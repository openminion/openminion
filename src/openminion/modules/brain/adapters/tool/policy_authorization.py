from __future__ import annotations

import asyncio
import concurrent.futures
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from openminion.modules.brain.constants import (
    BRAIN_STATE_ERROR,
    BRAIN_ACTION_STATUS_NEEDS_USER,
)
from openminion.modules.policy.models import PolicyControlError
from openminion.modules.runtime.sync import raise_if_cancelled
from openminion.modules.telemetry.trace.phase_timing import active_chat_phase
from openminion.modules.tool.plugin_api import (
    PolicyAuthorization,
    is_policy_authorization_pair,
)
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.registry import ToolSpec

from openminion.modules.tool import RuntimeContext, new_run_id
from openminion.modules.tool.contracts.schemas import TOOL_ERROR_CONFIRM_REQUIRED

if TYPE_CHECKING:
    from .runtime import ToolAdapter

from .blockchain_authorization import authorize_blockchain_send
from .policy_context import _approval_policy_facts, _is_confirm_required_code
from .results import _error_envelope, _policy_error


def requires_canonical_policy(tool_name: str) -> bool:
    tool, method = (
        tool_name.rsplit(".", 1) if "." in tool_name else (tool_name, "default")
    )
    return tool_name == "ops.command.run" or is_policy_authorization_pair(tool, method)


def requires_policy_confirmation(decision: Any) -> bool:
    return bool(decision.requires_confirm) or str(decision.code or "").lower() in {
        "require_approval",
        "confirm_required",
    }


def authorize_exact_tool_call(
    args: dict[str, Any],
    context: Any,
    policy_ctl: Any | None,
    *,
    spec: ToolSpec,
) -> dict[str, Any]:
    if spec.canonical_args is not None:
        try:
            args = spec.canonical_args(args)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ToolRuntimeError(
                "POLICY_DENIED", "Authorization arguments could not be verified."
            ) from exc
    if context.tool_name == "blockchain.send_transaction":
        args, context.policy_authorization = authorize_blockchain_send(
            args,
            context,
            policy_ctl,
        )
    else:
        tool, method = (
            context.tool_name.rsplit(".", 1)
            if "." in context.tool_name
            else (context.tool_name, "default")
        )
        if is_policy_authorization_pair(tool, method):
            if spec.policy_authorizer is None:
                raise ToolRuntimeError(
                    "POLICY_DENIED", "Exact action authorizer is unavailable."
                )
            try:
                authorization = spec.policy_authorizer(args, context, policy_ctl)
            except ToolRuntimeError:
                raise
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                raise ToolRuntimeError(
                    "POLICY_DENIED", "Exact action authorization failed."
                ) from exc
            if not isinstance(authorization, PolicyAuthorization):
                raise ToolRuntimeError(
                    "POLICY_DENIED", "Exact action authorization is invalid."
                )
            context.policy_authorization = authorization
    return args


def deny_inline_canonical_confirmation(
    policy_ctl: Any, tool_name: str, approval_id: str
) -> None:
    if policy_ctl is None or not requires_canonical_policy(tool_name):
        return
    try:
        policy_ctl.resolve_confirmation(approval_id, "deny")
    except PolicyControlError:
        pass


def invoke_inline_approval_callback(
    callback: Any,
    *,
    policy_ctl: Any,
    tool_name: str,
    args: dict[str, Any],
    approval_id: str,
    details: Mapping[str, Any] | None = None,
    reason_code: str = "",
) -> bool:
    try:
        raise_if_cancelled()
        with active_chat_phase("approval_wait"):
            approved = bool(
                callback(
                    tool_name,
                    dict(args),
                    approval_id,
                    _approval_policy_facts(
                        tool_name=tool_name,
                        details=details,
                        reason_code=reason_code,
                    ),
                )
            )
        raise_if_cancelled()
        return approved
    except (asyncio.CancelledError, concurrent.futures.CancelledError) as exc:
        deny_inline_canonical_confirmation(policy_ctl, tool_name, approval_id)
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise asyncio.CancelledError("Turn cancelled.") from exc


def settle_inline_canonical_confirmation(
    policy_ctl: Any,
    *,
    tool_name: str,
    approval_id: str,
    approved: bool,
    start_time: float,
) -> dict[str, Any] | None:
    if not requires_canonical_policy(tool_name):
        return None
    if policy_ctl is None:
        return _error_envelope(
            status=BRAIN_STATE_ERROR,
            summary="Operations approval is unavailable",
            code="POLICY_DENIED",
            message="Operations approval is unavailable.",
            latency_ms=int((time.monotonic() - start_time) * 1000),
            details={"reason": "action_policy_unavailable"},
        )
    try:
        policy_ctl.resolve_confirmation(
            approval_id,
            "allow_once" if approved else "deny",
        )
    except PolicyControlError as exc:
        return _policy_error(exc, int((time.monotonic() - start_time) * 1000))
    return None


def replay_inline_approval(
    adapter: ToolAdapter,
    *,
    command: dict[str, Any],
    tool_name: str,
    args: dict[str, Any],
    approval_id: str,
    session_id: str,
    trace_id: str,
    start_time: float,
    details: Mapping[str, Any] | None = None,
    reason_code: str = "",
    exec_context: RuntimeContext | None = None,
    exec_spec: ToolSpec | None = None,
) -> dict[str, Any] | None:
    from openminion.tools.exec.consent import (
        uses_exec_consent,
        prepare_exec_consent,
        exec_consent_preview,
    )

    exec_preparation = None
    try:
        if (
            exec_context is not None
            and exec_spec is not None
            and uses_exec_consent(exec_spec, args, exec_context.policy)
        ):
            try:
                exec_preparation = prepare_exec_consent(args, exec_context)
            except ToolRuntimeError as exc:
                return _error_envelope(
                    status=BRAIN_STATE_ERROR,
                    summary="Tool preparation failed",
                    code=exc.code,
                    message=exc.message,
                    latency_ms=int((time.monotonic() - start_time) * 1000),
                    details=dict(exc.details or {}),
                )
            args = exec_consent_preview(exec_preparation)
            if isinstance(details, dict):
                details["preview"] = args
        if adapter._approval_callback is None:
            return None
        approved = invoke_inline_approval_callback(
            adapter._approval_callback,
            policy_ctl=adapter.policy_ctl,
            tool_name=tool_name,
            args=args,
            approval_id=approval_id,
            details=details,
            reason_code=reason_code,
        )
    except Exception as exc:
        try:
            raise_if_cancelled()
        except asyncio.CancelledError:
            deny_inline_canonical_confirmation(
                adapter.policy_ctl, tool_name, approval_id
            )
            raise
        return _error_envelope(
            status=BRAIN_STATE_ERROR,
            summary="Tool approval failed",
            code="POLICY_DENIED",
            message=str(exc) or "Tool approval failed",
            latency_ms=int((time.monotonic() - start_time) * 1000),
            details={"reason": "approval_callback_failed"},
        )
    if policy_err := settle_inline_canonical_confirmation(
        adapter.policy_ctl,
        tool_name=tool_name,
        approval_id=approval_id,
        approved=approved,
        start_time=start_time,
    ):
        return policy_err
    if not approved:
        return _error_envelope(
            status=BRAIN_STATE_ERROR,
            summary="Tool execution denied by operator",
            code="POLICY_DENIED",
            message="Tool execution denied by operator.",
            latency_ms=int((time.monotonic() - start_time) * 1000),
            details={"reason": "operator_denied"},
        )
    inputs = command.get("inputs")
    replay_inputs = dict(inputs) if isinstance(inputs, Mapping) else {}
    replay_inputs["confirmation_grant_id"] = approval_id
    replay_inputs["confirmation_source"] = "policy_replay"
    return adapter.execute(
        command={**command, "inputs": replay_inputs},
        session_id=session_id,
        trace_id=trace_id,
        _exec_preparation=exec_preparation,
    )


def evaluate_tool_policy(
    adapter: ToolAdapter,
    *,
    command: dict[str, Any],
    validated_args: dict[str, Any],
    ctx: RuntimeContext,
    spec: ToolSpec,
    start_time: float,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if ctx.policy_adapter is not None:
        policy_decision = ctx.policy_adapter.evaluate(
            tool_name=ctx.tool_name,
            tool_spec=spec,
            args=validated_args,
        )
        if not policy_decision.allowed:
            details = dict(policy_decision.details or {})
            details.setdefault(
                "requires_confirm",
                bool(policy_decision.requires_confirm),
            )
            requires_confirm = requires_policy_confirmation(policy_decision)
            status = (
                BRAIN_ACTION_STATUS_NEEDS_USER
                if requires_confirm
                else BRAIN_STATE_ERROR
            )
            error_code = (
                TOOL_ERROR_CONFIRM_REQUIRED
                if requires_confirm
                else str(policy_decision.code or "POLICY_DENIED")
            )
            if requires_confirm:
                approval_id = str(details.get("approval_id", "") or new_run_id())
                details.setdefault("approval_id", approval_id)
                details.setdefault(
                    "choices",
                    ["allow_once", "allow_session", "deny"],
                )
                details.setdefault("reason", "policy_confirmation_required")
                replay = replay_inline_approval(
                    adapter,
                    command=command,
                    tool_name=ctx.tool_name,
                    args=validated_args,
                    approval_id=approval_id,
                    session_id=str(ctx.session_id or ""),
                    trace_id=ctx.trace_id,
                    start_time=start_time,
                    details=details,
                    reason_code=str(policy_decision.code or ""),
                    exec_context=ctx,
                    exec_spec=spec,
                )
                if replay is not None:
                    return validated_args, replay
            return validated_args, _error_envelope(
                status=status,
                summary=str(policy_decision.reason or "Policy denied tool execution"),
                code=error_code,
                message=str(policy_decision.reason or "Policy denied"),
                latency_ms=int((time.monotonic() - start_time) * 1000),
                details=details,
            )
        if policy_decision.modified_args:
            validated_args = dict(policy_decision.modified_args)
    return validated_args, None


def handle_tool_policy_error(
    adapter: ToolAdapter,
    *,
    exc: ToolRuntimeError,
    command: dict[str, Any],
    validated_args: dict[str, Any],
    ctx: RuntimeContext,
    spec: ToolSpec,
    replay_confirmed: bool,
    start_time: float,
) -> dict[str, Any]:
    requires_confirm = _is_confirm_required_code(exc.code)
    if requires_confirm and not replay_confirmed:
        details = dict(exc.details or {})
        approval_id = str(details.get("approval_id", "") or new_run_id())
        replay = replay_inline_approval(
            adapter,
            command=command,
            tool_name=ctx.tool_name,
            args=dict(details.get("preview") or validated_args),
            approval_id=approval_id,
            session_id=str(ctx.session_id or ""),
            trace_id=ctx.trace_id,
            start_time=start_time,
            details=details,
            reason_code=str(exc.code or ""),
            exec_context=ctx,
            exec_spec=spec,
        )
        if replay is not None:
            return replay
    return _error_envelope(
        status=BRAIN_ACTION_STATUS_NEEDS_USER
        if requires_confirm
        else BRAIN_STATE_ERROR,
        summary=exc.message or "Tool execution failed",
        code=TOOL_ERROR_CONFIRM_REQUIRED if requires_confirm else exc.code,
        message=exc.message or "Tool execution failed",
        latency_ms=int((time.monotonic() - start_time) * 1000),
        details=dict(exc.details or {}),
    )


__all__ = [
    "authorize_exact_tool_call",
    "deny_inline_canonical_confirmation",
    "invoke_inline_approval_callback",
    "requires_canonical_policy",
    "requires_policy_confirmation",
    "settle_inline_canonical_confirmation",
]
