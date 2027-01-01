"""Bind foreground consent to private execution preparation."""

from copy import deepcopy
from inspect import unwrap
from dataclasses import replace
import time
from typing import Any

from openminion.base.redaction import redact_mapping
from openminion.base.runtime.sandbox import ExecPreparation, ExecSpec
from openminion.modules.runtime.sync import raise_if_cancelled
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.registry import ToolSpec
from openminion.modules.tool import RuntimeContext, Policy
from openminion.modules.tool.contracts.schemas import TOOL_ERROR_CONFIRM_REQUIRED

from .handlers import _exec_run_target, _prepare_exec_run_request
from .plugin import _h_exec_run
from .process import _process_environment
from .schemas import ExecRunArgs
from .sessions import _ExecRunPreparation


def uses_exec_consent(spec: ToolSpec, args: dict[str, Any], policy: Policy) -> bool:
    metadata = policy.raw.get("context_metadata") or {}
    handler = getattr(spec, "handler", None)
    return (
        callable(handler)
        and unwrap(handler) is _h_exec_run
        and getattr(spec, "args_model", None) is ExecRunArgs
        and not args.get("background", False)
        and not args.get("pty", False)
        and str(metadata.get("lab_required", "")).lower() != "true"
    )


def _prepare_exec_consent(
    prep: _ExecRunPreparation, ctx: RuntimeContext
) -> _ExecRunPreparation:
    if prep.use_sandbox_runner:
        prepare = getattr(prep.sandbox_runner, "prepare_exec", None)
        if not callable(prepare):
            raise ToolRuntimeError(
                "POLICY_MODE_UNSUPPORTED",
                "This backend cannot prepare foreground consent.",
            )
        consent = prepare(prep.exec_spec, prep.sandbox_spec)
        if not isinstance(consent, ExecPreparation):
            raise ToolRuntimeError(
                "POLICY_DENIED", "Execution preparation could not be verified."
            )
    else:
        consent = ExecPreparation(
            ExecSpec(
                cmd=list(prep.shell_argv),
                cwd=str(prep.cwd_path),
                env=_process_environment(prep.env),
                inherit_env=False,
            )
        )
    return replace(
        prep, exec_spec=consent.spec, consent=consent, session_id=ctx.session_id
    )


def prepare_exec_consent(
    args: dict[str, Any], ctx: RuntimeContext
) -> _ExecRunPreparation:
    # ToolAdapter has already validated this exact built-in model and dumped field names.
    params = _exec_run_target(ExecRunArgs.model_construct(**deepcopy(args)), ctx)
    # Check hard denials without consuming consent or starting execution.
    prep, error, _request = _prepare_exec_run_request(
        params, replace(ctx, confirm=True), time.monotonic(), emit_requested=False
    )
    if error is not None:
        failure = error["error"]
        raise ToolRuntimeError(
            failure["code"], failure["message"], failure.get("details")
        )
    assert prep is not None
    return _prepare_exec_consent(prep, ctx)


def exec_consent_preview(prep: _ExecRunPreparation) -> dict[str, Any]:
    consent = prep.consent
    assert consent is not None
    preview = prep.params.model_dump(exclude={"env"})
    preview.update(
        argv=consent.spec.cmd,
        workdir=str(prep.cwd_path)
        if consent.workspace == "local"
        else "provider-assigned",
        backend=type(prep.sandbox_runner).__name__
        if prep.use_sandbox_runner
        else "local-process",
        workspace_settings=consent.settings,
        environment_keys=sorted(prep.env),
    )
    if consent.workspace == "provider-assigned":
        preview["local_workdir"] = str(prep.cwd_path)
    redacted: dict[str, Any] = redact_mapping(preview)[0]
    return redacted


def verify_exec_consent(
    prep: _ExecRunPreparation, ctx: RuntimeContext
) -> _ExecRunPreparation:
    approved: _ExecRunPreparation | None = ctx.exec_preparation
    assert approved is not None
    current = _prepare_exec_consent(prep, ctx)
    if (
        current.sandbox_runner is not approved.sandbox_runner
        or current.session_backend is not approved.session_backend
        or current != approved
    ):
        raise ToolRuntimeError(
            TOOL_ERROR_CONFIRM_REQUIRED,
            "Execution facts changed; fresh consent is required.",
            {
                "requires_confirm": True,
                "reason": "exec_preparation_changed",
                "preview": exec_consent_preview(current),
            },
        )
    raise_if_cancelled()
    ctx.exec_preparation = None
    return approved
