"""Adapt ToolSpec arguments, invocation and results for runtime callers."""

import copy
import inspect
import json
import os
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from openminion.base.config.env import EnvironmentConfig, resolve_environment_config
from openminion.base.config import resolve_data_root, resolve_home_root
from openminion.modules.artifact.refs import create_default_artifactctl
from openminion.modules.tool.base import ToolExecutionContext, ToolExecutionResult
from openminion.modules.tool.runtime.argument_repair import (
    repair_model_tool_arguments,
)
from openminion.modules.tool.runtime.result_cleaner import strip_tool_result_noise
from openminion.modules.tool.runtime.grounding_footer import with_source_footer
from openminion.modules.tool.runtime.context import enforce_watch_target_binding

_POLICY_REPLAY_SOURCE = "policy_replay"
_CONFIRMATION_SOURCE_METADATA_KEY = "confirmation_source"
_CONFIRMATION_GRANT_ID_METADATA_KEY = "confirmation_grant_id"


def requires_policy_service(tool: Any) -> bool:
    return bool(getattr(tool, "dangerous", False)) and callable(
        getattr(tool, "confirmation_preview", None)
    )


def _context_confirm_requested(
    context: ToolExecutionContext, tool: Any, args: dict[str, Any], policy: Any
) -> bool:
    from openminion.tools.exec.consent import uses_exec_consent

    if bool(getattr(context, "confirm", False)):
        return True
    if uses_exec_consent(tool, args, policy):
        return False
    metadata = context.metadata if isinstance(context.metadata, Mapping) else {}
    source = str(metadata.get(_CONFIRMATION_SOURCE_METADATA_KEY, "") or "").strip()
    grant_id = str(metadata.get(_CONFIRMATION_GRANT_ID_METADATA_KEY, "") or "").strip()
    return bool(grant_id) and source == _POLICY_REPLAY_SOURCE


def _validated_tool_arguments(
    *,
    tool_name: str,
    args_model: Any,
    arguments: Mapping[str, Any],
    context: ToolExecutionContext,
) -> dict[str, Any] | ToolExecutionResult:
    from openminion.modules.brain.runtime.recovery import (
        TCRPContext,
        TCRPRetryBudget,
        validate_payload,
    )

    try:
        if not hasattr(args_model, "model_validate"):
            return dict(arguments)
        validation = validate_payload(
            repair_model_tool_arguments(
                dict(arguments),
                args_model=args_model,
                channel_name=f"tool_spec:{tool_name}.args",
            ),
            model=args_model,
            ctx=TCRPContext(
                channel_name=f"tool_spec:{tool_name}.args",
                session_id=str(context.session_id or "").strip(),
                agent_id=str((context.metadata or {}).get("agent_id", "") or ""),
                trace_id=str((context.metadata or {}).get("trace_id", "") or ""),
            ),
            retry_budget=TCRPRetryBudget(
                channel_name=f"tool_spec:{tool_name}.args",
                max_retries=0,
            ),
        )
        if validation.structured_payload is None:
            message = "Invalid tool arguments."
            if validation.validation_errors:
                first_error = validation.validation_errors[0]
                message = (
                    f"Invalid tool arguments: {first_error.field_path} "
                    f"{first_error.error_code.value}"
                )
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                content="",
                verified=False,
                error=message,
                data={
                    "error_code": "invalid_arguments",
                    "reason_code": "tool_arg_validation_failed",
                    "tcrp.validation_errors": [
                        item.model_dump(mode="json")
                        for item in validation.validation_errors
                    ],
                },
            )
        parsed = validation.structured_payload
        if hasattr(parsed, "model_dump"):
            return parsed.model_dump(exclude_none=True)
        if isinstance(parsed, Mapping):
            return dict(parsed)
        return dict(arguments)
    except Exception as exc:
        return ToolExecutionResult(
            tool_name=tool_name,
            ok=False,
            content="",
            verified=False,
            error=f"Invalid tool arguments: {exc}",
            data={
                "error_code": "invalid_arguments",
                "reason_code": "tool_arg_validation_failed",
            },
        )


def _build_tool_runtime_context(
    *,
    tool: Any,
    tool_name: str,
    context: ToolExecutionContext,
    artifactctl: Any,
    arguments: dict[str, Any],
) -> Any:
    from openminion.modules.tool.runtime import (
        RuntimeContext,
        build_runtime_repositories,
    )
    from openminion.modules.tool.runtime.policy import DEFAULT_POLICY, Policy

    metadata = _normalized_workspace_metadata(context.metadata)
    workspace = resolve_workspace(context=context)
    policy_payload = copy.deepcopy(DEFAULT_POLICY)
    policy_payload.update(
        {
            "workspace_root": str(workspace),
            "context_metadata": metadata,
        }
    )
    agent_id = str(metadata.get("agent_id", "")).strip()
    if agent_id:
        policy_payload["agent_id"] = agent_id
    policy = Policy(raw=policy_payload)
    runtime_ctx = RuntimeContext(
        policy=policy,
        workspace=workspace,
        run_root=resolve_run_root(workspace=workspace, context=context),
        scope=resolve_tool_scope(tool=tool),
        confirm=_context_confirm_requested(context, tool, arguments, policy),
        env=EnvironmentConfig.from_sources(
            runtime_env=resolve_runtime_env(context=context)
        ),
        repositories=build_runtime_repositories(context_metadata=metadata),
        artifactctl=artifactctl,
        retrieve_ctl=context.retrieve_ctl,
        tool_resources=context.tool_resources,
        subject_id=context.subject_id,
        memory_service=context.memory_service,
        knowledge_graph_service=context.knowledge_graph_service,
        sandbox_runner=context.sandbox_runner,
        security_lab_runner=context.security_lab_runner,
        security_lab_metadata=context.security_lab_metadata,
        authored_tools_api=context.authored_tools_api,
        a2a_delegate_api=context.a2a_delegate_api,
        agent_query=context.agent_query,
        telemetryctl=context.telemetryctl,
        telemetry_session_id=str(context.session_id or "").strip() or None,
        telemetry_turn_id=str(
            metadata.get("turn_id") or metadata.get("trace_id") or ""
        ).strip()
        or None,
        ops_service=context.ops_service,
        tool_registry=context.tool_registry,
        task_manager=context.task_manager,
        scheduler_readiness=context.scheduler_readiness,
    )
    runtime_ctx.session_id = str(context.session_id or "").strip() or None
    runtime_ctx.trace_id = str(metadata.get("trace_id", "")).strip()
    runtime_ctx.agent_id = agent_id or None
    runtime_ctx.tool_name = tool_name
    return runtime_ctx


def _json_safe_tool_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {key: _json_safe_tool_value(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_tool_value(item) for item in value]
    return value


def _tool_result_from_payload(*, tool_name: str, payload: Any) -> ToolExecutionResult:
    payload_dict = (
        dict(payload)
        if isinstance(payload, Mapping)
        else {
            "ok": True,
            "data": {"result": payload},
        }
    )
    ok_field = payload_dict.get("ok")
    if ok_field is None:
        status = str(payload_dict.get("status", "") or "").strip().lower()
        raw_error = payload_dict.get("error")
        if isinstance(raw_error, Mapping):
            error_present = bool(raw_error.get("message") or raw_error.get("code"))
        else:
            error_present = bool(raw_error)
        ok = status not in {"error", "denied", "timeout"} and not error_present
    else:
        ok = bool(ok_field)
    verified = bool(payload_dict.get("verified", ok))
    content = str(payload_dict.get("content", "") or "")
    raw_source = payload_dict.get("source", "")
    source = (
        str(raw_source.get("provider_id", "") or "").strip()
        if isinstance(raw_source, Mapping)
        else str(raw_source or "").strip()
    )
    raw_error = payload_dict.get("error")
    error_message = (
        str(raw_error.get("message") or raw_error.get("code") or "")
        if isinstance(raw_error, Mapping)
        else str(raw_error or "")
    )
    data_field = payload_dict.get("data")
    data = (
        dict(data_field)
        if isinstance(data_field, Mapping)
        else {
            key: value
            for key, value in payload_dict.items()
            if key not in {"ok", "verified", "content", "error", "source"}
        }
    )
    data = strip_tool_result_noise(data)
    if isinstance(raw_error, Mapping):
        data["error_code"] = str(raw_error.get("code", "") or "EXEC_ERROR")
        if isinstance(raw_error.get("details"), Mapping):
            data["details"] = dict(raw_error["details"])
    data = _json_safe_tool_value(data)
    if not content and data:
        try:
            content = json.dumps(data, sort_keys=True, default=str)
        except Exception:
            content = str(data)
    if ok and source:
        content = with_source_footer(content, source)
    return ToolExecutionResult(
        tool_name=tool_name,
        ok=ok,
        content=content,
        verified=verified,
        error=error_message,
        data=data,
        source=source,
    )


def execute_tool_spec_call(
    *,
    tool: Any,
    arguments: Mapping[str, Any],
    context: ToolExecutionContext,
) -> ToolExecutionResult:
    from openminion.modules.tool.errors import ToolRuntimeError

    tool_name = str(getattr(tool, "name", "")).strip() or "unknown"
    if requires_policy_service(tool):
        return ToolExecutionResult(
            tool_name=tool_name,
            ok=False,
            content="",
            verified=False,
            error="This tool requires the canonical policy service.",
            data={"error_code": "POLICY_MODE_UNSUPPORTED"},
        )
    args_model = getattr(tool, "args_model", dict)
    validated_args = _validated_tool_arguments(
        tool_name=tool_name,
        args_model=args_model,
        arguments=arguments,
        context=context,
    )
    if isinstance(validated_args, ToolExecutionResult):
        return validated_args
    enforce_watch_target_binding(validated_args, context.metadata)
    owned_artifactctl = None
    artifactctl = context.artifactctl
    if artifactctl is None:
        owned_artifactctl = resolve_artifactctl()
        artifactctl = owned_artifactctl
    try:
        runtime_ctx = _build_tool_runtime_context(
            tool=tool,
            tool_name=tool_name,
            context=context,
            artifactctl=artifactctl,
            arguments=validated_args,
        )

        handler = getattr(tool, "handler", None)
        if not callable(handler):
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                content="",
                verified=False,
                error="tool handler is not callable",
                data={},
            )

        try:
            from openminion.modules.tool.runtime.dependencies import (
                enforce_tool_dependencies,
            )

            runtime_ctx.policy.ensure_confirm_if_required(
                tool_name=tool_name,
                args=validated_args,
                confirm=runtime_ctx.confirm,
                dangerous_default=bool(getattr(tool, "dangerous", False)),
            )
            enforce_tool_dependencies(tool, runtime_context=runtime_ctx)
            payload = invoke_tool_spec_handler(
                handler=handler,
                arguments=validated_args,
                runtime_ctx=runtime_ctx,
            )
            if inspect.iscoroutine(payload):
                from openminion.modules.runtime.sync import run_async_compat

                payload = run_async_compat(payload, preserve_result_on_cancel=True)
        except ToolRuntimeError as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                content="",
                verified=False,
                error=exc.message,
                data={"error_code": exc.code, "details": dict(exc.details or {})},
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                content="",
                verified=False,
                error=f"{type(exc).__name__}: {exc}",
                data={},
            )

        return _tool_result_from_payload(tool_name=tool_name, payload=payload)
    finally:
        if owned_artifactctl is not None:
            owned_artifactctl.close()


def invoke_tool_spec_handler(
    *,
    handler: Any,
    arguments: Mapping[str, Any],
    runtime_ctx: Any,
) -> Any:
    try:
        signature = inspect.signature(handler)
        params = list(signature.parameters.values())
    except Exception:
        params = []

    if len(params) >= 2:
        first = str(params[0].name or "").strip().lower()
        second = str(params[1].name or "").strip().lower()
        first_is_ctx = "ctx" in first or "context" in first
        second_is_ctx = "ctx" in second or "context" in second
        if first_is_ctx and not second_is_ctx:
            return handler(runtime_ctx, arguments)
        if second_is_ctx and not first_is_ctx:
            return handler(arguments, runtime_ctx)

    return handler(arguments, runtime_ctx)


def resolve_workspace(*, context: ToolExecutionContext) -> Path:
    metadata = _normalized_workspace_metadata(context.metadata)
    raw = str(metadata.get("workspace_root", "")).strip()
    if raw:
        candidate = Path(raw).expanduser()
    else:
        candidate = Path(os.getcwd())
    try:
        return candidate.resolve(strict=False)
    except Exception:
        return Path(os.getcwd()).resolve(strict=False)


def _normalized_workspace_metadata(
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    normalized = dict(metadata or {})
    raw_root = str(normalized.get("workspace_root", "") or "").strip()
    raw_working_dir = str(normalized.get("working_dir", "") or "").strip()
    if not raw_root and raw_working_dir:
        normalized["workspace_root"] = raw_working_dir
    if not str(normalized.get("cwd", "") or "").strip() and raw_working_dir:
        normalized["cwd"] = raw_working_dir
    return normalized


def resolve_runtime_env(*, context: ToolExecutionContext) -> dict[str, Any]:
    metadata = context.metadata if isinstance(context.metadata, Mapping) else {}
    payload = metadata.get("runtime_env")
    if isinstance(payload, Mapping):
        return dict(payload)
    if isinstance(payload, str):
        token = payload.strip()
        if token:
            try:
                decoded = json.loads(token)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, Mapping):
                return dict(decoded)
    return {}


def resolve_artifactctl() -> Any:
    return create_default_artifactctl()


def resolve_run_root(*, workspace: Path, context: ToolExecutionContext) -> Path:
    del workspace
    session = str(context.session_id or "default").strip() or "default"
    safe_session = (
        "".join(
            ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in session
        ).strip("-")
        or "default"
    )
    home_root = resolve_home_root()
    env_config = resolve_environment_config(
        runtime_env=resolve_runtime_env(context=context)
    )
    data_root = resolve_data_root(
        home_root,
        data_root=env_config.openminion_data_root or None,
    )
    run_root = data_root / "tool-runtime" / "sessions" / safe_session
    (run_root / "artifacts").mkdir(parents=True, exist_ok=True)
    return run_root


def resolve_tool_scope(*, tool: Any) -> str:
    min_scope = (
        str(getattr(tool, "min_scope", "WRITE_SAFE") or "WRITE_SAFE").strip().upper()
    )
    if min_scope in {"READ_ONLY", "WRITE_SAFE", "POWER_USER", "UI_AUTOMATION"}:
        return min_scope
    return "WRITE_SAFE"
