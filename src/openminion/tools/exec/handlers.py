import re
import time
from typing import Any
from collections.abc import Iterable

from openminion.modules.tool.contracts.model_ids import (
    MODEL_EXEC_KILL,
    MODEL_EXEC_POLL,
    MODEL_EXEC_RUN,
)
from openminion.modules.tool.runtime.context import RuntimeContext
from openminion.modules.tool.family.events import emit_family_event
from openminion.modules.tool.errors import ToolRuntimeError

from .constants import (
    EXEC_PROCESS_STATUS_KILLED,
    EXEC_STATUS_ERROR,
    EXEC_STATUS_OK,
)
from .process import PROCESS_MANAGER
from .schemas import (
    AckStatus,
    ExecErrorModel,
    ExecRunArgs,
    ProcessAckResult,
    ProcessClearArgs,
    ProcessKillArgs,
    ProcessListArgs,
    ProcessListResult,
    ProcessPollArgs,
    ProcessPollResult,
    ProcessPasteArgs,
    ProcessSendKeysArgs,
    ProcessSubmitArgs,
)

from .events import _emit_exec_operation
from .policy import _agent_id, _sanitize_command, _validate_host_allowlist
from .results import (
    _artifactize_output,
    _decode_preview,
    _sandbox_error_result,
    _status_for_entry,
)
from .sessions import (
    _ExecRunPreparation,
    _host_execution_enabled,
    _prepare_exec_run,
    _prepare_security_lab_exec,
    _sandbox_runner_for_ctx,
    _sandbox_session_manager_for_ctx,
    _security_lab_required,
    _session_backend_for_ctx,
    _start_exec_run_session,
)


_KEY_ALIASES = {
    "ENTER": b"\r",
    "RETURN": b"\r",
    "TAB": b"\t",
    "BACKSPACE": b"\x7f",
    "ESC": b"\x1b",
    "UP": b"\x1b[A",
    "DOWN": b"\x1b[B",
    "LEFT": b"\x1b[D",
    "RIGHT": b"\x1b[C",
    "C-C": b"\x03",
    "C-D": b"\x04",
    "C-Z": b"\x1a",
}


def _gateway_fallback_policy(command: str, ctx: RuntimeContext) -> dict[str, str]:
    allowed, _message, _details = _validate_host_allowlist(command, ctx)
    if allowed:
        return {"host": "gateway", "security": "allowlist", "ask": "off"}
    return {"host": "gateway", "security": "full", "ask": "on-miss"}


def _exec_run_sandbox_unavailable(params: ExecRunArgs, ctx: RuntimeContext) -> bool:
    return (
        not _security_lab_required(ctx)
        and params.host == "sandbox"
        and _sandbox_runner_for_ctx(ctx) is None
        and _sandbox_session_manager_for_ctx(ctx) is None
    )


def _check_exec_run_availability(args: dict[str, Any], ctx: RuntimeContext) -> None:
    params = ExecRunArgs.model_validate(args)
    if _exec_run_sandbox_unavailable(params, ctx) and not _host_execution_enabled(ctx):
        raise ToolRuntimeError(
            "SANDBOX_UNAVAILABLE",
            (
                "sandbox execution is not configured; use structured file tools, "
                "configure a sandbox, or restart with --allow-unsandboxed-exec"
            ),
            {
                "host": params.host,
                "host_warning": (
                    "Unsandboxed commands use the OpenMinion process's OS "
                    "permissions and are not confined to workspace roots."
                ),
            },
        )


def _encode_keys(keys: Iterable[str]) -> bytes:
    output = bytearray()
    for raw in keys:
        normalized = str(raw).strip()
        if not normalized:
            continue
        key_upper = normalized.upper()
        if key_upper in _KEY_ALIASES:
            output.extend(_KEY_ALIASES[key_upper])
            continue
        if re.fullmatch(r"C-[A-Z]", key_upper):
            ctrl_char = ord(key_upper[-1]) - ord("A") + 1
            output.append(ctrl_char)
            continue
        if len(normalized) == 1:
            output.extend(normalized.encode("utf-8", errors="replace"))
            continue
        # Unknown symbolic key; emit nothing to avoid sending surprising bytes.
    return bytes(output)


def _exec_run_target(params: ExecRunArgs, ctx: RuntimeContext) -> ExecRunArgs:
    if (
        not _security_lab_required(ctx)
        and params.host == "sandbox"
        and _sandbox_runner_for_ctx(ctx) is None
        and _sandbox_session_manager_for_ctx(ctx) is None
        and _host_execution_enabled(ctx)
    ):
        params = params.model_copy(update=_gateway_fallback_policy(params.command, ctx))
    return params


def _prepare_exec_run_request(
    params: ExecRunArgs,
    ctx: RuntimeContext,
    started: float,
    *,
    emit_requested: bool = True,
) -> tuple[_ExecRunPreparation | None, dict[str, Any] | None, dict[str, Any]]:
    tool_name = MODEL_EXEC_RUN
    request_payload = {
        "tool": tool_name,
        "command": _sanitize_command(params.command),
        "workdir": params.workdir,
        "host": params.host,
        "security": params.security,
        "ask": params.ask,
        "ask_fallback": params.ask_fallback,
        "background": params.background,
        "pty": params.pty,
        "timeout_s": params.timeout_s,
        "yield_ms": params.yield_ms,
        "include_evidence_artifact": params.include_evidence_artifact,
    }
    if emit_requested:
        emit_family_event(
            ctx, event="tool.requested", payload={"request": request_payload}
        )
    if _exec_run_sandbox_unavailable(params, ctx):
        return (
            None,
            _sandbox_error_result(
                ctx=ctx,
                request_payload=request_payload,
                started=started,
                tool_name=tool_name,
                code="SANDBOX_UNAVAILABLE",
                message=(
                    "sandbox execution is not configured; use structured file tools, "
                    "configure a sandbox, or restart with --allow-unsandboxed-exec"
                ),
                details={
                    "host": params.host,
                    "host_warning": (
                        "Unsandboxed commands use the OpenMinion process's OS "
                        "permissions and are not confined to workspace roots."
                    ),
                },
            ),
            request_payload,
        )
    prepare = (
        _prepare_security_lab_exec if _security_lab_required(ctx) else _prepare_exec_run
    )
    prep, early_result = prepare(
        params=params,
        ctx=ctx,
        started=started,
        tool_name=tool_name,
        request_payload=request_payload,
    )
    return prep, early_result, request_payload


def _h_exec_run(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    normalized_args = dict(args)
    security_lab_required = _security_lab_required(ctx)
    if (
        not security_lab_required
        and "host" not in normalized_args
        and _sandbox_runner_for_ctx(ctx) is None
        and _sandbox_session_manager_for_ctx(ctx) is None
        and _host_execution_enabled(ctx)
    ):
        normalized_args.update(
            _gateway_fallback_policy(
                str(normalized_args.get("command") or normalized_args.get("cmd") or ""),
                ctx,
            )
        )
    params = ExecRunArgs.model_validate(normalized_args)
    params = _exec_run_target(params, ctx)
    started = time.monotonic()
    prep, early_result, request_payload = _prepare_exec_run_request(
        params, ctx, started
    )
    if early_result is not None:
        return early_result
    assert prep is not None
    if ctx.exec_preparation is not None:
        from .consent import verify_exec_consent

        prep = verify_exec_consent(prep, ctx)
    return _start_exec_run_session(
        params=params,
        prep=prep,
        ctx=ctx,
        started=started,
        tool_name=MODEL_EXEC_RUN,
        request_payload=request_payload,
    )


def _h_process_poll(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessPollArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    session_backend = _session_backend_for_ctx(ctx, params.session_id)
    snapshot = session_backend.snapshot(session_id=params.session_id, agent_id=agent_id)
    if snapshot is None:
        _emit_exec_operation(
            ctx,
            operation="poll",
            tool_name=MODEL_EXEC_POLL,
            status=EXEC_STATUS_ERROR,
            error_code="NOT_FOUND",
            extra={"session_id": params.session_id},
        )
        result = ProcessPollResult(
            ok=False,
            status=EXEC_PROCESS_STATUS_KILLED,
            summary="Session not found.",
            error=ExecErrorModel(code="NOT_FOUND", message="session not found"),
        )
        return result.model_dump()

    stdout_new, stderr_new = session_backend.consume_new_output(
        session_id=params.session_id, agent_id=agent_id
    )
    stdout_artifact = _artifactize_output(
        ctx, session_id=params.session_id, stream="stdout-chunk", payload=stdout_new
    )
    stderr_artifact = _artifactize_output(
        ctx, session_id=params.session_id, stream="stderr-chunk", payload=stderr_new
    )

    result = ProcessPollResult(
        ok=True,
        status=_status_for_entry(snapshot),  # type: ignore[arg-type]
        exit_code=snapshot.exit_code,
        new_stdout_artifact=stdout_artifact,
        new_stderr_artifact=stderr_artifact,
        stdout_preview=_decode_preview(stdout_new, tail_lines=params.tail_lines)
        if stdout_new
        else None,
        stderr_preview=_decode_preview(stderr_new, tail_lines=params.tail_lines)
        if stderr_new
        else None,
        summary=f"Session {params.session_id} status={_status_for_entry(snapshot)}",
    )
    _emit_exec_operation(
        ctx,
        operation="poll",
        tool_name=MODEL_EXEC_POLL,
        status=EXEC_STATUS_OK,
        extra={"session_id": params.session_id, "status": result.status},
    )
    return result.model_dump()


def _h_process_send_keys(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessSendKeysArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    session_backend = _session_backend_for_ctx(ctx, params.session_id)
    snapshot = session_backend.snapshot(session_id=params.session_id, agent_id=agent_id)
    if snapshot is None:
        return ProcessAckResult(
            status=EXEC_STATUS_ERROR,
            summary="Session not found.",
            session_id=params.session_id,
            error=ExecErrorModel(code="NOT_FOUND", message="session not found"),
        ).model_dump()
    if not bool(snapshot.use_pty):
        return ProcessAckResult(
            status=EXEC_STATUS_ERROR,
            summary="send_keys requires a PTY session.",
            session_id=params.session_id,
            error=ExecErrorModel(
                code="INVALID_REQUEST", message="send_keys requires pty=true"
            ),
        ).model_dump()

    payload = _encode_keys(params.keys)
    if not payload:
        return ProcessAckResult(
            status=EXEC_STATUS_ERROR,
            summary="No encodable keys were provided.",
            session_id=params.session_id,
            error=ExecErrorModel(
                code="INVALID_ARGUMENT",
                message="keys list did not contain supported keys",
            ),
        ).model_dump()

    ok, message = session_backend.send_input(
        session_id=params.session_id, agent_id=agent_id, payload=payload
    )
    return ProcessAckResult(
        status=EXEC_STATUS_OK if ok else EXEC_STATUS_ERROR,
        summary=message,
        session_id=params.session_id,
        error=None if ok else ExecErrorModel(code="EXEC_ERROR", message=message),
    ).model_dump()


def _h_process_submit(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessSubmitArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    session_backend = _session_backend_for_ctx(ctx, params.session_id)
    ok, message = session_backend.send_input(
        session_id=params.session_id, agent_id=agent_id, payload=b"\r"
    )
    return ProcessAckResult(
        status=EXEC_STATUS_OK if ok else EXEC_STATUS_ERROR,
        summary=message,
        session_id=params.session_id,
        error=None if ok else ExecErrorModel(code="EXEC_ERROR", message=message),
    ).model_dump()


def _h_process_paste(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessPasteArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    payload = params.text.encode("utf-8", errors="replace")
    if params.bracketed:
        payload = b"\x1b[200~" + payload + b"\x1b[201~"
    session_backend = _session_backend_for_ctx(ctx, params.session_id)
    ok, message = session_backend.send_input(
        session_id=params.session_id, agent_id=agent_id, payload=payload
    )
    return ProcessAckResult(
        status=EXEC_STATUS_OK if ok else EXEC_STATUS_ERROR,
        summary=message,
        session_id=params.session_id,
        error=None if ok else ExecErrorModel(code="EXEC_ERROR", message=message),
    ).model_dump()


def _h_process_kill(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessKillArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    session_backend = _session_backend_for_ctx(ctx, params.session_id)
    ok, message, snapshot = session_backend.kill(
        session_id=params.session_id,
        agent_id=agent_id,
        signal_name=params.signal,
    )
    status: AckStatus = EXEC_STATUS_OK if ok else EXEC_STATUS_ERROR
    details = {"status": _status_for_entry(snapshot)} if snapshot is not None else {}
    requested_signal = str(params.signal or "TERM").strip().upper() or "TERM"
    operation = "kill" if requested_signal in {"KILL", "SIGKILL"} else "stop"
    _emit_exec_operation(
        ctx,
        operation=operation,
        tool_name=MODEL_EXEC_KILL,
        status=status,
        error_code=None if ok else "NOT_FOUND",
        extra={"session_id": params.session_id, "signal": requested_signal, **details},
    )
    return ProcessAckResult(
        status=status,
        summary=message,
        session_id=params.session_id,
        error=None
        if ok
        else ExecErrorModel(code="NOT_FOUND", message=message, details=details),
    ).model_dump()


def _h_process_clear(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessClearArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    session_backend = _session_backend_for_ctx(ctx, params.session_id)
    ok, message = session_backend.clear(session_id=params.session_id, agent_id=agent_id)
    return ProcessAckResult(
        status=EXEC_STATUS_OK if ok else EXEC_STATUS_ERROR,
        summary=message,
        session_id=params.session_id,
        error=None if ok else ExecErrorModel(code="INVALID_REQUEST", message=message),
    ).model_dump()


def _h_process_list(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    params = ProcessListArgs.model_validate(args)
    agent_id = _agent_id(ctx)
    sessions = PROCESS_MANAGER.list(
        agent_id=agent_id, include_exited=params.include_exited
    )
    sandbox_sessions = _sandbox_session_manager_for_ctx(ctx)
    if sandbox_sessions is not None:
        sessions.extend(
            sandbox_sessions.list(
                agent_id=agent_id,
                include_exited=params.include_exited,
            )
        )
        sessions.sort(
            key=lambda row: float(row.get("started_at_unix", 0.0)),
            reverse=True,
        )
    return ProcessListResult(sessions=sessions).model_dump()
