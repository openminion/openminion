"""Render exec outcomes, output previews and artifact references."""

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, cast

from openminion.base.runtime.sandbox import (
    ExecResult as SandboxExecResult,
)
from openminion.modules.runtime.sandboxes.security_lab import (
    SecurityLabExecutionDetails,
)
from openminion.modules.tool.runtime.context import (
    RuntimeContext,
    preferred_artifact_ref,
)
from openminion.modules.tool.family.events import emit_family_event
from openminion.modules.brain.runtime.escalation import pending_approval_decision

from .constants import (
    EXEC_ARTIFACT_THRESHOLD_BYTES,
    EXEC_MAX_PREVIEW_CHARS,
    EXEC_PROCESS_STATUS_EXITED,
    EXEC_PROCESS_STATUS_KILLED,
    EXEC_PROCESS_STATUS_RUNNING,
    EXEC_STATUS_APPROVAL_PENDING,
    EXEC_STATUS_ERROR,
    EXEC_STATUS_OK,
    EXEC_STATUS_TIMEOUT,
)
from .command_parser import CommandParseError, parse_command
from .process import ShellFamily, resolve_shell_family
from .schemas import (
    ExecErrorModel,
    ExecMetricsModel,
    ExecRunResult,
    ExecStatus,
)

from .events import (
    _declared_exec_risk_tier,
    _emit_exec_operation,
    _slug,
    _timestamp_token,
)


def _command_summary(
    *,
    exit_code: int | None,
    stdout_preview: str | None,
    stderr_preview: str | None,
) -> str:
    lines = [f"Command exited with code {exit_code}."]
    if stdout_preview:
        lines.extend(("", "stdout:", stdout_preview.rstrip()))
    if stderr_preview:
        lines.extend(("", "stderr:", stderr_preview.rstrip()))
    return "\n".join(lines)


def _artifact_ref_from_runtime(artifact: Any) -> Any:
    ref = preferred_artifact_ref(artifact)
    path = str(getattr(artifact, "path", ""))
    return {
        "ref": ref,
        "kind": "file",
        "name": Path(path).name,
        "meta": {
            "mime": getattr(artifact, "mime", ""),
            "bytes": int(getattr(artifact, "bytes", 0)),
            "sha256": str(getattr(artifact, "sha256", "")),
            "canonical_ref": str(getattr(artifact, "canonical_ref", "") or ""),
        },
    }


def _split_lines_tail(text: str, tail_lines: int) -> str:
    if tail_lines <= 0:
        return ""
    lines = text.splitlines()
    if len(lines) <= tail_lines:
        return text
    return "\n".join(lines[-tail_lines:])


def _decode_preview(
    payload: bytes,
    *,
    tail_lines: Optional[int] = None,
    untrusted: bool = False,
) -> str:
    decoded = payload.decode("utf-8", errors="replace")
    if untrusted:
        decoded = "".join(
            char
            if char in "\n\t" or 32 <= ord(char) < 127 or ord(char) >= 160
            else f"\\x{ord(char):02x}"
            for char in decoded
        )
    if tail_lines is not None:
        decoded = _split_lines_tail(decoded, tail_lines)
    marker = "[untrusted command output]\n" if untrusted else ""
    available = EXEC_MAX_PREVIEW_CHARS - len(marker)
    if len(decoded) > available:
        decoded = decoded[-available:]
    return marker + decoded


def _status_for_entry(entry: Any) -> str:
    if entry.exit_code is None:
        return EXEC_PROCESS_STATUS_RUNNING
    if bool(entry.killed) or bool(entry.timed_out) or int(entry.exit_code) < 0:
        return EXEC_PROCESS_STATUS_KILLED
    return EXEC_PROCESS_STATUS_EXITED


def _build_error(
    *,
    code: str,
    message: str,
    retryable: bool = False,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return ExecErrorModel(
        code=code,
        message=message,
        retryable=retryable,
        details=details or {},
    ).model_dump()


def _toolchain_discovery_failure_details(command: str) -> Dict[str, str]:
    shell_family = resolve_shell_family()
    if shell_family != ShellFamily.POSIX:
        return {}
    try:
        parsed = parse_command(command, shell_family=shell_family)
    except CommandParseError:
        return {}
    if len(parsed.segments) != 1:
        return {}
    argv = list(parsed.segments[0].argv)
    if len(argv) == 3 and argv[:2] == ["command", "-v"]:
        tool = str(argv[2]).strip()
    elif len(argv) == 2 and argv[0] == "which":
        tool = str(argv[1]).strip()
    else:
        return {}
    if not tool:
        return {}
    return {
        "action_class": "toolchain_discovery",
        "discovery_status": "not_found",
        "discovery_tool": tool,
        "next_action": (
            "Treat this as the tool being absent on this host. Do not repeat "
            "the identical discovery command; answer with the absence or ask "
            "whether to install/configure the toolchain."
        ),
    }


def _artifactize_output(
    ctx: RuntimeContext,
    *,
    session_id: str,
    stream: str,
    payload: bytes,
) -> Any:
    if not payload:
        return None
    relative_path = (
        f"artifacts/exec/{_slug(session_id)}-{stream}-{_timestamp_token()}.log"
    )
    artifact = ctx.write_artifact(relative_path, payload, "text/plain", durable=True)
    return _artifact_ref_from_runtime(artifact)


def _metrics(duration_ms: int, stdout_bytes: bytes, stderr_bytes: bytes) -> Any:
    return ExecMetricsModel(
        duration_ms=max(0, int(duration_ms)),
        bytes_out=len(stdout_bytes),
        bytes_err=len(stderr_bytes),
        retries=0,
    ).model_dump()


def _canonical_artifact_ref(value: Any) -> str:
    if not isinstance(value, Mapping):
        return ""
    ref = str(value.get("ref", "") or "")
    return ref if ref.startswith("artifact://sha256/") else ""


def _write_exec_evidence(
    *,
    ctx: RuntimeContext,
    tool_name: str,
    status: ExecStatus,
    exec_result: SandboxExecResult,
    details: SecurityLabExecutionDetails,
    stdout_bytes: bytes,
    stderr_bytes: bytes,
    stdout_artifact: Any,
    stderr_artifact: Any,
) -> Any:
    facts = details.execution_facts
    if facts is None:
        return None
    stdout_ref = _canonical_artifact_ref(stdout_artifact)
    stderr_ref = _canonical_artifact_ref(stderr_artifact)
    if (stdout_bytes and not stdout_ref) or (stderr_bytes and not stderr_ref):
        return None
    metadata = (getattr(ctx.policy, "raw", {}) or {}).get("context_metadata") or {}
    evidence = {
        "schema": "exec-evidence/v1",
        "tool_id": tool_name,
        "activity_class": str(metadata.get("activity_class", "") or ""),
        "session_id": str(ctx.session_id or ""),
        "activation_id": str(metadata.get("activation_id", "") or ""),
        "activation_expires_at": str(metadata.get("activation_expires_at", "") or ""),
        "agent_id": str(ctx.agent_id or metadata.get("agent_id", "") or ""),
        "profile_revision": str(metadata.get("profile_revision", "") or ""),
        "profile_version": str(metadata.get("profile_version", "") or ""),
        "permission_mode": str(ctx.permission_mode or ""),
        "config_fingerprint": str(metadata.get("config_fingerprint", "") or ""),
        "resolved_scope_fingerprint": str(
            metadata.get("resolved_scope_fingerprint", "") or ""
        ),
        "execution": asdict(facts),
        "result": {
            "status": status,
            "exit_code": exec_result.returncode,
            "timed_out": exec_result.timed_out,
            "terminated": details.terminated,
            "output_limited": details.output_limited,
            "limit_reason": details.limit_reason,
            "stdout": {
                "retained_bytes": len(stdout_bytes),
                "observed_bytes": details.stdout_observed_bytes,
                "truncated": details.stdout_truncated,
                "sha256": hashlib.sha256(stdout_bytes).hexdigest()
                if stdout_bytes
                else "",
                "artifact_ref": stdout_ref,
            },
            "stderr": {
                "retained_bytes": len(stderr_bytes),
                "observed_bytes": details.stderr_observed_bytes,
                "truncated": details.stderr_truncated,
                "sha256": hashlib.sha256(stderr_bytes).hexdigest()
                if stderr_bytes
                else "",
                "artifact_ref": stderr_ref,
            },
        },
    }
    payload = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    artifact = ctx.write_artifact(
        f"artifacts/exec/{uuid.uuid4().hex}-evidence.json",
        payload,
        "application/json",
        durable=True,
    )
    value = _artifact_ref_from_runtime(artifact)
    return value if _canonical_artifact_ref(value) else None


def _capture_sandbox_output(
    *,
    ctx: RuntimeContext,
    exec_result: SandboxExecResult,
    evidence_requested: bool,
) -> tuple[bytes, bytes, Any, Any, str | None, str | None]:
    details = cast(SecurityLabExecutionDetails | None, exec_result.execution_details)
    stdout_bytes = details.stdout_bytes if details else None
    stderr_bytes = details.stderr_bytes if details else None
    if stdout_bytes is None:
        stdout_bytes = exec_result.stdout.encode("utf-8", errors="replace")
    if stderr_bytes is None:
        stderr_bytes = exec_result.stderr.encode("utf-8", errors="replace")
    stdout_artifact = stderr_artifact = None
    stdout_preview = stderr_preview = None
    artifact_session_id = f"sandbox-{uuid.uuid4().hex[:12]}"

    if stdout_bytes and (
        evidence_requested or len(stdout_bytes) > EXEC_ARTIFACT_THRESHOLD_BYTES
    ):
        stdout_artifact = _artifactize_output(
            ctx,
            session_id=artifact_session_id,
            stream="stdout",
            payload=stdout_bytes,
        )
        stdout_preview = _decode_preview(
            stdout_bytes, tail_lines=80, untrusted=evidence_requested
        )
    elif stdout_bytes:
        stdout_preview = _decode_preview(stdout_bytes, untrusted=evidence_requested)

    if stderr_bytes and (
        evidence_requested or len(stderr_bytes) > EXEC_ARTIFACT_THRESHOLD_BYTES
    ):
        stderr_artifact = _artifactize_output(
            ctx,
            session_id=artifact_session_id,
            stream="stderr",
            payload=stderr_bytes,
        )
        stderr_preview = _decode_preview(
            stderr_bytes, tail_lines=80, untrusted=evidence_requested
        )
    elif stderr_bytes:
        stderr_preview = _decode_preview(stderr_bytes, untrusted=evidence_requested)
    return (
        stdout_bytes,
        stderr_bytes,
        stdout_artifact,
        stderr_artifact,
        stdout_preview,
        stderr_preview,
    )


def _write_requested_exec_evidence(
    *,
    ctx: RuntimeContext,
    tool_name: str,
    status: ExecStatus,
    exec_result: SandboxExecResult,
    stdout_bytes: bytes,
    stderr_bytes: bytes,
    stdout_artifact: Any,
    stderr_artifact: Any,
) -> Any:
    details = cast(SecurityLabExecutionDetails | None, exec_result.execution_details)
    if details is None:
        return None
    return _write_exec_evidence(
        ctx=ctx,
        tool_name=tool_name,
        status=status,
        exec_result=exec_result,
        details=details,
        stdout_bytes=stdout_bytes,
        stderr_bytes=stderr_bytes,
        stdout_artifact=stdout_artifact,
        stderr_artifact=stderr_artifact,
    )


def _sandbox_outcome(
    *,
    request_payload: Mapping[str, Any],
    timeout_s: int,
    exec_result: SandboxExecResult,
    details: SecurityLabExecutionDetails | None,
    stdout_preview: str | None,
    stderr_preview: str | None,
) -> tuple[ExecStatus, str, dict[str, Any] | None]:
    status: ExecStatus = EXEC_STATUS_OK
    summary = _command_summary(
        exit_code=exec_result.returncode,
        stdout_preview=stdout_preview,
        stderr_preview=stderr_preview,
    )
    if exec_result.timed_out:
        return (
            EXEC_STATUS_TIMEOUT,
            f"Command timed out after {timeout_s}s.",
            _build_error(
                code="SANDBOX_RESOURCE_LIMIT",
                message="sandbox resource limit exceeded",
                details={"timeout_s": timeout_s},
            ),
        )
    if details is not None and details.limit_reason is not None:
        return (
            EXEC_STATUS_ERROR,
            f"Command stopped at the sandbox {details.limit_reason} limit.",
            _build_error(
                code="SANDBOX_RESOURCE_LIMIT",
                message="sandbox resource limit exceeded",
                details={"limit_reason": details.limit_reason},
            ),
        )
    if int(exec_result.returncode or 0) == 0:
        return status, summary, None
    error_details: dict[str, Any] = {"exit_code": exec_result.returncode}
    error_details.update(
        _toolchain_discovery_failure_details(
            str(request_payload.get("command", "") or "")
        )
    )
    if error_details.get("discovery_status") == "not_found":
        tool = str(error_details.get("discovery_tool", "tool") or "tool")
        return EXEC_STATUS_OK, f"Toolchain discovery did not find {tool}.", None
    return (
        EXEC_STATUS_ERROR,
        summary,
        _build_error(
            code="EXEC_ERROR",
            message=f"command exited with code {exec_result.returncode}",
            details=error_details,
        ),
    )


def _exec_run_result_from_sandbox(
    *,
    ctx: RuntimeContext,
    request_payload: Mapping[str, Any],
    started: float,
    tool_name: str,
    timeout_s: int,
    exec_result: SandboxExecResult,
) -> Dict[str, Any]:
    evidence_requested = bool(request_payload.get("include_evidence_artifact"))
    (
        stdout_bytes,
        stderr_bytes,
        stdout_artifact,
        stderr_artifact,
        stdout_preview,
        stderr_preview,
    ) = _capture_sandbox_output(
        ctx=ctx,
        exec_result=exec_result,
        evidence_requested=evidence_requested,
    )
    details = cast(SecurityLabExecutionDetails | None, exec_result.execution_details)
    status, summary, error_payload = _sandbox_outcome(
        request_payload=request_payload,
        timeout_s=timeout_s,
        exec_result=exec_result,
        details=details,
        stdout_preview=stdout_preview,
        stderr_preview=stderr_preview,
    )
    evidence_artifact = None
    if evidence_requested:
        evidence_artifact = _write_requested_exec_evidence(
            ctx=ctx,
            tool_name=tool_name,
            status=status,
            exec_result=exec_result,
            stdout_bytes=stdout_bytes,
            stderr_bytes=stderr_bytes,
            stdout_artifact=stdout_artifact,
            stderr_artifact=stderr_artifact,
        )
    if evidence_requested and evidence_artifact is None:
        status = EXEC_STATUS_ERROR
        summary = "Command ran, but canonical execution evidence was unavailable."
        error_payload = _build_error(
            code="EVIDENCE_UNAVAILABLE",
            message="canonical execution evidence was unavailable",
        )
    terminated = None
    if exec_result.timed_out:
        terminated = True
    elif details is not None:
        terminated = details.terminated
    result = ExecRunResult(
        status=status,
        exit_code=exec_result.returncode,
        summary=summary,
        stdout_artifact=stdout_artifact,
        stderr_artifact=stderr_artifact,
        evidence_artifact=evidence_artifact,
        terminated=terminated,
        output_limited=details.output_limited if details else None,
        stdout_truncated=details.stdout_truncated if details else None,
        stderr_truncated=details.stderr_truncated if details else None,
        limit_reason=(
            "timeout"
            if exec_result.timed_out
            else details.limit_reason
            if details
            else None
        ),
        stdout=stdout_preview,
        stderr=stderr_preview,
        stdout_preview=stdout_preview,
        stderr_preview=stderr_preview,
        metrics=_metrics(
            int((time.monotonic() - started) * 1000), stdout_bytes, stderr_bytes
        ),
        error=ExecErrorModel.model_validate(error_payload) if error_payload else None,
    )
    if status == EXEC_STATUS_OK:
        emit_family_event(
            ctx,
            event="tool.completed",
            payload={
                "request": dict(request_payload),
                "exit_code": exec_result.returncode,
                "sandbox_runner": True,
            },
        )
        _emit_exec_operation(
            ctx,
            operation="run",
            tool_name=tool_name,
            status=EXEC_STATUS_OK,
            extra={"exit_code": exec_result.returncode, "sandbox_runner": True},
        )
    else:
        emit_family_event(
            ctx,
            event="tool.failed",
            payload={
                "request": dict(request_payload),
                "exit_code": exec_result.returncode,
                "sandbox_runner": True,
                "error": error_payload,
            },
        )
        error_code = None
        if isinstance(error_payload, dict):
            error_code = str(error_payload.get("code", "")).strip().upper() or None
        _emit_exec_operation(
            ctx,
            operation="run",
            tool_name=tool_name,
            status=EXEC_STATUS_ERROR,
            error_code=error_code,
            extra={"exit_code": exec_result.returncode, "sandbox_runner": True},
        )
        if status == EXEC_STATUS_TIMEOUT:
            _emit_exec_operation(
                ctx,
                operation="timeout",
                tool_name=tool_name,
                status=EXEC_STATUS_ERROR,
                error_code="TIMEOUT",
                extra={"timeout_s": timeout_s, "sandbox_runner": True},
            )

    return result.model_dump()


def _sandbox_error_result(
    *,
    ctx: RuntimeContext,
    request_payload: Mapping[str, Any],
    started: float,
    tool_name: str,
    code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    error = ExecErrorModel(
        code=code,
        message=message,
        details=details or {},
    )
    result = ExecRunResult(
        status=EXEC_STATUS_ERROR,
        summary=message,
        metrics=ExecMetricsModel(duration_ms=int((time.monotonic() - started) * 1000)),
        error=error,
    )
    emit_family_event(
        ctx,
        event="tool.failed",
        payload={
            "request": dict(request_payload),
            "error": error.model_dump(),
            "sandbox_runner": True,
        },
    )
    _emit_exec_operation(
        ctx,
        operation="run",
        tool_name=tool_name,
        status=EXEC_STATUS_ERROR,
        error_code=code,
        extra={"sandbox_runner": True},
    )
    return result.model_dump()


def _duration_ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _exec_run_error_result(
    *,
    ctx: RuntimeContext,
    request_payload: dict[str, Any],
    started: float,
    tool_name: str,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    summary: str | None = None,
    status: ExecStatus = EXEC_STATUS_ERROR,
    stdout_bytes: bytes = b"",
    stderr_bytes: bytes = b"",
) -> dict[str, Any]:
    error = ExecErrorModel(code=code, message=message, details=details or {})
    result = ExecRunResult(
        status=status,
        summary=summary or message,
        metrics=_metrics(_duration_ms_since(started), stdout_bytes, stderr_bytes),
        error=error,
    )
    emit_family_event(
        ctx,
        event="tool.failed",
        payload={"request": request_payload, "error": error.model_dump()},
    )
    _emit_exec_operation(
        ctx,
        operation="run",
        tool_name=tool_name,
        status=EXEC_STATUS_ERROR,
        error_code=code,
    )
    return result.model_dump()


def _exec_run_approval_pending_result(
    *,
    ctx: RuntimeContext,
    started: float,
    tool_name: str,
    approval_id: str,
) -> dict[str, Any]:
    approval = pending_approval_decision(
        declared_risk_tier=_declared_exec_risk_tier(tool_name),
        reason="host_execution_requires_approval",
    )
    result = ExecRunResult(
        status=EXEC_STATUS_APPROVAL_PENDING,
        risk_tier=approval.risk_tier,
        approval_id=approval_id,
        approval_response=approval.response,
        summary="Host execution requires approval.",
        metrics=ExecMetricsModel(duration_ms=_duration_ms_since(started)),
    )
    _emit_exec_operation(
        ctx,
        operation="run",
        tool_name=tool_name,
        status=EXEC_STATUS_OK,
        extra={"status": result.status, "approval_id": approval_id},
    )
    return result.model_dump()


def _build_completed_exec_run_result(
    *,
    ctx: RuntimeContext,
    request_payload: dict[str, Any],
    started: float,
    tool_name: str,
    session_id: str,
    snapshot: Any,
    stdout_bytes: bytes,
    stderr_bytes: bytes,
) -> dict[str, Any]:
    stdout_artifact = None
    stderr_artifact = None
    stdout_preview: Optional[str] = None
    stderr_preview: Optional[str] = None

    if len(stdout_bytes) > EXEC_ARTIFACT_THRESHOLD_BYTES:
        stdout_artifact = _artifactize_output(
            ctx, session_id=session_id, stream="stdout", payload=stdout_bytes
        )
        stdout_preview = _decode_preview(stdout_bytes, tail_lines=80)
    elif stdout_bytes:
        stdout_preview = _decode_preview(stdout_bytes)

    if len(stderr_bytes) > EXEC_ARTIFACT_THRESHOLD_BYTES:
        stderr_artifact = _artifactize_output(
            ctx, session_id=session_id, stream="stderr", payload=stderr_bytes
        )
        stderr_preview = _decode_preview(stderr_bytes, tail_lines=80)
    elif stderr_bytes:
        stderr_preview = _decode_preview(stderr_bytes)

    status: ExecStatus = EXEC_STATUS_OK
    summary = _command_summary(
        exit_code=snapshot.exit_code,
        stdout_preview=stdout_preview,
        stderr_preview=stderr_preview,
    )
    error_payload = None
    if bool(snapshot.timed_out):
        status = EXEC_STATUS_TIMEOUT
        summary = f"Command timed out after {snapshot.timeout_s}s."
        error_payload = _build_error(
            code="TIMEOUT",
            message="command timed out",
            details={"timeout_s": snapshot.timeout_s},
        )
    elif int(snapshot.exit_code or 0) != 0:
        details: Dict[str, Any] = {"exit_code": snapshot.exit_code}
        details.update(
            _toolchain_discovery_failure_details(
                str(request_payload.get("command", "") or "")
            )
        )
        message = f"command exited with code {snapshot.exit_code}"
        if details.get("discovery_status") == "not_found":
            tool = str(details.get("discovery_tool", "tool") or "tool")
            summary = f"Toolchain discovery did not find {tool}."
            status = EXEC_STATUS_OK
        else:
            status = EXEC_STATUS_ERROR
            error_payload = _build_error(
                code="EXEC_ERROR",
                message=message,
                details=details,
            )

    result = ExecRunResult(
        status=status,
        exit_code=snapshot.exit_code,
        summary=summary,
        stdout_artifact=stdout_artifact,
        stderr_artifact=stderr_artifact,
        stdout=stdout_preview,
        stderr=stderr_preview,
        stdout_preview=stdout_preview,
        stderr_preview=stderr_preview,
        metrics=_metrics(_duration_ms_since(started), stdout_bytes, stderr_bytes),
        error=ExecErrorModel.model_validate(error_payload) if error_payload else None,
    )
    if status == EXEC_STATUS_OK:
        emit_family_event(
            ctx,
            event="tool.completed",
            payload={
                "request": request_payload,
                "exit_code": snapshot.exit_code,
                "session_id": session_id,
            },
        )
        _emit_exec_operation(
            ctx,
            operation="run",
            tool_name=tool_name,
            status=EXEC_STATUS_OK,
            extra={"session_id": session_id, "exit_code": snapshot.exit_code},
        )
        return result.model_dump()

    emit_family_event(
        ctx,
        event="tool.failed",
        payload={
            "request": request_payload,
            "exit_code": snapshot.exit_code,
            "session_id": session_id,
            "error": error_payload,
        },
    )
    error_code = None
    if isinstance(error_payload, dict):
        error_code = str(error_payload.get("code", "")).strip().upper() or None
    _emit_exec_operation(
        ctx,
        operation="run",
        tool_name=tool_name,
        status=EXEC_STATUS_ERROR,
        error_code=error_code,
        extra={"session_id": session_id, "exit_code": snapshot.exit_code},
    )
    if status == EXEC_STATUS_TIMEOUT:
        _emit_exec_operation(
            ctx,
            operation="timeout",
            tool_name=tool_name,
            status=EXEC_STATUS_ERROR,
            error_code="TIMEOUT",
            extra={"session_id": session_id, "timeout_s": snapshot.timeout_s},
        )
    return result.model_dump()
