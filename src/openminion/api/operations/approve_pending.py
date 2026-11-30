"""Approval decision and pending-list helpers for the developer API."""

import logging
import sqlite3
from datetime import datetime, timezone
from http import HTTPStatus
from typing import Any, Mapping, cast

from openminion.api.config import close_api_runtime_if_owned
from openminion.api.core.deps import resolve_runtime_manager
from openminion.api.queries.sessions import (
    SessionQueryError,
    correlate_approval_events,
    list_approval_events,
    list_pending_approvals,
    record_approval_event,
)
from openminion.api.routes.contracts import (
    APIRouteContext,
    RouteResult,
    error_route_result,
    exception_route_result,
    query_value,
)
from openminion.base.time import utc_now_iso
from openminion.modules.policy.constants import (
    POLICY_APPROVAL_CHOICES as APPROVAL_CHOICES,
)
from openminion.modules.policy.models import PolicyControlError
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.tools.ops.api import job_view
from openminion.tools.ops.service import OpsService

_LOGGER = logging.getLogger(__name__)


def parse_decision(raw: Any) -> str | None:
    """Return the matching typed approval decision, if any."""
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    if not normalized:
        return None
    return normalized if normalized in APPROVAL_CHOICES else None


def _invalid_decision_error(
    raw: Any, *, choices: tuple[str, ...] = APPROVAL_CHOICES
) -> dict[str, Any]:
    return {
        "ok": False,
        "error": {
            "code": "INVALID_DECISION",
            "message": ("approval decision must be one of: " + ", ".join(choices)),
            "retryable": False,
            "details": {
                "received": raw
                if isinstance(raw, (str, int, float, bool, type(None)))
                else repr(raw),
                "choices": list(choices),
            },
        },
    }


def _missing_field_error(field: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error": {
            "code": "INVALID_REQUEST",
            "message": f"missing required field: {field}",
            "retryable": False,
            "details": {"field": field},
        },
    }


def process_approval_decision(
    *,
    config_path: str | None,
    runtime: Any,
    body: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve an exact active or server-owned approval request."""
    if not isinstance(body, Mapping):
        return _missing_field_error("body")

    approval_id_raw = body.get("approval_id")
    if not isinstance(approval_id_raw, str) or not approval_id_raw.strip():
        return _missing_field_error("approval_id")
    approval_id = approval_id_raw.strip()

    decision = parse_decision(body.get("decision"))
    if decision is None:
        return _invalid_decision_error(body.get("decision"))

    runtime_manager, active_runtime, own_runtime = resolve_runtime_manager(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        if "session_id" in body or "trace_id" in body:
            return _resolve_active_approval(
                active_runtime,
                runtime_manager,
                body=body,
                approval_id=approval_id,
                decision=decision,
            )
        ops_service = getattr(active_runtime, "ops_service", None)
        if isinstance(ops_service, OpsService) and (
            ops_service.jobs.find_by_approval_id(approval_id) is not None
        ):
            if decision not in {"allow_once", "deny"}:
                return _invalid_decision_error(decision, choices=("allow_once", "deny"))
            return _continue_ops_approval(
                ops_service,
                approval_id=approval_id,
                decision=decision,
            )
        if _is_ops_invocation(body):
            if decision not in {"allow_once", "deny"}:
                return _invalid_decision_error(
                    decision,
                    choices=("allow_once", "deny"),
                )
            return {
                "ok": False,
                "error": {
                    "code": "OPS_APPROVAL_NOT_FOUND",
                    "message": "Pending command approval was not found.",
                    "retryable": False,
                    "details": {"approval_id": approval_id},
                },
            }
        return _resolve_server_confirmation(
            active_runtime,
            approval_id=approval_id,
            decision=decision,
        )
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def handle_list_pending_approvals(
    ctx: APIRouteContext,
    *,
    query: str | None,
) -> RouteResult:
    """List one session's unresolved, non-expired approval requests."""
    session_id = query_value(query, "session_id")
    if session_id is None:
        return error_route_result(
            HTTPStatus.BAD_REQUEST,
            code="invalid_request",
            message="`session_id` is required.",
            details={"query": query or ""},
            retryable=False,
        )
    agent_id = query_value(query, "agent_id")
    try:
        payload = list_pending_approvals(
            config_path=ctx.config_path,
            session_id=session_id,
            agent_id=agent_id,
            runtime=ctx.runtime,
        )
    except SessionQueryError as exc:
        return exception_route_result(
            HTTPStatus.NOT_FOUND
            if exc.code == "session_not_found"
            else HTTPStatus.BAD_REQUEST,
            code=exc.code,
            exc=exc,
            details={"session_id": session_id},
            retryable=False,
            session_id=session_id,
        )
    return RouteResult(
        status=HTTPStatus.OK,
        payload={"ok": True, **payload},
        session_id=session_id,
    )


def _resolve_active_approval(
    active_runtime: Any,
    runtime_manager: Any,
    *,
    body: Mapping[str, Any],
    approval_id: str,
    decision: str,
) -> dict[str, Any]:
    session_id = _required_string(body, "session_id")
    if session_id is None:
        return _missing_field_error("session_id")
    trace_id = _required_string(body, "trace_id")
    if trace_id is None:
        return _missing_field_error("trace_id")
    if decision not in {"allow_once", "deny"}:
        return _invalid_decision_error(decision, choices=("allow_once", "deny"))

    record = _durable_approval_record(
        active_runtime,
        session_id=session_id,
        approval_id=approval_id,
    )
    if record["resolved"] is not None:
        return _already_resolved_error(
            record["resolved"],
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
        )
    handle = _live_handle(
        runtime_manager,
        session_id=session_id,
        trace_id=trace_id,
    )
    if handle is not None:
        return _resolve_live_approval(
            active_runtime,
            handle=handle,
            record=record,
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
            decision=decision,
        )
    return _resolve_durable_approval(
        active_runtime,
        record=record,
        session_id=session_id,
        trace_id=trace_id,
        approval_id=approval_id,
        decision=decision,
    )


def _resolve_live_approval(
    active_runtime: Any,
    *,
    handle: Any,
    record: Mapping[str, Any],
    session_id: str,
    trace_id: str,
    approval_id: str,
    decision: str,
) -> dict[str, Any]:
    try:
        applied = bool(
            handle.resolve_approval(
                approval_id=approval_id,
                decision=decision,
            )
        )
    except ValueError:
        return _invalid_decision_error(decision, choices=("allow_once", "deny"))
    if applied:
        return _live_resolution(
            active_runtime,
            handle=handle,
            record=record,
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
            decision=decision,
        )
    record = _durable_approval_record(
        active_runtime,
        session_id=session_id,
        approval_id=approval_id,
    )
    if record["resolved"] is not None:
        return _already_resolved_error(
            record["resolved"],
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
        )
    return _resolve_durable_approval(
        active_runtime,
        record=record,
        session_id=session_id,
        trace_id=trace_id,
        approval_id=approval_id,
        decision=decision,
    )


def _resolve_durable_approval(
    active_runtime: Any,
    *,
    record: Mapping[str, Any],
    session_id: str,
    trace_id: str,
    approval_id: str,
    decision: str,
) -> dict[str, Any]:
    requested_event = record["requested"]
    if requested_event is None:
        return _not_active_error(
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
        )
    requested_payload = requested_event["payload"]
    stored_trace_id = str(requested_payload.get("trace_id", "") or "").strip()
    if stored_trace_id != trace_id:
        return _approval_error(
            "APPROVAL_IDENTITY_MISMATCH",
            "Approval identity does not match the stored request.",
            details={
                "session_id": session_id,
                "trace_id": trace_id,
                "approval_id": approval_id,
                "stored_trace_id": stored_trace_id,
            },
        )
    if _expired_request(requested_event):
        _record_expired_resolution(
            active_runtime,
            requested_event=requested_event,
            session_id=session_id,
            approval_id=approval_id,
        )
        return _expired_error(
            requested_event,
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
        )

    outcome = "applied" if decision == "allow_once" else "denied"
    resolved_at = utc_now_iso()
    resolution_payload = _durable_resolution_payload(
        active_runtime,
        requested_event=requested_event,
        session_id=session_id,
        trace_id=trace_id,
        approval_id=approval_id,
        decision=decision,
        outcome=outcome,
        resolved_at=resolved_at,
    )
    recorded = _record_resolution(
        active_runtime,
        session_id=session_id,
        approval_id=approval_id,
        payload=resolution_payload,
        live=False,
    )
    if recorded is None:
        return _durable_resolution_failure(
            active_runtime,
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
        )
    return {
        "ok": True,
        "session_id": session_id,
        "trace_id": trace_id,
        "approval_id": approval_id,
        "decision": decision,
        "outcome": outcome,
        "resolved_at": resolved_at,
        "live": False,
        "durable_only": True,
        "durable_recorded": True,
        "message": "Decision recorded durably; the turn was not resumed.",
    }


def _durable_resolution_failure(
    active_runtime: Any,
    *,
    session_id: str,
    trace_id: str,
    approval_id: str,
) -> dict[str, Any]:
    record = _durable_approval_record(
        active_runtime,
        session_id=session_id,
        approval_id=approval_id,
    )
    if record["resolved"] is not None:
        return _already_resolved_error(
            record["resolved"],
            session_id=session_id,
            trace_id=trace_id,
            approval_id=approval_id,
        )
    return _approval_error(
        "APPROVAL_PERSISTENCE_FAILED",
        "The approval decision could not be recorded durably.",
        details={
            "session_id": session_id,
            "trace_id": trace_id,
            "approval_id": approval_id,
        },
    )


def _durable_resolution_payload(
    active_runtime: Any,
    *,
    requested_event: Mapping[str, Any],
    session_id: str,
    trace_id: str,
    approval_id: str,
    decision: str,
    outcome: str,
    resolved_at: str,
) -> dict[str, Any]:
    requested_payload = requested_event["payload"]
    return {
        "approval_id": approval_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "agent_id": _approval_agent_id(
            active_runtime,
            requested_event=requested_event,
            handle=None,
            session_id=session_id,
        ),
        "tool_name": str(requested_payload.get("tool_name", "") or ""),
        "consent_preview": str(requested_payload.get("consent_preview", "") or ""),
        "decision": decision,
        "outcome": outcome,
        "resolved_at": resolved_at,
    }


def _live_resolution(
    active_runtime: Any,
    *,
    handle: Any,
    record: Mapping[str, Any],
    session_id: str,
    trace_id: str,
    approval_id: str,
    decision: str,
) -> dict[str, Any]:
    chunk_payload = _live_resolution_chunk(handle, approval_id)
    agent_id = _approval_agent_id(
        active_runtime,
        requested_event=record["requested"],
        handle=handle,
        session_id=session_id,
    )
    outcome = "applied" if decision == "allow_once" else "denied"
    resolved_at = (
        str(chunk_payload.get("resolved_at", "") or "").strip()
        if chunk_payload is not None
        else ""
    ) or utc_now_iso()
    resolution_payload = dict(chunk_payload or {})
    resolution_payload.update(
        {
            "approval_id": approval_id,
            "session_id": session_id,
            "trace_id": trace_id,
            "agent_id": agent_id,
            "decision": decision,
            "outcome": outcome,
            "resolved_at": resolved_at,
            "live": True,
        }
    )
    recorded = _record_resolution(
        active_runtime,
        session_id=session_id,
        approval_id=approval_id,
        payload=resolution_payload,
        live=True,
    )
    return {
        "ok": True,
        "session_id": session_id,
        "trace_id": trace_id,
        "approval_id": approval_id,
        "decision": decision,
        "outcome": outcome,
        "resolved_at": resolved_at,
        "live": True,
        "durable_only": False,
        "durable_recorded": recorded is not None,
    }


def _durable_approval_record(
    active_runtime: Any,
    *,
    session_id: str,
    approval_id: str,
) -> dict[str, dict[str, Any] | None]:
    try:
        events = list_approval_events(
            None,
            session_id=session_id,
            runtime=active_runtime,
        )
    except SessionQueryError as exc:
        if exc.code != "session_not_found":
            raise
        return {"requested": None, "resolved": None}
    return cast(
        dict[str, dict[str, Any] | None], correlate_approval_events(events, approval_id)
    )


def _live_handle(
    runtime_manager: Any,
    *,
    session_id: str,
    trace_id: str,
) -> Any:
    handle = runtime_manager.get_turn_handle(trace_id)
    if handle is None or getattr(handle, "session_id", "") != session_id:
        return None
    return handle


def _live_resolution_chunk(handle: Any, approval_id: str) -> dict[str, Any] | None:
    for chunk in reversed(list(getattr(handle, "_history", ()))):
        data = getattr(chunk, "data", None)
        if getattr(chunk, "kind", "") != "approval" or not isinstance(data, Mapping):
            continue
        if (
            str(data.get("approval_id", "") or "") == approval_id
            and str(data.get("phase", "") or "") == "resolved"
        ):
            return dict(data)
    return None


def _record_resolution(
    active_runtime: Any,
    *,
    session_id: str,
    approval_id: str,
    payload: Mapping[str, Any],
    live: bool,
) -> dict[str, Any] | None:
    try:
        return cast(
            dict[str, Any] | None,
            record_approval_event(
                None,
                session_id=session_id,
                phase="resolved",
                payload=payload,
                live=live,
                runtime=active_runtime,
            ),
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        _LOGGER.warning("approval session event failed: %s", exc)
        return None


def _record_expired_resolution(
    active_runtime: Any,
    *,
    requested_event: Mapping[str, Any],
    session_id: str,
    approval_id: str,
) -> None:
    requested_payload = requested_event["payload"]
    try:
        _record_resolution(
            active_runtime,
            session_id=session_id,
            approval_id=approval_id,
            payload={
                "approval_id": approval_id,
                "session_id": session_id,
                "trace_id": str(requested_payload.get("trace_id", "") or ""),
                "agent_id": str(requested_payload.get("agent_id", "") or ""),
                "tool_name": str(requested_payload.get("tool_name", "") or ""),
                "consent_preview": str(
                    requested_payload.get("consent_preview", "") or ""
                ),
                "decision": None,
                "outcome": "expired",
                "resolved_at": utc_now_iso(),
            },
            live=False,
        )
    except SessionQueryError:
        return


def _expired_request(
    requested_event: Mapping[str, Any] | None,
) -> bool:
    if requested_event is None:
        return False
    expires_at = _parse_instant(requested_event["payload"].get("expires_at"))
    return expires_at is not None and expires_at <= datetime.now(timezone.utc)


def _parse_instant(value: Any) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _approval_agent_id(
    active_runtime: Any,
    *,
    requested_event: Mapping[str, Any] | None,
    handle: Any,
    session_id: str,
) -> str:
    if requested_event is not None:
        agent_id = str(requested_event["payload"].get("agent_id", "") or "").strip()
        if agent_id:
            return agent_id
    if handle is not None:
        agent_id = str(getattr(handle, "agent_id", "") or "").strip()
        if agent_id:
            return agent_id
    session = active_runtime.sessions.get_session(session_id)
    return str(getattr(session, "owner_agent_id", "") or "").strip()


def _already_resolved_error(
    resolved_event: Mapping[str, Any],
    *,
    session_id: str,
    trace_id: str,
    approval_id: str,
) -> dict[str, Any]:
    payload = resolved_event["payload"]
    return _approval_error(
        "APPROVAL_ALREADY_RESOLVED",
        "The approval request is already resolved.",
        details={
            "session_id": session_id,
            "trace_id": trace_id,
            "approval_id": approval_id,
            "decision": payload.get("decision"),
            "outcome": str(payload.get("outcome", "") or ""),
            "resolved_at": str(payload.get("resolved_at", "") or ""),
            "live": bool(payload.get("live", False)),
        },
    )


def _expired_error(
    requested_event: Mapping[str, Any] | None,
    *,
    session_id: str,
    trace_id: str,
    approval_id: str,
) -> dict[str, Any]:
    expires_at = (
        str(requested_event["payload"].get("expires_at", "") or "")
        if requested_event is not None
        else ""
    )
    return _approval_error(
        "APPROVAL_EXPIRED",
        "The approval request expired and was not applied.",
        details={
            "session_id": session_id,
            "trace_id": trace_id,
            "approval_id": approval_id,
            "expires_at": expires_at,
        },
    )


def _not_active_error(
    *,
    session_id: str,
    trace_id: str,
    approval_id: str,
) -> dict[str, Any]:
    return _approval_error(
        "APPROVAL_NOT_ACTIVE",
        "The approval request is not active.",
        details={
            "session_id": session_id,
            "trace_id": trace_id,
            "approval_id": approval_id,
        },
    )


def _approval_error(
    code: str,
    message: str,
    *,
    details: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "retryable": False,
            "details": dict(details),
        },
    }


def _required_string(body: Mapping[str, Any], field: str) -> str | None:
    value = body.get(field)
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _is_ops_invocation(body: Mapping[str, Any]) -> bool:
    invocation = body.get("invocation")
    if not isinstance(invocation, Mapping):
        return False
    tool = str(invocation.get("tool", "") or "")
    method = str(invocation.get("method", "") or "")
    if not method and "." in tool:
        tool, method = tool.rsplit(".", 1)
    return (tool, method) == ("ops.command", "run")


def _continue_ops_approval(
    ops_service: OpsService, *, approval_id: str, decision: str
) -> dict[str, Any]:
    try:
        job = ops_service.continue_command_approval(
            approval_id=approval_id,
            decision=decision,
        )
    except PolicyControlError as exc:
        return _policy_error(exc, approval_id=approval_id)
    except (KeyError, PermissionError, ValueError) as exc:
        return {
            "ok": False,
            "error": {
                "code": "OPS_APPROVAL_STALE",
                "message": str(exc),
                "retryable": False,
                "details": {"approval_id": approval_id},
            },
        }
    except ToolRuntimeError as exc:
        return {
            "ok": False,
            "error": {
                "code": exc.code,
                "message": str(exc),
                "retryable": False,
                "details": dict(exc.details),
            },
        }
    return {
        "ok": True,
        "approval_id": approval_id,
        "decision": decision,
        "job": job_view(job),
    }


def _resolve_server_confirmation(
    active_runtime: Any,
    *,
    approval_id: str,
    decision: str,
) -> dict[str, Any]:
    policyctl = getattr(active_runtime, "action_policy", None)
    if policyctl is None:
        return {
            "ok": False,
            "error": {
                "code": "POLICY_UNAVAILABLE",
                "message": "runtime has no PolicyCtl; cannot resolve approval",
                "retryable": False,
                "details": {"approval_id": approval_id},
            },
        }
    if decision not in {"allow_once", "deny"}:
        return _invalid_decision_error(decision, choices=("allow_once", "deny"))
    try:
        grant_id = policyctl.resolve_confirmation(approval_id, decision)
    except PolicyControlError as exc:
        return _policy_error(exc, approval_id=approval_id)
    return {
        "ok": True,
        "approval_id": approval_id,
        "decision": decision,
        "grant_id": grant_id,
    }


def _policy_error(exc: PolicyControlError, *, approval_id: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error": {
            "code": exc.code,
            "message": str(exc),
            "retryable": False,
            "details": {"approval_id": approval_id},
        },
    }


__all__ = [
    "APPROVAL_CHOICES",
    "parse_decision",
    "process_approval_decision",
]
