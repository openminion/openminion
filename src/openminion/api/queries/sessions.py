"""Session query helpers for the developer API."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence, cast

from openminion.api.config import close_api_runtime_if_owned, resolve_api_runtime
from openminion.api.runtime import APIRuntime
from openminion.base.config import resolve_agent_config
from openminion.modules.context.trace_inspection import (
    ContextTraceLookupError,
    list_context_traces,
)
from openminion.modules.telemetry.usage import RunStats

_APPROVAL_EVENT_PREFIX = "approval."
_APPROVAL_EVENT_LIMIT = 2000
_APPROVAL_PHASES = frozenset({"requested", "resolved"})


@dataclass
class SessionQueryError(RuntimeError):
    message: str
    code: str = "invalid_request"

    def __str__(self) -> str:
        return self.message


def list_session_messages(
    config_path: str | None,
    *,
    session_id: str,
    limit: int = 100,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")

    safe_limit = max(1, min(limit, 500))

    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        session = active_runtime.sessions.get_session(normalized_session_id)
        if session is None:
            raise SessionQueryError(
                f"Session '{normalized_session_id}' was not found.",
                code="session_not_found",
            )

        records = active_runtime.sessions.list_messages(
            session_id=normalized_session_id, limit=safe_limit
        )
        messages: list[dict[str, Any]] = []
        for record in records:
            stats = RunStats.from_message_metadata(record.metadata)
            messages.append(
                {
                    "id": record.id,
                    "session_id": record.session_id,
                    "role": record.role,
                    "body": record.body,
                    "metadata": record.metadata,
                    "stats": stats.as_payload() if stats is not None else {},
                    "created_at": record.created_at,
                }
            )
        return {
            "session": {
                "id": session.id,
                "channel": session.channel,
                "target": session.target,
                "turn_usage_display": resolve_agent_config(
                    active_runtime.config,
                    session.owner_agent_id,
                ).turn_usage_display,
                "created_at": session.created_at,
                "updated_at": session.updated_at,
            },
            "messages": messages,
            "limit": safe_limit,
        }
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def list_session_events(
    config_path: str | None,
    *,
    session_id: str,
    after_id: int = 0,
    limit: int = 100,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")
    if after_id < 0:
        raise SessionQueryError("`after_id` must not be negative.")

    safe_limit = max(1, min(limit, 1000))
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        session = active_runtime.sessions.get_session(normalized_session_id)
        if session is None:
            raise SessionQueryError(
                f"Session '{normalized_session_id}' was not found.",
                code="session_not_found",
            )
        high_water_id = active_runtime.sessions.event_high_water(
            session_id=normalized_session_id
        )
        records = active_runtime.sessions.list_events_after_id(
            session_id=normalized_session_id,
            after_id=after_id,
            high_water_id=high_water_id,
            limit=safe_limit,
        )
        events = [
            {
                "id": record.id,
                "session_id": record.session_id,
                "event_type": record.event_type,
                "created_at": record.created_at,
                "canonical_event_id": record.canonical_event_id,
            }
            for record in records
        ]
        return {
            "session_id": normalized_session_id,
            "events": events,
            "after_id": after_id,
            "next_after_id": records[-1].id if records else after_id,
            "high_water_id": high_water_id,
            "limit": safe_limit,
        }
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def append_session_event(
    config_path: str | None,
    *,
    session_id: str,
    event_type: str,
    payload: Mapping[str, Any] | None = None,
    canonical_event_id: str | None = None,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")
    normalized_event = str(event_type or "").strip()
    if not normalized_event:
        raise SessionQueryError("`event_type` is required.", code="invalid_request")

    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        session = active_runtime.sessions.get_session(normalized_session_id)
        if session is None:
            raise SessionQueryError(
                f"Session '{normalized_session_id}' was not found.",
                code="session_not_found",
            )
        event_kwargs: dict[str, Any] = {
            "session_id": normalized_session_id,
            "event_type": normalized_event,
            "payload": dict(payload or {}),
        }
        if canonical_event_id is not None:
            event_kwargs["canonical_event_id"] = canonical_event_id
        event = active_runtime.sessions.append_event(**event_kwargs)
        return {
            "session_id": normalized_session_id,
            "event": {
                "id": event.id,
                "session_id": event.session_id,
                "event_type": event.event_type,
                "payload": event.payload,
                "created_at": event.created_at,
                "canonical_event_id": getattr(event, "canonical_event_id", None),
            },
        }
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def record_approval_event(
    config_path: str | None,
    *,
    session_id: str,
    phase: str,
    payload: Mapping[str, Any],
    live: bool | None = None,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    """Persist one bounded approval event under its logical approval key.

    The canonical id `approval:<approval_id>:<phase>` makes redelivery a
    stored replay; a different payload for the same key is rejected by the
    session store's canonical-event guard instead of overwriting the record.
    """
    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")
    normalized_phase = str(phase or "").strip().lower()
    if normalized_phase not in _APPROVAL_PHASES:
        raise SessionQueryError(
            "`phase` must be requested or resolved.", code="invalid_request"
        )
    approval_id = str(payload.get("approval_id", "") or "").strip()
    if not approval_id:
        raise SessionQueryError("`approval_id` is required.", code="invalid_request")

    event_payload: dict[str, Any] = {
        "phase": normalized_phase,
        "approval_id": approval_id,
        "session_id": normalized_session_id,
        "trace_id": str(payload.get("trace_id", "") or "").strip(),
        "agent_id": str(payload.get("agent_id", "") or "").strip(),
        "tool_name": str(payload.get("tool_name", "") or "").strip(),
        "consent_preview": str(payload.get("consent_preview", "") or ""),
    }
    if normalized_phase == "requested":
        event_payload["requested_at"] = str(payload.get("requested_at", "") or "")
        event_payload["expires_at"] = str(payload.get("expires_at", "") or "")
    else:
        decision = payload.get("decision")
        event_payload["decision"] = (
            decision if isinstance(decision, str) and decision.strip() else None
        )
        event_payload["outcome"] = str(payload.get("outcome", "") or "").strip()
        event_payload["resolved_at"] = str(payload.get("resolved_at", "") or "")
        event_payload["live"] = (
            bool(live) if live is not None else bool(payload.get("live", False))
        )
    appended = append_session_event(
        config_path,
        session_id=normalized_session_id,
        event_type=f"approval.{normalized_phase}",
        payload=event_payload,
        canonical_event_id=f"approval:{approval_id}:{normalized_phase}",
        runtime=runtime,
    )
    return cast(dict[str, Any], appended["event"])


def list_approval_events(
    config_path: str | None,
    *,
    session_id: str,
    runtime: APIRuntime | None = None,
) -> list[dict[str, Any]]:
    """Return this session's stored approval events in insertion order."""
    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        if active_runtime.sessions.get_session(normalized_session_id) is None:
            raise SessionQueryError(
                f"Session '{normalized_session_id}' was not found.",
                code="session_not_found",
            )
        records = active_runtime.sessions.list_events(
            session_id=normalized_session_id,
            limit=_APPROVAL_EVENT_LIMIT,
            event_type_prefix=_APPROVAL_EVENT_PREFIX,
        )
        if not isinstance(records, (list, tuple)):
            return []
        events: list[dict[str, Any]] = []
        for record in records:
            payload = getattr(record, "payload", None)
            if not isinstance(payload, Mapping):
                continue
            phase = str(payload.get("phase", "") or "").strip().lower()
            approval_id = str(payload.get("approval_id", "") or "").strip()
            if not approval_id or phase not in _APPROVAL_PHASES:
                continue
            events.append(
                {
                    "id": int(getattr(record, "id", 0) or 0),
                    "event_type": str(getattr(record, "event_type", "") or ""),
                    "created_at": str(getattr(record, "created_at", "") or ""),
                    "canonical_event_id": getattr(record, "canonical_event_id", None),
                    "payload": dict(payload),
                }
            )
        return events
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def correlate_approval_events(
    events: Sequence[Mapping[str, Any]],
    approval_id: str,
) -> dict[str, dict[str, Any] | None]:
    """Return the preferred requested/resolved event for one approval id."""
    normalized_approval_id = str(approval_id or "").strip()
    matched: dict[str, dict[str, Any] | None] = {
        "requested": None,
        "resolved": None,
    }
    for event in events:
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            continue
        if str(payload.get("approval_id", "") or "").strip() != normalized_approval_id:
            continue
        phase = str(payload.get("phase", "") or "").strip().lower()
        if phase not in _APPROVAL_PHASES:
            continue
        current = matched[phase]
        candidate = dict(event)
        if current is None or _prefer_approval_event(candidate, current):
            matched[phase] = candidate
    return matched


def list_pending_approvals(
    config_path: str | None,
    *,
    session_id: str,
    agent_id: str | None = None,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    """List unresolved, non-expired approval requests for one session."""
    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        session = active_runtime.sessions.get_session(normalized_session_id)
        if session is None:
            raise SessionQueryError(
                f"Session '{normalized_session_id}' was not found.",
                code="session_not_found",
            )
        events = list_approval_events(
            config_path,
            session_id=normalized_session_id,
            runtime=active_runtime,
        )
        pending = _pending_approval_rows(
            events,
            manager=getattr(active_runtime, "runtime_manager", None),
            session=session,
            session_id=normalized_session_id,
            agent_id=agent_id,
            now=datetime.now(timezone.utc),
        )
        return {
            "session_id": normalized_session_id,
            "approvals": pending,
            "count": len(pending),
        }
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def _pending_approval_rows(
    events: Sequence[Mapping[str, Any]],
    *,
    manager: Any,
    session: Any,
    session_id: str,
    agent_id: str | None,
    now: datetime,
) -> list[dict[str, Any]]:
    normalized_agent = str(agent_id or "").strip()
    records: dict[str, dict[str, dict[str, Any] | None]] = {}
    order: list[str] = []
    for event in events:
        payload = event["payload"]
        approval_id = str(payload.get("approval_id", "") or "").strip()
        phase = str(payload.get("phase", "") or "").strip().lower()
        if not approval_id or phase not in _APPROVAL_PHASES:
            continue
        entry = records.setdefault(approval_id, {"requested": None, "resolved": None})
        if approval_id not in order:
            order.append(approval_id)
        current = entry[phase]
        if current is None or _prefer_approval_event(event, current):
            entry[phase] = dict(event)
    pending: list[dict[str, Any]] = []
    for approval_id in order:
        entry = records[approval_id]
        requested = entry["requested"]
        if requested is None or entry["resolved"] is not None:
            continue
        request_payload = requested["payload"]
        expires_at = _parse_approval_instant(request_payload.get("expires_at"))
        if expires_at is not None and expires_at <= now:
            continue
        trace_id = str(request_payload.get("trace_id", "") or "").strip()
        handle = (
            manager.get_turn_handle(trace_id)
            if manager is not None and trace_id
            else None
        )
        live = _handle_owns_approval(
            handle,
            session_id=session_id,
            approval_id=approval_id,
        )
        row_agent_id = str(request_payload.get("agent_id", "") or "").strip()
        if not row_agent_id and live:
            row_agent_id = str(getattr(handle, "agent_id", "") or "").strip()
        if not row_agent_id:
            row_agent_id = str(getattr(session, "owner_agent_id", "") or "").strip()
        if normalized_agent and row_agent_id != normalized_agent:
            continue
        pending.append(
            {
                "approval_id": approval_id,
                "session_id": session_id,
                "trace_id": trace_id,
                "agent_id": row_agent_id,
                "tool_name": str(request_payload.get("tool_name", "") or ""),
                "consent_preview": str(
                    request_payload.get("consent_preview", "") or ""
                ),
                "requested_at": str(request_payload.get("requested_at", "") or ""),
                "expires_at": str(request_payload.get("expires_at", "") or ""),
                "status": "pending",
                "expired": False,
                "live": live,
            }
        )
    return pending


def _prefer_approval_event(
    candidate: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    return _approval_event_rank(candidate) > _approval_event_rank(current)


def _approval_event_rank(event: Mapping[str, Any]) -> tuple[int, int]:
    canonical = 1 if event.get("canonical_event_id") else 0
    try:
        event_id = int(event.get("id", 0) or 0)
    except (TypeError, ValueError):
        event_id = 0
    return canonical, -event_id


def _parse_approval_instant(value: Any) -> datetime | None:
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


def _handle_owns_approval(
    handle: Any,
    *,
    session_id: str,
    approval_id: str,
) -> bool:
    if handle is None or str(getattr(handle, "session_id", "") or "") != session_id:
        return False
    pending = getattr(handle, "_pending_approval", None)
    return bool(
        pending is not None
        and str(getattr(pending, "approval_id", "") or "") == approval_id
    )


def list_session_context_traces(
    config_path: str | None,
    *,
    session_id: str,
    trace_session_id: str | None = None,
    turn_id: str | None = None,
    limit: int = 50,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    trace_store = getattr(active_runtime, "context_trace_store", None)
    own_trace_store = trace_store is None
    try:
        if active_runtime.sessions.get_session(session_id) is None:
            raise SessionQueryError(
                f"Session '{session_id}' was not found.",
                code="session_not_found",
            )
        if trace_store is None:
            from openminion.modules.brain.paths import resolve_brain_sessions_db_path
            from openminion.modules.session.runtime.factory import (
                build_module_session_store,
            )
            from openminion.modules.storage.engine import StorageEngineConfig

            session_path = resolve_brain_sessions_db_path(
                storage_path=active_runtime.storage_path
            )
            trace_store = build_module_session_store(
                config=StorageEngineConfig(
                    root_dir=session_path.parent,
                    sqlite_path=session_path,
                    fallback_root=session_path.parent,
                    record_backend=active_runtime.config.storage.record_backend(),
                    record_backend_options=(
                        active_runtime.config.storage.record_backend_options()
                    ),
                ),
                database_path=session_path,
                env=active_runtime.config_manager.env,
            )
        return list_context_traces(
            trace_store,
            session_id=str(trace_session_id or session_id).strip(),
            turn_id=turn_id,
            limit=limit,
        )
    except ContextTraceLookupError as exc:
        raise SessionQueryError(str(exc), code=exc.code) from exc
    finally:
        if own_trace_store and trace_store is not None:
            trace_store.close()
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)
