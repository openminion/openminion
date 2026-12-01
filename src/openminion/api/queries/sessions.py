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
from openminion.modules.session.approval import (
    APPROVAL_EVENT_PREFIX,
    approval_canonical_event_id,
    approval_event_record,
    approval_is_expired,
    group_approval_events,
)
from openminion.modules.telemetry.usage import RunStats

_APPROVAL_EVENT_PAGE_SIZE = 1000
_APPROVAL_EVENT_MAX = 20000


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
        event = active_runtime.sessions.append_event(
            session_id=normalized_session_id,
            event_type=normalized_event,
            payload=dict(payload or {}),
        )
        return {
            "session_id": normalized_session_id,
            "event": {
                "id": event.id,
                "session_id": event.session_id,
                "event_type": event.event_type,
                "payload": event.payload,
                "created_at": event.created_at,
            },
        }
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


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


def list_approval_events(
    config_path: str | None,
    *,
    session_id: str,
    runtime: APIRuntime | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Return this session's approval events and whether the read is complete."""
    normalized_session_id = _required_session_id(session_id)
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        _require_session(active_runtime, normalized_session_id)
        return _read_approval_events(active_runtime, normalized_session_id)
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def list_pending_approvals(
    config_path: str | None,
    *,
    session_id: str,
    agent_id: str | None = None,
    runtime: APIRuntime | None = None,
) -> dict[str, Any]:
    """List unresolved, non-expired approval requests for one session.

    `complete` is false when the bounded approval-event read stopped before the
    session's high-water mark; callers must not treat the rows as full history.
    """
    normalized_session_id = _required_session_id(session_id)
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        session = _require_session(active_runtime, normalized_session_id)
        events, complete = _read_approval_events(active_runtime, normalized_session_id)
        pending = _pending_approval_rows(
            events,
            active_runtime=active_runtime,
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
            "complete": complete,
        }
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def load_approval_record(
    config_path: str | None,
    *,
    session_id: str,
    approval_id: str,
    runtime: APIRuntime | None = None,
) -> tuple[dict[str, dict[str, Any] | None], bool]:
    """Return the authoritative requested/resolved record for one approval.

    Canonical events are fetched by their exact logical key, so a resolution is
    authoritative regardless of how many approval events the session holds.
    Legacy events without a canonical id are read through the bounded page and
    the `complete` flag reports whether that page is full history.
    """
    normalized_session_id = _required_session_id(session_id)
    normalized_approval_id = str(approval_id or "").strip()
    if not normalized_approval_id:
        raise SessionQueryError("`approval_id` is required.", code="invalid_request")
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        _require_session(active_runtime, normalized_session_id)
        requested = _get_canonical_approval_event(
            active_runtime,
            session_id=normalized_session_id,
            approval_id=normalized_approval_id,
            phase="requested",
        )
        resolved = _get_canonical_approval_event(
            active_runtime,
            session_id=normalized_session_id,
            approval_id=normalized_approval_id,
            phase="resolved",
        )
        if requested is not None:
            return {"requested": requested, "resolved": resolved}, True
        events, complete = _read_approval_events(active_runtime, normalized_session_id)
        record = group_approval_events(events).get(
            normalized_approval_id,
            {"requested": None, "resolved": None},
        )
        if resolved is not None:
            record["resolved"] = resolved
        return record, complete
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def _read_approval_events(
    active_runtime: Any,
    session_id: str,
) -> tuple[list[dict[str, Any]], bool]:
    sessions = active_runtime.sessions
    high_water_getter = getattr(sessions, "event_high_water", None)
    page_getter = getattr(sessions, "list_events_after_id", None)
    if not callable(high_water_getter) or not callable(page_getter):
        return [], False
    high_water_id = high_water_getter(session_id=session_id)
    if not isinstance(high_water_id, int):
        return [], False
    after_id = 0
    events: list[dict[str, Any]] = []
    complete = True
    while after_id < high_water_id:
        remaining = _APPROVAL_EVENT_MAX - len(events)
        if remaining <= 0:
            page = page_getter(
                session_id=session_id,
                after_id=after_id,
                high_water_id=high_water_id,
                limit=1,
                event_type_prefix=APPROVAL_EVENT_PREFIX,
            )
            complete = not bool(page)
            break
        page = page_getter(
            session_id=session_id,
            after_id=after_id,
            high_water_id=high_water_id,
            limit=min(_APPROVAL_EVENT_PAGE_SIZE, remaining),
            event_type_prefix=APPROVAL_EVENT_PREFIX,
        )
        if not isinstance(page, (list, tuple)) or not page:
            break
        next_after_id = int(getattr(page[-1], "id", 0) or 0)
        if next_after_id <= after_id:
            complete = False
            break
        after_id = next_after_id
        for record in page:
            event = approval_event_record(record)
            payload = event["payload"]
            phase = str(payload.get("phase", "") or "").strip().lower()
            approval_id = str(payload.get("approval_id", "") or "").strip()
            if approval_id and phase in {"requested", "resolved"}:
                events.append(event)
    return events, complete


def _get_canonical_approval_event(
    active_runtime: Any,
    *,
    session_id: str,
    approval_id: str,
    phase: str,
) -> dict[str, Any] | None:
    getter = getattr(active_runtime.sessions, "get_event_by_canonical_id", None)
    if not callable(getter):
        return None
    event = getter(approval_canonical_event_id(approval_id, phase))
    if event is None or str(getattr(event, "session_id", "")) != session_id:
        return None
    payload = getattr(event, "payload", None)
    if not isinstance(payload, Mapping):
        return None
    if str(payload.get("approval_id", "") or "").strip() != approval_id:
        return None
    if str(payload.get("phase", "") or "").strip().lower() != phase:
        return None
    return cast(dict[str, Any], approval_event_record(event))


def _pending_approval_rows(
    events: Sequence[Mapping[str, Any]],
    *,
    active_runtime: Any,
    manager: Any,
    session: Any,
    session_id: str,
    agent_id: str | None,
    now: datetime,
) -> list[dict[str, Any]]:
    normalized_agent = str(agent_id or "").strip()
    grouped = group_approval_events(events)
    pending: list[dict[str, Any]] = []
    for approval_id, entry in grouped.items():
        requested = entry["requested"]
        if requested is None or entry["resolved"] is not None:
            continue
        if (
            _get_canonical_approval_event(
                active_runtime,
                session_id=session_id,
                approval_id=approval_id,
                phase="resolved",
            )
            is not None
        ):
            continue
        request_payload = requested["payload"]
        if approval_is_expired(request_payload, now=now):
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


def _require_session(active_runtime: Any, session_id: str) -> Any:
    session = active_runtime.sessions.get_session(session_id)
    if session is None:
        raise SessionQueryError(
            f"Session '{session_id}' was not found.",
            code="session_not_found",
        )
    return session


def _required_session_id(session_id: str) -> str:
    normalized = str(session_id or "").strip()
    if not normalized:
        raise SessionQueryError("`session_id` is required.", code="invalid_request")
    return normalized
