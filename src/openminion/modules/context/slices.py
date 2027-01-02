import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from openminion.base.config.action_policy import (
    ACTION_POLICY_SESSION_OVERRIDE_KEY,
    normalize_action_policy_mode_override,
)
from openminion.base.constants import STATE_KEY_ACTIVE
from openminion.modules.session import (
    RESPOND_KIND_POLICY_CONFIRMATION_PROMPT,
    SESSION_EVENT_POLICY_CONFIRMATION_PROMPT,
)
from openminion.modules.context.schemas import (
    SessionSlice,
    SessionToolEvent,
    SessionTurn,
)
from openminion.modules.storage.runtime.session_store import (
    MessageRecord,
    SessionContextRecord,
    SessionStore,
)

RUNTIME_SESSION_SLICE_BRIDGE_VERSION = "runtime-bridge:v1"
SUMMARY_SHORT_SOURCE = "session_context.summary_short"


def message_visible_to_context(item: MessageRecord) -> bool:
    if (
        str(item.metadata.get("respond_kind", "")).strip()
        == RESPOND_KIND_POLICY_CONFIRMATION_PROMPT
    ):
        return False
    return not (
        item.role.strip() == "event"
        and str(item.metadata.get("event_type", "")).strip()
        == SESSION_EVENT_POLICY_CONFIRMATION_PROMPT
    )


def recent_context_messages(
    store: SessionStore, *, limit: int, **filters: Any
) -> list[MessageRecord]:
    rows = store.list_recent_messages(limit=limit * 2, **filters)
    return [row for row in rows if message_visible_to_context(row)][-limit:]


def compacted_prefix_matches(
    store: SessionStore, context: SessionContextRecord, conversation_id: str
) -> bool:
    count = context.compacted_message_count
    if not count:
        return False
    compacted = store.list_messages_after_rowid(
        session_id=context.session_id, limit=count
    )
    return (
        len(compacted) == count
        and compacted[-1].rowid <= context.compacted_until_rowid
        and all(item.conversation_id == conversation_id for item in compacted)
    )


def session_guidance(metadata: dict[str, Any]) -> str:
    mode = normalize_action_policy_mode_override(
        str(metadata.get(ACTION_POLICY_SESSION_OVERRIDE_KEY, ""))
    )
    history = "Session summary is historical, not current authorization."
    return (
        f"Session action policy: {mode} (not a grant)\n{history}" if mode else history
    )


class RuntimeMappedSessionClient:
    """Context session client backed by the runtime session store."""

    contract_version = "v1"

    def __init__(
        self,
        sqlite_path: Path | None = None,
        *,
        store: Any | None = None,
    ) -> None:
        self._sqlite_path = sqlite_path
        self._migrated = store is not None
        self._connection: sqlite3.Connection | None = None
        self._store: Any | None = store

    def _ensure_ready(self) -> Any:
        from openminion.modules.storage.runtime.migrations import migrate_database
        from openminion.modules.storage.runtime.sqlite import connect_database

        if self._store is not None:
            return self._store
        if self._sqlite_path is None:
            raise RuntimeError("runtime session storage is unavailable")
        if not self._migrated:
            migrate_database(self._sqlite_path)
            self._migrated = True
        if self._connection is None:
            self._connection = connect_database(self._sqlite_path)
            self._store = SessionStore(self._connection)
        return self._store

    def get_slice(
        self, *, session_id: str, purpose: str, limits: dict[str, int]
    ) -> Any:
        del purpose
        return build_session_slice_from_runtime_store(
            store=self._ensure_ready(),
            session_id=session_id,
            limits=limits,
            slice_version="runtime-map:v1",
        )

    def close(self) -> None:
        if self._connection is None:
            return
        try:
            self._connection.close()
        finally:
            self._connection = None
            self._store = None


def build_session_slice_from_runtime_store(
    *,
    store: SessionStore,
    session_id: str,
    limits: Mapping[str, int],
    slice_version: str = "runtime-map:v1",
) -> SessionSlice:
    session = store.get_session(session_id)
    if session is None:
        return SessionSlice(
            session_id=session_id,
            slice_version=slice_version,
            summary_short="",
            active_state={},
        )

    recent_turn_limit = max(1, int(limits.get("recent_turn_limit", 8)))
    tool_events_limit = max(0, int(limits.get("tool_events_limit", 3)))
    context = store.get_session_context(session_id=session_id)
    last_event = store.list_events(session_id=session_id, limit=1, newest_first=True)
    last_event_id = str(last_event[0].id) if last_event else None
    total_turn_count = store.count_messages(session_id=session_id)
    focus_id = f"focus-{session_id}"
    conversation_id = None
    mixed_prefix = False
    if (
        session.target == "focus"
        and context is not None
        and context.compacted_message_count > 0
        and store.latest_conversation_id(session_id=session_id) is not None
        and store.count_messages(session_id=session_id, conversation_id=focus_id)
        != total_turn_count
    ):
        conversation_id = focus_id
        mixed_prefix = not compacted_prefix_matches(store, context, focus_id)
    recent = recent_context_messages(
        store,
        session_id=session_id,
        limit=recent_turn_limit,
        conversation_id=conversation_id,
        after_rowid=context.compacted_until_rowid if context else 0,
    )
    turns = [
        _map_message_to_turn(item.id, item.role, item.body, item.created_at)
        for item in recent
    ]
    if mixed_prefix:
        return SessionSlice(
            session_id=session_id,
            slice_version=slice_version,
            last_event_id=last_event_id,
            summary_short="",
            recent_turns=turns,
        )

    summary_long = (
        context.rolling_summary.strip() if context and context.rolling_summary else None
    )
    summary_short = (
        context.summary_short.strip() if context and context.summary_short else ""
    )
    archive_refs = map_archive_refs(store=store, session_id=session_id)
    tool_events = []
    open_tasks = []
    active_state = None
    if conversation_id is None:
        tool_events = map_tool_events(
            store=store, session_id=session_id, limit=tool_events_limit
        )
        maybe_tasks = session.metadata.get("open_tasks")
        if isinstance(maybe_tasks, list):
            open_tasks = [str(item) for item in maybe_tasks if str(item).strip()]
        maybe_state = session.metadata.get(STATE_KEY_ACTIVE)
        active_state = dict(maybe_state) if isinstance(maybe_state, dict) else {}

    return SessionSlice(
        session_id=session_id,
        slice_version=slice_version,
        last_event_id=last_event_id,
        summary_short=summary_short,
        summary_long=summary_long,
        session_guidance=session_guidance(session.metadata)
        if context and context.compacted_message_count
        else "",
        total_turn_count=min(total_turn_count, 10_000)
        if conversation_id is None
        else 0,
        recent_turns=turns,
        open_tasks=open_tasks,
        active_state=active_state,
        recent_tool_events=tool_events,
        archive_refs=archive_refs,
    )


def map_archive_refs(*, store: SessionStore, session_id: str) -> list[str]:
    events = store.list_events(
        session_id=session_id,
        limit=5,
        newest_first=True,
        event_type_prefix="session.compaction.archive",
    )
    refs: list[str] = []
    for event in reversed(events):
        payload = event.payload if isinstance(event.payload, dict) else {}
        ref = str(payload.get("relative_path") or payload.get("path") or "").strip()
        if ref and ref not in refs:
            refs.append(ref)
    return refs


def map_tool_events(
    *, store: SessionStore, session_id: str, limit: int
) -> list[SessionToolEvent]:
    if limit <= 0:
        return []
    events = store.list_events(
        session_id=session_id, limit=max(limit * 4, 20), newest_first=True
    )
    collected: list[SessionToolEvent] = []
    for event in events:
        payload = event.payload if isinstance(event.payload, dict) else {}
        tool_name = str(payload.get("tool_name") or payload.get("tool") or "").strip()
        if not tool_name and not str(event.event_type).startswith("tool."):
            continue
        if not tool_name:
            tool_name = str(event.event_type)
        excerpt = str(
            payload.get("summary")
            or payload.get("message")
            or payload.get("error")
            or ""
        ).strip()
        if not excerpt:
            excerpt = (
                json.dumps(payload, sort_keys=True)[:240]
                if payload
                else str(event.event_type)
            )
        raw_refs = payload.get("artifact_refs", [])
        artifact_refs = (
            [str(item) for item in raw_refs] if isinstance(raw_refs, list) else []
        )
        collected.append(
            SessionToolEvent(
                event_id=str(event.id),
                tool_name=tool_name,
                excerpt=excerpt[:240],
                artifact_refs=artifact_refs,
            )
        )
        if len(collected) >= limit:
            break
    collected.reverse()
    return collected


def _map_message_to_turn(message_id: str, role: str, body: str, ts: str) -> SessionTurn:
    normalized_role = str(role or "").strip().lower()
    if normalized_role in {"inbound", "user"}:
        mapped_role = "user"
    elif normalized_role in {"outbound", "assistant"}:
        mapped_role = "assistant"
    else:
        mapped_role = normalized_role or "user"
    return SessionTurn(
        turn_id=message_id,
        role=mapped_role,
        content=str(body or ""),
        ts=str(ts or "") or None,
        is_error=False,
    )
