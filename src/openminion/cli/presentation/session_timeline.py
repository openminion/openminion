"""Compact, payload-free session timeline shared by the CLI and interactive shell."""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

from openminion.base.redaction import redact_sensitive_text
from openminion.modules.session.approval import (
    APPROVAL_DECISIONS,
    APPROVAL_EVENT_REQUESTED,
    APPROVAL_EVENT_RESOLVED,
    APPROVAL_OUTCOMES,
)
from openminion.modules.telemetry.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH
from openminion.modules.telemetry.events import catalog
from openminion.modules.telemetry.inspection import open_telemetry_inspection
from openminion.modules.telemetry.invocation_inspection import read_session_events

if TYPE_CHECKING:
    from openminion.modules.storage.runtime.session_store import (
        EventRecord,
        MessageRecord,
    )
    from openminion.modules.telemetry.schemas import TelemetryEvent

_ANSI_PATTERN: Final = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))"
)
_CONTROL_PATTERN: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SPACE_PATTERN: Final = re.compile(r"\s+")
_SENSITIVE_FIELD: Final = re.compile(
    r"""(?i)\b(?:args|arguments|api[_-]?key|token|secret|password|authorization)["']?\s*[:=]"""
)
_SUMMARY_LIMIT: Final = 160
_EPOCH: Final = datetime.min.replace(tzinfo=UTC)
_MESSAGE_ACTORS: Final = {"inbound": "user", "outbound": "assistant"}
_TOOL_RESULTS_KEYS: Final = ("tool_results", "tool_calls_cumulative")
# Timeline label for a recorded outbound result, not a stored runtime event.
_REPORTED_TOOL_EVENT: Final = "tool.result.reported"
_TOOL_EXECUTION_EVENTS: Final = (
    catalog.TOOL_EXECUTION_STARTED,
    catalog.TOOL_EXECUTION_COMPLETED,
    catalog.TOOL_EXECUTION_FAILED,
)
_TOOL_CALL_EVENTS: Final = (
    "tool.call.requested",
    "tool.call.completed",
    "tool.call.blocked",
)
_TELEMETRY_EVENTS: Final = (
    *_TOOL_EXECUTION_EVENTS,
    *_TOOL_CALL_EVENTS,
    "policy.applied",
    catalog.AGENT_INVOCATION_STARTED,
    catalog.AGENT_INVOCATION_COMPLETED,
    catalog.AGENT_INVOCATION_CANCELLED,
    catalog.AGENT_INVOCATION_FAILED,
    catalog.LLM_CALL_COMPLETED,
    catalog.LLM_CALL_FAILED,
    catalog.CHAT_PHASE_TIMING,
)
# Exact duplicate/progress records only. Each names a step already represented by
# a message row or an aggregate observation, so omitting it loses no outcome fact.
_OMITTED_EVENT_TYPES: Final = frozenset(
    {
        "run.queued",  # start transition; the inbound message row owns the turn start
        "run.running",  # progress transition between queue and the next state
        "run.responding",  # progress transition before response persistence
        "run.waiting_tool",  # one aggregate post-tool observation; tool rows carry it
        "response.persisted",  # delivery bookkeeping; the outbound message row covers it
        "response.delivered",  # delivery bookkeeping; the outbound message row covers it
    }
)
_KIND_PRIORITY: Final = {
    "tool": 0,
    "approval": 1,
    "handoff": 1,
    "message": 2,
    "event": 3,
}


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    seq: int
    timestamp: str
    kind: str
    actor: str
    summary: str
    status: str
    event_type: str
    event_id: str
    facts: dict[str, Any] = field(default_factory=dict)


def read_timeline_telemetry(
    owner: Any, session_id: str, *, limit: int
) -> list[TelemetryEvent]:
    if owner is None or owner.data_root is None:
        return []
    path = owner.data_root / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    with open_telemetry_inspection(db_path=path, home_root=owner.home_root) as service:
        if service is None:
            return []
        events: list[TelemetryEvent] = read_session_events(
            service, session_id, event_types=_TELEMETRY_EVENTS, limit=limit
        )
    return events


def build_timeline(
    *,
    messages: Iterable[MessageRecord] = (),
    events: Iterable[EventRecord] = (),
    telemetry: Iterable[TelemetryEvent] = (),
) -> list[TimelineEntry]:
    """Build one chronological timeline from the fetched messages and events."""
    event_list = sorted(events, key=lambda event: event.id)
    candidates: list[tuple[datetime, int, int, TimelineEntry]] = []
    for source, (entry, sort_at) in enumerate(_message_candidates(messages)):
        candidates.append((sort_at, _KIND_PRIORITY[entry.kind], source, entry))
    for source, event in enumerate(event_list, start=len(candidates)):
        candidate = _event_candidate(event)
        if candidate is None:
            continue
        entry, sort_at = candidate
        candidates.append((sort_at, _KIND_PRIORITY[entry.kind], source, entry))
    for event in telemetry:
        observed = datetime.fromtimestamp(event.timestamp, UTC)
        facts = _event_facts(event.event_type, event.data)
        facts["turn_id"] = _identifier(event.turn_id)
        if event.invocation_id:
            facts["invocation_id"] = _identifier(event.invocation_id)
        if event.execution_id:
            facts["execution_id"] = _identifier(event.execution_id)
        entry = TimelineEntry(
            seq=0,
            timestamp=observed.strftime("%Y-%m-%d %H:%M:%S"),
            kind="telemetry",
            actor="",
            summary=event.event_type,
            status="",
            event_type=event.event_type,
            event_id=_identifier(event.event_id),
            facts=facts,
        )
        candidates.append((observed, 3, len(candidates), entry))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        replace(entry, seq=seq)
        for seq, (_timestamp, _priority, _source, entry) in enumerate(candidates, 1)
    ]


def render_timeline(
    *,
    session_id: str,
    entries: Iterable[TimelineEntry],
    total: int | None = None,
) -> str:
    """Render the human timeline, or the empty marker when it has no entries."""
    items = list(entries)
    session = _text(session_id)
    if not items:
        return f"No events for session '{session}'."
    count = len(items)
    available = count if total is None else max(total, count)
    latest = f" (latest {count})" if available > count else ""
    lines = [f"Session: {session}", f"Events: {available}{latest}"]
    for entry in items:
        summary = (
            f"{entry.actor}: {entry.summary}"
            if entry.kind == "message" and entry.actor
            else entry.summary
        )
        details = " ".join(
            f"{key}={value}"
            for key, value in entry.facts.items()
            if key != "provider_attempts"
        )
        lines.append(
            f"{entry.timestamp:<19}  {entry.kind:<8}  {summary}  {details}".rstrip()
        )
        for attempt in entry.facts.get("provider_attempts", ()):
            lines.append(
                "  provider "
                + " ".join(f"{key}={value}" for key, value in attempt.items())
            )
    return "\n".join(
        textwrap.fill(line, width=_SUMMARY_LIMIT, break_on_hyphens=False)
        if len(line) > _SUMMARY_LIMIT
        else line
        for line in lines
    )


def timeline_payload(
    *,
    session_id: str,
    entries: Iterable[TimelineEntry],
    total: int | None = None,
) -> dict[str, Any]:
    """Return the machine timeline; raw message metadata never leaves the store."""
    items = list(entries)
    return {
        "ok": True,
        "session_id": _text(session_id),
        "event_count": max(total or 0, len(items)),
        "shown_count": len(items),
        "entries": [
            {
                "seq": entry.seq,
                "timestamp": entry.timestamp,
                "kind": entry.kind,
                "actor": entry.actor,
                "summary": entry.summary,
                "status": entry.status,
                "event_type": entry.event_type,
                "event_id": entry.event_id,
                **({"facts": entry.facts} if entry.facts else {}),
            }
            for entry in items
        ],
    }


def _message_candidates(
    messages: Iterable[MessageRecord],
) -> Iterator[tuple[TimelineEntry, datetime]]:
    for message in messages:
        metadata = message.metadata if isinstance(message.metadata, Mapping) else {}
        role = _raw(message.role)
        actor = _MESSAGE_ACTORS.get(role, _text(role))
        timestamp, sort_at = _timestamp(message.created_at)
        ids = _ids(metadata, "run_id", "request_id", "invocation_id")
        yield (
            TimelineEntry(
                seq=0,
                timestamp=timestamp,
                kind="message",
                actor=actor,
                summary=_text(message.body),
                status="",
                event_type=f"message.{_text(role)}" if role else "message",
                event_id=_text(message.id),
                facts=ids,
            ),
            sort_at,
        )
        if role != "outbound":
            continue
        for index, result in enumerate(_tool_results(metadata)):
            yield _tool_candidate(
                message_id=_text(message.id),
                ids=ids,
                index=index,
                result=result,
                observation_time=message.created_at,
            )


def _tool_results(metadata: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    for key in _TOOL_RESULTS_KEYS:
        value = metadata.get(key)
        if value is None:
            continue
        results = _parse_tool_results(value)
        if results:
            return results
    return []


def _parse_tool_results(value: object) -> list[Mapping[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _tool_candidate(
    *,
    message_id: str,
    ids: dict[str, str],
    index: int,
    result: Mapping[str, Any],
    observation_time: object,
) -> tuple[TimelineEntry, datetime]:
    """Project one recorded result; never an execution claim or a payload dump."""
    name = _identifier(result.get("tool_name"))
    call_id = _identifier(result.get("call_id"))
    ok = result.get("ok")
    status = "ok" if ok is True else "failed" if ok is False else "unknown"
    summary = f"tool {name} reported {status}"
    error_code = _tool_error_code(result) if ok is False else ""
    if error_code:
        summary = f"{summary} ({error_code})"
    timestamp, sort_at = _timestamp(observation_time)
    entry = TimelineEntry(
        seq=0,
        timestamp=timestamp,
        kind="tool",
        actor="tool",
        summary=_text(summary),
        status=status,
        event_type=_REPORTED_TOOL_EVENT,
        event_id=call_id if call_id != "unknown" else f"{message_id}:tool:{index}",
        facts={
            **ids,
            **_ids(result, "turn_scope_id", "research_invocation_id"),
            "call_id": call_id,
            "physical_attempt": "unknown",
        },
    )
    return entry, sort_at


def _tool_error_code(result: Mapping[str, Any]) -> str:
    error_code = _text(result.get("error_code"), limit=64)
    if error_code:
        return error_code
    data = result.get("data")
    if isinstance(data, Mapping):
        return _text(data.get("error_code"), limit=64)
    return ""


def _identifier(value: object) -> str:
    if (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value)
        and not redact_sensitive_text(value)[1]
    ):
        return value
    return "unknown"


def _ids(payload: Mapping[str, Any], *keys: str) -> dict[str, str]:
    return {key: _identifier(payload[key]) for key in keys if key in payload}


def _event_facts(event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    facts: dict[str, Any] = _ids(
        payload,
        "run_id",
        "request_id",
        "thread_id",
        "invocation_id",
        "trace_id",
        "research_invocation_id",
    )
    if event_type == catalog.THREAD_DECISION:
        facts["action"] = _identifier(payload.get("action"))
    elif event_type in {APPROVAL_EVENT_REQUESTED, APPROVAL_EVENT_RESOLVED}:
        facts["approval_id"] = _identifier(payload.get("approval_id"))
    elif event_type in {catalog.POLICY_DENIED, "approval_required"}:
        facts.update(_ids(payload, "call_id", "decision"))
    elif event_type == "policy.applied":
        facts["outcome"] = _identifier(payload.get("outcome"))
    elif event_type in _TOOL_EXECUTION_EVENTS:
        facts["tool_call_id"] = _identifier(payload.get("tool_call_id"))
        facts["physical_attempt"] = "unknown"
    elif event_type in _TOOL_CALL_EVENTS:
        facts["turn_scope_id"] = _identifier(payload.get("turn_scope_id"))
        facts["call_id"] = _identifier(payload.get("call_id"))
        facts.update(_ids(payload, "canonical_name", "status"))
        facts["physical_attempt"] = "unknown"
    elif event_type in {catalog.LLM_CALL_COMPLETED, catalog.LLM_CALL_FAILED}:
        facts["llm_call_id"] = _identifier(payload.get("llm_call_id"))
    elif event_type == catalog.CHAT_PHASE_TIMING:
        attempts = payload.get("provider_attempts")
        if isinstance(attempts, list):
            facts["provider_attempts"] = [
                {
                    "logical_call_id": _identifier(item.get("logical_call_id")),
                    "attempt": item["attempt"],
                    "outcome": _identifier(item.get("outcome")),
                }
                for item in attempts
                if isinstance(item, Mapping)
                and type(item.get("attempt")) is int
                and item["attempt"] > 0
            ]
    return facts


def _event_candidate(event: EventRecord) -> tuple[TimelineEntry, datetime] | None:
    event_type = _text(event.event_type)
    if event_type in _OMITTED_EVENT_TYPES:
        return None
    timestamp, sort_at = _timestamp(event.created_at)
    event_id = _text(event.canonical_event_id or str(event.id))
    payload = event.payload if isinstance(event.payload, Mapping) else {}
    if event_type == "policy_confirmation_prompt":
        entry = TimelineEntry(
            seq=0,
            timestamp=timestamp,
            kind="approval",
            actor="policy",
            summary="policy confirmation prompt",
            status="pending",
            event_type=event_type,
            event_id=event_id,
        )
    elif event_type in {APPROVAL_EVENT_REQUESTED, APPROVAL_EVENT_RESOLVED}:
        entry = _approval_event_entry(
            event_type=event_type,
            payload=payload,
            timestamp=timestamp,
            event_id=event_id,
        )
    elif event_type == "agent.switched":
        source = _raw(payload.get("from_agent_id"))
        target = _raw(payload.get("to_agent_id"))
        reason = _raw(payload.get("reason"))
        summary = " -> ".join(part for part in (source, target) if part)
        if reason:
            summary = f"{summary} ({reason})" if summary else reason
        entry = TimelineEntry(
            seq=0,
            timestamp=timestamp,
            kind="handoff",
            actor=_text(source) or "agent",
            summary=_text(summary) or "agent switched",
            status="",
            event_type=event_type,
            event_id=event_id,
        )
    elif event_type == "agent.bound":
        agent = _raw(payload.get("agent_id"))
        version = _raw(payload.get("profile_version"))
        summary = " ".join(part for part in ("agent", "bound", agent) if part)
        if version:
            summary = f"{summary} (profile {version})"
        entry = TimelineEntry(
            seq=0,
            timestamp=timestamp,
            kind="event",
            actor=_text(agent),
            summary=_text(summary) or "agent bound",
            status="",
            event_type=event_type,
            event_id=event_id,
        )
    else:
        entry = TimelineEntry(
            seq=0,
            timestamp=timestamp,
            kind="event",
            actor="",
            summary=_text(event_type) or "unknown event",
            status="",
            event_type=event_type,
            event_id=event_id,
        )
    return replace(entry, facts=_event_facts(event_type, payload)), sort_at


def _approval_event_entry(
    *,
    event_type: str,
    payload: Mapping[str, Any],
    timestamp: str,
    event_id: str,
) -> TimelineEntry:
    tool_name = (
        _identifier(payload.get("tool_name")) if payload.get("tool_name") else ""
    )
    if event_type == APPROVAL_EVENT_REQUESTED:
        status = "pending"
        summary = (
            f"approval requested for {tool_name}" if tool_name else "approval requested"
        )
    else:
        raw_outcome = _raw(payload.get("outcome")).strip().lower()
        status = raw_outcome if raw_outcome in APPROVAL_OUTCOMES else "resolved"
        raw_decision = _raw(payload.get("decision")).strip().lower()
        decision = raw_decision if raw_decision in APPROVAL_DECISIONS else ""
        summary = f"approval {status}"
        if tool_name:
            summary = f"{summary} for {tool_name}"
        if decision:
            summary = f"{summary} ({decision})"
    return TimelineEntry(
        seq=0,
        timestamp=timestamp,
        kind="approval",
        actor="policy",
        summary=_text(summary),
        status=status,
        event_type=event_type,
        event_id=event_id,
    )


def _timestamp(value: object) -> tuple[str, datetime]:
    text = _text(value)
    if not text:
        return "", _EPOCH
    parsed = _parse_timestamp(text)
    if parsed is None:
        return _cut(text, 19), _EPOCH
    return parsed.strftime("%Y-%m-%d %H:%M:%S"), parsed


def _parse_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _raw(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _text(value: object, *, limit: int = _SUMMARY_LIMIT) -> str:
    text = _SPACE_PATTERN.sub(
        " ",
        _CONTROL_PATTERN.sub(" ", _ANSI_PATTERN.sub("", _raw(value))),
    ).strip()
    if _SENSITIVE_FIELD.search(text):
        return "[REDACTED]"
    return _cut(redact_sensitive_text(text)[0], limit)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


__all__ = (
    "TimelineEntry",
    "build_timeline",
    "read_timeline_telemetry",
    "render_timeline",
    "timeline_payload",
)
