"""Bounded approval lifecycle events shared by the runtime producer and API readers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from openminion.modules.session.constants import (
    MAX_APPROVAL_ID_CHARS,
    MAX_CONSENT_PREVIEW_CHARS,
)

APPROVAL_EVENT_REQUESTED = "approval.requested"
APPROVAL_EVENT_RESOLVED = "approval.resolved"
APPROVAL_EVENT_PREFIX = "approval."
APPROVAL_PHASES = frozenset({"requested", "resolved"})
APPROVAL_DECISIONS = frozenset({"allow_once", "deny"})
APPROVAL_OUTCOMES = frozenset({"applied", "denied", "expired", "cancelled"})

_EVENT_TYPE_BY_PHASE = {
    "requested": APPROVAL_EVENT_REQUESTED,
    "resolved": APPROVAL_EVENT_RESOLVED,
}


class ApprovalEventError(ValueError):
    """Raised when an approval event violates its bounded event contract."""


def approval_canonical_event_id(approval_id: str, phase: str) -> str:
    """Return the deterministic logical key for one approval phase."""
    return f"approval:{_approval_id(approval_id)}:{_phase(phase)}"


def build_approval_event_payload(
    *,
    phase: str,
    payload: Mapping[str, Any],
    session_id: str,
    agent_id: str = "",
    live: bool | None = None,
) -> dict[str, Any]:
    """Build the bounded stored payload for one approval phase.

    Raises `ApprovalEventError` for missing identity, malformed timestamps,
    unbounded consent previews, or an outcome/decision pair that cannot come
    from the approval lifecycle.
    """
    normalized_phase = _phase(phase)
    event_payload: dict[str, Any] = {
        "phase": normalized_phase,
        "approval_id": _approval_id(payload.get("approval_id")),
        "session_id": _required_text(session_id, "session_id"),
        "trace_id": _required_text(payload.get("trace_id"), "trace_id"),
        "agent_id": _text(agent_id or payload.get("agent_id")),
        "tool_name": _required_text(payload.get("tool_name"), "tool_name"),
        "consent_preview": _bounded_preview(payload.get("consent_preview")),
    }
    if normalized_phase == "requested":
        event_payload["requested_at"] = _required_timestamp(
            payload.get("requested_at"), "requested_at"
        )
        event_payload["expires_at"] = _required_timestamp(
            payload.get("expires_at"), "expires_at"
        )
    else:
        decision = _decision(payload.get("decision"))
        outcome = _outcome(payload.get("outcome"))
        _assert_outcome_decision(outcome, decision)
        event_payload["decision"] = decision
        event_payload["outcome"] = outcome
        event_payload["resolved_at"] = _required_timestamp(
            payload.get("resolved_at"), "resolved_at"
        )
        event_payload["live"] = (
            bool(live) if live is not None else bool(payload.get("live", False))
        )
    return event_payload


def append_approval_event(
    sessions: Any,
    *,
    session_id: str,
    phase: str,
    payload: Mapping[str, Any],
    agent_id: str = "",
    live: bool | None = None,
) -> Any:
    """Append one canonical approval event and return the stored record."""
    event_payload = build_approval_event_payload(
        phase=phase,
        payload=payload,
        session_id=session_id,
        agent_id=agent_id,
        live=live,
    )
    normalized_phase = event_payload["phase"]
    return sessions.append_event(
        session_id=event_payload["session_id"],
        event_type=_EVENT_TYPE_BY_PHASE[normalized_phase],
        payload=event_payload,
        canonical_event_id=approval_canonical_event_id(
            event_payload["approval_id"], normalized_phase
        ),
    )


def approval_event_record(event: Any) -> dict[str, Any]:
    """Project a stored event into the reader shape used by the API."""
    payload = getattr(event, "payload", None)
    return {
        "id": int(getattr(event, "id", 0) or 0),
        "event_type": str(getattr(event, "event_type", "") or ""),
        "created_at": str(getattr(event, "created_at", "") or ""),
        "canonical_event_id": getattr(event, "canonical_event_id", None),
        "payload": dict(payload) if isinstance(payload, Mapping) else {},
    }


def group_approval_events(
    events: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any] | None]]:
    """Group approval events by id, preferring canonical rows for each phase."""
    grouped: dict[str, dict[str, dict[str, Any] | None]] = {}
    for event in events:
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            continue
        approval_id = str(payload.get("approval_id", "") or "").strip()
        phase = str(payload.get("phase", "") or "").strip().lower()
        if not approval_id or phase not in APPROVAL_PHASES:
            continue
        entry = grouped.setdefault(approval_id, {"requested": None, "resolved": None})
        current = entry[phase]
        candidate = dict(event)
        if current is None or _prefer_event(candidate, current):
            entry[phase] = candidate
    return grouped


def correlate_approval_events(
    events: Sequence[Mapping[str, Any]],
    approval_id: str,
) -> dict[str, dict[str, Any] | None]:
    """Return the preferred requested/resolved event for one approval id."""
    normalized_approval_id = str(approval_id or "").strip()
    grouped = group_approval_events(events)
    return grouped.get(
        normalized_approval_id,
        {"requested": None, "resolved": None},
    )


def parse_approval_instant(value: Any) -> datetime | None:
    """Parse a stored approval timestamp as an aware UTC instant."""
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


def approval_is_expired(
    requested_payload: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> bool:
    """Return whether a requested approval payload is at or past its expiry."""
    expires_at = parse_approval_instant(requested_payload.get("expires_at"))
    if expires_at is None:
        return False
    return expires_at <= (now or datetime.now(timezone.utc))


def _prefer_event(candidate: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    return _event_rank(candidate) > _event_rank(current)


def _event_rank(event: Mapping[str, Any]) -> tuple[int, int]:
    canonical = 1 if event.get("canonical_event_id") else 0
    try:
        event_id = int(event.get("id", 0) or 0)
    except (TypeError, ValueError):
        event_id = 0
    return canonical, -event_id


def _phase(value: Any) -> str:
    phase = str(value or "").strip().lower()
    if phase not in APPROVAL_PHASES:
        raise ApprovalEventError("phase must be requested or resolved")
    return phase


def _approval_id(value: Any) -> str:
    approval_id = _required_text(value, "approval_id")
    if len(approval_id) > MAX_APPROVAL_ID_CHARS:
        raise ApprovalEventError("approval_id is too long")
    return approval_id


def _required_text(value: Any, field: str) -> str:
    text = _text(value)
    if not text:
        raise ApprovalEventError(f"{field} is required")
    return text


def _text(value: Any) -> str:
    return str(value or "").strip()


def _bounded_preview(value: Any) -> str:
    preview = str(value or "")
    if len(preview) > MAX_CONSENT_PREVIEW_CHARS:
        raise ApprovalEventError("consent_preview is too long")
    return preview


def _required_timestamp(value: Any, field: str) -> str:
    raw = _required_text(value, field)
    if parse_approval_instant(raw) is None:
        raise ApprovalEventError(f"{field} must be an ISO timestamp")
    return raw


def _decision(value: Any) -> str | None:
    if value is None:
        return None
    decision = str(value).strip().lower()
    if decision not in APPROVAL_DECISIONS:
        raise ApprovalEventError("decision must be allow_once or deny")
    return decision


def _outcome(value: Any) -> str:
    outcome = str(value or "").strip().lower()
    if outcome not in APPROVAL_OUTCOMES:
        raise ApprovalEventError(
            "outcome must be applied, denied, expired, or cancelled"
        )
    return outcome


def _assert_outcome_decision(outcome: str, decision: str | None) -> None:
    expected = {"applied": "allow_once", "denied": "deny"}
    if outcome in expected and decision != expected[outcome]:
        raise ApprovalEventError(
            f"outcome {outcome} requires decision {expected[outcome]}"
        )
    if outcome in {"expired", "cancelled"} and decision is not None:
        raise ApprovalEventError(f"outcome {outcome} requires no decision")


__all__ = [
    "APPROVAL_DECISIONS",
    "APPROVAL_EVENT_PREFIX",
    "APPROVAL_EVENT_REQUESTED",
    "APPROVAL_EVENT_RESOLVED",
    "APPROVAL_OUTCOMES",
    "APPROVAL_PHASES",
    "ApprovalEventError",
    "MAX_CONSENT_PREVIEW_CHARS",
    "append_approval_event",
    "approval_canonical_event_id",
    "approval_event_record",
    "approval_is_expired",
    "build_approval_event_payload",
    "correlate_approval_events",
    "group_approval_events",
    "parse_approval_instant",
]
