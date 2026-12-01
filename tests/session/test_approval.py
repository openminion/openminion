from datetime import datetime, timedelta, timezone

import pytest

from openminion.modules.session.approval import (
    ApprovalEventError,
    MAX_CONSENT_PREVIEW_CHARS,
    append_approval_event,
    approval_canonical_event_id,
    approval_is_expired,
    build_approval_event_payload,
    correlate_approval_events,
    group_approval_events,
    parse_approval_instant,
)


def _requested_payload(**overrides):
    now = datetime.now(timezone.utc)
    payload = {
        "approval_id": "ap-1",
        "trace_id": "trace-1",
        "agent_id": "openminion",
        "tool_name": "lookup_order",
        "consent_preview": 'lookup_order({"order_id":"A-104"})',
        "requested_at": now.isoformat(),
        "expires_at": (now + timedelta(minutes=10)).isoformat(),
        "extra": "not persisted",
    }
    payload.update(overrides)
    return payload


def test_build_requested_event_is_bounded_and_canonical():
    payload = build_approval_event_payload(
        phase="requested",
        payload=_requested_payload(),
        session_id="session-1",
        agent_id="openminion",
    )

    assert set(payload) == {
        "phase",
        "approval_id",
        "session_id",
        "trace_id",
        "agent_id",
        "tool_name",
        "consent_preview",
        "requested_at",
        "expires_at",
    }
    assert "extra" not in payload
    assert payload["session_id"] == "session-1"
    assert payload["agent_id"] == "openminion"
    assert approval_canonical_event_id("ap-1", "requested") == (
        "approval:ap-1:requested"
    )
    assert parse_approval_instant(payload["expires_at"]) > datetime.now(timezone.utc)
    assert approval_is_expired(payload) is False


def test_resolved_payload_requires_consistent_outcome_and_decision():
    now = datetime.now(timezone.utc).isoformat()
    applied = build_approval_event_payload(
        phase="resolved",
        payload={
            **_requested_payload(),
            "decision": "allow_once",
            "outcome": "applied",
            "resolved_at": now,
        },
        session_id="session-1",
        live=True,
    )
    assert applied["decision"] == "allow_once"
    assert applied["outcome"] == "applied"
    assert applied["live"] is True
    assert "requested_at" not in applied
    assert "expires_at" not in applied

    with pytest.raises(ApprovalEventError):
        build_approval_event_payload(
            phase="resolved",
            payload={
                **_requested_payload(),
                "decision": "deny",
                "outcome": "applied",
                "resolved_at": now,
            },
            session_id="session-1",
            live=True,
        )
    with pytest.raises(ApprovalEventError):
        build_approval_event_payload(
            phase="resolved",
            payload={
                **_requested_payload(),
                "decision": "allow_once",
                "outcome": "expired",
                "resolved_at": now,
            },
            session_id="session-1",
            live=False,
        )
    expired = build_approval_event_payload(
        phase="resolved",
        payload={
            **_requested_payload(),
            "decision": None,
            "outcome": "expired",
            "resolved_at": now,
        },
        session_id="session-1",
        live=False,
    )
    assert expired["decision"] is None
    assert expired["live"] is False


def test_consent_preview_over_bound_is_rejected():
    with pytest.raises(ApprovalEventError):
        build_approval_event_payload(
            phase="requested",
            payload=_requested_payload(
                consent_preview="x" * (MAX_CONSENT_PREVIEW_CHARS + 1)
            ),
            session_id="session-1",
        )


def test_group_and_correlate_prefer_canonical_rows():
    legacy_requested = {
        "id": 1,
        "canonical_event_id": None,
        "payload": {"phase": "requested", "approval_id": "ap-1"},
    }
    canonical_requested = {
        "id": 2,
        "canonical_event_id": "approval:ap-1:requested",
        "payload": {"phase": "requested", "approval_id": "ap-1"},
    }
    legacy_resolved = {
        "id": 3,
        "canonical_event_id": None,
        "payload": {"phase": "resolved", "approval_id": "ap-1"},
    }
    canonical_resolved = {
        "id": 4,
        "canonical_event_id": "approval:ap-1:resolved",
        "payload": {"phase": "resolved", "approval_id": "ap-1"},
    }
    unrelated = {
        "id": 5,
        "canonical_event_id": "approval:ap-2:requested",
        "payload": {"phase": "requested", "approval_id": "ap-2"},
    }

    grouped = group_approval_events(
        [
            legacy_requested,
            canonical_requested,
            legacy_resolved,
            canonical_resolved,
            unrelated,
        ]
    )
    assert grouped["ap-1"]["requested"] == canonical_requested
    assert grouped["ap-1"]["resolved"] == canonical_resolved
    record = correlate_approval_events(
        [
            legacy_requested,
            canonical_requested,
            legacy_resolved,
            canonical_resolved,
        ],
        "ap-1",
    )
    assert record["requested"] == canonical_requested
    assert record["resolved"] == canonical_resolved
    assert correlate_approval_events([unrelated], "missing") == {
        "requested": None,
        "resolved": None,
    }


def test_append_approval_event_uses_the_logical_key():
    class _Store:
        def __init__(self):
            self.kwargs = None

        def append_event(self, **kwargs):
            self.kwargs = kwargs
            return kwargs

    store = _Store()
    append_approval_event(
        store,
        session_id="session-1",
        phase="requested",
        payload=_requested_payload(),
    )

    assert store.kwargs["event_type"] == "approval.requested"
    assert store.kwargs["canonical_event_id"] == "approval:ap-1:requested"
    assert store.kwargs["payload"]["approval_id"] == "ap-1"
