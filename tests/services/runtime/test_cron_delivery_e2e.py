from __future__ import annotations

from types import SimpleNamespace

import pytest

from openminion.modules.runtime.contracts import TurnResponse
from openminion.modules.storage.runtime.migrations import migrate_database
from openminion.modules.storage.runtime.session_store import SessionStore
from openminion.modules.storage.runtime.sqlite import connect_database
from openminion.modules.task.cron_payloads import build_cron_turn_result
from openminion.services.runtime.cron.delivery import CronDeliveryBridge


@pytest.mark.parametrize(
    "output",
    [
        {},
        {"watch_delivery_requested": True},
        {"watch_delivery_requested": "false"},
        {"watch_delivery_requested": 0},
        {"watch_delivery_requested": False},
    ],
)
def test_delivery_honors_only_explicit_false_without_domain_routing(
    monkeypatch, output
):
    calls = []

    def deliver(*args, **kwargs):
        calls.append(args)
        return {"ok": True}

    monkeypatch.setattr(
        "openminion.services.runtime.cron.delivery.deliver_cron_result", deliver
    )
    bridge = CronDeliveryBridge(runtime=SimpleNamespace())
    bridge.deliver("none", "", {"payload": {}}, {}, {"output": output})
    assert bool(calls) is (output.get("watch_delivery_requested") is not False)


def test_cron_announce_delivery_writes_session_message_and_event(tmp_path) -> None:
    db_path = tmp_path / "state" / "openminion.db"
    migrate_database(db_path)
    connection = connect_database(db_path)
    sessions = SessionStore(connection)
    session = sessions.resolve_session(
        agent_id="agent-default",
        channel="telegram",
        target="controlplane",
        session_id="cron-session",
    )
    bridge = CronDeliveryBridge(runtime=SimpleNamespace(sessions=sessions))

    bridge.deliver(
        "announce",
        "last",
        {
            "job_id": "cron-weather",
            "payload": {
                "_openminion_origin": {
                    "session_id": session.id,
                    "channel": "telegram",
                    "conversation_id": "chat-1",
                    "thread_id": "topic-1",
                }
            },
        },
        {"run_id": "run-1", "due_at": "2026-08-07T00:00:00+00:00"},
        {"summary": "Scheduled weather check complete."},
    )

    turns = sessions.list_messages(session_id=session.id)
    events = sessions.list_events(session_id=session.id, event_type_prefix="cron.")

    assert turns[-1].role == "outbound"
    assert turns[-1].body == "Scheduled weather check complete."
    assert turns[-1].metadata["cron_job_id"] == "cron-weather"
    assert turns[-1].metadata["origin_channel"] == "telegram"
    assert events[-1].payload["summary"] == "Scheduled weather check complete."
    assert events[-1].payload["cron_run_id"] == "run-1"
    assert events[-1].payload["conversation_id"] == "chat-1"
    assert events[-1].session_id == session.id


@pytest.mark.parametrize(
    ("final_text", "metadata", "expected"),
    [
        (
            "Note: keep this literal",
            {"body_form": "canonical", "reply_sender": "agent-default"},
            "agent-default: Note: keep this literal",
        ),
        (
            "agent-default: keep this literal",
            {},
            "agent-default: keep this literal",
        ),
    ],
    ids=["marked", "legacy"],
)
def test_cron_announce_names_the_reply_sender_once(
    tmp_path, final_text: str, metadata: dict[str, str], expected: str
) -> None:
    db_path = tmp_path / "state" / "openminion.db"
    migrate_database(db_path)
    sessions = SessionStore(connect_database(db_path))
    session = sessions.resolve_session(
        agent_id="agent-default",
        channel="telegram",
        target="controlplane",
        session_id="cron-session",
    )
    result = build_cron_turn_result(
        result=TurnResponse(final_text=final_text, metadata=metadata),
        session_id="cron-turn",
        consolidation=None,
        completed_at="2026-12-27T00:00:00Z",
    )

    CronDeliveryBridge(runtime=SimpleNamespace(sessions=sessions)).deliver(
        "announce",
        "last",
        {
            "job_id": "cron-note",
            "payload": {"_openminion_origin": {"session_id": session.id}},
        },
        {"run_id": "run-note"},
        result,
    )

    assert [item.body for item in sessions.list_messages(session_id=session.id)] == [
        expected
    ]


def test_cron_announce_without_route_surfaces_failure(tmp_path) -> None:
    db_path = tmp_path / "state" / "openminion.db"
    migrate_database(db_path)
    connection = connect_database(db_path)
    sessions = SessionStore(connection)
    session = sessions.resolve_session(
        agent_id="agent-default",
        channel="telegram",
        target="controlplane",
        session_id="cron-session",
    )
    bridge = CronDeliveryBridge(runtime=SimpleNamespace(sessions=sessions))

    with pytest.raises(
        RuntimeError, match="cron announce delivery route is unavailable"
    ):
        bridge.deliver(
            "announce",
            "last",
            {"job_id": "cron-unroutable", "payload": {}},
            {"run_id": "run-2"},
            {"summary": "No origin route."},
        )

    assert sessions.list_messages(session_id=session.id) == []
    assert sessions.list_events(session_id=session.id, event_type_prefix="cron.") == []


def test_cron_announce_supports_legacy_origin_without_conversation(tmp_path) -> None:
    db_path = tmp_path / "state" / "openminion.db"
    migrate_database(db_path)
    connection = connect_database(db_path)
    sessions = SessionStore(connection)
    session = sessions.resolve_session(
        agent_id="agent-default",
        channel="cli",
        target="local",
        session_id="legacy-session",
    )
    bridge = CronDeliveryBridge(runtime=SimpleNamespace(sessions=sessions))

    bridge.deliver(
        "announce",
        "last",
        {
            "job_id": "cron-legacy",
            "payload": {"_openminion_origin": {"session_id": session.id}},
        },
        {"run_id": "run-legacy"},
        {"summary": "Legacy delivery."},
    )

    message = sessions.list_messages(session_id=session.id)[0]
    assert message.conversation_id == ""
    event = next(
        item
        for item in sessions.list_events(
            session_id=session.id, event_type_prefix="cron."
        )
        if item.event_type == "cron.announce"
    )
    assert "conversation_id" not in event.payload


def test_cron_announce_session_write_failure_is_not_swallowed() -> None:
    class _FailingSessions:
        def append_message(self, **kwargs) -> None:  # noqa: ANN003
            del kwargs
            raise RuntimeError("session store unavailable")

        def append_event(self, **kwargs) -> None:  # noqa: ANN003
            raise AssertionError(f"unexpected event write: {kwargs}")

    bridge = CronDeliveryBridge(runtime=SimpleNamespace(sessions=_FailingSessions()))

    with pytest.raises(RuntimeError, match="session store unavailable"):
        bridge.deliver(
            "announce",
            "last",
            {
                "job_id": "cron-write-failure",
                "payload": {
                    "_openminion_origin": {
                        "session_id": "base-session",
                        "conversation_id": "conversation-1",
                    }
                },
            },
            {"run_id": "run-write-failure"},
            {"summary": "Delivery should fail."},
        )
