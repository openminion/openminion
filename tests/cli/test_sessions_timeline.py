from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from openminion.base.config import OpenMinionConfig, save_config
from openminion.base.config.env import EnvironmentConfig
from openminion.cli.commands import sessions as sessions_command
from openminion.cli.commands.sessions import run_sessions_list, run_sessions_timeline
from openminion.cli.parser.base import build_parser
from openminion.modules.session.approval import append_approval_event
from openminion.modules.storage import build_runtime_storage
from openminion.modules.storage.migrations import postgres_schema
from openminion.modules.storage.runtime.session_store import (
    EventRecord,
    MessageRecord,
)
from openminion.modules.telemetry.schemas import TelemetryEvent
from openminion.modules.telemetry.service import TelemetryService
from openminion.modules.telemetry.trace.phase_timing import (
    ChatPhaseTimingPayload,
    record_chat_phase_timing_payload,
)

TS = "2026-03-22T10:00:00+00:00"


def _message(
    role: str,
    body: str,
    *,
    metadata: dict[str, Any] | None = None,
    message_id: str = "msg-1",
    rowid: int = 1,
    created_at: str = TS,
) -> MessageRecord:
    return MessageRecord(
        id=message_id,
        session_id="sess-1",
        conversation_id="",
        thread_id="",
        attach_id="",
        role=role,
        body=body,
        metadata=dict(metadata or {}),
        created_at=created_at,
        rowid=rowid,
    )


def _event(
    event_id: int,
    event_type: str,
    payload: dict[str, Any] | None = None,
    *,
    created_at: str = TS,
) -> EventRecord:
    return EventRecord(
        id=event_id,
        session_id="sess-1",
        event_type=event_type,
        payload=dict(payload or {}),
        created_at=created_at,
    )


def _args(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "session_id": "sess-1",
        "limit": 500,
        "output_json": False,
        "config": None,
        "home_root": None,
        "data_root": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _runtime(
    messages: list[MessageRecord] | None = None,
    events: list[EventRecord] | None = None,
    *,
    exists: bool = True,
    read_error: Exception | None = None,
) -> MagicMock:
    runtime = MagicMock()
    runtime.sessions.get_session.return_value = MagicMock() if exists else None
    runtime.sessions.count_events.return_value = 0
    runtime.sessions.list_recent_messages.return_value = list(messages or [])
    runtime.sessions.list_events.return_value = list(events or [])
    if read_error is not None:
        runtime.sessions.list_recent_messages.side_effect = read_error
    runtime.__enter__.return_value = runtime.sessions
    return runtime


def _run(runtime: MagicMock, args: SimpleNamespace) -> int:
    with (
        patch.object(sessions_command, "load_cli_manager_from_args") as load,
        patch.object(sessions_command, "open_session_reader", return_value=runtime),
    ):
        load.return_value = SimpleNamespace(
            base_config=OpenMinionConfig(), env={}, data_root=None
        )
        return run_sessions_timeline(args)


def test_timeline_renders_messages_and_tools(capsys) -> None:
    runtime = _runtime(
        [
            _message("inbound", "hello"),
            _message(
                "outbound",
                "done",
                metadata={
                    "tool_results": [
                        {"tool_name": "probe_tool", "ok": True, "content": "ok"}
                    ]
                },
                message_id="msg-2",
                rowid=2,
            ),
        ]
    )

    assert _run(runtime, _args()) == 0

    out = capsys.readouterr().out
    assert "Session: sess-1" in out
    assert "Events: 3" in out
    assert "message   user: hello" in out
    assert "tool      tool probe_tool reported ok" in out
    assert "message   assistant: done" in out
    assert out.index("tool      tool probe_tool") < out.index("assistant: done")
    runtime.sessions.list_recent_messages.assert_called_once_with(
        session_id="sess-1", limit=500
    )
    runtime.sessions.list_events.assert_called_once_with(
        session_id="sess-1", limit=500, newest_first=True
    )
    runtime.__exit__.assert_called_once()


def test_timeline_reports_unknown_session(capsys) -> None:
    runtime = _runtime(exists=False)

    assert _run(runtime, _args()) == 1

    assert "unknown session 'sess-1'" in capsys.readouterr().err
    runtime.sessions.list_recent_messages.assert_not_called()
    runtime.sessions.list_events.assert_not_called()
    runtime.__exit__.assert_called_once()


def test_timeline_empty_session_succeeds(capsys) -> None:
    runtime = _runtime()

    assert _run(runtime, _args()) == 0

    assert "No events for session 'sess-1'." in capsys.readouterr().out


def test_timeline_json_payload_has_no_raw_metadata(capsys) -> None:
    runtime = _runtime(
        [
            _message(
                "outbound",
                "hello",
                metadata={
                    "api_key": "sk-live-secret",
                    "tool_results": [
                        {
                            "tool_name": "probe_tool",
                            "ok": True,
                            "content": "ok",
                            "data": {
                                "private_token": "SYNTHETIC-TIMELINE-SECRET",
                            },
                        }
                    ],
                },
            )
        ]
    )

    assert _run(runtime, _args(output_json=True)) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["session_id"] == "sess-1"
    assert payload["event_count"] == 2
    assert payload["shown_count"] == 2
    tool_payload = payload["entries"][0]
    assert tool_payload["summary"] == "tool probe_tool reported ok"
    assert tool_payload["event_type"] == "tool.result.reported"
    encoded = json.dumps(payload)
    assert "sk-live-secret" not in encoded
    assert "SYNTHETIC-TIMELINE-SECRET" not in encoded
    assert "private_token" not in encoded
    assert "api_key" not in encoded
    assert "tool_results" not in encoded


def test_timeline_text_omits_raw_metadata(capsys) -> None:
    runtime = _runtime(
        [
            _message(
                "outbound",
                "hello",
                metadata={
                    "api_key": "sk-live-secret",
                    "tool_results": [
                        {
                            "tool_name": "probe_tool",
                            "ok": True,
                            "data": {
                                "private_token": "SYNTHETIC-TIMELINE-SECRET",
                            },
                        }
                    ],
                },
            )
        ]
    )

    assert _run(runtime, _args()) == 0

    out = capsys.readouterr().out
    assert "tool      tool probe_tool reported ok" in out
    assert "sk-live-secret" not in out
    assert "SYNTHETIC-TIMELINE-SECRET" not in out
    assert "private_token" not in out


def test_timeline_text_reports_a_recorded_run_failure(capsys) -> None:
    runtime = _runtime(
        [_message("outbound", "failed", message_id="msg-2", rowid=2)],
        events=[_event(1, "run.failed", {"error_code": "RUNTIME_ERROR"})],
    )

    assert _run(runtime, _args()) == 0

    out = capsys.readouterr().out
    assert "event     run.failed" in out
    assert "run.queued" not in out


def test_timeline_shows_only_the_latest_limit(capsys) -> None:
    runtime = _runtime(
        [
            _message("inbound", "one", message_id="m1"),
            _message("inbound", "two", message_id="m2", rowid=2),
            _message("inbound", "three", message_id="m3", rowid=3),
        ]
    )

    assert _run(runtime, _args(limit=1)) == 0

    out = capsys.readouterr().out
    assert "Events: 3 (latest 1)" in out
    assert "three" in out
    assert "one" not in out


def test_timeline_limit_is_clamped(capsys) -> None:
    runtime = _runtime([_message("inbound", "hello")])

    assert _run(runtime, _args(limit=0)) == 0
    assert _run(runtime, _args(limit=-5)) == 0
    assert _run(runtime, _args(limit=9999)) == 0

    limits = [
        call.kwargs["limit"]
        for call in runtime.sessions.list_recent_messages.call_args_list
    ]
    assert limits == [1, 1, 5000]
    assert capsys.readouterr().err == ""


def test_parser_rejects_a_nonnumeric_limit() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["sessions", "timeline", "sess-1", "--limit", "bogus"])


def test_timeline_missing_session_id_exits_two(capsys) -> None:
    runtime = _runtime()

    assert _run(runtime, _args(session_id="")) == 2
    assert _run(runtime, _args(session_id=None)) == 2

    assert "missing session id" in capsys.readouterr().err
    runtime.sessions.get_session.assert_not_called()


def test_timeline_storage_startup_error_exits_one(capsys) -> None:
    with patch.object(
        sessions_command,
        "load_cli_manager_from_args",
        side_effect=RuntimeError("bad storage"),
    ):
        assert run_sessions_timeline(_args()) == 1

    assert "bad storage" in capsys.readouterr().err


def test_timeline_storage_read_error_exits_one(capsys) -> None:
    runtime = _runtime(read_error=RuntimeError("boom"))

    assert _run(runtime, _args()) == 1

    assert "could not read timeline: boom" in capsys.readouterr().err
    runtime.__exit__.assert_called_once()


def test_timeline_storage_read_error_catches_sqlite_database_error(capsys) -> None:
    runtime = _runtime(read_error=sqlite3.DatabaseError("boom"))

    assert _run(runtime, _args()) == 1

    assert "could not read timeline" in capsys.readouterr().err


def test_parser_accepts_the_session_alias_for_the_whole_group() -> None:
    parser = build_parser()

    for name in ("sessions", "session"):
        args = parser.parse_args([name, "timeline", "sess-9", "--limit", "5", "--json"])
        assert args.command == name
        assert args.sessions_command == "timeline"
        assert args.session_id == "sess-9"
        assert args.limit == 5
        assert args.output_json is True
        assert args.handler is run_sessions_timeline

    assert parser.parse_args(["session", "list"]).handler is run_sessions_list
    defaults = parser.parse_args(["sessions", "timeline", "sess-9"])
    assert defaults.limit == 500
    assert defaults.output_json is False


def test_timeline_reads_the_configured_messages_and_events(tmp_path, capsys) -> None:
    data_root = tmp_path / ".openminion"
    config = OpenMinionConfig()
    config.storage.path = str(data_root / "state" / "openminion.db")
    env = EnvironmentConfig(
        values={
            "OPENMINION_HOME": str(tmp_path),
            "OPENMINION_DATA_ROOT": str(data_root),
        }
    )
    storage = build_runtime_storage(
        config.storage.path,
        env=env,
        record_backend=config.storage.record_backend(),
        record_backend_options=config.storage.record_backend_options(),
    )
    try:
        session = storage.sessions.resolve_session(
            agent_id="agent",
            channel="cli",
            target="tests",
            session_id="sess-real",
        )
        storage.sessions.append_message(
            session_id=session.id,
            role="inbound",
            body="hello from store",
        )
        storage.sessions.append_event(
            session_id=session.id,
            event_type="run.waiting_tool",
            payload={"run_id": "run-real"},
        )
        storage.sessions.append_message(
            session_id=session.id,
            role="outbound",
            body="done from store",
            metadata={
                "run_id": "run-real",
                "tool_results": json.dumps(
                    [{"tool_name": "probe_tool", "ok": True, "content": "ok"}]
                ),
            },
        )
    finally:
        storage.close()

    save_config(config, str(tmp_path / "agents.json"))
    args = _args(
        session_id="sess-real", home_root=tmp_path, config=tmp_path / "agents.json"
    )
    assert run_sessions_timeline(args) == 0
    assert not (data_root / "telemetry").exists()

    out = capsys.readouterr().out
    assert "Session: sess-real" in out
    assert "message   user: hello from store" in out
    assert "tool      tool probe_tool reported ok" in out
    assert "message   assistant: done from store" in out
    assert "run.waiting_tool" not in out
    assert out.index("hello from store") < out.index("tool probe_tool")
    assert out.index("tool probe_tool") < out.index("done from store")


def test_timeline_rejects_empty_postgres_schema_before_session_lookup(capsys) -> None:
    config = OpenMinionConfig()
    config.storage.backend = "postgres"
    config.storage.postgres_url = (
        "postgresql://example.invalid/db?options=-csearch_path=empty,other"
    )
    manager = SimpleNamespace(base_config=config, env={}, data_root=None)
    empty = postgres_schema.SchemaLayout("empty", exists=True, usage=True, create=True)
    engine = MagicMock()
    with (
        patch.object(
            sessions_command, "load_cli_manager_from_args", return_value=manager
        ),
        patch("openminion.modules.storage.runtime.validation.validate_postgres_config"),
        patch.dict("sys.modules", sqlalchemy=MagicMock(create_engine=engine)),
        patch.object(postgres_schema, "read_schema", return_value=empty),
        patch(
            "openminion.modules.storage.runtime.context.default_backend_registry"
        ) as registry,
    ):
        connection = engine.return_value.connect.return_value
        connection.execute.return_value.scalar.return_value = "empty"
        registry.return_value.create_record.return_value.query_dicts.return_value = []
        assert run_sessions_timeline(_args()) == 1
        assert "No runtime storage ledger" in capsys.readouterr().err
        registry.return_value.create_record.assert_not_called()
        engine.return_value.dispose.assert_called_once()


def test_timeline_uses_configured_postgres_without_migrations(tmp_path) -> None:
    config = OpenMinionConfig()
    config.storage.backend = "postgres"
    config.storage.postgres_url = "postgresql://example.invalid/openminion"
    engine = MagicMock()
    manager = SimpleNamespace(
        base_config=config,
        env={},
        home_root=tmp_path,
        data_root=tmp_path / ".openminion",
    )
    with (
        patch.object(
            sessions_command, "load_cli_manager_from_args", return_value=manager
        ),
        patch("openminion.modules.storage.runtime.validation.validate_postgres_config"),
        patch.dict("sys.modules", sqlalchemy=MagicMock(create_engine=engine)),
        patch.object(postgres_schema, "check_module_connection") as inspect,
        patch(
            "openminion.modules.storage.runtime.context.default_backend_registry"
        ) as registry,
    ):
        inspect.return_value.ledger = "v15"
        create = registry.return_value.create_record
        create.return_value.query_dicts.return_value = []
        assert run_sessions_timeline(_args()) == 1
        inspect.assert_called_once_with(engine.return_value, postgres_schema.RUNTIME)
        create.assert_called_once_with(
            "record.postgres", config.storage.record_backend_options()
        )
        create.return_value.close.assert_called_once_with()


def test_timeline_does_not_initialize_missing_storage(tmp_path, capsys) -> None:
    config = OpenMinionConfig()
    path = tmp_path / "absent.db"
    config.storage.path = str(path)
    save_config(config, str(tmp_path / "agents.json"))
    args = _args(home_root=tmp_path, config=tmp_path / "agents.json")

    assert run_sessions_timeline(args) == 1
    assert not path.exists()
    assert not (tmp_path / ".openminion" / "telemetry").exists()
    assert capsys.readouterr().err


@pytest.mark.parametrize("live_writer", [False, True])
def test_timeline_preserves_sqlite_files_and_reads_committed_wal(
    tmp_path, capsys, live_writer
) -> None:
    path = tmp_path / "state.db"
    config = OpenMinionConfig()
    config.storage.path = str(path)
    save_config(config, str(tmp_path / "agents.json"))
    storage = build_runtime_storage(path)
    try:
        session = storage.sessions.resolve_session(
            agent_id="agent", channel="cli", target="tests"
        )
        storage.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        storage.sessions.append_message(
            session_id=session.id, role="inbound", body="committed message"
        )
        if not live_writer:
            storage.close()
        files = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert (tmp_path / "state.db-wal" in files) is live_writer
        args = _args(
            session_id=session.id, home_root=tmp_path, config=tmp_path / "agents.json"
        )
        assert run_sessions_timeline(args) == 0
        assert "committed message" in capsys.readouterr().out
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files
    finally:
        storage.close()


def test_timeline_correlates_reopened_session_and_telemetry(tmp_path, capsys) -> None:
    path = tmp_path / "state.db"
    config = OpenMinionConfig()
    config.storage.path = str(path)
    save_config(config, str(tmp_path / "agents.json"))
    storage = build_runtime_storage(path)
    telemetry = TelemetryService(home_root=tmp_path, include_local_content=True)
    try:
        sessions = storage.sessions
        session_id = sessions.resolve_session(
            agent_id="agent", channel="cli", target="tests"
        ).id
        sessions.append_event(
            session_id=session_id,
            event_type="thread.decision",
            payload={"thread_id": "thread-1", "action": "resume_thread"},
        )
        telemetry.record_event_sync(
            TelemetryEvent(
                session_id=session_id,
                turn_id="request-1",
                event_type="tool.call.requested",
                data={
                    "turn_scope_id": "trace-1",
                    "call_id": "call-1",
                    "canonical_name": "probe",
                    "sanitized_normalized_arguments": {"tag": "private-argument"},
                },
            )
        )
        append_approval_event(
            sessions,
            session_id=session_id,
            phase="resolved",
            payload={
                "approval_id": "approval-1",
                "trace_id": "trace-1",
                "tool_name": "probe",
                "consent_preview": "private-preview",
                "decision": "allow_once",
                "outcome": "applied",
                "resolved_at": TS,
            },
            live=True,
        )
        for owner in (session_id, "other-session"):
            telemetry.record_event_sync(
                TelemetryEvent(
                    session_id=owner,
                    turn_id="request-1",
                    event_type="tool.execution.started",
                    data={"tool_call_id": "call-1", "tool_name": "probe"},
                )
            )
        sessions.append_message(
            session_id=session_id,
            role="outbound",
            body="done token=private-credential",
            metadata={
                "request_id": "request-1",
                "run_id": "run-1",
                "tool_results": [
                    {"call_id": "call-1", "tool_name": "probe", "ok": True}
                ],
            },
        )
        sessions.append_event(
            session_id=session_id,
            event_type="run.completed",
            payload={"run_id": "run-1", "thread_id": "thread-1"},
        )
        record_chat_phase_timing_payload(
            telemetry,
            ChatPhaseTimingPayload(
                session_id=session_id,
                turn_id="request-1",
                cold_start=False,
                total_turn_ms=30,
                time_to_first_text_ms=None,
                provider_attempts=(
                    {"logical_call_id": "model-1", "attempt": 1, "outcome": "error"},
                    {"logical_call_id": "model-1", "attempt": 2, "outcome": "ok"},
                ),
            ),
        )
    finally:
        storage.close()
        telemetry.close_sync()

    args = _args(
        session_id=session_id,
        home_root=tmp_path,
        config=tmp_path / "agents.json",
        output_json=True,
    )
    databases = {db: db.read_bytes() for db in tmp_path.rglob("*.db")}
    assert run_sessions_timeline(args) == 0
    encoded = capsys.readouterr().out
    rows = json.loads(encoded)["entries"]
    assert [row["event_type"] for row in rows] == [
        "thread.decision",
        "tool.call.requested",
        "approval.resolved",
        "tool.execution.started",
        "tool.result.reported",
        "message.outbound",
        "run.completed",
        "chat.phase_timing",
    ]
    decision, request, approval, start, result, _, stop, timing = [
        row["facts"] for row in rows
    ]
    assert decision["thread_id"] == stop["thread_id"] == "thread-1"
    assert decision["action"] == "resume_thread"
    assert request["turn_scope_id"] == approval["trace_id"] == "trace-1"
    assert approval["approval_id"] == "approval-1"
    assert request["call_id"] == start["tool_call_id"] == result["call_id"] == "call-1"
    assert start["physical_attempt"] == result["physical_attempt"] == "unknown"
    assert start["turn_id"] == result["request_id"] == timing["turn_id"] == "request-1"
    assert result["run_id"] == stop["run_id"] == "run-1"
    assert timing["provider_attempts"] == [
        {"logical_call_id": "model-1", "attempt": 1, "outcome": "error"},
        {"logical_call_id": "model-1", "attempt": 2, "outcome": "ok"},
    ]
    args.output_json = False
    assert run_sessions_timeline(args) == 0
    assert {db: db.read_bytes() for db in tmp_path.rglob("*.db")} == databases
    text = capsys.readouterr().out
    for rendered in (text, encoded):
        assert "private-" not in rendered
        assert "approval applied for probe (allow_once)" in rendered
    assert "physical_attempt=unknown" in text
    assert "logical_call_id=model-1 attempt=2 outcome=ok" in text


def test_timeline_unknown_session_escapes_control_characters(capsys) -> None:
    runtime = _runtime(exists=False)

    assert _run(runtime, _args(session_id="\x1b[31mevil")) == 1
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "\\x1b" in err
