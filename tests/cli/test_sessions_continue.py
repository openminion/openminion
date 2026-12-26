from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

from openminion.cli.commands.sessions import run_sessions_continue
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore


class _Runtime:
    def __init__(self, store: SQLiteSessionStore) -> None:
        self.session_continuation_store = store
        self.config = SimpleNamespace(gateway=SimpleNamespace(host="127.0.0.1"))

    def close(self) -> None:
        pass


def _args(**updates) -> Namespace:
    values = {
        "source_session_id": "source",
        "target_session": None,
        "agent": "agent-a",
        "dry_run": False,
        "output_json": False,
        "expires_in_seconds": 86_400,
        "config": None,
        "home_root": None,
        "data_root": None,
    }
    values.update(updates)
    return Namespace(**values)


def _seed(store: SQLiteSessionStore) -> None:
    store.create_session(session_id="source", initial_agent_id="agent-a")
    store.put_working_state(
        "source",
        state_inline={"session_work_summary": "Continue from the verified step."},
    )


def test_cli_creates_target_and_applies(monkeypatch, tmp_path, capsys) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed(store)
    runtime = _Runtime(store)
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )

    assert run_sessions_continue(_args()) == 0

    output = capsys.readouterr().out
    assert "Continued source into" in output
    applied = store.get_events_by_parent_and_type(
        store.get_events("source", types=["session.continuation.packet_created"])[0][
            "event_id"
        ],
        "session.continuation.applied",
    )
    assert len(applied) == 1


def test_cli_dry_run_writes_nothing(monkeypatch, tmp_path, capsys) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed(store)
    runtime = _Runtime(store)
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )
    sessions_before = len(store.list_sessions())

    assert run_sessions_continue(_args(dry_run=True)) == 0

    assert "Continuation preview" in capsys.readouterr().out
    assert len(store.list_sessions()) == sessions_before
    assert (
        store.get_events("source", types=["session.continuation.packet_created"]) == []
    )


def test_cli_rejects_cross_agent_before_creating_target(
    monkeypatch, tmp_path, capsys
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed(store)
    runtime = _Runtime(store)
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )

    assert run_sessions_continue(_args(agent="agent-b")) == 1

    assert "continuation_cross_agent_requires_room_handoff" in capsys.readouterr().err
    assert [item["session_id"] for item in store.list_sessions()] == ["source"]
    assert (
        store.get_events("source", types=["session.continuation.packet_created"]) == []
    )


def test_parser_accepts_last_without_source() -> None:
    from openminion.cli.parser.base import build_parser

    args = build_parser().parse_args(["sessions", "continue", "--last"])
    assert args.last is True
    assert args.source_session_id == ""
    assert args.agent == ""


def _seed_with_target(store: SQLiteSessionStore) -> None:
    _seed(store)
    store.create_session(session_id="target", initial_agent_id="agent-a")


def _tracked_runtime(monkeypatch, store: SQLiteSessionStore) -> list[bool]:
    bootstraps: list[bool] = []

    def _from_config_path(*args, **kwargs):
        bootstraps.append(True)
        return _Runtime(store)

    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        _from_config_path,
    )
    return bootstraps


def _snapshot(store: SQLiteSessionStore) -> tuple[list[dict], dict[str, list[dict]]]:
    return (
        store.list_sessions(),
        {
            session_id: store.get_events(session_id)
            for session_id in ("source", "target")
        },
    )


def _assert_unchanged(
    store: SQLiteSessionStore, snapshot: tuple[list[dict], dict[str, list[dict]]]
) -> None:
    sessions, events = snapshot
    assert store.list_sessions() == sessions
    assert {
        session_id: store.get_events(session_id) for session_id in ("source", "target")
    } == events


def test_source_plus_last_rejected_before_bootstrap(
    monkeypatch, tmp_path, capsys
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed_with_target(store)
    snapshot = _snapshot(store)
    bootstraps = _tracked_runtime(monkeypatch, store)

    assert run_sessions_continue(_args(source_session_id="source", last=True)) == 2

    assert bootstraps == []
    _assert_unchanged(store, snapshot)
    assert "pass a source session with --agent" in capsys.readouterr().err


def test_neither_source_nor_last_rejected_before_bootstrap(
    monkeypatch, tmp_path, capsys
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed_with_target(store)
    snapshot = _snapshot(store)
    bootstraps = _tracked_runtime(monkeypatch, store)

    assert run_sessions_continue(_args(source_session_id="", agent="", last=False)) == 2

    assert bootstraps == []
    _assert_unchanged(store, snapshot)
    assert "or use --last without a source session" in capsys.readouterr().err


def test_explicit_source_without_agent_rejected_before_bootstrap(
    monkeypatch, tmp_path, capsys
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed_with_target(store)
    snapshot = _snapshot(store)
    bootstraps = _tracked_runtime(monkeypatch, store)

    assert (
        run_sessions_continue(_args(source_session_id="source", agent="", last=False))
        == 2
    )

    assert bootstraps == []
    _assert_unchanged(store, snapshot)
    assert "pass a source session with --agent" in capsys.readouterr().err


def test_same_target_rejected_without_writes(monkeypatch, tmp_path, capsys) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    _seed_with_target(store)
    snapshot = _snapshot(store)
    _tracked_runtime(monkeypatch, store)

    assert (
        run_sessions_continue(
            _args(source_session_id="source", target_session="source")
        )
        == 2
    )

    _assert_unchanged(store, snapshot)
    assert "target session must differ from source" in capsys.readouterr().err


class _LastStore:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def list_sessions(self, **kwargs):
        self.calls.append(kwargs)
        return list(self.rows)


class _PreviewService:
    def __init__(self, *args, **kwargs):
        pass

    def preview(self, session_id, *, target_agent_id, expires_in_seconds):
        return SimpleNamespace(
            model_dump=lambda mode="json": {
                "source_session_id": session_id,
                "target_agent_id": target_agent_id,
            }
        )


def test_last_handler_picks_last_row_and_infers_agent(monkeypatch, capsys) -> None:
    store = _LastStore([{"session_id": "latest", "active_agent_id": "agent-last"}])
    runtime = _Runtime(store)  # type: ignore[arg-type]
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )
    monkeypatch.setattr(
        "openminion.modules.session.SessionContinuationService", _PreviewService
    )

    assert (
        run_sessions_continue(
            _args(
                source_session_id="",
                agent="",
                last=True,
                dry_run=True,
                output_json=True,
            )
        )
        == 0
    )

    assert store.calls[0]["filters"] == {"status": "active"}
    assert store.calls[0]["limit"] == 1
    assert store.calls[0]["agent_id"] is None
    output = capsys.readouterr().out
    assert '"source_session_id": "latest"' in output
    assert '"target_agent_id": "agent-last"' in output


def test_last_handler_uses_explicit_agent_filter(monkeypatch, capsys) -> None:
    store = _LastStore([{"session_id": "latest", "active_agent_id": "agent-last"}])
    runtime = _Runtime(store)  # type: ignore[arg-type]
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )
    monkeypatch.setattr(
        "openminion.modules.session.SessionContinuationService", _PreviewService
    )

    assert (
        run_sessions_continue(
            _args(
                source_session_id="",
                agent="agent-explicit",
                last=True,
                dry_run=True,
                output_json=True,
            )
        )
        == 0
    )

    assert store.calls[0]["agent_id"] == "agent-explicit"


def test_last_handler_rejects_empty_active_agent(monkeypatch, capsys) -> None:
    store = _LastStore([{"session_id": "latest", "active_agent_id": ""}])
    runtime = _Runtime(store)  # type: ignore[arg-type]
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )

    assert (
        run_sessions_continue(
            _args(source_session_id="", agent="", last=True, dry_run=True)
        )
        == 2
    )
    assert "no active agent" in capsys.readouterr().err


def test_last_handler_reports_no_active_sessions(monkeypatch, capsys) -> None:
    store = _LastStore([])
    runtime = _Runtime(store)  # type: ignore[arg-type]
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )

    assert (
        run_sessions_continue(
            _args(source_session_id="", agent="", last=True, dry_run=True)
        )
        == 2
    )
    assert "no active sessions" in capsys.readouterr().err


def test_last_sqlite_picks_most_recent(monkeypatch, tmp_path, capsys) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    store.create_session(session_id="older", initial_agent_id="agent-a")
    store.put_working_state(
        "older", state_inline={"session_work_summary": "Older summary."}
    )
    store.create_session(session_id="newer", initial_agent_id="agent-a")
    store.put_working_state(
        "newer", state_inline={"session_work_summary": "Newer summary."}
    )
    runtime = _Runtime(store)
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )

    assert (
        run_sessions_continue(
            _args(
                source_session_id="",
                agent="",
                last=True,
                dry_run=True,
                output_json=True,
            )
        )
        == 0
    )

    output = capsys.readouterr().out
    assert '"source_session_id": "newer"' in output


def test_last_sqlite_filters_explicit_agent_and_skips_archived(
    monkeypatch, tmp_path, capsys
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    for session_id in ("agent-a-older", "agent-a-middle", "agent-a-archived"):
        store.create_session(session_id=session_id, initial_agent_id="agent-a")
        store.put_working_state(
            session_id,
            state_inline={"session_work_summary": f"Summary for {session_id}."},
        )
    store.archive_session("agent-a-archived")
    store.create_session(session_id="agent-b-newest", initial_agent_id="agent-b")
    store.put_working_state(
        "agent-b-newest",
        state_inline={"session_work_summary": "Newest overall."},
    )
    runtime = _Runtime(store)
    monkeypatch.setattr(
        "openminion.cli.commands.sessions.APIRuntime.from_config_path",
        lambda *args, **kwargs: runtime,
    )

    assert (
        run_sessions_continue(
            _args(
                source_session_id="",
                agent="agent-a",
                last=True,
                dry_run=True,
                output_json=True,
            )
        )
        == 0
    )

    output = capsys.readouterr().out
    assert '"source_session_id": "agent-a-middle"' in output
    assert '"target_agent_id": "agent-a"' in output
