from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


from openminion.cli.commands import sessions as sessions_command
from openminion.cli.commands.sessions import _build_rows, _age_label, _print_table
from openminion.base.config import OpenMinionConfig
from openminion.base.config.env import EnvironmentConfig
from openminion.modules.artifact.config import from_base_config
from openminion.modules.artifact.control import ArtifactCtl
from openminion.modules.storage import build_runtime_storage
from openminion.modules.storage.runtime.session_store import (
    SessionRecord,
    build_session_key,
)


def _make_session(
    *,
    session_id: str = "sess-abc",
    agent_id: str = "default",
    channel: str = "cli",
    target: str = "tui",
    status: str = "active",
    name: str = "",
) -> SessionRecord:
    key = build_session_key(agent_id=agent_id, channel=channel, target=target)
    return SessionRecord(
        id=session_id,
        session_key=key,
        channel=channel,
        target=target,
        metadata={"name": name} if name else {},
        created_at="2026-03-22T10:00:00+00:00",
        updated_at="2026-03-22T10:00:00+00:00",
        status=status,
        last_activity_at="2026-03-22T10:00:00+00:00",
        closed_at=None,
        expires_at=None,
    )


def _make_runtime(sessions: list[SessionRecord]) -> MagicMock:
    runtime = MagicMock()
    runtime.sessions.list_sessions.return_value = sessions
    runtime.sessions.count_messages.return_value = 5
    runtime.close.return_value = None
    return runtime


def _real_delete_case(tmp_path, session_id: str):
    data_root = tmp_path / ".openminion"
    config = OpenMinionConfig()
    config.storage.path = str(data_root / "state" / "openminion.db")
    env = EnvironmentConfig(
        values={
            "OPENMINION_HOME": str(tmp_path),
            "OPENMINION_DATA_ROOT": str(data_root),
        }
    )
    manager = SimpleNamespace(
        base_config=config,
        home_root=tmp_path,
        data_root=data_root,
        env=env,
    )
    runtime = build_runtime_storage(
        config.storage.path,
        env=env,
        record_backend=config.storage.record_backend(),
        record_backend_options=config.storage.record_backend_options(),
    )
    runtime.sessions.resolve_session(
        agent_id="agent",
        channel="cli",
        target="tests",
        session_id=session_id,
    )
    runtime.close()
    artifact_config = from_base_config(
        base_config=config,
        home_root=tmp_path,
        data_root=data_root,
    )
    with ArtifactCtl(artifact_config) as ctl:
        ref = ctl.ingest_bytes(b"evidence", original_name="evidence.txt")
        ctl.ref_add("session", session_id, ref.sha256)
    args = SimpleNamespace(
        session_id=session_id,
        yes=True,
        config=None,
        home_root=str(tmp_path),
        data_root=str(data_root),
    )
    return manager, config, env, artifact_config, ref, args


# ── _build_rows unit tests ────────────────────────────────────────────────────


def test_build_rows_returns_all_sessions() -> None:
    sessions = [
        _make_session(session_id=f"sess-{i:03d}", agent_id="default") for i in range(3)
    ]
    runtime = _make_runtime(sessions)
    rows = _build_rows(runtime, agent_filter="", limit=10)
    assert len(rows) == 3


def test_build_rows_agent_filter() -> None:
    sessions = [
        _make_session(session_id="sess-001", agent_id="default"),
        _make_session(session_id="sess-002", agent_id="agent-02"),
        _make_session(session_id="sess-003", agent_id="agent-02"),
    ]
    runtime = _make_runtime(sessions)
    rows = _build_rows(runtime, agent_filter="agent-02", limit=10)
    assert len(rows) == 2
    assert all(r["agent"] == "agent-02" for r in rows)
    runtime.sessions.list_sessions.assert_called_once_with(
        limit=10,
        agent_id="agent-02",
        status=None,
        channel=None,
    )


def test_build_rows_limit_respected() -> None:
    sessions = [_make_session(session_id=f"sess-{i:03d}") for i in range(20)]
    runtime = _make_runtime(sessions)
    rows = _build_rows(runtime, agent_filter="", limit=5)
    assert len(rows) <= 5


def test_build_rows_includes_name_from_metadata() -> None:
    sessions = [_make_session(session_id="sess-named", name="My Work Session")]
    runtime = _make_runtime(sessions)
    rows = _build_rows(runtime, agent_filter="", limit=10)
    assert rows[0]["name"] == "My Work Session"


def test_build_rows_passes_status_and_channel_filters_to_runtime() -> None:
    sessions = [_make_session(session_id="sess-001", agent_id="default")]
    runtime = _make_runtime(sessions)
    rows = _build_rows(
        runtime,
        agent_filter="default",
        status_filter="closed",
        channel_filter="cli",
        limit=3,
    )
    assert len(rows) == 1
    runtime.sessions.list_sessions.assert_called_once_with(
        limit=3,
        agent_id="default",
        status="closed",
        channel="cli",
    )


def test_build_rows_row_fields() -> None:
    sessions = [_make_session()]
    runtime = _make_runtime(sessions)
    rows = _build_rows(runtime, agent_filter="", limit=10)
    assert len(rows) == 1
    row = rows[0]
    assert "id" in row
    assert "name" in row
    assert "agent" in row
    assert "channel" in row
    assert "turns" in row
    assert "age" in row
    assert "status" in row


# ── _age_label tests ──────────────────────────────────────────────────────────


def test_age_label_invalid() -> None:
    assert _age_label("not-a-date") == "—"


# ── _print_table tests ────────────────────────────────────────────────────────


def test_print_table_no_sessions(capsys) -> None:
    _print_table([])
    out = capsys.readouterr().out
    assert "No sessions found" in out


def test_print_table_with_sessions(capsys) -> None:
    rows = [
        {
            "id": "sess-abc",
            "name": "Test",
            "agent": "default",
            "channel": "cli",
            "turns": 3,
            "age": "2h",
            "status": "active",
        }
    ]
    _print_table(rows)
    out = capsys.readouterr().out
    assert "sess-abc" in out
    assert "default" in out
    assert "Test" in out


# ── run_sessions_list integration via mock ────────────────────────────────────


def test_run_sessions_list_json_output(capsys) -> None:
    sessions = [_make_session(name="My Session")]
    runtime = _make_runtime(sessions)
    current = sys.modules.get("openminion.cli.commands.sessions", sessions_command)

    args = SimpleNamespace(
        agent=None,
        status=None,
        channel=None,
        limit=10,
        output_json=True,
        config=None,
        home_root=None,
        data_root=None,
    )

    with patch.object(current, "_load_session_storage", return_value=runtime):
        result = current.run_sessions_list(args)

    assert result == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert isinstance(parsed, list)
    assert len(parsed) == 1
    assert parsed[0]["name"] == "My Session"


def test_run_sessions_list_table_output(capsys) -> None:
    sessions = [_make_session()]
    runtime = _make_runtime(sessions)
    current = sys.modules.get("openminion.cli.commands.sessions", sessions_command)

    args = SimpleNamespace(
        agent=None,
        status=None,
        channel=None,
        limit=10,
        output_json=False,
        config=None,
        home_root=None,
        data_root=None,
    )

    with patch.object(current, "_load_session_storage", return_value=runtime):
        result = current.run_sessions_list(args)

    assert result == 0
    out = capsys.readouterr().out
    assert "ID" in out
    assert "AGENT" in out


def test_run_sessions_list_startup_error(capsys) -> None:
    current = sys.modules.get("openminion.cli.commands.sessions", sessions_command)
    args = SimpleNamespace(
        agent=None,
        status=None,
        channel=None,
        limit=10,
        output_json=False,
        config="/nonexistent.json",
        home_root=None,
        data_root=None,
    )

    with patch.object(
        current,
        "_load_session_storage",
        side_effect=RuntimeError("bad config"),
    ):
        result = current.run_sessions_list(args)

    assert result == 1
    err = capsys.readouterr().err
    assert "startup error" in err


def test_run_sessions_delete_yes_flag(capsys) -> None:
    runtime = MagicMock()
    runtime.sessions.delete_session.return_value = True
    runtime.close.return_value = None
    artifactctl = MagicMock()
    artifactctl.__enter__.return_value = artifactctl
    calls: list[str] = []
    runtime.sessions.delete_session.side_effect = lambda _session_id: (
        calls.append("delete") or True
    )
    artifactctl.ref_remove_owner.side_effect = lambda *_args: calls.append("edges")
    manager = MagicMock()
    current = sys.modules.get("openminion.cli.commands.sessions", sessions_command)
    args = SimpleNamespace(
        session_id="sess-abc",
        yes=True,
        config=None,
        home_root=None,
        data_root=None,
    )

    with (
        patch.object(current, "load_cli_manager_from_args", return_value=manager),
        patch.object(current, "from_base_config", return_value=MagicMock()),
        patch.object(current, "build_runtime_storage", return_value=runtime),
        patch.object(current, "ArtifactCtl", return_value=artifactctl),
    ):
        result = current.run_sessions_delete(args)

    assert result == 0
    runtime.sessions.delete_session.assert_called_once_with("sess-abc")
    artifactctl.ref_remove_owner.assert_called_once_with("session", "sess-abc")
    assert calls == ["delete", "edges"]
    assert "Deleted session sess-abc" in capsys.readouterr().out


def test_run_sessions_delete_prompts_and_can_cancel(capsys) -> None:
    current = sys.modules.get("openminion.cli.commands.sessions", sessions_command)
    args = SimpleNamespace(
        session_id="sess-abc",
        yes=False,
        config=None,
        home_root=None,
        data_root=None,
    )

    with patch("builtins.input", return_value="n"):
        with patch.object(current, "load_cli_manager_from_args") as load_cli_manager:
            result = current.run_sessions_delete(args)

    assert result == 1
    load_cli_manager.assert_not_called()
    assert "Cancelled." in capsys.readouterr().out


def test_run_sessions_delete_missing_session(capsys) -> None:
    runtime = MagicMock()
    runtime.sessions.delete_session.return_value = False
    runtime.close.return_value = None
    artifactctl = MagicMock()
    artifactctl.__enter__.return_value = artifactctl
    manager = MagicMock()
    current = sys.modules.get("openminion.cli.commands.sessions", sessions_command)
    args = SimpleNamespace(
        session_id="missing",
        yes=True,
        config=None,
        home_root=None,
        data_root=None,
    )

    with (
        patch.object(current, "load_cli_manager_from_args", return_value=manager),
        patch.object(current, "from_base_config", return_value=MagicMock()),
        patch.object(current, "build_runtime_storage", return_value=runtime),
        patch.object(current, "ArtifactCtl", return_value=artifactctl),
    ):
        result = current.run_sessions_delete(args)

    assert result == 1
    artifactctl.ref_remove_owner.assert_called_once_with("session", "missing")
    assert "session not found" in capsys.readouterr().err


def test_run_sessions_delete_surfaces_edge_release_failure(capsys) -> None:
    runtime = MagicMock()
    runtime.sessions.delete_session.return_value = True
    artifactctl = MagicMock()
    artifactctl.__enter__.return_value = artifactctl
    artifactctl.ref_remove_owner.side_effect = RuntimeError("edge failure")
    manager = MagicMock()
    args = SimpleNamespace(
        session_id="sess-abc",
        yes=True,
        config=None,
        home_root=None,
        data_root=None,
    )

    with (
        patch.object(
            sessions_command,
            "load_cli_manager_from_args",
            return_value=manager,
        ),
        patch.object(
            sessions_command,
            "from_base_config",
            return_value=MagicMock(),
        ),
        patch.object(
            sessions_command,
            "build_runtime_storage",
            return_value=runtime,
        ),
        patch.object(sessions_command, "ArtifactCtl", return_value=artifactctl),
    ):
        result = sessions_command.run_sessions_delete(args)

    assert result == 1
    runtime.sessions.delete_session.assert_called_once_with("sess-abc")
    assert "edge failure" in capsys.readouterr().err


def test_run_sessions_delete_removes_real_session_and_artifact_edges(
    tmp_path,
    capsys,
) -> None:
    manager, config, env, artifact_config, ref, args = _real_delete_case(
        tmp_path,
        "sess-real",
    )
    with patch.object(
        sessions_command,
        "load_cli_manager_from_args",
        return_value=manager,
    ):
        result = sessions_command.run_sessions_delete(args)

    assert result == 0
    assert "Deleted session sess-real" in capsys.readouterr().out
    reopened = build_runtime_storage(
        config.storage.path,
        env=env,
        record_backend=config.storage.record_backend(),
        record_backend_options=config.storage.record_backend_options(),
    )
    try:
        assert reopened.sessions.get_session("sess-real") is None
    finally:
        reopened.close()
    with ArtifactCtl(artifact_config) as ctl:
        assert ref.sha256 not in ctl.index.active_reference_shas()


def test_run_sessions_delete_retry_clears_stale_edge_after_release_failure(
    tmp_path,
    capsys,
) -> None:
    manager, _config, _env, artifact_config, ref, args = _real_delete_case(
        tmp_path,
        "sess-retry",
    )

    class FailingArtifactCtl:
        def __init__(self, _config) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def revoke_session_images(self, _session_id) -> None:
            pass

        def ref_remove_owner(self, _owner_type, _owner_id) -> None:
            raise RuntimeError("edge failure")

    with (
        patch.object(
            sessions_command,
            "load_cli_manager_from_args",
            return_value=manager,
        ),
        patch.object(sessions_command, "ArtifactCtl", FailingArtifactCtl),
    ):
        first = sessions_command.run_sessions_delete(args)

    assert first == 1
    with ArtifactCtl(artifact_config) as ctl:
        assert ref.sha256 in ctl.index.active_reference_shas()

    with patch.object(
        sessions_command,
        "load_cli_manager_from_args",
        return_value=manager,
    ):
        second = sessions_command.run_sessions_delete(args)

    assert second == 1
    assert "session not found" in capsys.readouterr().err
    with ArtifactCtl(artifact_config) as ctl:
        assert ref.sha256 not in ctl.index.active_reference_shas()


def test_run_sessions_show_reports_context(capsys) -> None:
    runtime = _make_runtime([])
    runtime.sessions.get_session.return_value = _make_session()
    runtime.sessions.get_session_context.return_value = SimpleNamespace(
        pinned_context="pin",
        summary_short="fixed SSH setup",
        rolling_summary="long summary",
        compacted_message_count=8,
        version=2,
        updated_at="2026-03-22T10:00:00+00:00",
    )
    args = SimpleNamespace(session_id="sess-abc", output_json=True)

    with (
        patch.object(
            sessions_command,
            "_load_session_storage",
            return_value=runtime,
        ),
        patch.object(
            sessions_command,
            "_session_turn_usage_display",
            return_value="input_output",
        ),
    ):
        result = sessions_command.run_sessions_show(args)

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "active"
    assert payload["context"]["summary_short"] == "fixed SSH setup"
    assert payload["context"]["compacted_message_count"] == 8
    assert payload["turn_usage_display"] == "input_output"


def test_session_lifecycle_commands_use_existing_store(capsys) -> None:
    runtime = _make_runtime([])
    closed = _make_session(status="closed")
    active = _make_session(status="active")
    runtime.sessions.set_session_status.side_effect = [closed, active]
    runtime.sessions.expire_session.return_value = closed
    commands = (
        SimpleNamespace(
            session_id="sess-abc",
            lifecycle_action="close",
            status="closed",
            reason="done",
        ),
        SimpleNamespace(
            session_id="sess-abc",
            lifecycle_action="set-status",
            status="active",
            reason="resume",
        ),
        SimpleNamespace(
            session_id="sess-abc",
            lifecycle_action="expire",
            at="",
            reason="old",
        ),
    )

    with patch.object(
        sessions_command,
        "_load_session_storage",
        return_value=runtime,
    ):
        for args in commands:
            assert sessions_command.run_sessions_update(args) == 0

    assert [
        item.kwargs for item in runtime.sessions.set_session_status.call_args_list
    ] == [
        {"session_id": "sess-abc", "status": "closed", "reason": "done"},
        {"session_id": "sess-abc", "status": "active", "reason": "resume"},
    ]
    runtime.sessions.expire_session.assert_called_once_with(
        session_id="sess-abc", expires_at=None, reason="old"
    )
    assert capsys.readouterr().out.count("Session sess-abc is now") == 3


def test_session_expire_cli_rejects_invalid_at_and_preserves_state(
    tmp_path, capsys
) -> None:
    db_path = tmp_path / "runtime.db"
    runtime = build_runtime_storage(str(db_path))
    try:
        session = runtime.sessions.resolve_session(
            agent_id="agent", channel="cli", target="expire-invalid"
        )
    finally:
        runtime.close()

    args = SimpleNamespace(
        session_id=session.id,
        lifecycle_action="expire",
        at="not-a-date",
        reason="ttl",
    )
    with patch.object(
        sessions_command,
        "_load_session_storage",
        side_effect=lambda _args: build_runtime_storage(str(db_path)),
    ):
        assert sessions_command.run_sessions_update(args) == 1
    assert "Invalid expires_at" in capsys.readouterr().err

    inspected = build_runtime_storage(str(db_path))
    try:
        current = inspected.sessions.get_session(session.id)
        assert current is not None
        assert current.status == "active"
        assert current.expires_at is None
        assert current.closed_at is None
    finally:
        inspected.close()

    args.at = "2026-03-17T00:00:00Z"
    with patch.object(
        sessions_command,
        "_load_session_storage",
        side_effect=lambda _args: build_runtime_storage(str(db_path)),
    ):
        assert sessions_command.run_sessions_update(args) == 0
    assert f"Session {session.id} is now closed." in capsys.readouterr().out

    inspected = build_runtime_storage(str(db_path))
    try:
        closed = inspected.sessions.get_session(session.id)
        assert closed is not None
        assert closed.status == "closed"
        assert closed.expires_at == "2026-03-17T00:00:00Z"
    finally:
        inspected.close()


def test_session_cli_share_retention_and_branch_commands(tmp_path, capsys) -> None:
    from openminion.modules.session.cli import main

    db = tmp_path / "sessions.db"
    assert (
        main(
            [
                "create-session",
                "--db",
                str(db),
                "--session-id",
                "cli-src",
                "--title",
                "source",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "create-session",
                "--db",
                str(db),
                "--session-id",
                "cli-target",
                "--title",
                "target",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "update-summary",
                "--db",
                str(db),
                "--session-id",
                "cli-src",
                "--summary-short",
                "summary",
                "--based-on-seq",
                "1",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "share-create",
                "--db",
                str(db),
                "--session-id",
                "cli-src",
                "--ttl-seconds",
                "60",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert '"token_return_policy": "returned_once_at_creation"' in output

    assert main(["share-list", "--db", str(db), "--session-id", "cli-src"]) == 0
    output = capsys.readouterr().out
    assert '"token"' not in output
    assert '"token_hint"' in output

    assert (
        main(
            [
                "branch-carry-forward",
                "--db",
                str(db),
                "--source-session-id",
                "cli-src",
                "--target-parent-session-id",
                "cli-target",
                "--fields-json",
                '["summary"]',
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert '"schema_version": "session_branch_carry_forward.v1"' in output

    assert (
        main(
            [
                "retention-dry-run",
                "--db",
                str(db),
                "--inactivity-ttl-seconds",
                "999999999",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert '"schema_version": "session_retention_plan.v1"' in output
