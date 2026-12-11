from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openminion.cli.commands.agent.delegation import (
    AgentDelegateRequest,
    request_from_slash_args,
    run_agent_delegate_request,
)
from openminion.cli.commands.agent.control import (
    agent_delegate,
    agent_ls,
    agent_status,
    run_agent_operator,
)
from openminion.cli.parser.base import build_parser
from openminion.modules.tool.runtime.delegation import A2ADelegateResult


class _DelegateSeam:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def delegate(
        self,
        *,
        agent_id,
        instruction,
        timeout_seconds,
        mode="sync",
        permission_mode="ask",
        workspace_root="",
        cwd="",
    ) -> A2ADelegateResult:
        self.calls.append(
            (
                "delegate",
                {
                    "agent_id": agent_id,
                    "instruction": instruction,
                    "timeout_seconds": timeout_seconds,
                    "mode": mode,
                    "permission_mode": permission_mode,
                    "workspace_root": workspace_root,
                    "cwd": cwd,
                },
            )
        )
        return A2ADelegateResult(
            ok=True,
            status="running" if mode == "async" else "success",
            content="delegated ok",
            target_agent_id=agent_id,
            trace_id="trace-1",
            task_id="task-1" if mode == "async" else "",
        )

    def status(self, *, task_id) -> A2ADelegateResult:
        self.calls.append(("status", {"task_id": task_id}))
        return A2ADelegateResult(
            ok=True,
            status="running",
            content="still running",
            task_id=task_id,
        )

    def list_recent(self, *, limit) -> A2ADelegateResult:
        self.calls.append(("list", {"limit": limit}))
        return A2ADelegateResult(
            ok=True,
            status="success",
            content="1 recent delegation(s).",
            outputs={
                "jobs": [
                    {
                        "task_id": "task-1",
                        "trace_id": "trace-1",
                        "agent_id": "worker",
                        "state": "RUNNING",
                    }
                ]
            },
        )

    def resume(self, *, task_id) -> A2ADelegateResult:
        self.calls.append(("resume", {"task_id": task_id}))
        return A2ADelegateResult(
            ok=True,
            status="success",
            content="final result",
            task_id=task_id,
        )

    def cancel(self, *, task_id) -> A2ADelegateResult:
        self.calls.append(("cancel", {"task_id": task_id}))
        return A2ADelegateResult(
            ok=True,
            status="canceled",
            content="cancelled",
            task_id=task_id,
        )


def test_agent_ls_json_output(capsys) -> None:
    registry = SimpleNamespace(
        list_agents=lambda: [
            SimpleNamespace(agent_id="agent-1", display_name="Agent One"),
            SimpleNamespace(agent_id="agent-2", display_name="Agent Two"),
        ],
        list_heartbeats=lambda: [
            SimpleNamespace(
                agent_id="agent-1",
                status="running",
                pid=111,
                host="127.0.0.1",
                port=8001,
            )
        ],
        is_agent_stale=lambda agent_id: agent_id == "agent-2",
    )

    code = agent_ls(registry, as_json=True)

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == [
        {
            "agent_id": "agent-1",
            "display_name": "Agent One",
            "configured": False,
            "registry_present": True,
            "hot": True,
            "heartbeat_active": True,
            "available": True,
            "running": True,
            "stopped": False,
            "unknown": False,
            "state": "running",
            "host": "127.0.0.1",
            "pid": 111,
            "port": 8001,
            "status": "running",
        },
        {
            "agent_id": "agent-2",
            "display_name": "Agent Two",
            "configured": False,
            "registry_present": True,
            "hot": False,
            "heartbeat_active": False,
            "available": True,
            "running": False,
            "stopped": True,
            "unknown": False,
            "state": "stopped",
            "host": "",
            "pid": 0,
            "port": 0,
            "status": "stopped",
        },
    ]


def test_agent_status_json_output(capsys) -> None:
    heartbeat = SimpleNamespace(
        status="running",
        pid=222,
        host="127.0.0.1",
        port=9001,
        active_run_id="run-1",
        started_at="2026-06-03T00:00:00",
        last_heartbeat_at="2026-06-03T00:01:00",
    )
    registry = SimpleNamespace(
        get_agent=lambda _agent_id: SimpleNamespace(display_name="Agent One"),
        get_heartbeat=lambda _agent_id: heartbeat,
        is_agent_stale=lambda _agent_id: False,
    )

    code = agent_status(registry, "agent-1", as_json=True)

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "agent_id": "agent-1",
        "display_name": "Agent One",
        "heartbeat": {
            "active_run_id": "run-1",
            "host": "127.0.0.1",
            "last_heartbeat_at": "2026-06-03T00:01:00",
            "pid": 222,
            "port": 9001,
            "started_at": "2026-06-03T00:00:00",
        },
        "registered": True,
        "status": "running",
    }


def test_agent_delegate_sync_json_uses_delegate_seam(capsys) -> None:
    seam = _DelegateSeam()
    expected_workspace = str(Path(".").resolve())

    code = agent_delegate(
        config=SimpleNamespace(),
        home_root="/tmp/home",
        parent_agent_id="parent",
        request=AgentDelegateRequest(
            mode="sync",
            target_agent_id="worker",
            instruction="summarize docs",
            timeout_seconds=42,
        ),
        as_json=True,
        delegate_api=seam,
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["agent_id"] == "worker"
    assert payload["mode"] == "sync"
    assert payload["status"] == "success"
    assert "child_permission_mode" not in payload
    assert seam.calls == [
        (
            "delegate",
            {
                "agent_id": "worker",
                "instruction": "summarize docs",
                "timeout_seconds": 42,
                "mode": "sync",
                "permission_mode": "ask",
                "workspace_root": expected_workspace,
                "cwd": expected_workspace,
            },
        )
    ]


def test_agent_delegate_async_text_surfaces_task_handle(capsys) -> None:
    seam = _DelegateSeam()

    code = agent_delegate(
        config=SimpleNamespace(),
        home_root="/tmp/home",
        parent_agent_id="parent",
        request=AgentDelegateRequest(
            mode="async",
            target_agent_id="worker",
            instruction="run long research",
        ),
        as_json=False,
        delegate_api=seam,
    )

    body = capsys.readouterr().out
    assert code == 0
    assert "status    running" in body
    assert "task      task-1" in body
    assert "child permissions" not in body


def test_agent_delegate_lifecycle_modes_use_task_id(capsys) -> None:
    seam = _DelegateSeam()
    modes = ("status", "resume", "result", "cancel")
    payloads: list[dict[str, object]] = []

    for mode in modes:
        code = agent_delegate(
            config=SimpleNamespace(),
            home_root="/tmp/home",
            parent_agent_id="parent",
            request=AgentDelegateRequest(mode=mode, task_id="task-1"),
            as_json=True,
            delegate_api=seam,
        )
        assert code == 0
        payloads.append(json.loads(capsys.readouterr().out))

    assert [payload["status"] for payload in payloads] == [
        "running",
        "success",
        "running",
        "canceled",
    ]
    assert [name for name, _payload in seam.calls] == [
        "status",
        "resume",
        "status",
        "cancel",
    ]


def test_agent_delegate_list_and_focus_parser_use_bounded_limit(capsys) -> None:
    seam = _DelegateSeam()

    code = agent_delegate(
        config=SimpleNamespace(),
        home_root="/tmp/home",
        parent_agent_id="parent",
        request=AgentDelegateRequest(mode="list", limit=7),
        as_json=False,
        delegate_api=seam,
    )
    parsed = request_from_slash_args("list 7")

    assert code == 0
    assert "task-1  RUNNING  worker  trace=trace-1" in capsys.readouterr().out
    assert seam.calls == [("list", {"limit": 7})]
    assert parsed.mode == "list"
    assert parsed.limit == 7


def test_focus_delegate_accept_parses_artifact_json() -> None:
    request = request_from_slash_args(
        'accept \'{"subtask_id": "child-1", "artifact": {"status": "stored"}}\''
    )

    assert request.mode == "accept"
    assert request.child_artifact == {
        "subtask_id": "child-1",
        "artifact": {"status": "stored"},
    }


def test_focus_delegate_review_parses_typed_request() -> None:
    request = request_from_slash_args(
        "review "
        '\'{"reviewer_agent_id":"reviewer",'
        '"instruction":"Review the child patch.",'
        '"review_criteria":["No blocking findings."],'
        '"repository_instructions":"Follow AGENTS.md.",'
        '"child_artifact":{"record_alias":"artifact-1"}}\''
    )

    assert request.mode == "review"
    assert request.target_agent_id == "reviewer"
    assert request.instruction == "Review the child patch."
    assert request.review_criteria == ("No blocking findings.",)
    assert request.repository_instructions == "Follow AGENTS.md."
    assert request.child_artifact == {"record_alias": "artifact-1"}


def test_focus_delegate_parses_readonly_child_permission() -> None:
    request = request_from_slash_args(
        "async --child-permission-mode readonly "
        "bogr-readonly-researcher find candidate contracts"
    )

    assert request.mode == "async"
    assert request.target_agent_id == "bogr-readonly-researcher"
    assert request.instruction == "find candidate contracts"
    assert request.child_permission_mode == "readonly"


@pytest.mark.parametrize(
    "scope", [[], ["--parent-agent-id", "selected", "--session-id", "conversation-1"]]
)
def test_visible_agent_delegate_command_uses_operator_seam(
    capsys, monkeypatch, scope
) -> None:
    import openminion.cli.commands.agent.control as agents_mod

    seen: dict[str, object] = {}
    config = SimpleNamespace(
        storage=SimpleNamespace(path="/tmp/openminion-test-storage"),
        runtime=SimpleNamespace(env={}),
    )

    def _fake_delegate_request(**kwargs):
        seen.update(kwargs)
        request = kwargs["request"]
        return {
            "ok": True,
            "mode": request.mode,
            "status": "success",
            "agent_id": request.target_agent_id,
            "content": "delegated from visible agent command",
            "trace_id": "trace-visible",
        }

    monkeypatch.setattr(agents_mod, "load_cli_config", lambda _path: config)
    monkeypatch.setattr(
        agents_mod,
        "resolve_cli_roots",
        lambda: SimpleNamespace(home_root="/tmp/openminion-home"),
    )
    monkeypatch.setattr(
        agents_mod,
        "AgentRegistryStore",
        lambda _path: SimpleNamespace(),
    )
    monkeypatch.setattr(agents_mod, "_default_agent_id", lambda _config: "parent")
    monkeypatch.setattr(
        agents_mod, "run_agent_delegate_request", _fake_delegate_request
    )

    args = build_parser().parse_args(
        [
            "agent",
            "delegate",
            "--target-agent-id",
            "worker",
            "--instruction",
            "do work",
            "--child-permission-mode",
            "readonly",
            "--json",
            *scope,
        ]
    )
    code = args.handler(args)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True
    assert payload["agent_id"] == "worker"
    assert payload["content"] == "delegated from visible agent command"
    request = seen["request"]
    assert request.target_agent_id == "worker"
    assert request.instruction == "do work"
    assert request.child_permission_mode == "readonly"
    assert seen["parent_agent_id"] == ("selected" if scope else "parent")
    assert seen["session_id"] == ("conversation-1" if scope else "")
    assert seen["home_root"] == "/tmp/openminion-home"


def test_agent_list_alias_dispatches_to_agent_ls(capsys, monkeypatch) -> None:
    import openminion.cli.commands.agent.control as agents_mod

    registry = SimpleNamespace(
        list_agents=lambda: [SimpleNamespace(agent_id="agent-1", display_name="Agent")],
        list_heartbeats=lambda: [],
        is_agent_stale=lambda _agent_id: False,
    )
    monkeypatch.setattr(
        agents_mod,
        "load_cli_config",
        lambda _path: SimpleNamespace(
            storage=SimpleNamespace(path="/tmp/openminion-test-storage"),
            runtime=SimpleNamespace(env={}),
        ),
    )
    monkeypatch.setattr(
        agents_mod,
        "resolve_cli_roots",
        lambda: SimpleNamespace(home_root="/tmp/openminion-home"),
    )
    monkeypatch.setattr(agents_mod, "AgentRegistryStore", lambda _path: registry)

    args = build_parser().parse_args(["agent", "list", "--json"])
    code = run_agent_operator(args)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload[0]["agent_id"] == "agent-1"


def test_agent_delegate_unavailable_seam_returns_failure(capsys, monkeypatch) -> None:
    import openminion.cli.commands.agent.delegation as delegation_mod

    monkeypatch.setattr(delegation_mod, "build_a2a_delegate_api", lambda **_: None)

    code = agent_delegate(
        config=SimpleNamespace(runtime=SimpleNamespace(env={})),
        home_root="/tmp/home",
        parent_agent_id="parent",
        request=AgentDelegateRequest(
            mode="sync",
            target_agent_id="worker",
            instruction="do work",
        ),
        as_json=True,
        delegate_api=None,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["ok"] is False
    assert payload["error"]["code"] == "DEPENDENCY_MISSING"


def test_delegate_request_threads_runtime_resolver_to_a2a_builder(monkeypatch) -> None:
    import openminion.cli.commands.agent.delegation as delegation_mod

    seam = _DelegateSeam()
    seen: dict[str, object] = {}
    runtime = object()
    approval_callback = object()

    def _fake_builder(**kwargs):
        seen.update(kwargs)
        return seam

    monkeypatch.setattr(delegation_mod, "build_a2a_delegate_api", _fake_builder)

    payload = run_agent_delegate_request(
        config=SimpleNamespace(runtime=SimpleNamespace(env={})),
        home_root="/tmp/home",
        parent_agent_id="parent",
        request=AgentDelegateRequest(
            mode="sync",
            target_agent_id="worker",
            instruction="do work",
        ),
        runtime_resolver=lambda: runtime,
        approval_callback=approval_callback,
    )

    assert payload["ok"] is True
    assert seen["runtime_resolver"]() is runtime
    assert seen["approval_callback"] is approval_callback


@pytest.mark.parametrize(
    "action", ["list", "status", "result", "inspect", "resume", "cancel"]
)
def test_delegation_lifecycle_accepts_explicit_scope(action):
    args = build_parser().parse_args(
        [
            "agent",
            f"delegate-{action}",
            *([] if action == "list" else ["--task-id", "task-1"]),
            "--parent-agent-id",
            "selected",
            "--session-id",
            "conversation-1",
            "--json",
        ]
    )
    assert args.parent_agent_id == "selected"
    assert args.session_id == "conversation-1"


def test_delegation_preserves_parent_position_session_flag():
    args = build_parser().parse_args(
        [
            "agent",
            "--session-id",
            "conversation-1",
            "delegate-list",
            "--parent-agent-id",
            "selected",
            "--json",
        ]
    )
    assert args.session_id == "conversation-1"
    assert args.parent_agent_id == "selected"


def _run_agent_cli(monkeypatch, db: Path, argv: list[str]) -> int:
    import openminion.cli.commands.agent.control as agents_mod

    monkeypatch.setattr(
        agents_mod,
        "load_cli_config",
        lambda _path: SimpleNamespace(
            storage=SimpleNamespace(path=str(db)),
            runtime=SimpleNamespace(env={}),
        ),
    )
    monkeypatch.setattr(
        agents_mod,
        "resolve_cli_roots",
        lambda: SimpleNamespace(home_root=str(db.parent)),
    )
    return run_agent_operator(build_parser().parse_args(["agent", *argv]))


def _ledger(db: Path) -> list[int]:
    import sqlite3

    with sqlite3.connect(db) as conn:
        return [
            row[0]
            for row in conn.execute("SELECT version FROM migrations ORDER BY version")
        ]


def test_agent_ls_on_fresh_config_is_empty_and_creates_nothing(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    db = tmp_path / "state" / "openminion.db"

    code = _run_agent_cli(monkeypatch, db, ["list", "--json"])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == []
    assert not db.exists()


def test_agent_inspect_on_fresh_config_matches_an_empty_registry(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    from openminion.modules.storage.runtime.migrations import migrate_database

    fresh = tmp_path / "fresh" / "openminion.db"
    fresh_code = _run_agent_cli(monkeypatch, fresh, ["inspect", "--agent-id", "ghost"])
    fresh_out = capsys.readouterr().out

    empty = tmp_path / "empty" / "openminion.db"
    empty.parent.mkdir()
    migrate_database(empty)
    empty_code = _run_agent_cli(monkeypatch, empty, ["inspect", "--agent-id", "ghost"])
    empty_out = capsys.readouterr().out

    assert (fresh_code, fresh_out) == (empty_code, empty_out)
    assert not fresh.exists()


def test_agent_ls_never_migrates_an_existing_database(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import sqlite3

    from openminion.modules.storage.runtime.migrations import (
        DEFAULT_MIGRATIONS,
        MigrationError,
        migrate_database,
        run_migrations,
    )
    from openminion.modules.storage.runtime.registry_store import AgentRegistryStore

    db = tmp_path / "openminion.db"
    with sqlite3.connect(db) as conn:
        run_migrations(conn, [m for m in DEFAULT_MIGRATIONS if m.version <= 14])
    AgentRegistryStore(str(db)).upsert_agent(agent_id="agent-1", display_name="Agent")
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO sessions (id, session_key, channel, target, metadata_json) "
            "VALUES ('s1', 'k1', 'cli', 't', 'not json')"
        )
    before = _ledger(db)

    code = _run_agent_cli(monkeypatch, db, ["list", "--json"])

    assert code == 0
    assert [row["agent_id"] for row in json.loads(capsys.readouterr().out)] == [
        "agent-1"
    ]
    assert _ledger(db) == before
    # Control: the runtime owner's migration does fail on this database.
    with pytest.raises(MigrationError):
        migrate_database(db)


def test_agent_spawn_on_fresh_config_asks_for_the_daemon(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    db = tmp_path / "state" / "openminion.db"

    code = _run_agent_cli(monkeypatch, db, ["spawn", "--agent-id", "agent-1"])

    assert code == 1
    assert "start the daemon first: openminion daemon start" in capsys.readouterr().out
    assert not db.exists()


def test_agent_spawn_after_runtime_migration_registers_the_agent(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    from openminion.modules.storage.runtime.migrations import migrate_database
    from openminion.modules.storage.runtime.registry_store import AgentRegistryStore

    db = tmp_path / "openminion.db"
    migrate_database(db)
    before = _ledger(db)

    code = _run_agent_cli(monkeypatch, db, ["spawn", "--agent-id", "agent-1"])

    assert code == 0
    agent = AgentRegistryStore(str(db)).get_agent("agent-1")
    assert agent is not None and agent.status == "starting"
    assert _ledger(db) == before
