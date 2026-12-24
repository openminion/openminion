from __future__ import annotations

from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

import openminion.cli.commands.tasks as tasks_command
import pytest

from openminion.base.config import ToolSelectionConfig
from openminion.cli.commands.tasks import run_tasks
from openminion.modules.session.storage.repository import create_sqlite_cron_repository
from openminion.modules.task import InMemoryTaskCtl, TaskCreateInput, TaskManager
from openminion.modules.tool.registry import ToolRegistry
from openminion.tools.task.plugin import register as register_task_tools


def test_tasks_cli_lists_task_as_json(capsys) -> None:
    ctl = InMemoryTaskCtl()
    ctl.create_task(TaskCreateInput(task_id="t1", title="CLI task"))
    args = Namespace(
        tasks_command="list",
        agent_id="agent",
        session="s1",
        limit=10,
        json=True,
    )

    exit_code = run_tasks(args, SimpleNamespace(task_ctl=ctl))

    out = capsys.readouterr().out
    assert exit_code == 0
    assert '"id": "t1"' in out
    assert '"title": "CLI task"' in out


def test_tasks_cli_shows_missing_task_as_failure(capsys) -> None:
    args = Namespace(
        tasks_command="show",
        task_id="missing",
        agent_id="agent",
        session="s1",
        limit=10,
        json=False,
    )

    exit_code = run_tasks(args, SimpleNamespace(task_ctl=InMemoryTaskCtl()))

    out = capsys.readouterr().out
    assert exit_code == 1
    assert "task not found" in out.lower()


def test_tasks_cli_shows_live_scheduler_readiness_for_scheduled_task(
    tmp_path,
    capsys,
) -> None:
    manager = TaskManager.from_cron_repository(
        create_sqlite_cron_repository(db_path=tmp_path / "tasks.db")
    )
    record = manager.schedule_task(
        name="scheduled",
        schedule={"kind": "every", "every_ms": 60_000},
        payload={"kind": "agentTurn", "message": "work"},
        agent_id="agent",
    )
    repository = getattr(manager, "_cron_repository")
    run_id = repository.trigger_cron_run(record.cron_job_id)
    repository.finish_cron_run(
        run_id,
        state="finished",
        summary="done",
        output={"delivery": {"state": "succeeded"}},
        isolated_session_id="result-session",
    )
    repository.mark_cron_delivery_target(run_id, target="session:origin")
    args = Namespace(
        tasks_command="show",
        task_id=record.task_id,
        agent_id="agent",
        session="s1",
        limit=10,
        json=False,
    )
    app = SimpleNamespace(
        task_manager=manager,
        scheduler_readiness=lambda: {
            "state": "ready",
            "hosted_by": "daemon",
            "reason": None,
        },
    )

    assert run_tasks(args, app) == 0
    detail = capsys.readouterr().out
    assert "scheduler: ready" in detail
    assert "result_session: result-session" in detail
    assert "delivery: succeeded" in detail
    assert "delivery_targets: session:origin" in detail

    args.tasks_command = "list"
    control = manager.scheduler_control_status()
    manager.pause_scheduler(
        reason="Provider maintenance",
        expected_updated_at=control["updated_at"],
        actor="operator",
    )
    assert run_tasks(args, app) == 0
    inventory = capsys.readouterr().out
    assert "scheduler: paused (daemon: ready)" in inventory
    assert "scheduler_reason: Provider maintenance" in inventory

    args.tasks_command = "show"
    assert run_tasks(args, app) == 0
    detail = capsys.readouterr().out
    assert "scheduler: paused (daemon: ready)" in detail
    assert "scheduler_reason: Provider maintenance" in detail


def test_tasks_cli_controls_lifecycle_task_through_registered_tool(
    tmp_path,
    capsys,
) -> None:
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "lifecycle.db")
    manager.create_task(
        session_id="session-1",
        mode_name="research",
        goal="finish the report",
        agent_id="agent-1",
        task_id="lifecycle-task",
    )
    registry = ToolRegistry()
    register_task_tools(registry)
    app = SimpleNamespace(
        config=SimpleNamespace(
            agents={"agent-1": object()},
            default_agent="agent-1",
            runtime=SimpleNamespace(
                env={}, tools=None, tool_selection=ToolSelectionConfig()
            ),
        ),
        tools=registry,
        task_manager=manager,
        scheduler_readiness=lambda: {"state": "ready"},
    )

    for command, expected_state in (
        ("pause", "paused"),
        ("resume", "active"),
        ("cancel", "cancelled"),
    ):
        args = Namespace(
            tasks_command=command,
            task_id="lifecycle-task",
            agent_id="agent-1",
            session="session-1",
            limit=10,
            json=True,
            confirm=False,
        )
        assert run_tasks(args, app) == 0
        assert manager.get_task("lifecycle-task").state.value == expected_state
        capsys.readouterr()


def test_tasks_show_parser_accepts_run_limit_and_rejects_invalid_value() -> None:
    parser = ArgumentParser()
    tasks_command.register(parser.add_subparsers(dest="command"))

    args = parser.parse_args(["tasks", "show", "task-1", "--runs-limit", "8"])

    assert args.runs_limit == 8
    with pytest.raises(SystemExit):
        parser.parse_args(["tasks", "show", "task-1", "--runs-limit", "invalid"])

    compatibility_args = parser.parse_args(["tasks", "show", "task-1", "--limit", "20"])
    assert compatibility_args.limit == 20
    assert compatibility_args.runs_limit is None


def test_tasks_cli_show_renders_requested_recent_runs(tmp_path, capsys) -> None:
    manager = TaskManager.from_cron_repository(
        create_sqlite_cron_repository(db_path=tmp_path / "runs.db")
    )
    record = manager.schedule_task(
        name="recent-runs",
        schedule={"kind": "every", "every_ms": 60_000},
        payload={"kind": "agentTurn", "message": "check"},
        agent_id="agent",
    )
    repository = getattr(manager, "_cron_repository")
    for index in range(8):
        run_id = repository.trigger_cron_run(record.cron_job_id)
        repository.finish_cron_run(run_id, state="finished", summary=f"run-{index}")
    args = Namespace(
        tasks_command="show",
        task_id=record.task_id,
        agent_id="agent",
        session="s1",
        limit=10,
        runs_limit=8,
        json=False,
    )

    assert run_tasks(args, SimpleNamespace(task_manager=manager)) == 0

    output = capsys.readouterr().out
    assert len([line for line in output.splitlines() if line.startswith("- ")]) == 8

    args.runs_limit = None
    args.limit = 7
    assert run_tasks(args, SimpleNamespace(task_manager=manager)) == 0
    compatibility_output = capsys.readouterr().out
    assert (
        len(
            [
                line
                for line in compatibility_output.splitlines()
                if line.startswith("- ")
            ]
        )
        == 7
    )


def test_tasks_cli_uses_configured_default_agent(capsys) -> None:
    ctl = InMemoryTaskCtl()
    seen: dict[str, str] = {}
    get_digest = ctl.get_digest

    def capture_digest(*, agent_id: str, session_id: str, limit: int = 5):
        seen["agent_id"] = agent_id
        return get_digest(agent_id=agent_id, session_id=session_id, limit=limit)

    ctl.get_digest = capture_digest  # type: ignore[method-assign]
    args = Namespace(
        tasks_command="list",
        agent_id="",
        session="s1",
        limit=10,
        json=True,
    )
    config = SimpleNamespace(
        agents={"agent-default": object()},
        default_agent="agent-default",
    )

    assert run_tasks(args, SimpleNamespace(task_ctl=ctl, config=config)) == 0
    assert seen["agent_id"] == "agent-default"
    capsys.readouterr()


def test_tasks_cli_list_always_shows_scheduler_readiness(capsys) -> None:
    args = Namespace(
        tasks_command="list",
        agent_id="agent",
        session="s1",
        limit=10,
        json=False,
    )
    app = SimpleNamespace(
        task_ctl=InMemoryTaskCtl(),
        scheduler_readiness=lambda: {
            "state": "unreachable",
            "check_command": "openminion status",
        },
    )

    assert run_tasks(args, app) == 0
    output = capsys.readouterr().out
    assert "No tasks found." in output
    assert "scheduler: unreachable" in output
    assert "scheduler_check: openminion status" in output


def test_tasks_cli_reports_inventory_backend_failure(capsys) -> None:
    class BrokenRepository:
        def list(self, **kwargs):
            del kwargs
            raise RuntimeError("database unavailable")

    class BrokenManager:
        lifecycle_repository = BrokenRepository()

        def get_task(self, task_id: str):
            del task_id
            return None

    args = Namespace(
        tasks_command="list",
        agent_id="agent",
        session="s1",
        limit=10,
        json=True,
    )
    app = SimpleNamespace(
        task_manager=BrokenManager(),
        scheduler_readiness=lambda: {"state": "unknown"},
    )

    assert run_tasks(args, app) == 1
    assert "TASK_INVENTORY_UNAVAILABLE" in capsys.readouterr().out


def test_tasks_cli_run_now_dispatches_registered_tool(monkeypatch, capsys) -> None:
    captured = {}

    def execute(_app, _args, *, tool_name, payload):
        captured.update(tool_name=tool_name, payload=payload)
        return {"ok": True, "error": "", "data": {"run_id": "run-1"}}

    monkeypatch.setattr(tasks_command, "_execute_task_tool", execute)
    args = Namespace(
        tasks_command="run-now",
        task_id="task-1",
        agent_id="agent",
        session="s1",
        limit=10,
        json=True,
    )

    assert run_tasks(args, SimpleNamespace(task_ctl=InMemoryTaskCtl())) == 0
    assert captured == {
        "tool_name": "task.run_now",
        "payload": {"task_id": "task-1"},
    }
    assert '"run_id": "run-1"' in capsys.readouterr().out


def test_tasks_cli_pause_dispatches_registered_tool(monkeypatch, capsys) -> None:
    captured = {}

    def execute(_app, _args, *, tool_name, payload):
        captured.update(tool_name=tool_name, payload=payload)
        return {
            "ok": True,
            "error": "",
            "data": {"task_id": "task-1", "paused": True},
        }

    monkeypatch.setattr(tasks_command, "_execute_task_tool", execute)
    args = Namespace(
        tasks_command="pause",
        task_id="task-1",
        agent_id="agent",
        session="s1",
        limit=10,
        json=True,
    )

    ctl = InMemoryTaskCtl()
    ctl.create_task(TaskCreateInput(task_id="task-1", title="Task 1"))

    assert run_tasks(args, SimpleNamespace(task_ctl=ctl)) == 0
    assert captured == {
        "tool_name": "task.pause",
        "payload": {"task_id": "task-1"},
    }
    assert '"paused": true' in capsys.readouterr().out


def test_tasks_cli_scheduler_pause_dispatches_revision(monkeypatch, capsys) -> None:
    captured = {}

    def execute(_app, args, *, tool_name, payload):
        captured.update(
            tool_name=tool_name,
            payload=payload,
            confirm=bool(getattr(args, "confirm", False)),
        )
        return {
            "ok": True,
            "error": "",
            "data": {"scheduler_control": {"paused": True, "updated_at": "r2"}},
        }

    monkeypatch.setattr(tasks_command, "_execute_task_tool", execute)
    args = Namespace(
        tasks_command="scheduler-pause",
        reason="maintenance",
        expected_updated_at="r1",
        confirm=True,
        agent_id="agent",
        session="s1",
        limit=10,
        json=True,
    )

    assert run_tasks(args, SimpleNamespace(task_ctl=InMemoryTaskCtl())) == 0
    assert captured == {
        "tool_name": "task.scheduler_pause",
        "payload": {"reason": "maintenance", "expected_updated_at": "r1"},
        "confirm": True,
    }
    capsys.readouterr()


def test_tasks_cli_dangerous_controls_use_canonical_confirmation(
    monkeypatch,
) -> None:
    contexts = []

    class Tools:
        def execute_calls(self, _calls, *, context):
            contexts.append(context)
            result = SimpleNamespace(
                ok=False,
                error="Approval required",
                data={"error_code": "CONFIRM_REQUIRED"},
            )
            return SimpleNamespace(results=[result])

    monkeypatch.setattr(
        "openminion.cli.commands.task_tools.ToolSelectionService",
        lambda *_args: SimpleNamespace(runtime_binding_policy_metadata=lambda: {}),
    )
    app = SimpleNamespace(
        config=SimpleNamespace(
            agents={"agent": object()},
            default_agent="agent",
            runtime=SimpleNamespace(env={}, tools=None, tool_selection=None),
        ),
        tools=Tools(),
        scheduler_readiness=lambda: {"state": "ready"},
    )
    args = Namespace(confirm=False)

    for tool_name in (
        "task.delete_history",
        "task.scheduler_pause",
        "task.scheduler_resume",
    ):
        result = tasks_command._execute_task_tool(
            app,
            args,
            tool_name=tool_name,
            payload={},
        )
        assert result["ok"] is False
        assert result["data"]["error_code"] == "CONFIRM_REQUIRED"
    assert all(context.confirm is False for context in contexts)
    assert all(context.target == "cli-tasks" for context in contexts)
    assert all(context.metadata["origin"] == "openminion.tasks" for context in contexts)


def test_tasks_cli_tool_control_uses_configured_default_agent(
    monkeypatch,
    capsys,
) -> None:
    seen: dict[str, str] = {}

    def execute(_app, args, *, tool_name, payload):
        del tool_name, payload
        seen["agent_id"] = args.agent_id
        return {"ok": True, "error": "", "data": {"run_id": "run-1"}}

    monkeypatch.setattr(tasks_command, "_execute_task_tool", execute)
    args = Namespace(
        tasks_command="run-now",
        task_id="task-1",
        agent_id="",
        session="s1",
        limit=10,
        json=True,
    )
    config = SimpleNamespace(
        agents={"agent-default": object()},
        default_agent="agent-default",
    )

    assert (
        run_tasks(args, SimpleNamespace(task_ctl=InMemoryTaskCtl(), config=config)) == 0
    )
    assert seen["agent_id"] == "agent-default"
    capsys.readouterr()


def test_tasks_cli_shows_canonical_security_scan(tmp_path, capsys):
    import json
    from tests.tools.security.test_schedule import admission

    manager = TaskManager.from_cron_repository(
        create_sqlite_cron_repository(db_path=tmp_path / "tasks.db")
    )
    scope = admission(tmp_path)
    record = manager.schedule_user_task(
        name="source audit",
        instruction="audit",
        agent_id=scope.agent_id,
        schedule={"kind": "every", "every_ms": 60000},
        security_scan=scope.model_dump(mode="json"),
    )["record"]
    args = Namespace(
        tasks_command="show",
        task_id=record.task_id,
        agent_id=scope.agent_id,
        session="",
        limit=10,
        json=True,
    )
    app = SimpleNamespace(
        task_manager=manager, scheduler_readiness=lambda: {"state": "ready"}
    )
    assert run_tasks(args, app) == 0
    scan = json.loads(capsys.readouterr().out)["task"]["security_scan"]
    assert scan["max_runs"] == 2 and scan["last_attempt"] is None
    args.json = False
    assert run_tasks(args, app) == 0
    human = capsys.readouterr().out
    assert "max_runs: 2" in human
    assert "remaining_runs: unavailable" in human
    assert "last_attempt: unavailable" in human
    assert "config_fingerprint" not in human
    manager.mutate_task_metadata(
        task_id=record.task_id,
        mutate=lambda metadata: {
            **metadata,
            "security_scan": {
                "status": "completed",
                "completed_run_id": "latest",
                "candidate_count": 1,
                "last_attempt": {
                    "run_id": "latest",
                    "status": "completed",
                    "report_ref": "artifact://sha256/" + "a" * 64,
                },
            },
            "security_repair": {
                "review_ref": "artifact://sha256/" + "b" * 64,
                "follow_up_review_ref": "artifact://sha256/" + "c" * 64,
                "finding_outcome": "residual",
                "remediation_objective": "private fix",
            },
        },
    )
    assert run_tasks(args, app) == 0
    human = capsys.readouterr().out
    assert "repair_handoff:" in human and "review_tool: security.review_report" in human
    assert "repair_project:" in human and "finding_outcome: residual" in human
    assert "follow_up_review_ref: artifact://sha256/" + "c" * 64 in human
    assert "private fix" not in human
    manager.close()
