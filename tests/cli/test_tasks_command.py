from __future__ import annotations

from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone
from types import SimpleNamespace

import openminion.cli.commands.tasks as tasks_command
import pytest

from openminion.base.config import ToolSelectionConfig
from openminion.cli.commands.tasks import run_tasks
from openminion.cli.presentation.visible_parity import render_tasks_report
from openminion.cli.status.overview import _render_work, _work_overview
from openminion.modules.session.storage.repository import create_sqlite_cron_repository
from openminion.modules.task import (
    AutonomyRunStatus,
    InMemoryTaskCtl,
    ResumePointer,
    TaskCreateInput,
    TaskManager,
    build_autonomy_run,
    build_project_run_projection,
    save_project_run_checkpoint,
)
from openminion.modules.task.plan import TaskPlan
from openminion.modules.task.project.checkpoints import plan_checkpoint_payload
from openminion.modules.task.project.turn import ProjectTurnResult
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


@pytest.fixture
def project_task(tmp_path):
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    task = manager.create_task(
        session_id="s1", mode_name="project", goal="Ship", agent_id="agent"
    )
    run = build_autonomy_run(
        goal_text="Ship",
        goal_id="g1",
        agent_id="agent",
        session_id="s1",
        workspace_ref="local:/repo",
        max_iterations=3,
    ).model_copy(update={"task_id": task.task_id, "status": AutonomyRunStatus.RUNNING})
    project = build_project_run_projection(
        run,
        objective_ledger_ref="objective",
        evidence_ledger_ref="evidence",
        resume_packet_ref="resume",
        operator_decision_log_ref="decisions",
        capability_plan_ref="capabilities",
        metrics_summary_ref="metrics",
    )
    initial = save_project_run_checkpoint(manager, project, checkpoint_id="initial")
    plan = TaskPlan(
        plan_id="plan-1",
        objective="Ship",
        steps=[
            {"step_id": "src", "description": "Source", "status": "completed"},
            {"step_id": "docs", "description": "Docs", "depends_on": ["src"]},
            {"step_id": "build", "description": "Build", "status": "in_progress"},
            {"step_id": "check", "description": "Check", "status": "blocked"},
            {
                "step_id": "ship",
                "description": "Ship",
                "depends_on": ["src", "build", "check"],
            },
        ],
    )
    turn = ProjectTurnResult(summary="progress", task_plan=plan)
    save_project_run_checkpoint(
        manager,
        initial.project_run,
        checkpoint_id="cp-1",
        payload=plan_checkpoint_payload(initial, turn),
    )
    yield manager, task.task_id
    manager.close()


def test_task_views_show_checkpoint_dependencies_without_mutation(project_task, capsys):
    manager, task_id = project_task
    before = manager.get_task(task_id), manager.get_latest_checkpoint(task_id)
    runtime = SimpleNamespace(task_manager=manager, agent_id="agent", session_id="s1")
    args = Namespace(
        tasks_command="list", agent_id="agent", session="s1", task_id=task_id
    )
    assert run_tasks(args, runtime) == 0
    listing = capsys.readouterr().out
    args.tasks_command = "show"
    assert run_tasks(args, runtime) == 0
    detail = capsys.readouterr().out
    work = _work_overview(runtime, runtime=runtime, now=datetime.now(timezone.utc))
    for text in (
        listing,
        detail,
        render_tasks_report(runtime),
        render_tasks_report(runtime, task_id),
        _render_work(work),
    ):
        assert "src: completed" in text
        assert "docs: ready" in text
        assert "build: running" in text
        assert "check: waiting blocked_by=unknown" in text
        assert "ship: waiting blocked_by=build,check" in text
    assert before == (manager.get_task(task_id), manager.get_latest_checkpoint(task_id))


def test_task_views_skip_unscoped_and_json_checkpoint_reads(
    project_task, monkeypatch, capsys
):
    manager, task_id = project_task
    runtime = SimpleNamespace(
        task_manager=manager, agent_id="agent", session_id="other"
    )
    monkeypatch.setattr(manager, "get_latest_checkpoint", lambda _: pytest.fail("read"))
    for action in ("list", "show"):
        args = Namespace(tasks_command=action, agent_id="agent", task_id=task_id)
        for session in ("", "other"):
            args.session = session
            assert run_tasks(args, runtime) == 0
            assert "blocked_by=unknown" in capsys.readouterr().out
        args.session = "s1"
        args.json = True
        assert run_tasks(args, runtime) == 0
        assert "blocked_by" not in capsys.readouterr().out
    assert "blocked_by=unknown" in render_tasks_report(runtime)
    work = _work_overview(runtime, runtime=runtime, now=datetime.now(timezone.utc))
    assert "blocked_by=unknown" in _render_work(work)


@pytest.mark.parametrize(
    "field",
    [
        "agent_id",
        "session_id",
        "project_run_id",
        "autonomy_run_id",
        "task_id",
        "goal_id",
    ],
)
def test_task_views_hide_mismatched_checkpoint(project_task, field, capsys):
    manager, task_id = project_task
    checkpoint_id, state = manager.get_latest_checkpoint(task_id)
    run = state["project_run"]
    if field == "agent_id":
        run = run["execution_selectors"]
    run[field] = "other"
    manager.save_checkpoint(task_id, checkpoint_id, state)
    runtime = SimpleNamespace(task_manager=manager, agent_id="agent", session_id="s1")
    args = Namespace(tasks_command="list", agent_id="agent", session="s1")
    assert run_tasks(args, runtime) == 0
    for text in (capsys.readouterr().out, render_tasks_report(runtime, task_id)):
        assert "blocked_by=unknown" in text
        assert "step " not in text


@pytest.mark.parametrize(
    "restriction",
    [{"detail_code": "waiting_for_checks"}, {"plan_revision_required": True}],
)
def test_task_views_do_not_advertise_restricted_work(project_task, restriction):
    manager, task_id = project_task
    checkpoint_id, state = manager.get_latest_checkpoint(task_id)
    state["payload"].update(restriction)
    manager.save_checkpoint(task_id, checkpoint_id, state)
    runtime = SimpleNamespace(task_manager=manager, agent_id="agent", session_id="s1")
    text = render_tasks_report(runtime, task_id)
    assert "src: completed" in text
    assert "docs: ready" not in text
    assert "build: running" not in text


def test_task_views_quote_ambiguous_step_ids(project_task):
    manager, task_id = project_task
    checkpoint_id, state = manager.get_latest_checkpoint(task_id)
    steps = state["payload"]["task_plan"]["steps"]
    steps[2]["step_id"] = "a,b\nstep c"
    steps[3]["step_id"] = "unknown"
    steps[-1]["depends_on"][1] = steps[2]["step_id"]
    steps[-1]["depends_on"][2] = steps[3]["step_id"]
    manager.save_checkpoint(task_id, checkpoint_id, state)
    runtime = SimpleNamespace(task_manager=manager, agent_id="agent", session_id="s1")
    text = render_tasks_report(runtime, task_id)
    assert r'step "a,b\nstep c": running' in text
    assert r'blocked_by="a,b\nstep c","unknown"' in text


def test_task_views_report_pending_approval_without_predecessor(capsys):
    ctl = InMemoryTaskCtl()
    task = ctl.create_task(TaskCreateInput(task_id="t1", title="Draft"))
    ctl.record_pending_action(
        policy_request_id="decision",
        cursor=ResumePointer(
            task_id=task.task_id, plan_id="p", step_id="s", trace_id="t"
        ),
    )
    args = Namespace(tasks_command="list", agent_id="agent", session="s1")
    assert run_tasks(args, SimpleNamespace(task_ctl=ctl)) == 0
    assert "blocked_by=unknown" in capsys.readouterr().out


def test_failed_task_does_not_report_old_plan_as_running(project_task, capsys):
    manager, task_id = project_task
    manager.transition_task(task_id=task_id, to_state="failed")
    args = Namespace(
        tasks_command="show", agent_id="agent", session="s1", task_id=task_id
    )
    assert run_tasks(args, SimpleNamespace(task_manager=manager)) == 0
    text = capsys.readouterr().out
    assert "state=failed" in text
    assert "src: completed" in text
    assert "ship: waiting blocked_by=build,check" in text
    assert "build: unknown" in text
    assert "docs: unknown" in text


@pytest.mark.parametrize("state, label", [("paused", "waiting"), ("failed", "failed")])
def test_task_views_do_not_guess_predecessor(tmp_path, capsys, state, label):
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    task = manager.create_task(
        session_id="s1", mode_name="research", goal="After build", agent_id="agent"
    )
    manager.transition_task(task_id=task.task_id, to_state=state)
    runtime = SimpleNamespace(task_manager=manager, agent_id="agent", session_id="s1")
    for action in ("list", "show"):
        args = Namespace(tasks_command=action, agent_id="agent", task_id=task.task_id)
        assert run_tasks(args, runtime) == 0
        output = capsys.readouterr().out
        assert f"state={label}" in output
        assert "blocked_by=unknown" in output
    manager.close()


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
