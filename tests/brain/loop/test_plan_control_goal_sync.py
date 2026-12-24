from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace

import pytest

from openminion.modules.brain.loop.tools.plan_control import (
    build_plan_tool_spec,
    complete_active_plan_if_ready,
    handle_plan_tool_call,
)
from openminion.modules.brain.runtime.goal.long_running import LongRunningGoalRuntime
from openminion.modules.brain.schemas import Deliverable, Goal, SuccessCriterion
from openminion.modules.brain.storage.goals import SQLiteGoalStore
from openminion.modules.brain.storage.missions import SQLiteMissionStateStore
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore


class _FakeGoalRuntime:
    def __init__(self) -> None:
        self.calls: list[dict[str, str | None]] = []

    def apply_task_plan_signal(
        self,
        *,
        plan_id: str,
        root_goal_id: str | None,
        terminal_status: str,
        reason: str,
    ) -> None:
        self.calls.append(
            {
                "plan_id": plan_id,
                "root_goal_id": root_goal_id,
                "terminal_status": terminal_status,
                "reason": reason,
            }
        )


def test_build_plan_tool_spec_exposes_root_goal_id() -> None:
    spec = build_plan_tool_spec()
    properties = dict(spec.input_schema.get("properties") or {})

    assert "root_goal_id" in properties
    assert properties["root_goal_id"]["type"] == "string"


def test_linked_goal_stays_active_until_plan_completion(tmp_path) -> None:
    db_path = tmp_path / "brain.db"
    with (
        closing(SQLiteGoalStore(db_path)) as goals,
        closing(SQLiteMissionStateStore(db_path)) as missions,
        closing(SQLiteSessionStore(tmp_path / "session.db")) as sessions,
    ):
        goal = goals.create(
            Goal(
                goal_id="goal-1",
                description="Ship the change",
                success_criteria=[
                    SuccessCriterion(
                        criterion_id="release",
                        description="Release exists",
                        structural_check="artifact_present",
                    )
                ],
                deliverables=[
                    Deliverable(deliverable_id="release", description="Release")
                ],
            )
        )
        session_id = sessions.create_session(
            initial_agent_id="agent", profile_version="v1"
        )
        runtime = LongRunningGoalRuntime(goal_store=goals, mission_store=missions)
        loop_ctx = SimpleNamespace(
            _runner=SimpleNamespace(goal_runtime=runtime),
            session_api=sessions,
            state=SimpleNamespace(session_id=session_id, agent_id="agent"),
        )
        declared = handle_plan_tool_call(
            loop_ctx=loop_ctx,
            arguments={
                "action": "declare",
                "plan_id": "plan-1",
                "root_goal_id": goal.goal_id,
                "objective": goal.description,
                "steps": [
                    {"step_id": "build", "description": "Build"},
                    {"step_id": "ship", "description": "Ship", "depends_on": ["build"]},
                ],
            },
        )
        assert declared.status == "success"

        statuses = []
        for step_id in ("build", "ship"):
            result = handle_plan_tool_call(
                loop_ctx=loop_ctx,
                arguments={
                    "action": "step_completed",
                    "plan_id": "plan-1",
                    "step_id": step_id,
                },
            )
            assert result.status == "success"
            linked = goals.get(goal.goal_id)
            assert linked is not None and linked.apd_plan_id == "plan-1"
            statuses.append(linked.status.value)

        assert statuses == ["active", "active"]
        terminal = handle_plan_tool_call(
            loop_ctx=loop_ctx, arguments={"action": "complete", "plan_id": "plan-1"}
        )
        assert terminal.status == "success"
        completed = goals.get(goal.goal_id)
        assert completed is not None and completed.status == "completed"


def _plan_ctx(sessions, session_id, runtime):
    return SimpleNamespace(
        _runner=SimpleNamespace(goal_runtime=runtime),
        session_api=sessions,
        state=SimpleNamespace(session_id=session_id, agent_id="agent"),
    )


def _call(ctx, action, **values):
    return handle_plan_tool_call(
        loop_ctx=ctx,
        arguments={"action": action, "plan_id": "plan-1", **values},
    )


@pytest.mark.parametrize("reconcile", [False, True], ids=["explicit", "reconcile"])
def test_revised_plan_syncs_original_root_once_after_reopen(
    tmp_path, reconcile
) -> None:
    path = tmp_path / "session.db"
    goal_runtime = _FakeGoalRuntime()
    with closing(SQLiteSessionStore(path)) as sessions:
        session_id = sessions.create_session(
            initial_agent_id="agent", profile_version="v1"
        )
        ctx = _plan_ctx(sessions, session_id, goal_runtime)
        declared = _call(
            ctx,
            "declare",
            root_goal_id="goal-1",
            steps=[{"step_id": "draft", "description": "Draft"}],
        )
        assert declared.status == "success"
        revision = _call(
            ctx, "revise", revised_steps=[{"step_id": "ship", "description": "Ship"}]
        )
        assert revision.status == "success"
        assert _call(ctx, "step_completed", step_id="ship").status == "success"
        assert [call["terminal_status"] for call in goal_runtime.calls] == ["active"]

    with closing(SQLiteSessionStore(path)) as sessions:
        ctx = _plan_ctx(sessions, session_id, goal_runtime)
        active = sessions.get_active_task_plan(session_id)
        assert active["root_goal_id"] == "goal-1"
        assert active["steps"][0]["status"] == "completed"
        if reconcile:
            assert complete_active_plan_if_ready(ctx)["plan_id"] == "plan-1"
        else:
            assert _call(ctx, "complete").status == "success"
        assert sessions.get_active_task_plan(session_id) is None
        assert complete_active_plan_if_ready(ctx) is None
        assert (
            len(sessions.list_events(session_id, event_type="task_plan.completed")) == 1
        )

    assert goal_runtime.calls == [
        {
            "plan_id": "plan-1",
            "root_goal_id": "goal-1",
            "terminal_status": "active",
            "reason": "task_plan_declared",
        },
        {
            "plan_id": "plan-1",
            "root_goal_id": "goal-1",
            "terminal_status": "completed",
            "reason": "task_plan_completed",
        },
    ]


@pytest.mark.parametrize("failure", ["append", "sync", "absent"])
def test_plan_terminal_respects_persistence_boundary(
    tmp_path, monkeypatch, failure
) -> None:
    runtime = None if failure == "absent" else _FakeGoalRuntime()
    with closing(SQLiteSessionStore(tmp_path / "session.db")) as sessions:
        session_id = sessions.create_session(
            initial_agent_id="agent", profile_version="v1"
        )
        ctx = _plan_ctx(sessions, session_id, runtime)
        declared = _call(
            ctx,
            "declare",
            root_goal_id="goal-1",
            steps=[{"step_id": "ship", "description": "Ship", "status": "completed"}],
        )
        assert declared.status == "success"
        if runtime is None:
            assert _call(ctx, "complete").status == "success"
        else:
            sync = runtime.apply_task_plan_signal

            def refuse(*args, **kwargs):
                if failure == "sync":
                    assert sessions.get_active_task_plan(session_id) is None
                    sync(**kwargs)
                raise RuntimeError(failure)

            if failure == "append":
                monkeypatch.setattr(sessions, "append_event", refuse)
            else:
                monkeypatch.setattr(runtime, "apply_task_plan_signal", refuse)
            with pytest.raises(RuntimeError, match=failure):
                _call(ctx, "complete")
            assert len(runtime.calls) == (1 if failure == "append" else 2)
        events = sessions.list_events(session_id, event_type="task_plan.completed")
        if failure == "append":
            assert events == []
            assert sessions.get_active_task_plan(session_id) is not None
        else:
            assert len(events) == 1
            assert complete_active_plan_if_ready(ctx) is None


def test_blocked_plan_syncs_blocked_but_never_completed(tmp_path) -> None:
    runtime = _FakeGoalRuntime()
    with closing(SQLiteSessionStore(tmp_path / "session.db")) as sessions:
        session_id = sessions.create_session(
            initial_agent_id="agent", profile_version="v1"
        )
        ctx = _plan_ctx(sessions, session_id, runtime)
        declared = _call(
            ctx,
            "declare",
            root_goal_id="goal-1",
            steps=[{"step_id": "ship", "description": "Ship"}],
        )
        assert declared.status == "success"
        blocked = _call(ctx, "step_blocked", step_id="ship", blocker_type="needs_user")
        assert blocked.status == "success"
        assert _call(ctx, "complete").error.code == "PLAN_STEPS_UNRESOLVED"
        assert _call(ctx, "abandon").status == "success"
        assert complete_active_plan_if_ready(ctx) is None

    assert [call["terminal_status"] for call in runtime.calls] == ["active", "blocked"]
    assert runtime.calls[-1]["root_goal_id"] == "goal-1"
