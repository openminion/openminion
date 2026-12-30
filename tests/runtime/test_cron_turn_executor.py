from __future__ import annotations

import json
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from openminion.cli.commands import autonomy_project
from openminion.modules.runtime.contracts import TurnError, TurnResponse
from openminion.modules.task import (
    AutonomyRunStore,
    ProjectCycleDecision,
    TaskLifecycleState,
    TaskManager,
    load_latest_project_checkpoint,
    load_project_policy_state,
    save_project_run_checkpoint,
)
from openminion.modules.task.scheduling import CronError
from openminion.modules.task.runtime.lifecycle import StaleProjectCycleClaim
from openminion.services.runtime.cron.delivery import CronDeliveryBridge
from openminion.services.runtime.cron.executor import CronTurnExecutor
from openminion.services.runtime.project_worker import ProjectWorkerResult
from openminion.modules.tool import build_default_tool_registry
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.exposure import ToolExposureProfile
from openminion.modules.tool import enforce_watch_target_binding
from openminion.tools.ops.service import OpsService, local_ops_service
from tests.runtime.test_cron_project_cycle import _CronStore
from tests.task.test_project_run import (
    _admit_project_effect,
    _autonomy_run,
    _create_project_task,
)


class _FakeHandle:
    def __init__(
        self,
        responses: list[object | Exception],
        result_timeouts: list[float],
    ) -> None:
        self._responses = responses
        self._result_timeouts = result_timeouts

    def result(self, timeout_s: float = 0) -> object:
        self._result_timeouts.append(timeout_s)
        value = self._responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class _FakeRuntimeManager:
    def __init__(self, responses: list[object | Exception]) -> None:
        self._responses = responses
        self.submitted: list[object] = []
        self.result_timeouts: list[float] = []

    def submit_turn(self, request):  # noqa: ANN001
        self.submitted.append(request)
        return _FakeHandle(self._responses, self.result_timeouts)


class _FakeCronStore:
    def __init__(self) -> None:
        self.cutoffs: list[str] = []
        self.replaced_payloads: list[tuple[str, dict[str, object]]] = []
        self.disabled_jobs: list[str] = []

    def delete_old_cron_runs(self, cutoff: str) -> int:
        self.cutoffs.append(cutoff)
        return 3

    def replace_cron_job_payload(
        self,
        job_id: str,
        payload: dict[str, object],
    ) -> None:
        self.replaced_payloads.append((job_id, dict(payload)))

    def set_cron_job_enabled(
        self,
        job_id: str,
        enabled: bool,
        *,
        cancel_queued: bool = False,
    ) -> None:
        assert enabled is False
        assert cancel_queued is True
        self.disabled_jobs.append(job_id)


class _FakeSessions:
    def __init__(self) -> None:
        self.messages: list[dict[str, object]] = []
        self.events: list[dict[str, object]] = []

    def append_message(self, **kwargs):  # noqa: ANN003
        self.messages.append(dict(kwargs))
        return SimpleNamespace(id="msg-1")

    def append_event(self, **kwargs):  # noqa: ANN003
        self.events.append(dict(kwargs))
        return SimpleNamespace(id="evt-1")


class _FakeGoalRuntime:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def advance_from_cron(
        self,
        *,
        goal_id: str | None,
        mission_id: str | None,
        session_api,
        session_id: str,
    ) -> None:
        self.calls.append(
            {
                "goal_id": goal_id,
                "mission_id": mission_id,
                "session_api": session_api,
                "session_id": session_id,
            }
        )


def _runtime(
    responses: list[object | Exception],
    *,
    agent_name: str = "agent-main",
    registered_agents: list[str] | None = None,
    goal_runtime: object | None = None,
    monitoring: bool = False,
):
    runtime_manager = _FakeRuntimeManager(list(responses))
    runner = SimpleNamespace(goal_runtime=goal_runtime)
    agent_service = SimpleNamespace(
        _runner=runner,
        _security_policy=None,
        _tools=None,
        _identity_agent_id=agent_name,
        extract_memory_capture_candidates=lambda **_kwargs: [],
    )
    memory_assembly = SimpleNamespace(recover_pending_captures=lambda **_kwargs: None)
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            agent=SimpleNamespace(name=agent_name),
            agents={agent_name: SimpleNamespace(name=agent_name)},
            default_agent=agent_name,
        ),
        runtime_manager=runtime_manager,
        list_registered_agents=(lambda: list(registered_agents or [])),
        sessions=_FakeSessions(),
        resolve_agent_service=(lambda _agent_id: agent_service),
        resolve_memory_assembly=(lambda _agent_id: memory_assembly),
        tools=build_default_tool_registry(strict=False) if monitoring else None,
        ops_service=local_ops_service() if monitoring else None,
    )
    return runtime, runtime_manager


def _monitoring_job(
    *,
    last_condition_met: bool = False,
    last_alert_requested_at: str | None = None,
    checks_completed: int = 0,
    max_checks: int = 10,
    deliver_resolution: bool = True,
    profile_id: str = "ops_minimal",
    last_accepted_observation: dict[str, object] | None = None,
) -> dict[str, object]:
    watch: dict[str, object] = {
        "description": "Watch local service health",
        "check_instruction": "Inspect local service health.",
        "alert_condition": "the service is unhealthy",
        "check_profile_id": profile_id,
        "target_id": "local",
        "stop_on_condition": False,
        "delivery_cooldown_minutes": 60,
        "deliver_resolution": deliver_resolution,
        "checks_completed": checks_completed,
        "max_checks": max_checks,
        "ttl_minutes": 60,
        "timeout_seconds": 45,
        "last_condition_met": last_condition_met,
        "last_alert_requested_at": last_alert_requested_at,
    }
    if last_accepted_observation is not None:
        watch["last_accepted_observation"] = last_accepted_observation
    return {
        "job_id": "job-monitor",
        "agent_id": "agent-main",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "payload": {
            "kind": "agentTurn",
            "message": "inspect local service health",
            "session_id": "watch:job-monitor",
            "_openminion_watch": watch,
        },
    }


def _request_builder(
    payload: dict[str, object],
    agent_id: str,
    trusted_memory_consolidation_context: dict[str, str] | None = None,
    trusted_watch_context: dict[str, str] | None = None,
) -> object:
    return SimpleNamespace(
        agent_id=agent_id,
        session_id=str(payload.get("session_id") or ""),
        trace_id=str(payload.get("trace_id") or ""),
        meta=dict(payload.get("meta") or {}),
        payload=dict(payload),
        trusted_memory_consolidation_context=trusted_memory_consolidation_context,
        trusted_watch_context=trusted_watch_context,
    )


def _task_manager(kind: str = "memory_consolidation") -> object:
    return SimpleNamespace(
        get_task_by_job=lambda _job_id: SimpleNamespace(metadata={"kind": kind})
    )


@pytest.fixture
def project_wake(tmp_path):
    run = _autonomy_run()
    manager, project = _create_project_task(tmp_path, run)
    other = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    cron = _CronStore()
    store = AutonomyRunStore(root=tmp_path)
    store.create(run)
    project = project.model_copy(update={"next_wake_job_id": "wake-1"})
    save_project_run_checkpoint(manager, project, checkpoint_id="checkpoint-1")
    yield manager, other, run, project, cron, store
    manager.close()
    other.close()


def _record_wake(manager, run, project, cron):
    executor = CronTurnExecutor(
        runtime=None, cron_store=cron, request_builder=_request_builder, timeout_s=10
    )
    return executor._record_project_wake(
        ProjectWorkerResult(run, project, ProjectCycleDecision.CONTINUE, ()),
        payload={"run_id": run.run_id, "task_id": run.task_id},
        task_manager=manager,
    )


@pytest.mark.parametrize("operation", ["cron", "foreground", "rollback", "cancel"])
def test_project_wake_preserves_concurrent_metadata(
    project_wake, monkeypatch, operation
):
    manager, other, run, project, cron, store = project_wake

    def replace_link(*_args):
        other.mutate_task_metadata(
            task_id=run.task_id,
            mutate=lambda metadata: {**metadata, "linked_cron_job_id": "replacement"},
        )

    def schedule():
        autonomy_project.schedule_project_wake(
            cron_store=cron, store=store, manager=manager, run=run
        )

    if operation == "cancel":
        schedule()
        monkeypatch.setattr(
            autonomy_project, "configured_cron_store", lambda *_a, **_kw: cron
        )
        monkeypatch.setattr(cron, "close", replace_link)

    if operation == "rollback":

        def fail_save(_run):
            _admit_project_effect(other)
            replace_link()
            raise OSError("projection failed")

        monkeypatch.setattr(store, "save", fail_save)
        with pytest.raises(OSError, match="projection failed"):
            schedule()
    else:
        repo = manager.lifecycle_repository
        original_get = repo.get

        def read_then_debit(task_id):
            task = original_get(task_id)
            monkeypatch.setattr(repo, "get", original_get)
            _admit_project_effect(other)
            return task

        monkeypatch.setattr(repo, "get", read_then_debit)
        if operation == "cancel":
            autonomy_project.cancel_project_task_wake(None, run, manager)
            assert other.get_task(run.task_id).state == TaskLifecycleState.CANCELLED
        elif operation == "cron":
            assert _record_wake(manager, run, project, cron) == "wake-1"
        else:
            schedule()

    assert load_project_policy_state(other, task_id=run.task_id).grants[0].uses == 1
    current = load_latest_project_checkpoint(other, task_id=run.task_id)
    assert current.project_run.effect_refs == ("effect:github.open_pr:1",)
    linked = other.get_task(run.task_id).metadata["linked_cron_job_id"]
    if operation in {"cancel", "rollback"}:
        assert linked == "replacement"
        assert not cron.jobs
    else:
        assert linked == "wake-1"
        assert list(cron.jobs) == ["wake-1"]


def test_project_wake_rollback_restores_only_prior_link(project_wake, monkeypatch):
    manager, other, run, _project, cron, store = project_wake
    manager.mutate_task_metadata(
        task_id=run.task_id,
        mutate=lambda metadata: {**metadata, "linked_cron_job_id": "old"},
    )

    def fail_save(_run):
        _admit_project_effect(other)
        raise OSError("projection failed")

    monkeypatch.setattr(store, "save", fail_save)
    with pytest.raises(OSError, match="projection failed"):
        autonomy_project.schedule_project_wake(
            cron_store=cron, store=store, manager=manager, run=run
        )
    assert not cron.jobs
    assert other.get_task(run.task_id).metadata["linked_cron_job_id"] == "old"
    assert load_project_policy_state(other, task_id=run.task_id).grants[0].uses == 1


@pytest.mark.parametrize("route", ["foreground", "cron"])
@pytest.mark.parametrize("stop", ["cancel", "advance", "claim"])
@pytest.mark.parametrize("during_add", [False, True])
def test_project_wake_stops_on_ownership_loss(
    project_wake, monkeypatch, route, stop, during_add
):
    manager, other, run, project, cron, store = project_wake
    add = cron.add_cron_job

    def lose_ownership():
        if stop == "cancel":
            other.transition_task(
                task_id=run.task_id, to_state=TaskLifecycleState.CANCELLED
            )
        elif stop == "claim":
            other.lifecycle_repository.acquire_project_cycle_claim(
                task_id=run.task_id,
                owner_id="successor",
                expected_checkpoint_id=run.checkpoint_id,
            )
        else:
            save_project_run_checkpoint(other, project, checkpoint_id="successor")

    def add_job(**kwargs):
        assert during_add
        lose_ownership()
        return add(**kwargs)

    monkeypatch.setattr(cron, "add_cron_job", add_job)
    if not during_add:
        lose_ownership()
    if route == "cron":
        assert _record_wake(manager, run, project, cron) is None
    else:
        with pytest.raises(StaleProjectCycleClaim):
            autonomy_project.schedule_project_wake(
                cron_store=cron, store=store, manager=manager, run=run
            )
        assert store.require(run.run_id) == run
    assert not cron.jobs
    assert "linked_cron_job_id" not in other.get_task(run.task_id).metadata


def test_cron_turn_executor_success_injects_metadata() -> None:
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="cron ok")],
        registered_agents=["agent-explicit"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        {
            "job_id": "job-abc",
            "agent_id": "agent-explicit",
            "payload": {"kind": "agentTurn", "message": "cron message"},
        },
        {
            "run_id": "run-def",
            "due_at": "2026-03-20T00:00:00Z",
            "isolated_session_id": "cron-run-session-1",
        },
    )

    assert result == {
        "summary": "cron ok",
        "isolated_session_id": "cron-run-session-1",
        "metadata": {},
    }
    request = runtime_manager.submitted[0]
    assert request.agent_id == "agent-explicit"
    assert request.session_id == "cron-run-session-1"
    assert request.meta == {
        "cron_job_id": "job-abc",
        "cron_run_id": "run-def",
        "scheduled_for": "2026-03-20T00:00:00Z",
    }


def test_cron_turn_executor_builds_typed_consolidation_watermark() -> None:
    runtime, _runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="consolidated",
                errors=[],
                metadata={
                    "memory_consolidation.candidate_ids": '["cand-1", "cand-2"]',
                    "memory_consolidation.state_hash": "hash-123",
                },
            )
        ],
        registered_agents=["agent-a"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
        task_manager=_task_manager(),
    )

    result = executor.execute(
        {
            "job_id": "job-consolidate",
            "agent_id": "agent-a",
            "payload": {
                "kind": "agentTurn",
                "message": "consolidate",
                "_openminion_memory_consolidation": {"target_scope": "agent:agent-a"},
            },
        },
        {
            "run_id": "run-consolidate",
            "due_at": "2026-08-22T00:00:00Z",
            "isolated_session_id": "consolidation-session",
        },
    )

    watermark = result["output"]["coordination_watermark"]
    assert watermark["target_scope"] == "agent:agent-a"
    assert watermark["candidate_ids"] == ["cand-1", "cand-2"]
    assert watermark["state_hash"] == "hash-123"
    assert watermark["completed_at"]


def test_cron_turn_executor_prefers_payload_session_and_forwards_linked_task_id() -> (
    None
):
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="cron ok")],
        registered_agents=["agent-explicit"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    executor.execute(
        {
            "job_id": "job-resume",
            "agent_id": "agent-explicit",
            "payload": {
                "kind": "agentTurn",
                "message": "resume task",
                "session_id": "session-linked",
                "linked_task_id": "task-123",
            },
        },
        {
            "run_id": "run-linked",
            "due_at": "2026-03-20T00:00:00Z",
            "isolated_session_id": "cron-run-session-1",
        },
    )

    request = runtime_manager.submitted[0]
    assert request.session_id == "session-linked"
    assert request.meta["linked_task_id"] == "task-123"


def test_cron_turn_executor_preloads_goal_context_and_forwards_ids() -> None:
    goal_runtime = _FakeGoalRuntime()
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="cron ok")],
        registered_agents=["agent-explicit"],
        goal_runtime=goal_runtime,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    executor.execute(
        {
            "job_id": "job-goal",
            "agent_id": "agent-explicit",
            "payload": {
                "kind": "agentTurn",
                "message": "advance goal",
                "goal_id": "goal-1",
                "mission_id": "mission-1",
            },
        },
        {
            "run_id": "run-goal",
            "due_at": "2026-03-20T00:00:00Z",
            "isolated_session_id": "cron-run-session-2",
        },
    )

    request = runtime_manager.submitted[0]
    assert request.meta["goal_id"] == "goal-1"
    assert request.meta["mission_id"] == "mission-1"
    assert request.meta["goal_context_preloaded"] == "true"
    assert goal_runtime.calls == [
        {
            "goal_id": "goal-1",
            "mission_id": "mission-1",
            "session_api": None,
            "session_id": "cron-run-session-2",
        }
    ]


def test_cron_turn_executor_forwards_memory_consolidation_metadata() -> None:
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="consolidated")],
        registered_agents=["agent-explicit"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
        task_manager=_task_manager(),
    )

    executor.execute(
        {
            "job_id": "job-consolidate",
            "agent_id": "agent-explicit",
            "payload": {
                "kind": "agentTurn",
                "message": "consolidate",
                "session_id": "consolidate:job-consolidate",
                "_openminion_memory_consolidation": {
                    "batch_limit": 8,
                    "max_iterations": 2,
                    "timeout_seconds": 30,
                    "target_scope": "agent:agent-explicit",
                },
            },
        },
        {"run_id": "run-consolidate", "due_at": "2026-03-20T00:00:00Z"},
    )

    request = runtime_manager.submitted[0]
    assert request.meta["memory_consolidation_job"] == "true"
    assert request.meta["memory_consolidation_target_scope"] == "agent:agent-explicit"
    assert request.meta["memory_consolidation_batch_limit"] == "8"
    assert request.meta["memory_consolidation_max_iterations"] == "2"
    assert request.meta["memory_consolidation_timeout_seconds"] == "30"
    assert request.trusted_memory_consolidation_context == {
        "memory_consolidation_job": "true",
        "memory_consolidation_target_scope": "agent:agent-explicit",
        "memory_consolidation_batch_limit": "8",
        "memory_consolidation_max_iterations": "2",
        "memory_consolidation_timeout_seconds": "30",
    }


def test_cron_turn_executor_pauses_pre_upgrade_consolidation_job() -> None:
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="ordinary cron turn")],
        registered_agents=["agent-explicit"],
    )
    task_manager = MagicMock()
    task_manager.get_task_by_job.return_value = SimpleNamespace(
        task_id="legacy-consolidation",
        metadata={},
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
        task_manager=task_manager,
    )

    result = executor.execute(
        {
            "job_id": "legacy-consolidation",
            "agent_id": "agent-explicit",
            "payload": {
                "kind": "agentTurn",
                "message": "review memory candidates",
                "_openminion_memory_consolidation": {"target_scope": "global:system"},
            },
        },
        {"run_id": "run-legacy", "due_at": "2026-03-20T00:00:00Z"},
    )

    assert result == {
        "summary": (
            "memory consolidation job is missing trusted task provenance; "
            "it was paused and must be recreated with task.consolidate_memory"
        ),
        "error": True,
    }
    task_manager.pause_task.assert_called_once_with("legacy-consolidation")
    assert runtime_manager.submitted == []


def test_cron_turn_executor_disables_unowned_consolidation_job() -> None:
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="ordinary cron turn")],
        registered_agents=["agent-explicit"],
    )
    cron_store = _FakeCronStore()
    task_manager = MagicMock()
    task_manager.get_task_by_job.return_value = None
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=cron_store,
        request_builder=_request_builder,
        timeout_s=90.0,
        task_manager=task_manager,
    )

    result = executor.execute(
        {
            "job_id": "unowned-consolidation",
            "agent_id": "agent-explicit",
            "payload": {
                "kind": "agentTurn",
                "message": "review memory candidates",
                "_openminion_memory_consolidation": {"target_scope": "global:system"},
            },
        },
        {"run_id": "run-unowned", "due_at": "2026-03-20T00:00:00Z"},
    )

    assert result["error"] is True
    assert "task.consolidate_memory" in result["summary"]
    assert cron_store.disabled_jobs == ["unowned-consolidation"]
    assert runtime_manager.submitted == []


def test_cron_turn_executor_submits_once_per_acquired_attempt() -> None:
    runtime, runtime_manager = _runtime(
        [RuntimeError("transient"), SimpleNamespace(final_text="second try")],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=10.0,
    )

    with pytest.raises(RuntimeError, match="transient"):
        executor.execute(
            {
                "job_id": "job-retry",
                "payload": {"kind": "agentTurn", "message": "retry me"},
            },
            {"run_id": "run-retry", "due_at": "2026-03-20T00:00:00Z"},
        )

    assert len(runtime_manager.submitted) == 1


def test_cron_turn_executor_propagates_failure_after_one_submission() -> None:
    runtime, runtime_manager = _runtime(
        [RuntimeError("transient"), RuntimeError("boom")],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=10.0,
    )

    with pytest.raises(RuntimeError, match="transient"):
        executor.execute(
            {
                "job_id": "job-fail",
                "payload": {"kind": "agentTurn", "message": "fail"},
            },
            {"run_id": "run-fail", "due_at": "2026-03-20T00:00:00Z"},
        )

    assert len(runtime_manager.submitted) == 1


def test_cron_turn_executor_preserves_typed_turn_error_retryability() -> None:
    runtime, runtime_manager = _runtime(
        [
            TurnResponse(
                final_text="",
                errors=[
                    TurnError(
                        code="provider_unavailable",
                        message="provider unavailable",
                        retryable=True,
                        details={"provider": "test"},
                    )
                ],
            )
        ],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=10.0,
    )

    with pytest.raises(CronError) as excinfo:
        executor.execute(
            {
                "job_id": "job-typed-error",
                "payload": {"kind": "agentTurn", "message": "retry later"},
            },
            {"run_id": "run-typed-error", "due_at": "2026-03-20T00:00:00Z"},
        )

    assert excinfo.value.code == "provider_unavailable"
    assert excinfo.value.retryable is True
    assert excinfo.value.details == {"provider": "test"}
    assert len(runtime_manager.submitted) == 1


def test_cron_turn_executor_preserves_final_timeout() -> None:
    runtime, runtime_manager = _runtime(
        [TimeoutError("slow")],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=10.0,
    )

    with pytest.raises(TimeoutError, match="slow"):
        executor.execute(
            {
                "job_id": "job-timeout",
                "payload": {"kind": "agentTurn", "message": "time out"},
            },
            {"run_id": "run-timeout", "due_at": "2026-03-20T00:00:00Z"},
        )

    assert len(runtime_manager.submitted) == 1


@pytest.mark.parametrize("request_timeout", (300, 1800))
def test_cron_turn_executor_waits_for_request_timeout_plus_allowance(
    request_timeout: int,
) -> None:
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="completed")],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        {
            "job_id": "job-long-turn",
            "payload": {
                "kind": "agentTurn",
                "message": "run a long project turn",
                "timeout_seconds": request_timeout,
            },
        },
        {"run_id": "run-long-turn", "due_at": "2026-03-20T00:00:00Z"},
    )

    assert result["summary"] == "completed"
    assert runtime_manager.result_timeouts == [request_timeout + 90.0]


def test_idle_tick_waits_for_request_timeout_plus_allowance() -> None:
    runtime, runtime_manager = _runtime([SimpleNamespace(final_text="completed")])
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor._submit_idle_tick_turn(
        manager=runtime_manager,
        request_payload={"timeout_seconds": 300, "session_id": "session-1"},
        agent_id="agent-main",
    )

    assert result["summary"] == "completed"
    assert runtime_manager.result_timeouts == [390.0]


def test_idle_tick_timeout_is_not_resubmitted() -> None:
    runtime, runtime_manager = _runtime([TimeoutError("slow")])
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    with pytest.raises(TimeoutError, match="slow"):
        executor._submit_idle_tick_turn(
            manager=runtime_manager,
            request_payload={"timeout_seconds": 300, "session_id": "session-1"},
            agent_id="agent-main",
        )

    assert len(runtime_manager.submitted) == 1
    assert runtime_manager.result_timeouts == [390.0]


def test_cron_turn_executor_handles_system_cleanup_event() -> None:
    runtime, _runtime_manager = _runtime([], registered_agents=["agent-main"])
    store = _FakeCronStore()
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=10.0,
    )

    result = executor.execute(
        {
            "job_id": "job-cleanup",
            "payload": {
                "kind": "systemEvent",
                "event_text": "prune_cron_runs",
                "kwargs": {"days": 7},
            },
        },
        {"run_id": "run-cleanup"},
    )

    assert result["status"] == "completed"
    assert result["summary"] == "Pruned 3 old cron runs."
    assert store.cutoffs


def test_cron_turn_executor_rejects_unregistered_agent() -> None:
    runtime, runtime_manager = _runtime(
        [],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=10.0,
    )

    result = executor.execute(
        {
            "job_id": "job-unknown",
            "agent_id": "other-agent",
            "payload": {"kind": "agentTurn", "message": "cron message"},
        },
        {"run_id": "run-unknown"},
    )

    assert result["error"] is True
    assert "not registered" in result["summary"]
    assert runtime_manager.submitted == []


def test_cron_turn_executor_watch_forwards_bounds_and_stages_progress() -> None:
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="Deployment is unhealthy.",
                metadata={
                    "watch_condition_met": "true",
                    "watch_summary": "Deployment is unhealthy.",
                },
            ),
            SimpleNamespace(
                final_text="Restarted the deployment.",
                metadata={
                    "tool_results": json.dumps(
                        [
                            {
                                "tool_name": "file.write",
                                "ok": True,
                                "call_id": "call-write",
                            },
                            {
                                "tool_name": "file.trash",
                                "ok": True,
                                "call_id": "call-trash",
                            },
                        ]
                    )
                },
            ),
        ],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    created_at = datetime.now(timezone.utc).isoformat()
    result = executor.execute(
        {
            "job_id": "job-watch",
            "payload": {
                "kind": "agentTurn",
                "message": "check deployment",
                "session_id": "watch:job-watch",
                "_openminion_watch": {
                    "description": "Watch deployment",
                    "alert_condition": "deployment becomes unhealthy",
                    "on_condition_action": "Run kubectl rollout restart deployment/app",
                    "checks_completed": 0,
                    "max_checks": 3,
                    "ttl_minutes": 60,
                    "timeout_seconds": 45,
                    "max_iterations": 3,
                    "allowed_tools": ["file.read", "web.fetch"],
                    "write_authorized": True,
                    "created_at": created_at,
                },
            },
        },
        {"run_id": "run-watch", "due_at": "2026-04-13T00:10:00Z"},
    )

    request = runtime_manager.submitted[0]
    assert request.session_id == "watch:job-watch"
    assert request.payload["timeout_seconds"] == 45
    assert request.meta["watch_job"] == "true"
    assert request.meta["watch_turn_kind"] == "check"
    assert request.meta["watch_allowed_tools"] == "file.read,web.fetch"
    action_request = runtime_manager.submitted[1]
    assert action_request.session_id == "watch:job-watch"
    assert action_request.meta["watch_job"] == "true"
    assert action_request.meta["watch_turn_kind"] == "action"
    assert action_request.meta["watch_write_authorized"] == "true"
    assert action_request.meta["watch_write_authorization_scope"] == "watch_job"
    assert "watch_allowed_tools" not in action_request.meta
    assert "Declared action: Run kubectl rollout restart deployment/app" in str(
        action_request.payload["message"]
    )
    assert "operator-authorized background write access" in str(
        action_request.payload["message"]
    )
    assert result["output"]["watch_condition_met"] is True
    assert result["output"]["watch_delivery_requested"] is True
    assert result["output"]["watch_terminal"] is True
    assert result["output"]["watch_action_executed"] is True
    assert result["output"]["watch_action_summary"] == "Restarted the deployment."
    assert result["summary"] == "Restarted the deployment."
    assert store.replaced_payloads[-1][0] == "job-watch"
    stored_watch = store.replaced_payloads[-1][1]["_openminion_watch"]
    assert stored_watch["write_audit"] == [
        {"tool_name": "file.write", "ok": True, "call_id": "call-write"},
        {"tool_name": "file.trash", "ok": True, "call_id": "call-trash"},
    ]


def test_cron_turn_executor_watch_without_trailer_fails_closed() -> None:
    store = _FakeCronStore()
    runtime, _runtime_manager = _runtime(
        [SimpleNamespace(final_text="Still checking.", metadata={})],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    created_at = datetime.now(timezone.utc).isoformat()
    result = executor.execute(
        {
            "job_id": "job-watch-open",
            "payload": {
                "kind": "agentTurn",
                "message": "check deployment",
                "_openminion_watch": {
                    "description": "Watch deployment",
                    "alert_condition": "deployment unhealthy",
                    "checks_completed": 0,
                    "max_checks": 3,
                    "created_at": created_at,
                },
            },
        },
        {"run_id": "run-open", "due_at": "2026-04-13T00:10:00Z"},
    )

    assert result["output"]["watch_condition_met"] is False
    assert result["output"]["watch_delivery_requested"] is False
    assert result["output"]["watch_terminal"] is False


def test_monitoring_watch_uses_exact_default_profile_and_stays_active() -> None:
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="Service is unhealthy.",
                metadata={
                    "watch_condition_met": "true",
                    "watch_summary": "Service is unhealthy.",
                },
            )
        ],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        _monitoring_job(),
        {"run_id": "run-open", "due_at": "2026-08-19T00:00:00Z"},
    )

    profile = runtime.tools.exposure_service.profile("ops_minimal")
    assert profile is not None
    request = runtime_manager.submitted[0]
    assert set(request.meta["watch_allowed_tools"].split(",")) == set(
        profile.tool_names
    )
    assert "exec.run" not in request.meta["watch_allowed_tools"]
    assert request.meta["watch_profile_id"] == "ops_minimal"
    assert request.meta["watch_target_id"] == "local"
    assert request.meta["target_id"] == "local"
    assert request.trusted_watch_context == {
        key: request.meta[key] for key in request.meta if key.startswith("watch_")
    }
    assert result["output"]["watch_delivery_requested"] is True
    assert result["output"]["watch_delivery_transition"] == "open"
    assert result["output"]["watch_terminal"] is False
    stored_watch = store.replaced_payloads[-1][1]["_openminion_watch"]
    assert stored_watch["last_condition_met"] is True
    assert stored_watch["last_accepted_observation"] == {
        "condition_met": True,
        "summary": "Service is unhealthy.",
    }
    assert stored_watch["last_alert_requested_at"]
    assert not any(
        event["event"] == "activated" for event in runtime.tools.exposure_service.events
    )


def test_monitoring_watch_repeat_cooldown_and_resolution() -> None:
    now = datetime.now(timezone.utc)
    cases = [
        (
            "true",
            True,
            now.isoformat(),
            False,
            "",
            True,
        ),
        (
            "true",
            True,
            (now - timedelta(hours=2)).isoformat(),
            True,
            "repeat",
            True,
        ),
        ("false", True, now.isoformat(), True, "resolved", False),
    ]
    for index, (
        condition,
        previous,
        last_requested,
        expected_delivery,
        expected_transition,
        expected_condition,
    ) in enumerate(cases):
        store = _FakeCronStore()
        runtime, _runtime_manager = _runtime(
            [
                SimpleNamespace(
                    final_text="monitoring result",
                    metadata={
                        "watch_condition_met": condition,
                        "watch_summary": "Accepted observation.",
                    },
                )
            ],
            registered_agents=["agent-main"],
            monitoring=True,
        )
        executor = CronTurnExecutor(
            runtime=runtime,
            cron_store=store,
            request_builder=_request_builder,
            timeout_s=90.0,
        )

        result = executor.execute(
            _monitoring_job(
                last_condition_met=previous,
                last_alert_requested_at=last_requested,
            ),
            {
                "run_id": f"run-transition-{index}",
                "due_at": "2026-08-19T00:00:00Z",
            },
        )

        assert result["output"]["watch_delivery_requested"] is expected_delivery
        assert result["output"]["watch_delivery_transition"] == expected_transition
        assert result["output"]["watch_terminal"] is False
        stored_watch = store.replaced_payloads[-1][1]["_openminion_watch"]
        assert stored_watch["last_condition_met"] is expected_condition


def test_monitoring_watch_invalid_result_preserves_condition_state() -> None:
    store = _FakeCronStore()
    runtime, _runtime_manager = _runtime(
        [SimpleNamespace(final_text="missing typed condition", metadata={})],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        _monitoring_job(
            last_condition_met=True,
            last_accepted_observation={
                "condition_met": True,
                "summary": "Service was unhealthy.",
            },
        ),
        {"run_id": "run-invalid", "due_at": "2026-08-19T00:00:00Z"},
    )

    assert result["output"]["watch_condition_valid"] is False
    assert result["output"]["watch_condition_met"] is True
    assert result["output"]["watch_delivery_requested"] is False
    stored_watch = store.replaced_payloads[-1][1]["_openminion_watch"]
    assert stored_watch["last_condition_met"] is True
    assert stored_watch["last_accepted_observation"] == {
        "condition_met": True,
        "summary": "Service was unhealthy.",
    }


def test_monitoring_watch_empty_summary_preserves_accepted_state() -> None:
    store = _FakeCronStore()
    runtime, _runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="Condition remains false.",
                metadata={"watch_condition_met": "true", "watch_summary": ""},
            )
        ],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        _monitoring_job(
            last_accepted_observation={
                "condition_met": False,
                "summary": "Service was healthy.",
            },
        ),
        {"run_id": "run-empty-summary", "due_at": "2026-08-19T00:00:00Z"},
    )

    stored_watch = store.replaced_payloads[-1][1]["_openminion_watch"]
    assert result["output"]["watch_condition_valid"] is False
    assert result["output"]["watch_condition_met"] is False
    assert result["output"]["watch_delivery_requested"] is False
    assert stored_watch["last_condition_met"] is False
    assert stored_watch["last_accepted_observation"] == {
        "condition_met": False,
        "summary": "Service was healthy.",
    }


def test_monitoring_watch_projects_atomic_previous_observation() -> None:
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="Service remains healthy.",
                metadata={
                    "watch_condition_met": "false",
                    "watch_summary": "Service remains healthy.",
                },
            )
        ],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    executor.execute(
        _monitoring_job(
            last_accepted_observation={
                "condition_met": False,
                "summary": "Service was healthy.",
            }
        ),
        {"run_id": "run-previous", "due_at": "2026-08-19T00:00:00Z"},
    )

    request = runtime_manager.submitted[0]
    assert request.meta["watch_previous_summary"] == "Service was healthy."
    assert request.meta["watch_previous_condition_met"] == "false"
    assert request.trusted_watch_context["watch_previous_summary"] == (
        "Service was healthy."
    )


def test_monitoring_watch_carries_ready_ready_blocked_history() -> None:
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="ready",
                metadata={
                    "watch_condition_met": "false",
                    "watch_summary": "status is ready",
                },
            ),
            SimpleNamespace(
                final_text="still ready",
                metadata={
                    "watch_condition_met": "false",
                    "watch_summary": "status is ready; timestamp changed",
                },
            ),
            SimpleNamespace(
                final_text="blocked",
                metadata={
                    "watch_condition_met": "true",
                    "watch_summary": "status changed from ready to blocked",
                },
            ),
        ],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )
    job = _monitoring_job()

    outcomes: list[bool] = []
    for index in range(3):
        result = executor.execute(
            job,
            {
                "run_id": f"run-transition-{index}",
                "due_at": f"2026-08-19T00:0{index}:00Z",
            },
        )
        outcomes.append(result["output"]["watch_condition_met"])
        job["payload"] = store.replaced_payloads[-1][1]

    assert outcomes == [False, False, True]
    assert runtime_manager.submitted[1].meta["watch_previous_summary"] == (
        "status is ready"
    )
    assert runtime_manager.submitted[2].meta["watch_previous_summary"] == (
        "status is ready; timestamp changed"
    )
    assert store.replaced_payloads[-1][1]["_openminion_watch"][
        "last_accepted_observation"
    ] == {
        "condition_met": True,
        "summary": "status changed from ready to blocked",
    }


def test_monitoring_watch_unavailable_target_preserves_state_before_turn() -> None:
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    runtime.ops_service = OpsService()
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        _monitoring_job(last_condition_met=True),
        {"run_id": "run-unavailable", "due_at": "2026-08-19T00:00:00Z"},
    )

    assert runtime_manager.submitted == []
    assert result["error"] is True
    assert result["metadata"]["watch_preflight_reason"] == "watch_target_unavailable"
    assert result["output"]["watch_condition_valid"] is False
    assert result["output"]["watch_condition_met"] is True
    stored_watch = store.replaced_payloads[-1][1]["_openminion_watch"]
    assert stored_watch["last_condition_met"] is True


def test_monitoring_watch_max_checks_closes_without_resolution() -> None:
    store = _FakeCronStore()
    runtime, _runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="Service is healthy.",
                metadata={"watch_condition_met": "false"},
            )
        ],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    result = executor.execute(
        _monitoring_job(
            last_condition_met=True,
            checks_completed=1,
            max_checks=2,
        ),
        {"run_id": "run-close", "due_at": "2026-08-19T00:00:00Z"},
    )

    assert result["output"]["watch_terminal"] is True
    assert result["output"]["watch_terminal_reason"] == "max_checks_reached"
    assert result["output"]["watch_delivery_transition"] == ""


def test_monitoring_watch_ttl_closure_preserves_open_condition() -> None:
    runtime, runtime_manager = _runtime(
        [],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=_FakeCronStore(),
        request_builder=_request_builder,
        timeout_s=90.0,
    )
    job = _monitoring_job(last_condition_met=True)
    job["created_at"] = "2020-01-01T00:00:00+00:00"
    payload = dict(job["payload"])
    watch = dict(payload["_openminion_watch"])
    watch["created_at"] = "2020-01-01T00:00:00+00:00"
    payload["_openminion_watch"] = watch
    job["payload"] = payload

    result = executor.execute(
        job,
        {"run_id": "run-ttl", "due_at": "2026-08-19T00:00:00Z"},
    )

    assert runtime_manager.submitted == []
    assert result["output"]["watch_terminal_reason"] == "ttl_expired"
    assert result["output"]["watch_condition_met"] is True
    assert result["output"]["watch_condition_valid"] is False


def test_monitoring_watch_reconstructs_hidden_profile_activation() -> None:
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [SimpleNamespace(final_text="ok", metadata={"watch_condition_met": "false"})],
        registered_agents=["agent-main"],
        monitoring=True,
    )
    runtime.tools.exposure_service.register_profiles(
        [
            ToolExposureProfile(
                profile_id="monitor_read",
                title="Monitor read",
                summary="One hidden read tool.",
                tool_names=frozenset({"file.read"}),
            )
        ]
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    executor.execute(
        _monitoring_job(profile_id="monitor_read"),
        {"run_id": "run-hidden", "due_at": "2026-08-19T00:00:00Z"},
    )

    assert runtime_manager.submitted[0].meta["watch_allowed_tools"] == "file.read"
    events = runtime.tools.exposure_service.events
    assert [event["event"] for event in events[-2:]] == ["activated", "deactivated"]
    assert events[-2]["target_id"] == "local"
    assert events[-2]["task_id"] == "job-monitor"


def test_watch_target_binding_rejects_mismatch_before_invocation() -> None:
    with pytest.raises(ToolRuntimeError) as exc:
        enforce_watch_target_binding(
            {"target_id": "other"},
            {"watch_target_id": "local"},
        )

    assert exc.value.details["reason_code"] == "watch_target_mismatch"


def test_cron_turn_executor_watch_does_not_fire_action_when_condition_is_false() -> (
    None
):
    store = _FakeCronStore()
    runtime, runtime_manager = _runtime(
        [
            SimpleNamespace(
                final_text="Deployment is healthy.",
                metadata={
                    "watch_condition_met": "false",
                    "watch_summary": "Deployment is healthy.",
                },
            )
        ],
        registered_agents=["agent-main"],
    )
    executor = CronTurnExecutor(
        runtime=runtime,
        cron_store=store,
        request_builder=_request_builder,
        timeout_s=90.0,
    )

    created_at = datetime.now(timezone.utc).isoformat()
    result = executor.execute(
        {
            "job_id": "job-watch-no-action",
            "payload": {
                "kind": "agentTurn",
                "message": "check deployment",
                "_openminion_watch": {
                    "description": "Watch deployment",
                    "alert_condition": "deployment unhealthy",
                    "on_condition_action": "Restart the deployment",
                    "checks_completed": 0,
                    "max_checks": 3,
                    "created_at": created_at,
                },
            },
        },
        {"run_id": "run-no-action", "due_at": "2026-04-13T00:10:00Z"},
    )

    assert len(runtime_manager.submitted) == 1
    assert result["output"]["watch_condition_met"] is False
    assert result["output"]["watch_action_executed"] is False
    assert result["output"]["watch_action_summary"] == ""


def test_cron_delivery_bridge_routes_announce_to_origin_session() -> None:
    runtime, _runtime_manager = _runtime([], registered_agents=["agent-main"])
    bridge = CronDeliveryBridge(runtime=runtime)

    bridge.deliver(
        "announce",
        "last",
        {
            "job_id": "job-abc",
            "payload": {
                "kind": "agentTurn",
                "message": "cron message",
                "_openminion_origin": {
                    "session_id": "sess-123",
                    "conversation_id": "conv-123",
                    "thread_id": "thread-123",
                    "attach_id": "att-123",
                },
            },
        },
        {"run_id": "run-def", "due_at": "2026-03-20T00:00:00Z"},
        {"summary": "scheduled result"},
    )

    assert runtime.sessions.messages
    message = runtime.sessions.messages[-1]
    assert message["session_id"] == "sess-123"
    assert message["conversation_id"] == "conv-123"
    assert message["thread_id"] == "thread-123"
    assert message["attach_id"] == "att-123"
    assert message["body"] == "scheduled result"

    assert runtime.sessions.events
    event = runtime.sessions.events[-1]
    assert event["session_id"] == "sess-123"
    assert event["event_type"] == "cron.announce"
    assert event["payload"]["conversation_id"] == "conv-123"


def test_cron_delivery_bridge_surfaces_unroutable_announce() -> None:
    runtime, _runtime_manager = _runtime([], registered_agents=["agent-main"])
    bridge = CronDeliveryBridge(runtime=runtime)

    with pytest.raises(
        RuntimeError, match="cron announce delivery route is unavailable"
    ):
        bridge.deliver(
            "announce",
            "last",
            {
                "job_id": "job-abc",
                "payload": {"kind": "agentTurn", "message": "cron message"},
            },
            {"run_id": "run-def", "due_at": "2026-03-20T00:00:00Z"},
            {"summary": "scheduled result"},
        )

    assert runtime.sessions.messages == []
    assert runtime.sessions.events == []
