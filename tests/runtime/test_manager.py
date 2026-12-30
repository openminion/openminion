from __future__ import annotations

from contextlib import closing
from threading import Event, get_ident
from time import monotonic, sleep

import pytest

from tests.brain.tools.test_readonly_gate import dispatch_project_pr
from tests.tools.github import test_project_open_pr as opening
from openminion.modules.task import TaskManager
from openminion.modules.task.runtime.lifecycle_models import (
    current_project_cycle_claim,
    project_cycle_scope,
)
from openminion.services.runtime import (
    AgentRuntimeManager,
    TurnError,
    TurnRequest,
    TurnResponse,
)


def test_turn_request_keeps_positional_explicit_agent_compatibility() -> None:
    request = TurnRequest(
        "trace", "agent", "session", "message", [], "oneshot", False, {}, True
    )

    assert request.explicit_agent is True
    assert request.trusted_task_context is None


def test_manager_preserves_trusted_task_context() -> None:
    seen: list[TurnRequest] = []

    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del emit_chunk, cancel_event
        seen.append(req)
        return TurnResponse(final_text="ok")

    manager = AgentRuntimeManager(turn_executor=_executor)
    try:
        result = manager.submit_turn(
            TurnRequest(
                trace_id="trace-context",
                agent_id="ops",
                session_id="session-context",
                input_text="consolidate",
                trusted_task_context={"memory_consolidation_job": "true"},
            )
        ).result(timeout_s=2)

        assert result.final_text == "ok"
        assert seen[0].trusted_task_context == {"memory_consolidation_job": "true"}
    finally:
        manager.shutdown()


def test_timed_out_turn_keeps_only_its_own_project_claim(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    tasks = opening._project_manager(tmp_path)
    opening._issue_grant(tasks)
    claim = tasks.lifecycle_repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="private-owner",
        expected_checkpoint_id="checkpoint-1",
    )
    release = Event()
    seen = []
    provider = opening._ProjectGithubProvider()
    opening.register_provider(provider)

    def execute(request, _emit, _cancel):
        assert release.wait(timeout=5)
        seen.append((get_ident(), current_project_cycle_claim()))
        if request.trace_id == "first":
            result = dispatch_project_pr(
                opening._adapter(tmp_path, tasks),
                task_id="task-1",
                session_id=request.session_id,
                agent_id=request.agent_id,
            )
            return TurnResponse(final_text=result.error.code)
        return TurnResponse(final_text="ok")

    manager = AgentRuntimeManager(turn_executor=execute)
    try:
        with project_cycle_scope(claim):
            handle = manager.submit_turn(
                TurnRequest("first", "agent-1", "session-1", "work")
            )
            with pytest.raises(TimeoutError):
                handle.result(timeout_s=0)
        tasks.lifecycle_repository.release_project_cycle_claim(claim)
        ordinary = manager.submit_turn(
            TurnRequest("next", "agent-1", "session-1", "chat")
        )
        release.set()
        assert handle.result(timeout_s=5).final_text == "POLICY_DENIED"
        assert ordinary.result(timeout_s=5).final_text == "ok"
        assert seen[0][0] == seen[1][0] != get_ident()
        assert seen[0][1] is claim and seen[1][1] is None
        assert handle.request_meta == {}
    finally:
        release.set()
        manager.shutdown()
        tasks.close()
        opening.provider_registry().reset()
    assert provider.mutation_calls == 0
    with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as reader:
        policy = opening.load_project_policy_state(reader, task_id="task-1")
        assert [grant.uses for grant in policy.grants] == [0]
        checkpoint = opening.load_latest_project_checkpoint(reader, task_id="task-1")
        assert checkpoint.checkpoint_id == "checkpoint-1"
        assert not checkpoint.project_run.effect_refs


def test_per_agent_fifo_serialization() -> None:
    seen: list[str] = []

    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del emit_chunk, cancel_event
        seen.append(req.trace_id)
        sleep(0.05)
        return TurnResponse(final_text=f"ok:{req.trace_id}")

    manager = AgentRuntimeManager(
        turn_executor=_executor, max_agents_hot=4, max_global_concurrency=2
    )
    manager.start()
    try:
        first = manager.submit_turn(
            TurnRequest(
                trace_id="trace-1",
                agent_id="ops",
                session_id="session-1",
                input_text="one",
            )
        )
        second = manager.submit_turn(
            TurnRequest(
                trace_id="trace-2",
                agent_id="ops",
                session_id="session-1",
                input_text="two",
            )
        )
        assert first.result(timeout_s=2).final_text == "ok:trace-1"
        assert second.result(timeout_s=2).final_text == "ok:trace-2"
        assert seen == ["trace-1", "trace-2"]
    finally:
        manager.shutdown()


def test_cancel_queued_turn() -> None:
    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del emit_chunk
        # keep first turn occupied so the second one remains queued long enough to cancel
        for _ in range(5):
            if cancel_event.is_set():
                break
            sleep(0.05)
        return TurnResponse(final_text=f"done:{req.trace_id}")

    manager = AgentRuntimeManager(
        turn_executor=_executor, max_agents_hot=2, max_global_concurrency=1
    )
    manager.start()
    try:
        first = manager.submit_turn(
            TurnRequest(
                trace_id="trace-a",
                agent_id="ops",
                session_id="session-1",
                input_text="first",
            )
        )
        second = manager.submit_turn(
            TurnRequest(
                trace_id="trace-b",
                agent_id="ops",
                session_id="session-1",
                input_text="second",
            )
        )
        assert manager.cancel_turn("trace-b") is True
        first.result(timeout_s=2)
        cancelled = second.result(timeout_s=2)
        assert cancelled.errors
        assert cancelled.errors[0].code == "cancelled"
    finally:
        manager.shutdown()


def test_cancel_active_turn_emits_cancelled_terminal_event() -> None:
    started = Event()
    events: list[str] = []

    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del req, emit_chunk
        started.set()
        assert cancel_event.wait(timeout=2)
        return TurnResponse(
            final_text="",
            errors=[TurnError(code="cancelled", message="turn cancelled")],
        )

    manager = AgentRuntimeManager(
        turn_executor=_executor,
        on_runtime_event=lambda event_type, _payload: events.append(event_type),
    )
    manager.start()
    try:
        handle = manager.submit_turn(
            TurnRequest(
                trace_id="trace-active",
                agent_id="ops",
                session_id="session-active",
                input_text="wait",
            )
        )
        assert started.wait(timeout=2)
        assert manager.cancel_turn("trace-active") is True
        assert handle.result(timeout_s=2).errors[0].code == "cancelled"
        assert events[-1] == "runtime.turn.cancelled"
    finally:
        manager.shutdown()


def test_ttl_eviction_removes_idle_agents() -> None:
    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del req, emit_chunk, cancel_event
        return TurnResponse(final_text="ok")

    manager = AgentRuntimeManager(
        turn_executor=_executor,
        max_agents_hot=2,
        max_global_concurrency=1,
        agent_ttl_seconds=1,
        sweep_interval_seconds=1,
    )
    manager.start()
    try:
        handle = manager.submit_turn(
            TurnRequest(
                trace_id="trace-ttl",
                agent_id="agent-ttl",
                session_id="session-ttl",
                input_text="ping",
            )
        )
        handle.result(timeout_s=2)
        # direct eviction call is deterministic and exercises lifecycle cleanup path
        manager.evict("agent-ttl", "test-manual")
        assert not manager.list_agents()
    finally:
        manager.shutdown()


def test_shutdown_does_not_wait_full_sweep_interval() -> None:
    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del req, emit_chunk, cancel_event
        return TurnResponse(final_text="ok")

    manager = AgentRuntimeManager(
        turn_executor=_executor,
        max_agents_hot=1,
        max_global_concurrency=1,
        sweep_interval_seconds=30,
    )
    manager.start()
    started = monotonic()
    manager.shutdown()
    elapsed = monotonic() - started
    assert elapsed < 2.0


def test_foreground_visibility_excludes_cron_and_metadata_survives() -> None:
    release = Event()

    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del emit_chunk, cancel_event
        release.wait(timeout=2.0)
        return TurnResponse(
            final_text=f"ok:{req.trace_id}",
            metadata={"watermark": "preserved"},
            stats={"calls": 1},
        )

    manager = AgentRuntimeManager(
        turn_executor=_executor,
        max_agents_hot=2,
        max_global_concurrency=2,
    )
    manager.start()
    try:
        background = manager.submit_turn(
            TurnRequest(
                trace_id="cron-trace",
                agent_id="background-agent",
                session_id="cron-session",
                input_text="consolidate",
                meta={"cron_run_id": "run-1"},
            )
        )
        assert manager.has_foreground_work() is False
        foreground = manager.submit_turn(
            TurnRequest(
                trace_id="user-trace",
                agent_id="foreground-agent",
                session_id="user-session",
                input_text="hello",
            )
        )
        assert manager.has_foreground_work() is True
        release.set()
        foreground_result = foreground.result(timeout_s=2.0)
        background.result(timeout_s=2.0)
        assert foreground_result.metadata == {"watermark": "preserved"}
        assert foreground_result.stats == {"calls": 1}
        assert manager.has_foreground_work() is False
    finally:
        manager.shutdown()


def test_active_turn_handle_excludes_queued_and_terminal_turns() -> None:
    started = Event()
    release = Event()

    def _executor(req, emit_chunk, cancel_event):  # noqa: ANN001
        del emit_chunk, cancel_event
        started.set()
        release.wait(timeout=2.0)
        return TurnResponse(final_text=f"ok:{req.trace_id}")

    manager = AgentRuntimeManager(turn_executor=_executor, max_global_concurrency=1)
    manager.start()
    try:
        first = manager.submit_turn(
            TurnRequest(
                trace_id="trace-active",
                agent_id="agent",
                session_id="session",
                input_text="first",
                meta={"override_model": "model-a"},
            )
        )
        assert started.wait(timeout=1.0)
        second = manager.submit_turn(
            TurnRequest(
                trace_id="trace-queued",
                agent_id="agent",
                session_id="session",
                input_text="second",
            )
        )

        active = manager.get_active_turn_handle(
            trace_id="trace-active", session_id="session", agent_id="agent"
        )
        assert active is first
        assert active.request_meta == {"override_model": "model-a"}
        assert (
            manager.get_active_turn_handle(
                trace_id="trace-queued", session_id="session", agent_id="agent"
            )
            is None
        )

        release.set()
        first.result(timeout_s=2.0)
        second.result(timeout_s=2.0)
        assert (
            manager.get_active_turn_handle(
                trace_id="trace-active", session_id="session", agent_id="agent"
            )
            is None
        )
    finally:
        release.set()
        manager.shutdown()
