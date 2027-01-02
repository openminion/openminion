from __future__ import annotations

import time
from threading import Barrier, Event
from unittest.mock import Mock

import pytest

from openminion.modules.brain.adapters.llm.runtime import LlmctlAdapter
from openminion.modules.brain.adapters.session import LocalSessionStore
from openminion.modules.brain.diagnostics.usage import llm_usage_scope
from openminion.modules.brain.execution.orchestrate.handler import (
    OrchestrateMode,
)
from openminion.modules.brain.execution.orchestrate.parallel import (
    ConservativeSideEffectPolicy,
    ContinueOnErrorPolicy,
    DefaultConcurrencyPolicy,
    EvenSplitBudgetAllocator,
    ParallelExecutionStrategy,
)
from openminion.modules.brain.execution.orchestrate.strategies import FailFastPolicy
from openminion.modules.brain.schemas import (
    ActDecision,
    ActionError,
    ExecutionTargetPayload,
)
from openminion.modules.llm.schemas import LLMResponse, UsageInfo
from openminion.modules.runtime.sync import raise_if_cancelled
from openminion.services.brain.post_execution.usage import (
    collect_llm_call_events,
    summarize_llm_usage,
)

from .test_decompose_integration import _ctx, _execute_until_runtime_stop, _mode_result


def test_parallel_execution_strategy_runs_independent_subtasks_concurrently(
    monkeypatch,
    tmp_path,
) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "Alpha", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "Beta", "suggested_mode": "act"},
            {"subtask_id": "c", "goal": "Gamma", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="plan-a",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["a"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="plan-b",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["b"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="plan-c",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["c"],
            ),
        ],
    )
    ctx._services.runner.llm_api.answer = "parallel summary"
    started_together = Barrier(3, timeout=5)
    completed: list[str] = []
    runner.session_api = LocalSessionStore(tmp_path)
    client = Mock()
    client.call.return_value = LLMResponse(
        ok=True,
        provider="fixture",
        model="local",
        output_text='{"kind":"local"}',
        usage=UsageInfo(input_tokens=4, output_tokens=2),
        cost_usd=0,
    )

    def _fake_invoke(runner, *, user_input, **kwargs):
        started_together.wait()
        LlmctlAdapter(client).call_structured(
            model="local", purpose="act", context={}, schema=ExecutionTargetPayload
        )
        completed.append(user_input)
        return _mode_result(ctx.state, f"done:{user_input}")

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        _fake_invoke,
    )

    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(
            side_effect_policy=ConservativeSideEffectPolicy(
                parallel_writes_enabled=True
            )
        ),
        allocator=EvenSplitBudgetAllocator(),
    )
    with llm_usage_scope(runner.session_api, "s", "trace", "run"):
        result = mode.execute(ctx)

    assert len(completed) == 3
    events = collect_llm_call_events(
        runner=runner, session_id="s", trace_id="trace", run_id="run"
    )
    assert len(events) == client.call.call_count == 3
    assert summarize_llm_usage(events)["total_tokens_used"] == 18
    assert all(event["payload"]["cost_usd"] == 0 for event in events)
    assert result.message == "parallel summary"
    assert [
        item["subtask_id"] for item in result.action_result.outputs["subtask_results"]
    ] == [
        "a",
        "b",
        "c",
    ]


def test_parallel_execution_strategy_respects_dependency_levels(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "B", "suggested_mode": "act"},
            {
                "subtask_id": "c",
                "goal": "C",
                "suggested_mode": "act",
                "depends_on": ["a"],
            },
            {
                "subtask_id": "d",
                "goal": "D",
                "suggested_mode": "act",
                "depends_on": ["b"],
            },
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="a",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["a"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="b",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["b"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="c",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["c"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="d",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["d"],
            ),
        ],
    )
    ctx._services.runner.llm_api.answer = "dependency summary"
    level_barriers = [Barrier(2, timeout=5), Barrier(2, timeout=5)]
    starts: dict[str, float] = {}
    ends: dict[str, float] = {}

    def _fake_invoke(self, *, state, decision, user_input, logger, depth=0):
        del self, state, decision, logger, depth
        label = user_input.split("Subtask goal: ", 1)[1].strip()
        starts[label] = time.monotonic()
        level_barriers[0 if label in {"A", "B"} else 1].wait()
        ends[label] = time.monotonic()
        return _mode_result(ctx.state, label)

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        lambda runner, *, state, decision, user_input, logger, depth=0: _fake_invoke(
            None,
            state=state,
            decision=decision,
            user_input=user_input,
            logger=logger,
            depth=depth,
        ),
    )

    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(
            side_effect_policy=ConservativeSideEffectPolicy(
                parallel_writes_enabled=True
            )
        ),
        allocator=EvenSplitBudgetAllocator(),
    )
    result = mode.execute(ctx)

    assert set(ends) == {"A", "B", "C", "D"}
    assert starts["C"] >= ends["A"]
    assert starts["D"] >= ends["B"]
    assert [
        item["subtask_id"] for item in result.action_result.outputs["subtask_results"]
    ] == [
        "a",
        "b",
        "c",
        "d",
    ]


def test_parallel_dependency_context_uses_declared_order(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "B", "suggested_mode": "act"},
            {
                "subtask_id": "c",
                "goal": "C",
                "suggested_mode": "act",
                "depends_on": [" a ", "a", " b "],
            },
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code=label.lower(),
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=[label.lower()],
            )
            for label in ("A", "B", "C")
        ],
    )
    child_c_input = ""

    def _fake_invoke(*, state, decision, user_input, logger, depth=0):
        nonlocal child_c_input
        del state, decision, logger, depth
        label = user_input.rsplit("Subtask goal: ", 1)[1].strip()
        if label == "A":
            time.sleep(0.05)
        if label == "C":
            child_c_input = user_input
        return _mode_result(ctx.state, f"output-{label}")

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        lambda runner, **kwargs: _fake_invoke(**kwargs),
    )

    OrchestrateMode(
        strategy=ParallelExecutionStrategy(
            side_effect_policy=ConservativeSideEffectPolicy(
                parallel_writes_enabled=True
            )
        ),
        allocator=EvenSplitBudgetAllocator(),
    ).execute(ctx)

    assert child_c_input.index('"subtask_id": "a"') < child_c_input.index(
        '"subtask_id": "b"'
    )
    assert child_c_input.count('"subtask_id": "a"') == 1


def test_parallel_execution_strategy_falls_back_to_sequential_when_unsafe(
    monkeypatch,
) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "write",
                "goal": "Write file",
                "suggested_mode": "act",
            },
            {"subtask_id": "reply", "goal": "Reply", "suggested_mode": "respond"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="write",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["write"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="reply",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["reply"],
            ),
        ],
    )
    ctx._services.runner.llm_api.answer = "unsafe summary"
    starts: dict[str, float] = {}
    ends: dict[str, float] = {}

    def _fake_invoke(self, *, state, decision, user_input, logger, depth=0):
        del self, state, decision, logger, depth
        label = user_input.split("Subtask goal: ", 1)[1].strip()
        starts[label] = time.monotonic()
        time.sleep(0.04)
        ends[label] = time.monotonic()
        return _mode_result(ctx.state, label)

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        lambda runner, *, state, decision, user_input, logger, depth=0: _fake_invoke(
            None,
            state=state,
            decision=decision,
            user_input=user_input,
            logger=logger,
            depth=depth,
        ),
    )

    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(
            concurrency_policy=DefaultConcurrencyPolicy(
                max_workers_config=3, enabled=True
            ),
            side_effect_policy=ConservativeSideEffectPolicy(
                parallel_writes_enabled=False
            ),
        ),
        allocator=EvenSplitBudgetAllocator(),
    )
    mode.execute(ctx)

    assert starts["Reply"] >= ends["Write file"]


@pytest.mark.parametrize("retry", [False, True])
def test_diamond_requires_both_branches_and_keeps_completed_work(
    monkeypatch, retry
) -> None:
    ctx, runner, _ = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A"},
            {
                "subtask_id": "b",
                "goal": "B",
                "depends_on": ["a"],
                "inputs": {"target_agent_id": "agent.reader"},
            },
            {"subtask_id": "c", "goal": "C", "depends_on": ["a"]},
            {"subtask_id": "d", "goal": "D", "depends_on": ["b", "c"]},
        ],
        failure_decisions=[{"disposition": "retry_once" if retry else "continue"}],
    )
    runner.agent_registry = {"agent.reader": {"state": "healthy"}}
    calls = []

    def invoke(runner, *, state, **kwargs):
        calls.append(state.goal)
        if state.goal == "B" and calls.count("B") == 1:
            rejected = _mode_result(state, "No target", failed=True)
            rejected.action_result.error = ActionError(
                code="DELEGATE_TARGET_INVALID", message="No target"
            )
            return rejected
        return _mode_result(state, state.goal)

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        invoke,
    )
    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(),
        failure_policy=ContinueOnErrorPolicy(),
    )
    result = mode.execute(ctx)
    assert calls == (["A", "B", "C", "B", "D"] if retry else ["A", "B", "C"])
    assert result.status == ("done" if retry else "failed")
    children = result.action_result.outputs["subtask_results"]
    assert [child["subtask_id"] for child in children] == ["a", "b", "c", "d"]
    assert children[-1]["status"] == ("completed" if retry else "skipped")
    if not retry:
        assert "b" in children[-1]["error"]
        assert "d" not in ctx.state.child_tasks


def test_two_failures_skip_transitive_dependencies_without_second_decision(
    monkeypatch,
) -> None:
    ctx, runner, _ = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A"},
            {"subtask_id": "b", "goal": "B"},
            {"subtask_id": "c", "goal": "C", "depends_on": ["a", "b"]},
            {"subtask_id": "d", "goal": "D", "depends_on": ["c"]},
        ],
        failure_decisions=[{"disposition": "continue"}],
    )
    barrier = Barrier(2, timeout=5)
    calls = []

    def invoke(runner, *, state, **kwargs):
        calls.append(state.goal)
        barrier.wait()
        return _mode_result(state, state.goal, failed=True)

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        invoke,
    )
    result = OrchestrateMode(
        strategy=ParallelExecutionStrategy(
            side_effect_policy=ConservativeSideEffectPolicy(
                parallel_writes_enabled=True
            )
        ),
    ).execute(ctx)
    assert sorted(calls) == ["A", "B"]
    assert result.status == "failed"
    assert [c["status"] for c in result.action_result.outputs["subtask_results"]] == [
        "failed",
        "failed",
        "skipped",
        "skipped",
    ]
    assert sum(c["schema"] == "ChildFailureDecision" for c in runner.llm_api.calls) == 1
    aggregate = ctx.state.module_state["delegation_policy"]["aggregations"][0][
        "aggregation"
    ]
    assert aggregate["failure_count"] == aggregate["skipped_count"] == 2


def test_stop_after_last_child_retains_results_without_synthesis(monkeypatch) -> None:
    ctx, runner, _ = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A"},
            {"subtask_id": "b", "goal": "B", "depends_on": ["a"]},
        ]
    )

    def invoke(runner, *, state, **kwargs):
        ctx.options.decompose_cancel_requested = state.goal == "B"
        return _mode_result(state, state.goal)

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        invoke,
    )
    mode = OrchestrateMode(strategy=ParallelExecutionStrategy())
    result = mode.execute(ctx)

    assert result.status == "failed"
    assert result.action_result.outputs["completed_subtasks"] == 2
    assert result.action_result.error.code == "orchestrate_cancelled"
    assert not runner.llm_api.calls
    assert not mode.validate(ctx).should_retry


@pytest.fixture
def two_workers_with_queue():
    ctx, runner, _ = _ctx(
        subtasks=[
            {"subtask_id": label, "goal": label, "suggested_mode": "act"}
            for label in "ABC"
        ],
        failure_decisions=[{"disposition": "stop"}],
    )
    strategy = ParallelExecutionStrategy(
        concurrency_policy=DefaultConcurrencyPolicy(max_workers_config=2),
        side_effect_policy=ConservativeSideEffectPolicy(parallel_writes_enabled=True),
    )
    return ctx, runner, strategy


@pytest.mark.parametrize("parent_stop", [True, False])
def test_parallel_stop_drains_running_child_without_starting_queue(
    monkeypatch, parent_stop, two_workers_with_queue
) -> None:
    ctx, runner, strategy = two_workers_with_queue
    started = Barrier(2, timeout=5)
    stop_observed = Event()
    pending_input = Event()
    calls = []

    class FailFast(FailFastPolicy):
        def on_failure(self, *, subtask, result):
            stop_observed.set()
            return super().on_failure(subtask=subtask, result=result)

    def take_pending_input(*args):
        pending = pending_input.is_set()
        pending_input.clear()
        return pending

    monkeypatch.setattr(
        runner.session_api, "has_pending_user_input", take_pending_input
    )

    def invoke(runner, *, state, **kwargs):
        calls.append(state.goal)
        if state.goal != "C":
            started.wait()
        if state.goal == "B" and parent_stop:
            pending_input.set()
            stop_observed.set()
        if state.goal == "A":
            assert stop_observed.wait(timeout=5)
        return _mode_result(
            state,
            state.goal,
            failed=state.goal == "B" and not parent_stop,
            tokens_used=10,
        )

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        invoke,
    )
    mode = OrchestrateMode(
        strategy=strategy,
        allocator=EvenSplitBudgetAllocator(),
        failure_policy=FailFast(),
    )
    result = mode.execute(ctx)

    assert sorted(calls) == ["A", "B"]
    assert result.status == "failed"
    assert ctx.state.budgets_remaining.tokens == 5980
    aggregate = ctx.state.module_state["delegation_policy"]["aggregations"][0][
        "aggregation"
    ]
    assert aggregate["child_ids"] == ["A", "B", "C"]
    assert aggregate["canceled_count"] == 1
    assert aggregate["failure_count"] == (0 if parent_stop else 1)
    assert not aggregate["completed_required"]
    outputs = result.action_result.outputs
    assert [(r["subtask_id"], r["status"]) for r in outputs["subtask_results"]] == [
        ("A", "completed"),
        ("B", "completed" if parent_stop else "failed"),
        ("C", "cancelled"),
    ]
    if parent_stop:
        assert not runner.llm_api.calls
    else:
        assert outputs["child_recovery"]["failed_subtask_id"] == "B"


def test_runtime_stop_interrupts_both_workers_before_queued_child(
    monkeypatch, two_workers_with_queue
):
    ctx, runner, strategy = two_workers_with_queue
    stop = Event()
    started = Barrier(2, action=stop.set, timeout=5)
    calls = []
    initial_tokens = ctx.state.budgets_remaining.tokens

    def invoke(runner, *, state, **kwargs):
        calls.append(state.goal)
        state.budgets_remaining.tokens -= 7
        started.wait()
        raise_if_cancelled()
        pytest.fail("worker did not inherit the parent stop")

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        invoke,
    )
    mode = OrchestrateMode(strategy=strategy, allocator=EvenSplitBudgetAllocator())
    outcome = _execute_until_runtime_stop(mode, ctx, stop)
    assert sorted(calls) == ["A", "B"]
    assert initial_tokens - ctx.state.budgets_remaining.tokens == 14
    assert [r["status"] for r in outcome.outputs["subtask_results"]] == [
        "cancelled"
    ] * 3
    assert not runner.llm_api.calls


def test_parallel_stop_during_workspace_setup_blocks_first_invocation(
    monkeypatch,
) -> None:
    ctx, runner, _ = _ctx(subtasks=[{"subtask_id": key, "goal": key} for key in "AB"])
    setup = Barrier(2, timeout=5)
    observed = Event()
    invoked = []

    def allocate(*, subtask, child_state, task_manager):
        assert task_manager is runner.task_manager
        setup.wait()
        if subtask.subtask_id == "A":
            assert observed.wait(timeout=5)

    def take_pending_input(*args):
        if invoked and not observed.is_set():
            observed.set()
            return True
        return False

    def invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        result = _mode_result(state, state.goal)
        if state.goal == "B":
            result.status = "continue"
        return result

    owner = "openminion.modules.brain.execution.orchestrate.handler"
    monkeypatch.setattr(
        runner.session_api, "has_pending_user_input", take_pending_input
    )
    monkeypatch.setattr(f"{owner}.allocate_child_worktree", allocate)
    monkeypatch.setattr(f"{owner}.invoke_decision_direct", invoke)
    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(
            side_effect_policy=ConservativeSideEffectPolicy(
                parallel_writes_enabled=True
            )
        )
    )
    result = mode.execute(ctx)

    assert observed.is_set()
    assert invoked == ["B"]
    assert result.action_result.error.code == "orchestrate_cancelled"
    assert [r["status"] for r in result.action_result.outputs["subtask_results"]] == [
        "cancelled",
        "cancelled",
    ]
    assert not runner.llm_api.calls


def test_parallel_execution_strategy_continue_on_error_keeps_all_results(
    monkeypatch,
) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "B", "suggested_mode": "act"},
            {"subtask_id": "c", "goal": "C", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="a",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["a"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="b",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["b"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="c",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["c"],
            ),
        ],
    )
    ctx._services.runner.llm_api.answer = "complete summary"

    def _fake_invoke(self, *, state, decision, user_input, logger, depth=0):
        del self, state, decision, logger, depth
        if user_input.endswith("B"):
            return _mode_result(ctx.state, "boom", failed=True)
        time.sleep(0.03)
        return _mode_result(ctx.state, user_input)

    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        lambda runner, *, state, decision, user_input, logger, depth=0: _fake_invoke(
            None,
            state=state,
            decision=decision,
            user_input=user_input,
            logger=logger,
            depth=depth,
        ),
    )

    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(),
        allocator=EvenSplitBudgetAllocator(),
        failure_policy=ContinueOnErrorPolicy(),
    )
    result = mode.execute(ctx)

    subtask_results = result.action_result.outputs["subtask_results"]
    assert len(subtask_results) == 3
    assert [item["subtask_id"] for item in subtask_results] == ["a", "b", "c"]
    assert len([item for item in subtask_results if item["status"] == "failed"]) == 1
    validation = mode.validate(ctx)
    assert validation is not None
    assert validation.passed is False
    assert validation.code == "orchestrate_subtask_failed"


def test_parallel_execution_strategy_rejects_cyclic_dependencies() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "a",
                "goal": "A",
                "suggested_mode": "act",
                "depends_on": ["b"],
            },
            {
                "subtask_id": "b",
                "goal": "B",
                "suggested_mode": "act",
                "depends_on": ["a"],
            },
        ]
    )

    preparation = OrchestrateMode(
        strategy=ParallelExecutionStrategy(),
        allocator=EvenSplitBudgetAllocator(),
    ).prepare(ctx)

    assert preparation.mode_result is not None
    assert "cyclic" in preparation.mode_result.message.lower()
