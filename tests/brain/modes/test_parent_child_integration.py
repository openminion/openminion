from __future__ import annotations

import pytest

from openminion.modules.brain.constants import BRAIN_INTERNAL_MODE_ACT_RESEARCH
from openminion.modules.brain.execution.orchestrate.handler import (
    OrchestrateMode,
)
from openminion.modules.brain.execution.orchestrate.strategies import (
    AllInlinePromoter,
    BlockingWait,
    HeuristicPromoter,
)
from openminion.modules.brain.schemas import (
    ActDecision,
    ExecutionTargetPayload,
    RespondDecision,
)
from .test_decompose_integration import _ctx, _mode_result


def _patch_invoke(monkeypatch, callback) -> None:
    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        lambda runner, *, state, decision, user_input, logger, depth=0: callback(
            state=state,
            decision=decision,
            user_input=user_input,
            logger=logger,
            depth=depth,
        ),
    )


def test_decompose_all_inline_promoter_preserves_inline_behavior(monkeypatch) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"goal": "Research AWS pricing", "suggested_mode": "act"},
            {"goal": "Summarize differences", "suggested_mode": "respond"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="aws",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["aws"],
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="summary",
                sub_intents=["summary"],
                answer="summary",
            ),
        ],
    )
    invoked: list[str] = []

    def _fake_invoke(*, state, decision, user_input, logger, depth=0):
        del state, decision, logger, depth
        invoked.append(user_input)
        return _mode_result(ctx.state, f"result:{user_input}")

    _patch_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode(promoter=AllInlinePromoter()).execute(ctx)

    assert result.status == "done"
    assert len(invoked) == 2
    assert ctx.state.child_tasks == {
        "subtask-1": "inline",
        "subtask-2": "inline",
    }
    assert runner.task_manager.list_open_tasks_for_session(ctx.state.session_id) == []


@pytest.mark.parametrize("field", ["outer_id", "inner_id", "goal"])
def test_mismatched_promoted_result_stops_before_dependent(monkeypatch, field) -> None:
    ctx, runner, _ = _ctx(
        subtasks=[
            {
                "subtask_id": "x",
                "goal": "Read",
                "suggested_mode": BRAIN_INTERNAL_MODE_ACT_RESEARCH,
            },
            {"subtask_id": "y", "goal": "Read", "depends_on": ["x"]},
        ]
    )

    class WrongResult(BlockingWait):
        def wait_for_child(self, **kwargs):
            child = super().wait_for_child(**kwargs)
            if field == "outer_id":
                child.subtask_id = "y"
            elif field == "inner_id":
                child.result.subtask_id = "y"
            else:
                child.result.goal = "Other"
            return child

    _patch_invoke(monkeypatch, lambda state, **kwargs: _mode_result(state, "done"))
    mode = OrchestrateMode(promoter=HeuristicPromoter(), wait_policy=WrongResult())
    result = mode.execute(ctx)

    assert result.status == "failed"
    assert result.action_result.error.code == "invalid_subtask_result"
    assert list(ctx.state.child_tasks) == ["x"]
    assert not runner.llm_api.calls
    assert not mode.validate(ctx).should_retry


@pytest.mark.parametrize("cancel_on_write", [False, True])
def test_cancelled_promoted_task_cannot_unlock_dependent(
    monkeypatch, cancel_on_write
) -> None:
    ctx, runner, services = _ctx(
        subtasks=[
            {
                "subtask_id": "x",
                "goal": "Read",
                "suggested_mode": BRAIN_INTERNAL_MODE_ACT_RESEARCH,
            },
            {"subtask_id": "y", "goal": "Use", "depends_on": ["x"]},
        ]
    )
    invoked = []

    def finish(*, state, **kwargs):
        invoked.append(state.goal)
        if state.task_backed_task_id and not cancel_on_write:
            ctx.transition_task(task_id=state.task_backed_task_id, to_state="cancelled")
        return _mode_result(state, "Late result", tokens_used=17)

    if cancel_on_write:
        update = services.update_task_progress

        def cancel_during_write(*, task_id, progress):
            update(task_id=task_id, progress=progress)
            ctx.transition_task(task_id=task_id, to_state="cancelled")

        monkeypatch.setattr(services, "update_task_progress", cancel_during_write)

    _patch_invoke(monkeypatch, finish)
    result = OrchestrateMode(promoter=HeuristicPromoter()).execute(ctx)

    assert invoked == ["Read"]
    assert result.status == "failed"
    assert result.action_result.metrics.tokens_used == 17
    outputs = result.action_result.outputs
    assert "child_recovery" not in outputs
    (child,) = outputs["subtask_results"]
    assert child["status"] == "cancelled"
    record = runner.task_manager.get_task(ctx.state.child_tasks["x"])
    assert record.state == "cancelled"
    assert record.metadata["progress"]["child_task_result"]["status"] == "cancelled"


def test_decompose_promotes_research_child_and_collects_result(monkeypatch) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "goal": "Research quantum computing",
                "suggested_mode": BRAIN_INTERNAL_MODE_ACT_RESEARCH,
            },
            {"goal": "Write executive summary", "suggested_mode": "respond"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="research",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["research"],
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="summary",
                sub_intents=["summary"],
                answer="summary",
            ),
        ],
    )

    def _fake_invoke(*, state, decision, user_input, logger, depth=0):
        del logger, depth
        label = str(getattr(decision, "reason_code", "") or "child")
        return _mode_result(state, f"child:{label}:{user_input}")

    _patch_invoke(monkeypatch, _fake_invoke)
    ctx._services.runner.llm_api.answer = "Research plus summary"

    result = OrchestrateMode(promoter=HeuristicPromoter()).execute(ctx)

    child_tasks = dict(ctx.state.child_tasks)
    promoted_task_id = child_tasks["subtask-1"]
    assert promoted_task_id != "inline"
    assert child_tasks["subtask-2"] == "inline"
    record = runner.task_manager.get_task(promoted_task_id)
    assert record is not None
    assert str(record.state) == "done"
    assert record.metadata["mode_name"] == BRAIN_INTERNAL_MODE_ACT_RESEARCH
    assert record.metadata["progress"]["child_task_result"]["subtask_id"] == "subtask-1"
    assert result.message == "Research plus summary"


def test_decompose_collector_preserves_mixed_inline_and_promoted_results(
    monkeypatch,
) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "goal": "Research topic",
                "suggested_mode": BRAIN_INTERNAL_MODE_ACT_RESEARCH,
            },
            {"goal": "Quick response", "suggested_mode": "respond"},
            {"goal": "Another quick response", "suggested_mode": "respond"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="research",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["research"],
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="quick-a",
                sub_intents=["quick-a"],
                answer="quick-a",
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="quick-b",
                sub_intents=["quick-b"],
                answer="quick-b",
            ),
        ],
    )

    def _fake_invoke(*, state, decision, user_input, logger, depth=0):
        del logger, depth
        label = str(getattr(decision, "reason_code", "") or "child")
        return _mode_result(state, f"normalized:{label}:{user_input}")

    _patch_invoke(monkeypatch, _fake_invoke)
    ctx._services.runner.llm_api.answer = "all child results used"

    result = OrchestrateMode(promoter=HeuristicPromoter()).execute(ctx)

    subtask_results = result.action_result.outputs["subtask_results"]
    assert len(subtask_results) == 3
    assert [item["subtask_id"] for item in subtask_results] == [
        "subtask-1",
        "subtask-2",
        "subtask-3",
    ]
    assert result.message == "all child results used"


def test_decompose_depends_on_executes_in_topological_order(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "report",
                "goal": "Write report",
                "suggested_mode": "respond",
                "depends_on": ["analyze"],
            },
            {
                "subtask_id": "gather",
                "goal": "Gather data",
                "suggested_mode": "act",
            },
            {
                "subtask_id": "analyze",
                "goal": "Analyze data",
                "suggested_mode": "act",
                "depends_on": ["gather"],
            },
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="gather",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["gather"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="analyze",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["analyze"],
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="report",
                sub_intents=["report"],
                answer="report",
            ),
        ],
    )
    invoked: list[str] = []
    outputs = {
        "Gather data": "raw-nonce-781",
        "Analyze data": "analysis-from-nonce-781",
        "Write report": "final-report",
    }

    def _fake_invoke(*, state, decision, user_input, logger, depth=0):
        del state, decision, logger, depth
        invoked.append(user_input)
        goal = user_input.rsplit("Subtask goal: ", 1)[1]
        return _mode_result(ctx.state, outputs[goal])

    _patch_invoke(monkeypatch, _fake_invoke)

    OrchestrateMode().execute(ctx)

    assert ctx.state.child_task_order == ["gather", "analyze", "report"]
    assert "Direct dependency results" not in invoked[0]
    assert '"output": "raw-nonce-781"' in invoked[1]
    assert '"subtask_id": "gather"' in invoked[1]
    assert '"output": "analysis-from-nonce-781"' in invoked[2]
    assert '"subtask_id": "analyze"' in invoked[2]
    assert '"subtask_id": "gather"' not in invoked[2]


def test_decompose_dependency_context_reaches_delegated_child(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "research",
                "goal": "Produce evidence",
                "suggested_mode": "act",
            },
            {
                "subtask_id": "review",
                "goal": "Review the evidence",
                "suggested_mode": "delegate",
                "depends_on": ["research"],
                "inputs": {
                    "target_agent_id": "critic-agent",
                    "delegation_context": {"summary": "Use the strict rubric."},
                },
            },
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="research",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["research"],
            )
        ],
    )
    delegated_contexts: list[dict] = []

    def _fake_invoke(*, state, decision, user_input, logger, depth=0):
        del state, user_input, logger, depth
        context = getattr(decision, "delegation_context", None)
        if context:
            delegated_contexts.append(context)
            return _mode_result(ctx.state, "review-complete")
        return _mode_result(ctx.state, "evidence-nonce-918")

    _patch_invoke(monkeypatch, _fake_invoke)

    OrchestrateMode().execute(ctx)

    assert len(delegated_contexts) == 1
    assert "evidence-nonce-918" in delegated_contexts[0]["summary"]
    assert '"subtask_id": "research"' in delegated_contexts[0]["summary"]
    assert "Use the strict rubric." in delegated_contexts[0]["summary"]


def test_decompose_rejects_cyclic_depends_on_graph() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "a",
                "goal": "Step A",
                "suggested_mode": "act",
                "depends_on": ["b"],
            },
            {
                "subtask_id": "b",
                "goal": "Step B",
                "suggested_mode": "act",
                "depends_on": ["a"],
            },
        ]
    )

    preparation = OrchestrateMode().prepare(ctx)

    assert preparation.mode_result is not None
    assert "cyclic depends_on graph" in preparation.mode_result.message
