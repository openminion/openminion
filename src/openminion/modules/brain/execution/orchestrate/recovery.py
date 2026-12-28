"""One bounded, model-authored recovery after an orchestration child fails."""

import asyncio
from collections.abc import Callable
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from openminion.modules.runtime.sync import is_turn_cancelled
from openminion.modules.brain.constants import (
    BRAIN_INTERNAL_MODE_EXECUTION_TARGET_DELEGATED,
)
from openminion.modules.brain.execution.child_tasks import (
    CancellationPolicy,
    ChildTaskResult,
    SubtaskExecutor,
    SubtaskSpec,
)
from openminion.modules.brain.execution.loop_contracts import ExecutionContext
from openminion.modules.brain.execution.orchestrate.strategies import (
    bounded_child_budget,
    has_model_budget,
)
from openminion.modules.brain.execution.targets.delegated.strategies import (
    RegistryDiscoveryProvider,
    list_available_agent_ids,
)
from openminion.modules.brain.loop.services import runner_from_context
from openminion.modules.brain.schemas import BudgetCounters


class ChildFailureDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    disposition: Literal["continue", "retry_once", "reassign_exact", "stop"]
    target_agent_id: str = ""

    @model_validator(mode="after")
    def validate_target(self) -> "ChildFailureDecision":
        self.target_agent_id = self.target_agent_id.strip()
        if self.disposition == "reassign_exact" and not self.target_agent_id:
            raise ValueError("reassign_exact requires target_agent_id")
        if self.disposition != "reassign_exact" and self.target_agent_id:
            raise ValueError("target_agent_id is only valid for reassign_exact")
        return self


def _failure_decision(
    ctx: ExecutionContext,
    failed: ChildTaskResult,
    failed_subtask: SubtaskSpec,
    available_agent_ids: list[str],
) -> ChildFailureDecision:
    runner = runner_from_context(ctx)
    llm_api = getattr(runner, "llm_api", None) if runner is not None else None
    if llm_api is None or not callable(getattr(llm_api, "call_structured", None)):
        raise RuntimeError("Orchestration child recovery requires an LLM service")
    profiles = getattr(getattr(runner, "profile", None), "llm_profiles", None)
    recovery_facts = {
        "failed_child": failed.result.model_dump(mode="python", exclude_none=True),
        "failed_subtask": failed_subtask.model_dump(mode="python", exclude_none=True),
        "available_agent_ids": available_agent_ids,
        "allowed_dispositions": (
            ["continue", "retry_once", "reassign_exact", "stop"]
            if failed.retry_budget is not None
            else ["continue", "stop"]
        ),
    }
    ctx.state.llm_calls_used += 1
    raw = llm_api.call_structured(
        model=str(getattr(profiles, "act_model", "") or "act-default"),
        purpose="act",
        context={
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Choose exactly one disposition for the failed child. If "
                        "the failed subtask names a replacement target that appears "
                        "in available_agent_ids, choose reassign_exact with that "
                        "exact ID. Otherwise do not invent an agent ID."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(recovery_facts, sort_keys=True),
                },
            ],
        },
        schema=ChildFailureDecision,
    )
    return ChildFailureDecision.model_validate(raw)


def _retry_budget(
    failed: ChildTaskResult, parent: BudgetCounters
) -> BudgetCounters | None:
    if failed.retry_budget is None:
        return None
    remaining = bounded_child_budget(failed.retry_budget, parent)
    if (
        min(remaining.ticks, remaining.tokens, remaining.time_ms, remaining.a2a_calls)
        <= 0
    ):
        return None
    return remaining


def recover_child_failure(
    ctx: ExecutionContext,
    *,
    child_results: list[ChildTaskResult],
    subtasks: list[SubtaskSpec],
    budgets: list[BudgetCounters],
    cancellation_policy: CancellationPolicy,
    run_subtask: SubtaskExecutor,
    emit_recovery: Callable[[str], None],
) -> tuple[list[ChildTaskResult], dict[str, Any] | None]:
    failed_index = next(
        (i for i, item in enumerate(child_results) if item.result.status == "failed"),
        None,
    )
    if (
        failed_index is None
        or not has_model_budget(ctx.state)
        or cancellation_policy.should_cancel(
            ctx=ctx, results=child_results, attempts=len(child_results)
        )
    ):
        return child_results, None

    failed = child_results[failed_index]
    failed_subtask = next(
        item for item in subtasks if item.subtask_id == failed.subtask_id
    )
    available_agent_ids = list_available_agent_ids(
        RegistryDiscoveryProvider().get_registry(ctx=ctx)
    )
    try:
        decision = _failure_decision(ctx, failed, failed_subtask, available_agent_ids)
    except asyncio.CancelledError:
        if not is_turn_cancelled():
            raise
        return child_results, None
    if cancellation_policy.should_cancel(
        ctx=ctx, results=child_results, attempts=len(child_results)
    ):
        return child_results, None
    fact: dict[str, Any] = {
        "disposition": decision.disposition,
        "failed_subtask_id": failed.subtask_id,
    }
    target = decision.target_agent_id
    if target:
        fact["target_agent_id"] = target
    retry = decision.disposition in {"retry_once", "reassign_exact"}
    remaining = _retry_budget(failed, ctx.state.budgets_remaining) if retry else None
    if (
        decision.disposition == "stop"
        or not has_model_budget(ctx.state)
        or (retry and remaining is None)
        or (target and target not in available_agent_ids)
    ):
        fact["outcome"] = "stopped"
        emit_recovery(f"stop for {failed.subtask_id}")
        return child_results, fact
    emit_recovery(f"{decision.disposition} for {failed.subtask_id}")
    recovered = list(child_results)
    if remaining is not None:
        retry_subtask = failed_subtask
        if decision.disposition == "reassign_exact":
            retry_subtask = failed_subtask.model_copy(
                update={
                    "suggested_mode": BRAIN_INTERNAL_MODE_EXECUTION_TARGET_DELEGATED,
                    "inputs": {
                        **failed_subtask.inputs,
                        "target_agent_id": target,
                    },
                }
            )
        index = subtasks.index(failed_subtask)
        retry_result = run_subtask(
            retry_subtask, remaining, index + 1, len(subtasks), recovered
        )
        retry_result.result.tokens_used += failed.result.tokens_used
        recovered[failed_index] = retry_result
        fact["outcome"] = retry_result.result.status
        if retry_result.result.status != "completed":
            return recovered, fact
        recovered = [item for item in recovered if item.result.status != "skipped"]
    by_id = {item.subtask_id: item for item in recovered}
    for index, (subtask, budget) in enumerate(
        zip(subtasks, budgets, strict=True), start=1
    ):
        if subtask.subtask_id in by_id:
            continue
        if not has_model_budget(ctx.state):
            fact.setdefault("outcome", "stopped")
            break
        result = run_subtask(
            subtask, budget, index, len(subtasks), list(by_id.values())
        )
        by_id[subtask.subtask_id] = result
        if result.result.status == "cancelled":
            break
    fact.setdefault("outcome", "continued")
    ordered = [by_id[item.subtask_id] for item in subtasks if item.subtask_id in by_id]
    return ordered, fact


__all__ = ["ChildFailureDecision", "recover_child_failure"]
