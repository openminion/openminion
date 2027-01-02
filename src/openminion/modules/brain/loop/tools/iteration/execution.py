"""Adaptive tool-result processing and terminal outcomes."""

from __future__ import annotations

from typing import Any, NamedTuple

from openminion.modules.runtime.sync import raise_if_cancelled

from openminion.modules.tool.contracts.schemas import TOOL_ERROR_CONFIRM_REQUIRED

from openminion.modules.brain.constants import (
    BRAIN_ACTION_STATUS_FAILED,
    BRAIN_ACTION_STATUS_NEEDS_USER,
    BRAIN_ACTION_STATUS_SUCCESS,
    BRAIN_ACTION_STATUS_TIMEOUT,
)
from openminion.modules.brain.schemas import ActionResult
from openminion.modules.brain.loop.constants import (
    PLAN_TOOL_LAST_SUBSTANTIVE_COUNT_SCRATCHPAD_KEY,
    RECOVERABLE_TOOL_ARGUMENT_FAILURE_KEY,
    RECOVERABLE_TOOL_ARGUMENT_RETRY_USED_KEY,
)
from openminion.modules.llm.schemas import Message, ToolCall

from ..contracts import (
    ADAPTIVE_TERM_BUDGET_EXHAUSTED,
    ADAPTIVE_TERM_JOB_PENDING,
    ADAPTIVE_TERM_LLM_ERROR,
    ADAPTIVE_TERM_NEEDS_USER,
    ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY,
    AdaptiveToolLoopContext,
    AdaptiveToolLoopOutcome,
    AdaptiveToolLoopProfile,
    AdaptiveToolLoopState,
    CommandExecutionOutcome,
    canonical_tool_call_signature,
    is_budget_exhausted_action_result,
)
from ..evidence import _count_substantive_non_control_tool_results
from ..confirmation import (
    attach_confirmation_replay_queue,
    confirmation_required_user_message,
)
from ..events import IterationToolCallRecord
from ..messages import action_result_to_tool_message
from ..plan_control import is_plan_family_tool_name
from ..reflection import detect_anomaly
from ..status import emit_adaptive_status
from ..transcript import persist_terminal_tool_result


MICRO_CORRECTION_ANOMALY_THRESHOLD = 0.5


class LoopExecutionResult(NamedTuple):
    """Outputs of the per-iteration execution phase."""

    batch_had_progress: bool
    outcome: AdaptiveToolLoopOutcome | None


def _error_code(action_result: ActionResult) -> str:
    if action_result.error is not None:
        return str(action_result.error.code or "").strip().upper()
    outputs = getattr(action_result, "outputs", None)
    nested_error = outputs.get("error") if isinstance(outputs, dict) else None
    if isinstance(nested_error, dict):
        return str(nested_error.get("code", "") or "").strip().upper()
    return ""


def _apply_tool_failure_recovery(
    loop_state: AdaptiveToolLoopState,
    *,
    tool_call: ToolCall,
    action_result: ActionResult,
    recovery_enabled: bool,
    build_recovery_message: Any,
) -> None:
    recovery_message: Message | None = build_recovery_message(
        tool_name=tool_call.name.strip(),
        action_result=action_result,
    )
    if not recovery_enabled or _is_operator_denied(action_result):
        return
    _reopen_failed_terminal_tool_request(loop_state, action_result)
    scratchpad = loop_state.scratchpad
    tool_name = tool_call.name.strip()
    pending = scratchpad.get(RECOVERABLE_TOOL_ARGUMENT_FAILURE_KEY)
    if action_result.status == BRAIN_ACTION_STATUS_SUCCESS and pending == tool_name:
        scratchpad.pop(RECOVERABLE_TOOL_ARGUMENT_FAILURE_KEY, None)
        scratchpad.pop(RECOVERABLE_TOOL_ARGUMENT_RETRY_USED_KEY, None)
        return
    if recovery_message is not None:
        loop_state.messages.append(recovery_message)
        if _error_code(action_result) in {
            "INVALID_ARGUMENT",
            "TOOL_ARG_VALIDATION_FAILED",
        }:
            scratchpad[RECOVERABLE_TOOL_ARGUMENT_FAILURE_KEY] = tool_name
            scratchpad.pop(RECOVERABLE_TOOL_ARGUMENT_RETRY_USED_KEY, None)


def _is_structured_policy_recoverable(action_result: ActionResult) -> bool:
    if _error_code(action_result) != "POLICY_DENIED":
        return False
    return bool(
        action_result.error
        and str(action_result.error.details.get("suggested_tool", "") or "").strip()
    )


def _is_operator_denied(action_result: ActionResult) -> bool:
    return (
        _error_code(action_result) == "POLICY_DENIED"
        and action_result.error is not None
        and action_result.error.details.get("reason") == "operator_denied"
    )


def _is_confirm_required(action_result: ActionResult) -> bool:
    return (
        action_result.status == BRAIN_ACTION_STATUS_NEEDS_USER
        and _error_code(action_result) == TOOL_ERROR_CONFIRM_REQUIRED
    )


def _reopen_failed_terminal_tool_request(
    loop_state: AdaptiveToolLoopState,
    action_result: ActionResult,
) -> None:
    if action_result.status not in {
        BRAIN_ACTION_STATUS_FAILED,
        BRAIN_ACTION_STATUS_TIMEOUT,
    }:
        return
    key = "tool_schema_shortlisting.terminal_tool"
    terminal_tool = str(loop_state.scratchpad.get(key, "") or "").strip()
    if not terminal_tool:
        return
    loop_state.direct_tool_turn = None
    loop_state.scratchpad.pop(key, None)
    loop_state.scratchpad["tool_schema_shortlisting.failed_terminal_tool"] = (
        terminal_tool
    )


def _record_plan_family_call(
    loop_state: AdaptiveToolLoopState,
    *,
    tool_name: str,
    action_result: ActionResult,
) -> None:
    if not is_plan_family_tool_name(tool_name):
        return
    if action_result.status != BRAIN_ACTION_STATUS_SUCCESS:
        return
    loop_state.scratchpad[PLAN_TOOL_LAST_SUBSTANTIVE_COUNT_SCRATCHPAD_KEY] = (
        _count_substantive_non_control_tool_results(loop_state)
    )


def _set_pending_confirmation(
    loop_ctx: AdaptiveToolLoopContext,
    *,
    command_outcome: CommandExecutionOutcome,
    later_outcomes: list[tuple[ToolCall, CommandExecutionOutcome]],
) -> None:
    state = loop_ctx.state
    state.pending_policy_approval_id = command_outcome.policy_approval_id
    state.pending_policy_confirmation_preview = (
        command_outcome.policy_confirmation_preview
    )
    state.pending_policy_facts = dict(command_outcome.policy_facts)
    pending_confirmation = command_outcome.approved_command.model_copy(deep=True)
    queued_siblings = [
        later_outcome.approved_command.model_copy(deep=True)
        for _tool_call, later_outcome in later_outcomes
        if later_outcome.action_result is not None
        and _is_confirm_required(later_outcome.action_result)
    ]
    state.pending_confirmation_command = (
        attach_confirmation_replay_queue(pending_confirmation, queued_siblings)
        if queued_siblings
        else pending_confirmation
    )
    state.post_action_user_message = confirmation_required_user_message(
        state.pending_confirmation_command,
        state.pending_policy_confirmation_preview,
        state.pending_policy_facts,
    )


def _record_iteration_results(
    loop_ctx: AdaptiveToolLoopContext,
    *,
    loop_state: AdaptiveToolLoopState,
    ordered_tool_results: list[tuple[ToolCall, CommandExecutionOutcome]],
    has_dependencies: bool,
    append_tool_result_payload: Any,
    build_missing_action_result: Any,
) -> list[tuple[ToolCall, CommandExecutionOutcome, ActionResult]]:
    dispatched = []
    turn_scope_id = str(getattr(loop_ctx.state, "trace_id", "") or "")
    for tool_call, command_outcome in ordered_tool_results:
        tool_name = tool_call.name.strip()
        action_result = command_outcome.action_result or build_missing_action_result(
            tool_name
        )
        if not has_dependencies:
            persist_terminal_tool_result(
                loop_ctx,
                loop_state=loop_state,
                turn_scope_id=turn_scope_id,
                tool_call=tool_call,
                action_result=action_result,
                finalized=True,
            )
            append_tool_result_payload(
                loop_state,
                call_id=tool_call.id,
                tool_name=tool_name,
                action_result=action_result,
                turn_scope_id=turn_scope_id,
                job_pending=command_outcome.job is not None,
            )
            _record_plan_family_call(
                loop_state, tool_name=tool_name, action_result=action_result
            )
        loop_state.messages.append(
            action_result_to_tool_message(tool_call.id, tool_name, action_result)
        )
        if has_dependencies and command_outcome.dispatch_skipped:
            continue
        dispatched.append((tool_call, command_outcome, action_result))
    raise_if_cancelled()
    return dispatched


def execute_iteration_results(
    loop_ctx: AdaptiveToolLoopContext,
    *,
    profile: AdaptiveToolLoopProfile,
    loop_state: AdaptiveToolLoopState,
    runtime: Any,
    model: str,
    max_output_tokens: Any,
    metadata: dict[str, Any] | None,
    allowed_tools: frozenset[str],
    public_mode_tag: str,
    signature: str,
    ordered_tool_results: list[tuple[ToolCall, CommandExecutionOutcome]],
    cached_indices: frozenset[int],
    iter_batch_parallel_count: int,
    initial_batch_had_progress: bool,
    loop_cache: Any,
    loop_profiler: Any,
    on_tool_result: Any,
    iter_tool_records: list[IterationToolCallRecord],
    append_tool_result_payload: Any,
    set_turn_progress: Any,
    effective_cap: Any,
    debit_tool_budget: Any,
    profile_budget_exhausted: Any,
    tool_budget_exhausted_for_answer_only: Any,
    force_budget_answer_only_finalization: Any,
    build_missing_action_result: Any,
    build_tool_failure_recovery_message: Any,
    build_enrichment_message: Any,
    direct_tool_turn_active: Any,
    trigger_macro_correction: Any,
    dispatch_correction_plan: Any,
) -> LoopExecutionResult:
    batch_had_progress = initial_batch_had_progress
    has_dependencies = any(call.depends_on for call, _ in ordered_tool_results)
    dispatched = _record_iteration_results(
        loop_ctx,
        loop_state=loop_state,
        ordered_tool_results=ordered_tool_results,
        has_dependencies=has_dependencies,
        append_tool_result_payload=append_tool_result_payload,
        build_missing_action_result=build_missing_action_result,
    )

    def account_tool_call(
        tool_call: ToolCall,
        command_outcome: CommandExecutionOutcome,
        action_result: ActionResult,
        *,
        cache_hit: bool,
    ) -> None:
        tool_name = tool_call.name.strip()
        set_turn_progress(
            loop_state,
            llm_call_count=loop_state.llm_calls,
            llm_call_limit=effective_cap(profile, loop_state),
            progress_phase="tool",
            tool_name=tool_name,
        )
        emit_adaptive_status(
            loop_ctx,
            profile=profile,
            loop_state=loop_state,
            detail_text=f"{public_mode_tag} tool {tool_name}",
            mode_state="tool_call",
            extra={"tool_name": tool_name},
        )
        if not has_dependencies:
            loop_state.tool_calls_made.append(tool_name)
            loop_state.total_tool_calls += 1
            if cache_hit or not command_outcome.tool_budget_debited:
                debit_tool_budget(loop_ctx)
        cache_args = dict(tool_call.arguments)
        if not has_dependencies or _error_code(action_result) != "POLICY_DENIED":
            loop_cache.invalidate_for_tool(tool_name, cache_args, command_outcome)
        if not has_dependencies:
            loop_cache.put(tool_name, cache_args, command_outcome)

        iter_tool_records.append(
            IterationToolCallRecord(
                tool_name=tool_name,
                duration_ms=0,
                status=action_result.status,
                cache_hit=cache_hit,
                parallel=not cache_hit and iter_batch_parallel_count > 0,
            )
        )
        loop_profiler.record_tool_call(tool_name, 0)

    # A graph may finish independent work after a pending call in input order.
    if has_dependencies:
        for result in dispatched:
            account_tool_call(*result, cache_hit=False)

    for result_index, result in enumerate(dispatched):
        tool_call, command_outcome, action_result = result
        if not has_dependencies:
            account_tool_call(
                tool_call,
                command_outcome,
                action_result,
                cache_hit=result_index in cached_indices,
            )
        tool_name = tool_call.name.strip()

        if command_outcome.job is not None and profile.stop_on_job_pending:
            loop_state.termination_reason = ADAPTIVE_TERM_JOB_PENDING
            emit_adaptive_status(
                loop_ctx,
                profile=profile,
                loop_state=loop_state,
                detail_text=f"{public_mode_tag} job pending",
                mode_state="job_pending",
                termination_reason=ADAPTIVE_TERM_JOB_PENDING,
            )
            return LoopExecutionResult(
                batch_had_progress=batch_had_progress,
                outcome=AdaptiveToolLoopOutcome(
                    profile_name=profile.profile_name,
                    mode_name=profile.mode_name,
                    termination_reason=ADAPTIVE_TERM_JOB_PENDING,
                    state=loop_state,
                    allowed_tools=allowed_tools,
                    action_result=action_result,
                    job=command_outcome.job,
                ),
            )

        if (
            action_result.status == BRAIN_ACTION_STATUS_NEEDS_USER
            and profile.stop_on_needs_user
        ):
            if _is_confirm_required(action_result):
                _set_pending_confirmation(
                    loop_ctx,
                    command_outcome=command_outcome,
                    later_outcomes=[]
                    if has_dependencies
                    else ordered_tool_results[result_index + 1 :],
                )
            loop_state.termination_reason = ADAPTIVE_TERM_NEEDS_USER
            emit_adaptive_status(
                loop_ctx,
                profile=profile,
                loop_state=loop_state,
                detail_text=f"{public_mode_tag} waiting for user input",
                mode_state="needs_user",
                termination_reason=ADAPTIVE_TERM_NEEDS_USER,
            )
            return LoopExecutionResult(
                batch_had_progress=batch_had_progress,
                outcome=AdaptiveToolLoopOutcome(
                    profile_name=profile.profile_name,
                    mode_name=profile.mode_name,
                    termination_reason=ADAPTIVE_TERM_NEEDS_USER,
                    state=loop_state,
                    allowed_tools=allowed_tools,
                    action_result=action_result,
                ),
            )

        if is_budget_exhausted_action_result(action_result):
            budget_finalization_outcome = force_budget_answer_only_finalization(
                loop_ctx=loop_ctx,
                profile=profile,
                loop_state=loop_state,
                runtime=runtime,
                model=model,
                max_output_tokens=int(max_output_tokens)
                if max_output_tokens is not None
                else None,
                metadata=metadata,
                allowed_tools=allowed_tools,
                public_mode_tag=public_mode_tag,
            )
            if budget_finalization_outcome is not None:
                return LoopExecutionResult(
                    batch_had_progress=batch_had_progress,
                    outcome=budget_finalization_outcome,
                )
            loop_state.termination_reason = ADAPTIVE_TERM_BUDGET_EXHAUSTED
            emit_adaptive_status(
                loop_ctx,
                profile=profile,
                loop_state=loop_state,
                detail_text=f"{public_mode_tag} budget exhausted",
                mode_state="budget_exhausted",
                termination_reason=ADAPTIVE_TERM_BUDGET_EXHAUSTED,
            )
            return LoopExecutionResult(
                batch_had_progress=batch_had_progress,
                outcome=AdaptiveToolLoopOutcome(
                    profile_name=profile.profile_name,
                    mode_name=profile.mode_name,
                    termination_reason=ADAPTIVE_TERM_BUDGET_EXHAUSTED,
                    state=loop_state,
                    allowed_tools=allowed_tools,
                    action_result=action_result,
                ),
            )

        _apply_tool_failure_recovery(
            loop_state,
            tool_call=tool_call,
            action_result=action_result,
            recovery_enabled=profile.allow_llm_recovery_after_tool_failure,
            build_recovery_message=build_tool_failure_recovery_message,
        )
        batch_had_progress = True
        if on_tool_result is not None:
            on_tool_result(loop_state)

        if profile.reflection_policy == "anomaly":
            tool_history = [
                message
                for message in loop_state.messages
                if getattr(message, "_tool_name", None) == tool_name
            ]
            score = detect_anomaly(
                result=action_result,
                history=tool_history,
            )
            triggered = score.score >= profile.reflection_anomaly_threshold
            if triggered:
                loop_state.scratchpad["reflection_calls"] = (
                    loop_state.scratchpad.get("reflection_calls", 0) + 1
                )
            triggers = loop_state.scratchpad.setdefault("reflection_triggers", [])
            triggers.append(
                {
                    "iteration": loop_state.iteration,
                    "tool_name": tool_name,
                    "anomaly_score": score.score,
                    "triggered": triggered,
                }
            )

        micro_score = detect_anomaly(
            result=action_result,
            history=[],
        )
        if micro_score.score >= MICRO_CORRECTION_ANOMALY_THRESHOLD:
            result_summary = str(action_result.summary or "")
            loop_state.messages.append(
                build_enrichment_message(
                    tool_name=tool_name,
                    score=micro_score.score,
                    result_summary=result_summary,
                )
            )
            loop_state.scratchpad["micro_correction_count"] = (
                loop_state.scratchpad.get("micro_correction_count", 0) + 1
            )
            current_sig = canonical_tool_call_signature(tool_call)
            last_anomalous_sig = loop_state.scratchpad.get("last_anomalous_signature")
            if last_anomalous_sig is not None and current_sig == last_anomalous_sig:
                loop_state.scratchpad["layer2_escalation_needed"] = True
            loop_state.scratchpad["last_anomalous_signature"] = current_sig

            if loop_state.scratchpad.get("layer2_escalation_needed"):
                failure_ctx = (
                    f"Tool {tool_name!r} has produced anomalous output "
                    f"(score: {micro_score.score:.2f}) twice in a row. "
                    f"Last result: {action_result.summary[:300]}"
                )
                plan = trigger_macro_correction(
                    loop_ctx=loop_ctx,
                    profile=profile,
                    loop_state=loop_state,
                    failure_context=failure_ctx,
                    model=model,
                    runtime=runtime,
                    messages=loop_state.messages,
                )
                if plan is not None:
                    loop_state.scratchpad["layer2_escalation_needed"] = False
                    try:
                        dispatch_result = dispatch_correction_plan(
                            plan=plan,
                            loop_ctx=loop_ctx,
                            loop_state=loop_state,
                            messages=loop_state.messages,
                            last_tool_call=tool_call,
                            profile=profile,
                        )
                    except ValueError:
                        dispatch_result = ADAPTIVE_TERM_LLM_ERROR
                    if dispatch_result is not None:
                        loop_state.termination_reason = dispatch_result
                        return LoopExecutionResult(
                            batch_had_progress=batch_had_progress,
                            outcome=AdaptiveToolLoopOutcome(
                                profile_name=profile.profile_name,
                                mode_name=profile.mode_name,
                                termination_reason=dispatch_result,
                                state=loop_state,
                                allowed_tools=allowed_tools,
                            ),
                        )

        layer2_severe = (
            micro_score.score >= 0.9
            and loop_state.scratchpad.get("macro_correction_count", 0)
            < profile.max_macro_corrections
            and not profile.allow_llm_recovery_after_tool_failure
        )
        if layer2_severe:
            failure_ctx = (
                f"Tool {tool_name!r} returned a severe anomaly "
                f"(score: {micro_score.score:.2f}) on first occurrence. "
                f"Last result: {action_result.summary[:300]}"
            )
            plan = trigger_macro_correction(
                loop_ctx=loop_ctx,
                profile=profile,
                loop_state=loop_state,
                failure_context=failure_ctx,
                model=model,
                runtime=runtime,
                messages=loop_state.messages,
            )
            if plan is not None:
                try:
                    dispatch_result = dispatch_correction_plan(
                        plan=plan,
                        loop_ctx=loop_ctx,
                        loop_state=loop_state,
                        messages=loop_state.messages,
                        last_tool_call=tool_call,
                        profile=profile,
                    )
                except ValueError:
                    dispatch_result = ADAPTIVE_TERM_LLM_ERROR
                if dispatch_result is not None:
                    loop_state.termination_reason = dispatch_result
                    return LoopExecutionResult(
                        batch_had_progress=batch_had_progress,
                        outcome=AdaptiveToolLoopOutcome(
                            profile_name=profile.profile_name,
                            mode_name=profile.mode_name,
                            termination_reason=dispatch_result,
                            state=loop_state,
                            allowed_tools=allowed_tools,
                        ),
                    )

        direct_tool_failure = _is_operator_denied(action_result) or (
            direct_tool_turn_active(loop_state)
            and action_result.status
            in {
                BRAIN_ACTION_STATUS_FAILED,
                BRAIN_ACTION_STATUS_TIMEOUT,
            }
            and not _is_structured_policy_recoverable(action_result)
        )
        if action_result.status in {
            BRAIN_ACTION_STATUS_FAILED,
            BRAIN_ACTION_STATUS_TIMEOUT,
        } and (
            not profile.allow_llm_recovery_after_tool_failure or direct_tool_failure
        ):
            if signature not in loop_state.seen_signatures:
                loop_state.seen_signatures.append(signature)
            loop_state.termination_reason = ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
            emit_adaptive_status(
                loop_ctx,
                profile=profile,
                loop_state=loop_state,
                detail_text=f"{public_mode_tag} tool failure",
                mode_state="tool_failure",
                termination_reason=ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY,
                extra={"tool_name": tool_name},
            )
            return LoopExecutionResult(
                batch_had_progress=batch_had_progress,
                outcome=AdaptiveToolLoopOutcome(
                    profile_name=profile.profile_name,
                    mode_name=profile.mode_name,
                    termination_reason=ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY,
                    state=loop_state,
                    allowed_tools=allowed_tools,
                    action_result=action_result,
                    tool_name=tool_name,
                ),
            )

    return LoopExecutionResult(
        batch_had_progress=batch_had_progress,
        outcome=None,
    )
