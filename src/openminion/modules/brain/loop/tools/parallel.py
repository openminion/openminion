"""Dispatch independent and dependent tool batches with bounded concurrency."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any

from openminion.modules.brain.schemas import ActionError, ActionResult, ToolCommand
from openminion.modules.llm.schemas import ToolCall
from openminion.modules.runtime.sync import raise_if_cancelled
from openminion.modules.tool.contracts import ProviderToolCall
from openminion.modules.tool.contracts.schemas import TOOL_ERROR_CONFIRM_REQUIRED
from openminion.modules.tool.executor import iter_dependency_calls

from .budget import _debit_tool_budget
from .causal import classify_batch
from .confirmation import requires_individual_confirmation
from .contracts import CommandExecutionOutcome, PreparedToolDispatch, PrepareOutcome
from .duplicate_batch import _build_missing_action_result
from .iteration.helpers import _append_tool_result_payload
from .transcript import persist_terminal_tool_result


@dataclass(frozen=True, slots=True)
class ParallelDispatchResult:
    ordered_results: tuple[tuple[Any, Any], ...]
    parallel_fan_out_count: int
    tool_calls_parallel: int
    tool_calls_sequential: int


def _tool_command_for_call(
    *,
    tool_call: Any,
) -> ToolCommand:
    if isinstance(tool_call, ToolCommand):
        return tool_call.model_copy(deep=True)
    tool_name = str(getattr(tool_call, "name", "") or "").strip()
    call_id = str(getattr(tool_call, "id", "") or "").strip()
    inputs = getattr(tool_call, "inputs", None)
    arguments = getattr(tool_call, "arguments", None)
    fields = {
        "title": tool_name,
        "tool_name": tool_name,
        "args": dict(arguments) if isinstance(arguments, dict) else {},
        "inputs": dict(inputs) if isinstance(inputs, dict) else {},
    }
    if call_id:
        fields["command_id"] = call_id
    return ToolCommand.model_validate(fields)


def _execute_one(
    loop_ctx: Any,
    *,
    prepared_dispatch: PreparedToolDispatch,
) -> Any:
    return (
        prepared_dispatch,
        loop_ctx.execute_prepared_tool_dispatch(
            prepared_dispatch=prepared_dispatch,
        ),
    )


def _execute_single_call(
    loop_ctx: Any,
    *,
    tool_call: Any,
    include_reflect: bool,
) -> tuple[Any, Any]:
    command = _tool_command_for_call(tool_call=tool_call)
    return (
        tool_call,
        loop_ctx.execute_command(
            command=command,
            include_reflect=include_reflect,
        ),
    )


def _completed_futures(futures: dict[int, Future[Any]]) -> Iterator[tuple[int, Any]]:
    failure = None
    for index, future in futures.items():
        try:
            result = future.result()
        except BaseException as exc:
            if failure is None:
                failure = exc
        else:
            yield index, result
    if failure is not None:
        raise failure


@contextmanager
def _persist_partial_results(
    loop_ctx: Any, loop_state: Any, results: dict[int, tuple[Any, Any]]
) -> Iterator[None]:
    try:
        yield
    except BaseException:
        for call, outcome in results.values():
            if outcome.action_result is not None:
                persist_terminal_tool_result(
                    loop_ctx,
                    loop_state=loop_state,
                    turn_scope_id=str(loop_ctx.state.trace_id or ""),
                    tool_call=call,
                    action_result=outcome.action_result,
                    finalized=True,
                )
        raise


def _execute_parallel_tool_batch_without_prepared_dispatch(
    *,
    loop_ctx: Any,
    loop_state: Any,
    tool_calls: list[Any],
    include_reflect: bool,
    provider_parallel_tool_capacity: int,
) -> ParallelDispatchResult:
    causal_batch = classify_batch(tool_calls)
    results_by_index: dict[int, tuple[Any, Any]] = {}
    parallel_fan_out_count = 0
    tool_calls_parallel = 0
    tool_calls_sequential = 0

    capacity = max(0, provider_parallel_tool_capacity)

    with _persist_partial_results(loop_ctx, loop_state, results_by_index):
        for group in causal_batch.groups:
            if len(group) <= 1 or capacity == 1:
                tool_calls_sequential += len(group)
                for index in group:
                    results_by_index[index] = _execute_single_call(
                        loop_ctx,
                        tool_call=tool_calls[index],
                        include_reflect=include_reflect,
                    )
                continue

            indices = sorted(group)
            effective_cap = capacity if capacity > 0 else len(indices)
            sub_batches = [
                indices[start : start + effective_cap]
                for start in range(0, len(indices), effective_cap)
            ]
            for sub_batch in sub_batches:
                if len(sub_batch) == 1:
                    tool_calls_sequential += 1
                    results_by_index[sub_batch[0]] = _execute_single_call(
                        loop_ctx,
                        tool_call=tool_calls[sub_batch[0]],
                        include_reflect=include_reflect,
                    )
                else:
                    parallel_fan_out_count += 1
                    tool_calls_parallel += len(sub_batch)
                    with ThreadPoolExecutor(max_workers=len(sub_batch)) as executor:
                        futures = {
                            index: executor.submit(
                                copy_context().run,
                                _execute_single_call,
                                loop_ctx,
                                tool_call=tool_calls[index],
                                include_reflect=include_reflect,
                            )
                            for index in sub_batch
                        }
                        for index, result in _completed_futures(futures):
                            results_by_index[index] = result

    return ParallelDispatchResult(
        ordered_results=tuple(
            results_by_index[index] for index in range(len(tool_calls))
        ),
        parallel_fan_out_count=parallel_fan_out_count,
        tool_calls_parallel=tool_calls_parallel,
        tool_calls_sequential=tool_calls_sequential,
    )


def _supports_prepared_parallel_dispatch(loop_ctx: Any) -> bool:
    if getattr(loop_ctx, "prepared_parallel_dispatch_supported", True) is False:
        return False
    return all(
        callable(getattr(loop_ctx, attr, None))
        for attr in (
            "prepare_tool_dispatch",
            "execute_prepared_tool_dispatch",
            "finalize_tool_result",
            "finalize_prepare_outcome",
        )
    )


def _deferred_confirmation(command: ToolCommand) -> ActionResult:
    message = "This action requires a separate confirmation."
    return ActionResult(
        command_id=command.command_id,
        status="needs_user",
        summary=message,
        error=ActionError(code=TOOL_ERROR_CONFIRM_REQUIRED, message=message),
    )


def _prepare_dispatch_entries(
    *,
    loop_ctx: Any,
    tool_calls: list[Any],
    include_reflect: bool,
) -> list[PreparedToolDispatch | PrepareOutcome]:
    entries: list[PreparedToolDispatch | PrepareOutcome] = []
    individual_confirmation_pending = False
    for tool_call in tool_calls:
        command = _tool_command_for_call(tool_call=tool_call)
        if individual_confirmation_pending and requires_individual_confirmation(
            command
        ):
            entries.append(
                PrepareOutcome(
                    approved_command=command,
                    original_command=command,
                    command_id=command.command_id,
                    tool_name=command.tool_name,
                    disposition="individual_confirmation_deferred",
                    action_result=_deferred_confirmation(command),
                )
            )
            continue
        entry = loop_ctx.prepare_tool_dispatch(
            command=command,
            include_reflect=include_reflect,
        )
        entries.append(entry)
        if (
            isinstance(entry, PrepareOutcome)
            and entry.policy_approval_id
            and requires_individual_confirmation(command)
        ):
            individual_confirmation_pending = True
    return entries


def _collect_prepared_dispatches(
    *,
    loop_ctx: Any,
    tool_calls: list[Any],
    prepared_entries: list[PreparedToolDispatch | PrepareOutcome],
    results_by_index: dict[int, tuple[Any, Any]],
) -> dict[int, PreparedToolDispatch]:
    prepared_by_index: dict[int, PreparedToolDispatch] = {}
    for index, prepared_entry in enumerate(prepared_entries):
        if isinstance(prepared_entry, PrepareOutcome):
            results_by_index[index] = (
                tool_calls[index],
                loop_ctx.finalize_prepare_outcome(prepare_outcome=prepared_entry),
            )
            continue
        prepared_by_index[index] = prepared_entry
    return prepared_by_index


def _finalized_prepared_result(
    *,
    loop_ctx: Any,
    tool_call: Any,
    prepared_dispatch: PreparedToolDispatch,
) -> tuple[Any, Any]:
    prepared_dispatch, raw_result = _execute_one(
        loop_ctx,
        prepared_dispatch=prepared_dispatch,
    )
    return (
        tool_call,
        loop_ctx.finalize_tool_result(
            prepared_dispatch=prepared_dispatch,
            raw_result=raw_result,
        ),
    )


def _execute_prepared_sub_batch(
    *,
    loop_ctx: Any,
    tool_calls: list[Any],
    prepared_by_index: dict[int, PreparedToolDispatch],
    sub_batch: list[int],
    results: dict[int, tuple[Any, Any]],
) -> None:
    if len(sub_batch) == 1:
        index = sub_batch[0]
        results[index] = _finalized_prepared_result(
            loop_ctx=loop_ctx,
            tool_call=tool_calls[index],
            prepared_dispatch=prepared_by_index[index],
        )
        return
    with ThreadPoolExecutor(max_workers=len(sub_batch)) as executor:
        futures = {
            index: executor.submit(
                copy_context().run,
                _execute_one,
                loop_ctx,
                prepared_dispatch=prepared_by_index[index],
            )
            for index in sub_batch
        }
        for index, (prepared_dispatch, raw_result) in _completed_futures(futures):
            results[index] = (
                tool_calls[index],
                loop_ctx.finalize_tool_result(
                    prepared_dispatch=prepared_dispatch,
                    raw_result=raw_result,
                ),
            )


def _account_graph_result(
    loop_ctx: Any,
    loop_state: Any,
    call: ToolCall,
    outcome: CommandExecutionOutcome,
) -> None:
    if not outcome.tool_budget_debited:
        _debit_tool_budget(loop_ctx)
        outcome.tool_budget_debited = True
    tool_name = call.name.strip()
    loop_state.tool_calls_made.append(tool_name)
    loop_state.total_tool_calls += 1
    _append_tool_result_payload(
        loop_state,
        call_id=call.id,
        tool_name=tool_name,
        action_result=outcome.action_result,
        turn_scope_id=str(loop_ctx.state.trace_id or ""),
        job_pending=outcome.job is not None,
    )


def execute_dependent_tool_batch(
    *,
    loop_ctx: Any,
    loop_state: Any,
    tool_calls: list[ToolCall],
    include_reflect: bool,
    tool_batch_runner: Any,
) -> list[tuple[ToolCall, CommandExecutionOutcome]]:
    calls = [
        ProviderToolCall(name=call.name, id=call.id, depends_on=call.depends_on)
        for call in tool_calls
    ]
    outcomes: dict[int, CommandExecutionOutcome] = {}
    confirmation_pending = False

    def succeeded(index: int) -> bool:
        outcome = outcomes[index]
        return (
            outcome.job is None
            and outcome.action_result is not None
            and outcome.action_result.status == "success"
        )

    for index, error in iter_dependency_calls(calls, succeeded=succeeded):
        raise_if_cancelled()
        call = tool_calls[index]
        command = _tool_command_for_call(tool_call=call)
        if error is not None:
            outcome = CommandExecutionOutcome(
                approved_command=command,
                dispatch_skipped=True,
                action_result=ActionResult(
                    command_id=command.command_id,
                    status="failed",
                    summary=error.error,
                    error=ActionError(
                        code=error.data["reason_code"],
                        message=error.error,
                        details=error.data,
                    ),
                ),
            )
        elif confirmation_pending and requires_individual_confirmation(command):
            outcome = CommandExecutionOutcome(
                approved_command=command,
                dispatch_skipped=True,
                action_result=_deferred_confirmation(command),
            )
        elif tool_batch_runner is not None:
            [(returned_call, outcome)] = tool_batch_runner(
                loop_ctx=loop_ctx,
                loop_state=loop_state,
                tool_calls=[call],
                include_reflect=include_reflect,
            )
            if returned_call.id != call.id:
                raise ValueError("Tool batch runner returned a different call ID")
        elif _supports_prepared_parallel_dispatch(loop_ctx):
            entry = loop_ctx.prepare_tool_dispatch(
                command=command, include_reflect=include_reflect
            )
            if isinstance(entry, PrepareOutcome):
                outcome = loop_ctx.finalize_prepare_outcome(prepare_outcome=entry)
            else:
                raise_if_cancelled()
                _, outcome = _finalized_prepared_result(
                    loop_ctx=loop_ctx, tool_call=call, prepared_dispatch=entry
                )
        else:
            outcome = loop_ctx.execute_command(
                command=command, include_reflect=include_reflect
            )

        if outcome.action_result is None:
            outcome.action_result = _build_missing_action_result(call.name)
        if not outcome.dispatch_skipped:
            _account_graph_result(loop_ctx, loop_state, call, outcome)
        if outcome.policy_approval_id and requires_individual_confirmation(command):
            confirmation_pending = True
        outcomes[index] = outcome
        persist_terminal_tool_result(
            loop_ctx,
            loop_state=loop_state,
            turn_scope_id=str(loop_ctx.state.trace_id or ""),
            tool_call=call,
            action_result=outcome.action_result,
            finalized=not outcome.dispatch_skipped,
        )
        raise_if_cancelled()

    return [(call, outcomes[index]) for index, call in enumerate(tool_calls)]


def execute_parallel_tool_batch(
    *,
    loop_ctx: Any,
    loop_state: Any,
    tool_calls: list[Any],
    include_reflect: bool,
    provider_parallel_tool_capacity: int = 1,
) -> ParallelDispatchResult:
    if not _supports_prepared_parallel_dispatch(loop_ctx):
        return _execute_parallel_tool_batch_without_prepared_dispatch(
            loop_ctx=loop_ctx,
            loop_state=loop_state,
            tool_calls=tool_calls,
            include_reflect=include_reflect,
            provider_parallel_tool_capacity=provider_parallel_tool_capacity,
        )

    causal_batch = classify_batch(tool_calls)
    results_by_index: dict[int, tuple[Any, Any]] = {}
    parallel_fan_out_count = 0
    tool_calls_parallel = 0
    tool_calls_sequential = 0

    capacity = max(0, provider_parallel_tool_capacity)

    prepared_by_index = _collect_prepared_dispatches(
        loop_ctx=loop_ctx,
        tool_calls=tool_calls,
        prepared_entries=_prepare_dispatch_entries(
            loop_ctx=loop_ctx,
            tool_calls=tool_calls,
            include_reflect=include_reflect,
        ),
        results_by_index=results_by_index,
    )

    with _persist_partial_results(loop_ctx, loop_state, results_by_index):
        for group in causal_batch.groups:
            dispatch_indices = [index for index in group if index in prepared_by_index]
            if not dispatch_indices:
                continue
            if len(dispatch_indices) <= 1 or capacity == 1:
                tool_calls_sequential += len(dispatch_indices)
                for index in dispatch_indices:
                    results_by_index[index] = _finalized_prepared_result(
                        loop_ctx=loop_ctx,
                        tool_call=tool_calls[index],
                        prepared_dispatch=prepared_by_index[index],
                    )
                continue

            indices = sorted(dispatch_indices)
            effective_cap = capacity if capacity > 0 else len(indices)
            sub_batches = [
                indices[start : start + effective_cap]
                for start in range(0, len(indices), effective_cap)
            ]
            for sub_batch in sub_batches:
                if len(sub_batch) == 1:
                    tool_calls_sequential += 1
                else:
                    parallel_fan_out_count += 1
                    tool_calls_parallel += len(sub_batch)
                _execute_prepared_sub_batch(
                    loop_ctx=loop_ctx,
                    tool_calls=tool_calls,
                    prepared_by_index=prepared_by_index,
                    sub_batch=sub_batch,
                    results=results_by_index,
                )

    return ParallelDispatchResult(
        ordered_results=tuple(
            results_by_index[index] for index in range(len(tool_calls))
        ),
        parallel_fan_out_count=parallel_fan_out_count,
        tool_calls_parallel=tool_calls_parallel,
        tool_calls_sequential=tool_calls_sequential,
    )
