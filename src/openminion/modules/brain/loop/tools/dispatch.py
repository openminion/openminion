"""Adaptive loop dispatch runtime helpers."""

from __future__ import annotations

from typing import Any

from openminion.modules.brain.constants import BRAIN_ACTION_STATUS_FAILED
from openminion.modules.brain.schemas import ActionError, ActionResult, new_uuid

from .contracts import (
    AdaptiveToolLoopContext,
    AdaptiveToolLoopProfile,
    AdaptiveToolLoopState,
    profile_include_reflect,
)
from .parallel import execute_dependent_tool_batch, execute_parallel_tool_batch
from .shortlisting import activate_requestable_tool
from .telemetry import _accumulate_parallel_telemetry


def _tool_request_result(
    *,
    requested_name: str,
    active_tool_names: set[str],
    requestable_specs_by_name: dict[str, Any],
    active_tool_specs: list[Any],
    arguments: dict[str, Any] | None = None,
) -> tuple[ActionResult, bool]:
    if arguments is not None:
        arguments = dict(arguments)
        terminal_value = arguments.get("terminal_after_success")
        if isinstance(terminal_value, str) and terminal_value.strip().lower() in {
            "false",
            "true",
        }:
            arguments["terminal_after_success"] = (
                terminal_value.strip().lower() == "true"
            )
        unexpected = sorted(set(arguments) - {"name", "terminal_after_success"})
        terminal_after_success = arguments.get("terminal_after_success", False)
        if (
            not isinstance(arguments.get("name"), str)
            or not isinstance(terminal_after_success, bool)
            or unexpected
        ):
            return (
                ActionResult(
                    command_id=new_uuid(),
                    status=BRAIN_ACTION_STATUS_FAILED,
                    summary="tool.request arguments do not match its schema.",
                    outputs={"tool_name": requested_name, "activated": False},
                    error=ActionError(
                        code="TOOL_REQUEST_INVALID_ARGUMENTS",
                        message="Invalid tool.request arguments.",
                        details={"unexpected_fields": unexpected},
                    ),
                ),
                False,
            )
    if not requested_name:
        return (
            ActionResult(
                command_id=new_uuid(),
                status=BRAIN_ACTION_STATUS_FAILED,
                summary="tool.request requires an exact inactive tool name.",
                error=ActionError(
                    code="TOOL_REQUEST_MISSING_NAME",
                    message="Missing required tool name.",
                ),
            ),
            False,
        )
    if requested_name in active_tool_names:
        return (
            ActionResult(
                command_id=new_uuid(),
                status="success",
                summary=f"Tool schema already active: {requested_name}",
                outputs={"tool_name": requested_name, "activated": False},
            ),
            False,
        )
    requested_spec = requestable_specs_by_name.get(requested_name)
    if requested_spec is None:
        requestable_names = sorted(requestable_specs_by_name)
        return (
            ActionResult(
                command_id=new_uuid(),
                status=BRAIN_ACTION_STATUS_FAILED,
                summary=(
                    f"Tool schema is not requestable in this loop: {requested_name}. "
                    f"Use one exact name from: {requestable_names}"
                ),
                outputs={"tool_name": requested_name, "activated": False},
                error=ActionError(
                    code="TOOL_REQUEST_UNAVAILABLE",
                    message="Requested tool is not available in this loop.",
                    details={
                        "tool_name": requested_name,
                        "requestable_tool_names": requestable_names,
                    },
                ),
            ),
            False,
        )
    activated = activate_requestable_tool(
        tool_name=requested_name,
        active_tool_names=active_tool_names,
        requestable_specs_by_name=requestable_specs_by_name,
        active_tool_specs=active_tool_specs,
    )
    return (
        ActionResult(
            command_id=new_uuid(),
            status="success",
            summary=f"Activated tool schema: {requested_name}",
            outputs={"tool_name": requested_name, "activated": activated},
        ),
        activated,
    )


def _dispatch_tool_batches(
    loop_ctx: AdaptiveToolLoopContext,
    *,
    profile: AdaptiveToolLoopProfile,
    loop_state: AdaptiveToolLoopState,
    tool_calls: list[Any],
    tool_batch_runner: Any,
    loop_cache: Any,
) -> tuple[list[tuple[Any, Any]], frozenset[int], int]:
    if any(call.depends_on for call in tool_calls):
        results = execute_dependent_tool_batch(
            loop_ctx=loop_ctx,
            loop_state=loop_state,
            tool_calls=tool_calls,
            include_reflect=profile_include_reflect(profile),
            tool_batch_runner=tool_batch_runner,
        )
        _accumulate_parallel_telemetry(
            loop_state,
            parallel_fan_out_count=0,
            tool_calls_parallel=0,
            tool_calls_sequential=sum(
                not result.dispatch_skipped for _, result in results
            ),
        )
        return results, frozenset(), 0

    cached_results: dict[int, Any] = {}
    uncached_tool_calls: list[Any] = []
    for tc_idx, tool_call in enumerate(tool_calls):
        tc_name = str(getattr(tool_call, "name", "") or "").strip()
        tc_args = dict(getattr(tool_call, "arguments", {}) or {})
        cached_result = loop_cache.get(tc_name, tc_args)
        if cached_result is not None:
            cached_results[tc_idx] = cached_result
        else:
            uncached_tool_calls.append(tool_call)

    iter_batch_parallel_count = 0
    if tool_batch_runner is None:
        if uncached_tool_calls:
            dispatch_result = execute_parallel_tool_batch(
                loop_ctx=loop_ctx,
                loop_state=loop_state,
                tool_calls=uncached_tool_calls,
                include_reflect=profile_include_reflect(profile),
                provider_parallel_tool_capacity=int(
                    profile.provider_parallel_tool_capacity or 0
                ),
            )
            _accumulate_parallel_telemetry(
                loop_state,
                parallel_fan_out_count=dispatch_result.parallel_fan_out_count,
                tool_calls_parallel=dispatch_result.tool_calls_parallel,
                tool_calls_sequential=dispatch_result.tool_calls_sequential,
            )
            iter_batch_parallel_count = dispatch_result.tool_calls_parallel
            dispatch_pairs: list[tuple[Any, Any]] = list(
                dispatch_result.ordered_results
            )
        else:
            dispatch_pairs = []
    elif uncached_tool_calls:
        dispatch_pairs = list(
            tool_batch_runner(
                loop_ctx=loop_ctx,
                tool_calls=uncached_tool_calls,
                include_reflect=profile_include_reflect(profile),
                loop_state=loop_state,
            )
        )
    else:
        dispatch_pairs = []

    ordered_tool_results: list[tuple[Any, Any]] = []
    dispatch_iter = iter(dispatch_pairs)
    for tc_idx, tool_call in enumerate(tool_calls):
        if tc_idx in cached_results:
            ordered_tool_results.append((tool_call, cached_results[tc_idx]))
        else:
            ordered_tool_results.append(next(dispatch_iter))

    return (
        ordered_tool_results,
        frozenset(cached_results),
        iter_batch_parallel_count,
    )
