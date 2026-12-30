from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from openminion.modules.task.project.constants import SECURITY_REPAIR_DELEGATE_MODES
from openminion.modules.task.project.policy import security_repair_tool_names
from openminion.modules.tool.plugin_api import confirmation_preview_payload

from ..runtime.context import build_context as build_context_pack
from ..bootstrap.skill.hints import resolve_skill_hints as resolve_skill_hints_events
from ..execution.failure_response import (
    build_time_sensitive_failure_response as build_time_sensitive_failure_response_events,
)
from ..execution.tool_inventory import (
    build_tool_inventory_response as build_tool_inventory_response_events,
)
from ..execution import (
    advance_after_action as advance_after_action_exec,
    apply_closure_judgment as apply_closure_judgment_exec,
    available_tool_names as available_tool_names_exec,
    budget_blocked_result as budget_blocked_result_exec,
    build_forced_tool_command as build_forced_tool_command_exec,
    evaluate_turn_closure as evaluate_turn_closure_exec,
    normalize_execution_result as normalize_execution_result_exec,
    reconcile_pending_jobs as reconcile_pending_jobs_exec,
    remember_idempotency as remember_idempotency_exec,
    resolve_browser_tool as resolve_browser_tool_exec,
    resolve_capability_tool_fallback as resolve_capability_tool_fallback_exec,
    resolve_forced_tool_name as resolve_forced_tool_name_exec,
    run_recursive_turn as run_recursive_turn_exec,
    validate_tool_args as validate_tool_args_exec,
)
from ..execution.feasibility import assess_plan_feasibility
from ..loop.clarify import (
    clarify as clarify_flow,
    enter_clarify_mode as enter_clarify_mode_flow,
    process_clarification_response as process_clarification_response_flow,
)
from ..loop.orchestration import decide as decide_flow
from ..loop.tools.confirmation import (
    confirmation_required_user_message,
)
from ..bootstrap.recovery import heuristic_decision as heuristic_decision_flow
from ..bootstrap.payloads import (
    normalize_decision_payload as normalize_decision_payload_flow,
)
from ..runtime.memory import apply_improvements
from ..meta.bridge import (
    apply_meta_directive as apply_meta_directive_flow,
    evaluate_meta as evaluate_meta_flow,
    meta_override_response as meta_override_response_flow,
    meta_tool_restriction_reason as meta_tool_restriction_reason_flow,
    respond_with_meta as respond_with_meta_flow,
)
from ..runtime.verification.policy import (
    resolve_verification_mode,
    verify as verify_policy,
)
from .turn import (
    autonomous_requires_confirmation as autonomous_requires_confirmation_utils,
    command_has_side_effects as command_has_side_effects_utils,
    debit_tokens as debit_tokens_runner_logging,
    direct_response as direct_response_utils,
    estimate_tokens as estimate_tokens_runner_logging,
    idempotency_key as idempotency_key_utils,
    interpret as interpret_runner_utils,
    is_time_sensitive_tool_command as is_time_sensitive_tool_command_utils,
    now_ms as now_ms_utils,
    track_call_completed as track_call_completed_runner_logging,
    track_call_started as track_call_started_runner_logging,
    validate_call_order as validate_call_order_runner_logging,
)
from ..schemas import AskUserCommand, Command, PolicyDecision, WorkingState
from ..constants import BRAIN_COMMAND_KIND_ASK_USER
from ..schemas.commands import AgentCommand, ToolCommand
from ..tools.action_dispatch import security_repair_active
from openminion.modules.runtime.sync import raise_if_cancelled
from openminion.modules.telemetry.trace.phase_timing import active_chat_phase
from .tick.context import (
    _clear_pending_confirmation_metadata,
    _deny_pending_confirmation,
    _grant_once_from_confirmation,
)
from ..tools.executor import execute_action
from ..tools.executor.arguments import normalize_tool_call_envelope
from openminion.modules.tool.contracts.model_ids import (  # noqa: PLC0415
    MODEL_TASK_CANCEL,
    MODEL_TASK_DELEGATE,
    MODEL_TASK_SCHEDULE,
)
from ..state import (
    compact as compact_state,
    consume_tick as consume_tick_state,
    load_or_init_state,
    respond as respond_state,
    save_state,
)
from ..tools.parser import (
    normalize_command_payload,
    parse_agent_command,
    parse_tool_command,
)
from ..tools.schema import (
    build_prompt_tool_schemas,
    collect_runtime_tool_schemas,
    tool_description,
    tool_parameters,
)


def _delegate_without_runner(func: Callable[..., Any]) -> Callable[..., Any]:
    def _delegate(_runner: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    return _delegate


def _delegate_with_runner_keyword(func: Callable[..., Any]) -> Callable[..., Any]:
    def _delegate(runner: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, runner=runner, **kwargs)

    return _delegate


def _normalize_decision_payload_delegate(runner: Any, raw: Any) -> Any:
    return normalize_decision_payload_flow(runner=runner, raw=raw)


def _format_confirmation_value(value: Any) -> str:
    text = str(value).replace("\n", " ").strip()
    if len(text) > 180:
        return f"{text[:177]}..."
    return text


def _format_every_schedule(every_ms: int) -> str:
    if every_ms % 86_400_000 == 0:
        days = every_ms // 86_400_000
        return f"every {days} day{'s' if days != 1 else ''}"
    if every_ms % 3_600_000 == 0:
        hours = every_ms // 3_600_000
        return f"every {hours} hour{'s' if hours != 1 else ''}"
    if every_ms % 60_000 == 0:
        minutes = every_ms // 60_000
        return f"every {minutes} minute{'s' if minutes != 1 else ''}"
    if every_ms % 1_000 == 0:
        seconds = every_ms // 1_000
        return f"every {seconds} second{'s' if seconds != 1 else ''}"
    return f"every {every_ms}ms"


def _render_schedule_for_confirmation(schedule: Any) -> str:
    if not isinstance(schedule, Mapping):
        return _format_confirmation_value(schedule)
    kind = str(schedule.get("kind") or "").strip().lower()
    if kind == "every":
        every_ms = int(schedule.get("every_ms", 0) or 0)
        if every_ms > 0:
            return _format_every_schedule(every_ms)
    if kind == "cron":
        expr = str(schedule.get("expr") or "").strip()
        tz_name = str(schedule.get("tz") or "UTC").strip()
        if expr:
            return f"cron {expr} ({tz_name})"
    if kind == "at":
        at_value = str(schedule.get("at") or "").strip()
        if at_value:
            return f"at {at_value}"
    return _format_confirmation_value(schedule)


def _build_confirmation_question(*, command: Command, fallback: str) -> str:
    if command.kind != "tool":
        return fallback
    tool_name = command.tool_name
    args = command.args

    details: list[str] = []
    if tool_name == MODEL_TASK_SCHEDULE:
        instruction = str(args.get("instruction") or "").strip()
        schedule_text = _render_schedule_for_confirmation(args.get("schedule"))
        task_name = str(args.get("name") or "").strip()
        task_id = str(args.get("task_id") or "").strip()
        if instruction:
            details.append(
                f'- instruction: "{_format_confirmation_value(instruction)}"'
            )
        if schedule_text:
            details.append(f"- schedule: {schedule_text}")
        if task_name:
            details.append(f'- name: "{_format_confirmation_value(task_name)}"')
        if task_id:
            details.append(f'- task_id: "{_format_confirmation_value(task_id)}"')
    elif tool_name == MODEL_TASK_CANCEL:
        task_id = str(args.get("task_id") or "").strip()
        if task_id:
            details.append(f'- task_id: "{_format_confirmation_value(task_id)}"')

    if not details:
        return fallback

    header = f"{tool_name} will be called with:"
    prefix = fallback or "Policy requires confirmation before proceeding."
    return f"{prefix}\n\n{header}\n" + "\n".join(details)


def _evaluate_policy_decision(
    runner: Any,
    *,
    state: WorkingState,
    command: Command,
    logger: Any,
) -> PolicyDecision:
    outside_repair_scope = isinstance(command, AgentCommand) and security_repair_active(
        runner, state
    )
    valid_envelope = True
    if isinstance(command, ToolCommand):
        valid_envelope = normalize_tool_call_envelope(runner, command)
        allowed_tools = security_repair_tool_names(
            getattr(runner, "task_manager", None),
            task_id=state.resume_task_id_hint,
            agent_id=state.agent_id,
            child_binding=state.module_state.get("security_repair_binding"),
        )
        mode = command.args.get("mode", "sync")
        outside_repair_scope = allowed_tools is not None and (
            command.tool_name not in allowed_tools
            or (
                command.tool_name == MODEL_TASK_DELEGATE
                and (
                    mode not in SECURITY_REPAIR_DELEGATE_MODES
                    or (mode == "sync" and command.args.get("code_bearing") is not True)
                )
            )
        )
    if not valid_envelope:
        decision = PolicyDecision(
            outcome="DENY", explanation="Invalid tool call envelope."
        )
    elif outside_repair_scope:
        decision = PolicyDecision(
            outcome="DENY",
            explanation="Command is outside the approved security repair scope.",
        )
    elif runner.policy_api is None:
        decision = PolicyDecision(
            outcome="ALLOW", explanation="No policy engine configured."
        )
    else:
        decision = runner.policy_api.evaluate(
            command=command,
            working_state=state,
            session_context={
                "session_id": state.session_id,
                "trace_id": state.trace_id,
                "constraints": state.constraints,
                "mode_name": state.active_mode_name,
            },
        )
    payload: dict[str, Any] = {
        "outcome": decision.outcome,
        "explanation": decision.explanation,
        "require_clarification": decision.require_clarification,
    }
    if decision.clarification_question:
        payload["clarification_question"] = decision.clarification_question
    if decision.patched_command is not None:
        payload["patched_command"] = decision.patched_command.model_dump(mode="json")
    logger.emit("policy.applied", payload, trace_id=state.trace_id)
    return decision


def _resolve_callback_confirmation(
    runner: Any,
    *,
    state: WorkingState,
    command: ToolCommand,
    decision: PolicyDecision,
    logger: Any,
) -> PolicyDecision:
    state.pending_policy_approval_id = decision.approval_id
    state.pending_policy_confirmation_preview = decision.confirmation_preview
    state.pending_policy_facts = dict(decision.policy_facts)
    facts = dict(decision.policy_facts)
    if decision.confirmation_preview is not None:
        facts["confirmation_preview"] = confirmation_preview_payload(
            decision.confirmation_preview
        )
    grant_id = None
    try:
        raise_if_cancelled()
        with active_chat_phase("approval_wait"):
            approved = runner._approval_callback(
                command.tool_name,
                dict(command.args),
                decision.approval_id or command.command_id,
                facts,
            )
        raise_if_cancelled()
        if not approved:
            return PolicyDecision(
                outcome="DENY",
                explanation="Confirmation denied. The action was not run.",
            )
        grant_id, _supported = _grant_once_from_confirmation(
            runner, state=state, command=command, logger=logger
        )
        if not grant_id:
            return PolicyDecision(
                outcome="DENY", explanation="Tool approval could not be resolved."
            )
        return _evaluate_policy_decision(
            runner, state=state, command=command, logger=logger
        )
    finally:
        if not grant_id:
            _deny_pending_confirmation(runner, state=state)
        _clear_pending_confirmation_metadata(state)


def _approve_delegate(
    runner: Any,
    *,
    state: WorkingState,
    command: Command,
    logger: Any,
) -> Command:
    decision = _evaluate_policy_decision(
        runner, state=state, command=command, logger=logger
    )
    if (
        decision.outcome == "REQUIRE_CONFIRMATION"
        and command.kind == "tool"
        and getattr(runner, "_approval_callback", None) is not None
    ):
        decision = _resolve_callback_confirmation(
            runner, state=state, command=command, decision=decision, logger=logger
        )
    inputs = dict(command.inputs)
    local_replay = (
        inputs.get("confirmation_source") == "policy_replay"
        and str(inputs.get("confirmation_grant_id", "")).startswith(
            "local-confirmation-"
        )
        and command.command_id in state.local_confirmation_command_ids
    )
    if local_replay:
        state.local_confirmation_command_ids.remove(command.command_id)

    if decision.outcome == "REQUIRE_CLARIFICATION" or decision.require_clarification:
        return AskUserCommand(
            kind=BRAIN_COMMAND_KIND_ASK_USER,
            title="Policy clarification required",
            question=decision.clarification_question
            or decision.explanation
            or "Please provide clarification before proceeding.",
            success_criteria={"clarification_received": True},
        )
    if decision.outcome == "DENY":
        state.pending_confirmation_command = None
        _clear_pending_confirmation_metadata(state)
        return AskUserCommand(
            kind=BRAIN_COMMAND_KIND_ASK_USER,
            title="Policy denied",
            disposition="policy_denied",
            question=decision.explanation or "Policy denied this action.",
            success_criteria={"user_acknowledged": True},
        )
    if decision.outcome == "ALLOW":
        if decision.matched_grant_id:
            command = command.model_copy(deep=True)
            command.inputs = {
                **dict(command.inputs),
                "confirmation_source": "policy_replay",
                "confirmation_grant_id": decision.matched_grant_id,
            }
        elif not local_replay and (
            "confirmation_source" in command.inputs
            or "confirmation_grant_id" in command.inputs
        ):
            command = command.model_copy(deep=True)
            command.inputs = dict(command.inputs)
            command.inputs.pop("confirmation_source", None)
            command.inputs.pop("confirmation_grant_id", None)
        return command
    if decision.outcome == "MODIFY":
        modified = (decision.patched_command or command).model_copy(deep=True)
        modified.inputs = dict(modified.inputs)
        modified.inputs.pop("confirmation_source", None)
        modified.inputs.pop("confirmation_grant_id", None)
        return modified
    if decision.outcome == "REQUIRE_CONFIRMATION" and local_replay:
        return command
    fallback_question = (
        decision.explanation
        or "Policy requires confirmation before proceeding. Proceed?"
    )
    if decision.confirmation_preview is not None or decision.policy_facts:
        confirmation_question = confirmation_required_user_message(
            command, decision.confirmation_preview, decision.policy_facts
        )
    else:
        confirmation_question = _build_confirmation_question(
            command=command,
            fallback=fallback_question,
        )
    state.pending_policy_approval_id = decision.approval_id
    state.pending_policy_confirmation_preview = decision.confirmation_preview
    state.pending_policy_facts = dict(decision.policy_facts)
    return AskUserCommand(
        kind=BRAIN_COMMAND_KIND_ASK_USER,
        title="Policy confirmation required",
        question=confirmation_question,
        options=["Yes", "No"],
        success_criteria={"confirmation_received": True},
    )


RUNNER_DELEGATES: dict[str, Callable[..., Any]] = {
    "_run_recursive_turn": run_recursive_turn_exec,
    "_load_or_init_state": load_or_init_state,
    "_save_state": save_state,
    "_interpret": interpret_runner_utils,
    "_collect_runtime_tool_schemas": collect_runtime_tool_schemas,
    "_build_prompt_tool_schemas": build_prompt_tool_schemas,
    "_tool_description": _delegate_without_runner(tool_description),
    "_tool_parameters": _delegate_without_runner(tool_parameters),
    "_normalize_command_payload": _delegate_without_runner(normalize_command_payload),
    "_normalize_decision_payload": _normalize_decision_payload_delegate,
    "_autonomous_requires_confirmation": _delegate_without_runner(
        autonomous_requires_confirmation_utils
    ),
    "_approve": _approve_delegate,
    "_act": execute_action,
    "_clarify": clarify_flow,
    "_decide": decide_flow,
    "_heuristic_decision": heuristic_decision_flow,
    "_is_time_sensitive_tool_command": is_time_sensitive_tool_command_utils,
    "_build_time_sensitive_failure_response": build_time_sensitive_failure_response_events,
    "_build_tool_inventory_response": build_tool_inventory_response_events,
    "_improve": apply_improvements,
    "_compact": compact_state,
    "_advance_after_action": advance_after_action_exec,
    "_evaluate_turn_closure": evaluate_turn_closure_exec,
    "_apply_closure_judgment": apply_closure_judgment_exec,
    "_assess_plan_feasibility": assess_plan_feasibility,
    "_evaluate_meta": evaluate_meta_flow,
    "_apply_meta_directive": apply_meta_directive_flow,
    "_meta_override_response": meta_override_response_flow,
    "_respond_with_meta": respond_with_meta_flow,
    "_command_has_side_effects": command_has_side_effects_utils,
    "_meta_tool_restriction_reason": _delegate_without_runner(
        meta_tool_restriction_reason_flow
    ),
    "_resolve_verification_mode": _delegate_without_runner(resolve_verification_mode),
    "_resolve_skill_hints": resolve_skill_hints_events,
    "_verify": _delegate_without_runner(verify_policy),
    "_respond": respond_state,
    "_direct_response": _delegate_without_runner(direct_response_utils),
    "_consume_tick": _delegate_without_runner(consume_tick_state),
    "_reconcile_pending_jobs": reconcile_pending_jobs_exec,
    "_build_context": build_context_pack,
    "_track_call_started": track_call_started_runner_logging,
    "_track_call_completed": track_call_completed_runner_logging,
    "_validate_call_order": validate_call_order_runner_logging,
    "_estimate_tokens": estimate_tokens_runner_logging,
    "_debit_tokens": _delegate_without_runner(debit_tokens_runner_logging),
    "_remember_idempotency": remember_idempotency_exec,
    "_validate_tool_args": validate_tool_args_exec,
    "_normalize_execution_result": _delegate_without_runner(
        normalize_execution_result_exec
    ),
    "_budget_blocked_result": _delegate_without_runner(budget_blocked_result_exec),
    "_resolve_forced_tool_name": resolve_forced_tool_name_exec,
    "_resolve_capability_tool_fallback": _delegate_without_runner(
        resolve_capability_tool_fallback_exec
    ),
    "_build_forced_tool_command": build_forced_tool_command_exec,
    "_parse_tool_command": _delegate_with_runner_keyword(parse_tool_command),
    "_parse_agent_command": _delegate_with_runner_keyword(parse_agent_command),
    "_idempotency_key": _delegate_without_runner(idempotency_key_utils),
    "_available_tool_names": available_tool_names_exec,
    "_resolve_browser_tool": resolve_browser_tool_exec,
    "_now_ms": _delegate_without_runner(now_ms_utils),
    "_process_clarification_response": process_clarification_response_flow,
    "_enter_clarify_mode": enter_clarify_mode_flow,
}
