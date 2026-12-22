import json
from typing import Any

from openminion.base.constants import STATE_KEY_WORKING
from openminion.base.config.core import resolve_default_agent_id
from openminion.modules.brain.runner import BrainRunner
from openminion.modules.llm.providers.envelope_v2 import CONTRACT_VERSION_V2
from openminion.modules.session.capture import capture_response_metadata
from openminion.modules.telemetry.usage.coverage import coverage_from_session_events
from openminion.services.brain.post_execution.usage import (
    collect_llm_call_events,
    count_llm_calls,
    summarize_llm_usage,
)

_STRUCTURED_ACTION_OUTPUT_METADATA_KEYS: tuple[str, ...] = (
    "adaptive.finalization_status",
    "pending_turn_context",
    "project_handoff",
    "meta_rule_preference",
    "session_work_summary",
    "goal_declaration",
    "goal_revision",
    "memory_consolidation.target_scope",
    "memory_consolidation.candidate_ids",
    "memory_consolidation.state_hash",
)

# Legacy result shapes state the decision in the code; explicit producer facts win.
_LEGACY_EVENT_KINDS = {
    "require_approval": "approval_required",
    "confirm_required": "approval_required",
    "approval_denied": "policy_denied",
    "policy_denied": "policy_denied",
    "tool_exposure_denied": "policy_denied",
}


def _build_turn_response_metadata(
    self,
    *,
    runner: BrainRunner,
    step_out: Any,
    session_id: str,
    request_id: str | None,
    elapsed_ms: float,
    llm_steps: int,
    termination_reason: str,
) -> dict[str, str]:
    working_state = getattr(step_out, STATE_KEY_WORKING, None)
    action_outputs = getattr(getattr(step_out, "action_result", None), "outputs", None)
    if not isinstance(action_outputs, dict):
        action_outputs = {}
    events = collect_llm_call_events(
        runner=runner,
        session_id=session_id,
        trace_id=request_id,
        run_id=str(getattr(working_state, "root_turn_id", "") or ""),
    )
    llm_call_counts = count_llm_calls(events, max(0, llm_steps))
    usage = summarize_llm_usage(events)
    if not events:
        for key in (
            "total_input_tokens_used",
            "total_output_tokens_used",
            "total_tokens_used",
        ):
            usage[key] = int(action_outputs.get(key, 0) or 0)
    tool_calls_count = int(action_outputs.get("tool_calls_count", 0) or 0)
    _default_agent_id = resolve_default_agent_id(self._config)
    metadata = {
        "agent": self._config.agents[_default_agent_id].name or _default_agent_id,
        "provider": str(getattr(self._provider, "name", "brain-orchestrator")),
        "model": "brain-orchestrator",
        "inference_steps": str(max(llm_steps, 1)),
        "tool_loop_max_steps": "16",
        "tool_loop_termination_reason": termination_reason,
        "elapsed_ms": str(int(elapsed_ms)),
        "turn_duration_ms": str(int(elapsed_ms)),
        "brain_status": str(getattr(step_out, "status", "completed")),
        "brain_working_status": str(getattr(working_state, "status", "") or ""),
        "llm_call_counts_by_purpose": json.dumps(llm_call_counts, sort_keys=True),
        "llm_calls_count": str(sum(llm_call_counts.values())),
        "tool_calls_count": str(tool_calls_count),
        **{key: str(value) for key, value in usage.items()},
    }
    metadata["llm_usage_coverage"] = json.dumps(
        coverage_from_session_events(
            [{**event, "event_type": event["type"]} for event in events]
        ).as_payload(),
        sort_keys=True,
    )
    metadata.update(capture_response_metadata(step_out))
    trace_id = str(getattr(working_state, "trace_id", "") or "").strip() or request_id
    _attach_session_task_plan_metadata(
        metadata=metadata, runner=runner, session_id=session_id, request_id=trace_id
    )
    # Standalone actions can supply a declaration, but never override session facts.
    if (
        isinstance(action_outputs.get("task_plan"), dict)
        and not any(key.startswith("task_plan") for key in metadata)
        and not (
            trace_id
            and runner.session_api.list_events(
                session_id, event_type="task_plan.invalid_trailer", trace_id=trace_id
            )
        )
    ):
        for key in ("task_plan", "task_plan.revision"):
            if isinstance(action_outputs.get(key), dict):
                metadata[key] = json.dumps(action_outputs[key], sort_keys=True)
    action_error = getattr(getattr(step_out, "action_result", None), "error", None)
    if action_error is not None:
        metadata["error_code"] = str(getattr(action_error, "code", "") or "")
        metadata["error_message"] = str(getattr(action_error, "message", "") or "")
        error_details = getattr(action_error, "details", None)
        if isinstance(error_details, dict) and error_details:
            metadata["error_details"] = json.dumps(error_details, sort_keys=True)
            provider_request_id = str(error_details.get("request_id") or "").strip()
            if provider_request_id:
                metadata["provider_request_id"] = provider_request_id
    return metadata


def _attach_session_task_plan_metadata(
    *,
    metadata: dict[str, str],
    runner: BrainRunner,
    session_id: str,
    request_id: str | None,
) -> None:
    session_api = runner.session_api
    active_plan = session_api.get_active_task_plan(session_id)
    if active_plan:
        metadata["task_plan"] = json.dumps(active_plan, sort_keys=True)

    if not request_id:
        return

    def events(kind: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = session_api.list_events(
            session_id, event_type=f"task_plan.{kind}", trace_id=request_id
        )
        return records

    plan = active_plan
    if not plan and (declarations := events("declared")):
        plan = declarations[-1]["payload"].get("plan")
    plan_id = plan["plan_id"] if plan else None
    revisions = [
        revision
        for event in events("revised")
        if isinstance(revision := event["payload"].get("revision"), dict)
        and (plan_id is None or revision.get("plan_id") == plan_id)
    ]
    if revisions:
        metadata["task_plan.revisions"] = json.dumps(revisions, sort_keys=True)
        metadata["task_plan.revision"] = json.dumps(revisions[-1], sort_keys=True)
    for suffix in ("abandoned", "completed", "step_completed", "step_blocked"):
        for event in events(suffix):
            payload = event["payload"]
            if plan_id and payload.get("plan_id") != plan_id:
                continue
            if suffix.startswith("step_"):
                # A later revision can reset or remove an earlier step.
                if plan and not any(
                    step["step_id"] == payload["step_id"]
                    and step.get("status") == suffix.removeprefix("step_")
                    for step in plan["steps"]
                ):
                    continue
            elif not active_plan and (event_id := event.get("event_id")):
                snapshot = session_api.get_active_task_plan(
                    session_id, before_id=event_id
                )
                if snapshot and snapshot["plan_id"] == payload["plan_id"]:
                    plan = snapshot
            metadata[f"task_plan.{suffix}"] = json.dumps(payload, sort_keys=True)
    if plan:
        metadata["task_plan"] = json.dumps(plan, sort_keys=True)


def _security_events_from_tool_results(
    *,
    tool_results_payload: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, str]]:
    security_events: list[dict[str, str]] = []
    metadata_updates: dict[str, str] = {}
    for item in tool_results_payload:
        data = item.get("data", {})
        data = data if isinstance(data, dict) else {}
        code = str(item.get("error_code") or data.get("error_code") or "").strip()
        if not code:
            continue
        details = data.get("error_details")
        details = details if isinstance(details, dict) else {}
        if code.startswith("tool_budget") and details:
            metadata_updates["tool_budget"] = json.dumps(details, sort_keys=True)
        blocked_kind = str(item.get("blocked_kind") or data.get("blocked_kind") or "")
        source = str(item.get("denial_source") or data.get("denial_source") or "")
        # Only the concrete legacy decision codes map to an event; a budget denial
        # states itself through the producer's blocked_kind/denial_source facts.
        event_kind = blocked_kind.strip() or _LEGACY_EVENT_KINDS.get(code.lower(), "")
        if not event_kind:
            continue
        reason_code = str(item.get("reason_code") or data.get("reason_code") or "")
        security_events.append(
            {
                "event_kind": event_kind,
                "reason_code": reason_code.strip() or code,
                "policy_version": str(details.get("policy_version") or "v1"),
                "decision": str(details.get("decision") or code),
                "tool_name": str(item.get("tool_name") or item.get("name") or ""),
                "call_id": str(item.get("call_id") or item.get("id") or ""),
                "source": source.strip() or "policy",
            }
        )
    return security_events, metadata_updates


def _attach_tool_result_metadata(
    self,
    *,
    metadata: dict[str, str],
    tool_results_payload: list[dict[str, Any]],
    termination_reason: str,
) -> None:
    if not tool_results_payload:
        return
    metadata["tool_contract_version"] = CONTRACT_VERSION_V2
    metadata["tool_calls_count"] = str(len(tool_results_payload))
    metadata["tool_execution_count"] = str(len(tool_results_payload))
    metadata["tool_verified"] = str(
        all(bool(item.get("verified")) for item in tool_results_payload)
    ).lower()
    metadata["tool_results"] = json.dumps(
        tool_results_payload,
        sort_keys=True,
        default=str,
    )
    if not all(bool(item.get("ok")) for item in tool_results_payload):
        metadata["tool_loop_termination_reason"] = (
            termination_reason
            if termination_reason
            and termination_reason not in {"tool_final", "model_final"}
            else "tool_no_success"
        )
    else:
        metadata["tool_loop_termination_reason"] = (
            "tool_final" if termination_reason == "tool_final" else "model_final"
        )
    security_events, metadata_updates = _security_events_from_tool_results(
        tool_results_payload=tool_results_payload
    )
    metadata.update(metadata_updates)
    if security_events:
        metadata["security_events"] = json.dumps(security_events, sort_keys=True)


def _attach_cumulative_tool_result_metadata(
    *,
    metadata: dict[str, str],
    tool_results_payload: list[dict[str, Any]],
) -> None:
    if not tool_results_payload:
        return
    metadata["tool_calls_count_cumulative"] = str(len(tool_results_payload))
    metadata["tool_execution_count_cumulative"] = str(len(tool_results_payload))
    metadata["tool_calls_cumulative"] = json.dumps(
        tool_results_payload,
        sort_keys=True,
        default=str,
    )


def _attach_watch_outcome_metadata(
    *,
    metadata: dict[str, str],
    action_result: Any | None,
) -> None:
    if action_result is None:
        return
    outputs = getattr(action_result, "outputs", None)
    if not isinstance(outputs, dict):
        return
    if "watch.condition_met" not in outputs and "watch.summary" not in outputs:
        return
    condition_met = bool(outputs.get("watch.condition_met", False))
    summary = str(outputs.get("watch.summary", "") or "").strip()
    metadata["watch_condition_met"] = str(condition_met).lower()
    metadata["watch_outcome"] = json.dumps(
        {"condition_met": condition_met, "summary": summary},
        sort_keys=True,
    )
    if summary:
        metadata["watch_summary"] = summary


def _attach_delegation_result_metadata(
    *,
    metadata: dict[str, str],
    action_result: Any | None,
) -> None:
    if action_result is None:
        return
    outputs = getattr(action_result, "outputs", None)
    if not isinstance(outputs, dict):
        return
    result_summary = outputs.get("delegation_result_summary")
    if not isinstance(result_summary, dict):
        return
    metadata["delegation_result_summary"] = json.dumps(
        result_summary,
        sort_keys=True,
        default=str,
    )


def _attach_structured_action_output_metadata(
    *,
    metadata: dict[str, str],
    action_result: Any | None,
) -> None:
    outputs = getattr(action_result, "outputs", None)
    if not isinstance(outputs, dict):
        return
    for key in _STRUCTURED_ACTION_OUTPUT_METADATA_KEYS:
        value = outputs.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            metadata[key] = str(value).lower()
            continue
        if isinstance(value, (dict, list)):
            metadata[key] = json.dumps(value, sort_keys=True, default=str)
            continue
        token = str(value).strip()
        if token:
            metadata[key] = token
