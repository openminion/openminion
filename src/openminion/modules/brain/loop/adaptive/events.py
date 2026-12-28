from typing import Any

from openminion.modules.brain.execution.loop_contracts import (
    ExecutionContext,
)
from openminion.modules.brain.loop.tools import (
    AdaptiveToolLoopOutcome,
    PLAN_TOOL_ATTEMPTED_SCRATCHPAD_KEY,
    PLAN_TOOL_USED_SCRATCHPAD_KEY,
)
from openminion.modules.brain.trailers import (
    TrailerPostprocessService,
)
from openminion.modules.task.plan import (
    TaskPlan,
    TaskPlanRevision,
    TaskPlanStepBlocked,
    TaskPlanStepCompleted,
    TaskPlanTerminalSignal,
    apply_task_plan_signals,
    validate_task_plan_progress,
)

from ..services import runner_from_context
from ..tools.plan import _revised_task_plan, _sync_goal_plan
from ..tools.plan_control import (
    _validate_revision_lineage,
    complete_active_plan_if_ready,
)


def _append_task_plan_event(
    ctx: ExecutionContext,
    *,
    event_type: str,
    payload: dict[str, Any],
) -> bool:
    runner = runner_from_context(ctx)
    session_api = getattr(runner, "session_api", None) if runner is not None else None
    append_event = getattr(session_api, "append_event", None)
    if not callable(append_event):
        return False
    try:
        append_event(
            ctx.state.session_id,
            event_type,
            {"source": "trailer", **payload},
            actor_type="agent",
            actor_id=ctx.state.agent_id,
            trace={"trace_id": ctx.state.trace_id}
            if str(ctx.state.trace_id or "").strip()
            else None,
            importance=2,
            redaction="none",
            status="ok",
        )
    except Exception:  # noqa: BLE001
        return False
    return True


def _current_active_plan(ctx: ExecutionContext) -> dict[str, Any] | None:
    runner = runner_from_context(ctx)
    session_api = getattr(runner, "session_api", None) if runner is not None else None
    store = getattr(session_api, "store", None)
    get_slice = getattr(store or session_api, "get_slice", None)
    if not callable(get_slice):
        return None
    try:
        raw = get_slice(
            ctx.state.session_id,
            purpose="decide",
            limits={"max_turns": 1, "max_tool_events": 0},
        )
    except TypeError:
        try:
            raw = get_slice(
                session_id=ctx.state.session_id,
                purpose="decide",
                limits={"max_turns": 1, "max_tool_events": 0},
            )
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(raw, dict):
        return None
    active = raw.get("active_task_plan")
    if not isinstance(active, dict):
        return None
    return dict(active)


def _active_plan_id(active_plan: dict[str, Any] | None) -> str:
    if active_plan is None:
        return ""
    return str(active_plan.get("plan_id") or "").strip()


def _active_step_ids(active_plan: dict[str, Any] | None) -> set[str]:
    if active_plan is None:
        return set()
    steps = active_plan.get("steps")
    if not isinstance(steps, list):
        return set()
    return {
        str(step.get("step_id") or "").strip()
        for step in steps
        if isinstance(step, dict) and str(step.get("step_id") or "").strip()
    }


def _append_invalid_task_plan_event(
    ctx: ExecutionContext,
    *,
    trailer_type: str,
    reason: str,
    payload: dict[str, Any] | None,
) -> None:
    _append_task_plan_event(
        ctx,
        event_type="task_plan.invalid_trailer",
        payload={
            "trailer_type": trailer_type,
            "reason": reason,
            "payload": dict(payload or {}),
        },
    )


def _progress_payload_is_active(
    ctx: ExecutionContext,
    *,
    trailer_type: str,
    payload: dict[str, Any],
    active_plan: dict[str, Any] | None,
    require_step: bool,
) -> bool:
    active_plan_id = _active_plan_id(active_plan)
    payload_plan_id = str(payload.get("plan_id") or "").strip()
    if not active_plan_id or payload_plan_id != active_plan_id:
        _append_invalid_task_plan_event(
            ctx,
            trailer_type=trailer_type,
            reason="plan_id_mismatch",
            payload=payload,
        )
        return False
    if require_step:
        step_id = str(payload.get("step_id") or "").strip()
        if step_id not in _active_step_ids(active_plan):
            _append_invalid_task_plan_event(
                ctx,
                trailer_type=trailer_type,
                reason="unknown_step_id",
                payload=payload,
            )
            return False
    return True


def _postprocess_adaptive_response_trailers(
    ctx: ExecutionContext,
    loop_outcome: AdaptiveToolLoopOutcome,
    *,
    request_metadata: dict[str, Any] | None = None,
) -> None:
    runner = runner_from_context(ctx)
    session_api = getattr(runner, "session_api", None) if runner is not None else None
    if session_api is None:
        return
    payloads = {
        "task_plan": loop_outcome.task_plan,
        "task_plan_step_completed": loop_outcome.task_plan_step_completed,
        "task_plan_step_blocked": loop_outcome.task_plan_step_blocked,
        "task_plan_revision": loop_outcome.task_plan_revision,
        "task_plan_abandoned": loop_outcome.task_plan_abandoned,
        "task_plan_completed": loop_outcome.task_plan_completed,
        "session_work_summary": loop_outcome.session_work_summary,
    }
    service = TrailerPostprocessService()
    service.process(
        emitted_payloads=payloads,
        session_api=session_api,
        session_id=ctx.state.session_id,
        agent_id=ctx.state.agent_id,
        trace_id=str(ctx.state.trace_id or ""),
        route="adaptive_final",
        request_metadata=request_metadata,
    )


def _stage_plan_snapshot(
    ctx: ExecutionContext,
    active_plan: dict[str, Any] | None,
    payload: dict[str, Any],
    *,
    revised: bool,
    progress: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    event_type = "task_plan.revised" if revised else "task_plan.declared"
    event: dict[str, Any] = {}
    try:
        if revised:
            if not _progress_payload_is_active(
                ctx,
                trailer_type=event_type,
                payload=payload,
                active_plan=active_plan,
                require_step=False,
            ):
                return None
            revision = TaskPlanRevision.model_validate(payload)
            if _validate_revision_lineage(ctx, revision) is not None:
                raise ValueError("Invalid task plan revision lineage")
            plan = _revised_task_plan(active_plan, revision)
            if progress is not None:
                supplied = TaskPlan.model_validate(progress)
                by_id = {step.step_id: step for step in supplied.steps}
                if supplied.status != "active" or len(by_id) != len(plan.steps):
                    raise ValueError("Progress must match the revised plan")
                steps = []
                for step in plan.steps:
                    update = by_id.get(step.step_id)
                    if update is None or set(update.depends_on) != set(step.depends_on):
                        raise ValueError("Progress must match revised dependencies")
                    if update.status != "pending":
                        step = step.model_copy(
                            update={
                                "status": update.status,
                                "output_summary": update.output_summary,
                                "blocker_type": update.blocker_type,
                                "blocker_details": update.blocker_details,
                            }
                        )
                    steps.append(step)
                plan = plan.model_copy(update={"steps": steps})
                validate_task_plan_progress(
                    plan, previous=TaskPlan.model_validate(active_plan)
                )
                revision = revision.model_copy(update={"revised_steps": plan.steps})
            event["revision"] = revision.model_dump(mode="json")
            event["reason"] = revision.reason
        else:
            plan = TaskPlan.model_validate(payload)
            validate_task_plan_progress(plan)
    except ValueError:
        _append_invalid_task_plan_event(
            ctx, trailer_type=event_type, reason="invalid_plan", payload=payload
        )
        return None

    previous_id = _active_plan_id(active_plan)
    if previous_id and previous_id != plan.plan_id:
        if not _append_task_plan_event(
            ctx,
            event_type="task_plan.abandoned",
            payload={"plan_id": previous_id, "reason": "replaced_by_new_task_plan"},
        ):
            return None
    snapshot: dict[str, Any] = plan.model_dump(mode="json")
    event["plan"] = snapshot
    if not _append_task_plan_event(ctx, event_type=event_type, payload=event):
        _append_invalid_task_plan_event(
            ctx, trailer_type=event_type, reason="write_rejected", payload=payload
        )
        return None
    return snapshot


def _stage_task_plan_events(
    ctx: ExecutionContext,
    loop_outcome: AdaptiveToolLoopOutcome,
) -> tuple[bool, TaskPlan | None]:
    # Structured plan tools own their own events, including rejected attempts.
    scratchpad = loop_outcome.state.scratchpad
    if scratchpad.get(PLAN_TOOL_USED_SCRATCHPAD_KEY):
        return True, None
    if scratchpad.get(PLAN_TOOL_ATTEMPTED_SCRATCHPAD_KEY):
        return False, None
    active_plan = _current_active_plan(ctx)
    snapshot = loop_outcome.task_plan
    revision = loop_outcome.task_plan_revision
    if snapshot is not None and (
        revision is None or _active_plan_id(snapshot) != _active_plan_id(active_plan)
    ):
        active_plan = _stage_plan_snapshot(ctx, active_plan, snapshot, revised=False)
        if active_plan is None:
            return False, None
        if revision and all(
            step["status"] == "pending" for step in active_plan["steps"]
        ):
            snapshot = None
    if revision is not None:
        active_plan = _stage_plan_snapshot(
            ctx, active_plan, revision, revised=True, progress=snapshot
        )
        if active_plan is None:
            return False, None

    step = loop_outcome.task_plan_step_completed
    blocked = loop_outcome.task_plan_step_blocked
    abandoned = loop_outcome.task_plan_abandoned
    completed = loop_outcome.task_plan_completed
    if (
        step
        and blocked
        and str(step.get("step_id")).strip() == str(blocked.get("step_id")).strip()
    ):
        _append_invalid_task_plan_event(
            ctx,
            trailer_type="task_plan.step_completed",
            reason="conflicting_step_signals",
            payload=step,
        )
        return False, None
    if abandoned and completed:
        _append_invalid_task_plan_event(
            ctx,
            trailer_type="task_plan.completed",
            reason="conflicting_terminal_signals",
            payload=completed,
        )
        return False, None

    plan = None
    for action, payload, signal_type in (
        ("step_completed", step, TaskPlanStepCompleted),
        ("step_blocked", blocked, TaskPlanStepBlocked),
        ("abandoned", abandoned, TaskPlanTerminalSignal),
        ("completed", completed, TaskPlanTerminalSignal),
    ):
        if payload is None:
            continue
        event_type = f"task_plan.{action}"
        if not _progress_payload_is_active(
            ctx,
            trailer_type=event_type,
            payload=payload,
            active_plan=active_plan,
            require_step=signal_type is not TaskPlanTerminalSignal,
        ):
            return False, None
        try:
            if plan is None:
                plan = TaskPlan.model_validate(active_plan)
            signal: dict[str, Any] = {action: signal_type.model_validate(payload)}
            plan = apply_task_plan_signals(plan, **signal)
        except ValueError:
            _append_invalid_task_plan_event(
                ctx, trailer_type=event_type, reason="invalid_progress", payload=payload
            )
            return False, None
        if action == "completed":
            # The judge needs current steps, but only an accepted close can finish a plan.
            return True, plan
        if not _append_task_plan_event(ctx, event_type=event_type, payload=payload):
            _append_invalid_task_plan_event(
                ctx, trailer_type=event_type, reason="write_rejected", payload=payload
            )
            return False, None
    return True, None


def _stage_task_plan_outputs(
    ctx: ExecutionContext, outcome: AdaptiveToolLoopOutcome, outputs: dict[str, Any]
) -> tuple[bool, TaskPlan | None]:
    accepted, pending = _stage_task_plan_events(ctx, outcome)
    if accepted:
        if pending is not None:
            outputs.pop("task_plan.completed", None)
        return True, pending
    # Only persisted session events can attest to partial progress.
    for key in tuple(outputs):
        if key == "task_plan" or key.startswith("task_plan."):
            del outputs[key]
    return False, None


def _reconcile_successful_task_plan(
    ctx: ExecutionContext,
    outcome: AdaptiveToolLoopOutcome,
    outputs: dict[str, Any],
    staged: tuple[bool, TaskPlan | None],
    *,
    reconcile_steps: bool = True,
) -> None:
    accepted, plan = staged
    if not accepted or outcome.task_plan_abandoned:
        return
    payload = outcome.task_plan_completed
    if payload is None:
        if reconcile_steps and (completed := complete_active_plan_if_ready(ctx)):
            outputs["task_plan.completed"] = completed
        return
    if plan is None:
        return
    if not _append_task_plan_event(
        ctx, event_type="task_plan.completed", payload=payload
    ):
        _append_invalid_task_plan_event(
            ctx,
            trailer_type="task_plan.completed",
            reason="write_rejected",
            payload=payload,
        )
        return
    _sync_goal_plan(ctx, plan=plan, terminal_status="completed")
    outputs["task_plan.completed"] = payload
