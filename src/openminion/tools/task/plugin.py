from contextlib import contextmanager
from collections.abc import Iterator, Mapping
from typing import Any, cast
from uuid import uuid4

from openminion.modules.brain.runtime.goal.policy import authorize_goal_action
from openminion.modules.task.errors import (
    TaskResumeExpiredError,
    TaskScheduleIntervalTooShortError,
)
from openminion.modules.task.scheduling.schedule import utc_now
from openminion.modules.task.scheduling.user_schedule import normalize_user_schedule
from openminion.modules.tool.runtime.environment import (
    agent_id_from_context as _agent_id_from_context,
)
from openminion.modules.tool.runtime.context import (
    RuntimeContext,
    resolve_cron_repository,
)
from openminion.modules.tool.contracts.schemas import ErrorCode
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.registry import ToolRegistry
from openminion.modules.task import TaskLifecycleState, TaskManager
from openminion.modules.task.constants import (
    DEFAULT_INTEGRATED_SQLITE_SUBPATH,
    TASK_LIST_MAX_LIMIT,
    TASK_REASON_RESUME_EXPIRED_ONE_SHOT,
    TASK_REASON_SCHEDULE_INTERVAL_TOO_SHORT,
)
from openminion.tools.config import resolve_tool_data_root
from openminion.modules.task.scheduling.coordination import (
    resolve_scheduler_readiness,
)
from openminion.modules.task.surface import supports_generic_lifecycle_control

from .constants import (
    CONSOLIDATION_PAYLOAD_KEY,
    CONSOLIDATION_TASK_KIND,
    DEFAULT_TASK_NAME_MAX_CHARS,
    DEFAULT_CONSOLIDATION_MAX_ITERATIONS,
    DEFAULT_CONSOLIDATION_MAX_ATTEMPTS,
    DEFAULT_CONSOLIDATION_RETRY_BACKOFF_SECONDS,
    DEFAULT_CONSOLIDATION_TIMEOUT_SECONDS,
    DEFAULT_WATCH_MAX_ITERATIONS,
    TASK_REASON_RECORD_NOT_FOUND,
    TASK_REASON_STORAGE_EXEC_ERROR,
    TASK_REASON_STORAGE_UNAVAILABLE,
    TASK_REASON_STORAGE_UNCONFIGURED,
    TASK_REASON_OWNERSHIP_DENIED,
    TASK_REASON_SCHEDULER_REVISION_CONFLICT,
    TASK_REASON_UNSUPPORTED_KIND,
    WATCH_PAYLOAD_KEY,
    WATCH_TURN_KIND_CHECK,
)
from .args import (
    TaskCancelArgs,
    TaskConsolidateMemoryArgs,
    TaskListArgs,
    TaskPauseArgs,
    TaskResumeArgs,
    TaskScheduleArgs,
    TaskShowArgs,
    TaskRunNowArgs,
    TaskUpdateArgs,
    TaskDeleteHistoryArgs,
    TaskSchedulerStatusArgs,
    TaskSchedulerPauseArgs,
    TaskSchedulerResumeArgs,
    TaskWatchArgs,
)
from .scheduled_task.runtime import (
    _background_write_authorization_allowed,
    _apply_pause_metadata,
    _coerce_schedule_aliases,
    _context_metadata,
    _origin_delivery_context,
    _paused_reason_from_payload,
    _safe_str,
    _text,
    _watch_delivery_payload,
    _watch_payload,
)
from .scheduled_task.views import (
    _latest_run_fields,
    _task_list_payload,
    _task_show_payload,
)
from .watch import watch_profile_tools
from .lifecycle_views import (
    append_lifecycle_task_payloads,
    lifecycle_task_result,
    restrict_task_actions_to_owner,
    task_list_policy,
)


def _tool_error(
    code: ErrorCode,
    *,
    message: str,
    reason_code: str,
    details: Mapping[str, Any] | None = None,
) -> ToolRuntimeError:
    payload = dict(details or {})
    payload["reason_code"] = str(reason_code)
    return ToolRuntimeError(code, message, payload)


def _enforce_goal_execution_policy(
    *,
    ctx: RuntimeContext,
    goal_origin_action_type: str | None,
    surface: str,
) -> None:
    normalized_action_type = _normalized_goal_origin_action_type(
        ctx=ctx,
        goal_origin_action_type=goal_origin_action_type,
        surface=surface,
    )
    if not normalized_action_type:
        return
    profile = getattr(ctx, "agent_profile", None)
    if profile is None:
        return
    policy = getattr(profile, "goal_execution_policy", None) or "suggest"
    auth = authorize_goal_action(
        profile_policy=policy,
        action_type=normalized_action_type,
    )
    if auth.allowed:
        return
    raise _tool_error(
        "POLICY_DENIED",
        message=(
            f"goal_execution_policy={policy!r} does not permit "
            f"auto-creating a {surface} for action_type="
            f"{normalized_action_type!r}. Surface this as a "
            "suggestion to the user before creating the action."
        ),
        reason_code=auth.reason,
        details={
            "field": "goal_origin_action_type",
            "surface": surface,
            "policy": str(policy),
            "action_type": str(normalized_action_type),
            "requires_user_confirm": bool(auth.requires_user_confirm),
            "risk_tier": auth.risk_tier,
        },
    )


def _truthy(value: Any) -> bool:
    return (
        value
        if isinstance(value, bool)
        else _text(value).lower() in {"1", "true", "yes", "on"}
    )


def _goal_backed_context_present(ctx: RuntimeContext) -> bool:
    metadata = _context_metadata(ctx)
    if _truthy(metadata.get("goal_backed_request")):
        return True
    if _truthy(metadata.get("goal_origin_enforced")):
        return True
    refs = metadata.get("decision_memory_refs")
    if isinstance(refs, Mapping):
        return bool(refs)
    if isinstance(refs, (list, tuple, set)):
        return bool(refs)
    return False


def _normalized_goal_origin_action_type(
    *,
    ctx: RuntimeContext,
    goal_origin_action_type: str | None,
    surface: str,
) -> str | None:
    token = _text(goal_origin_action_type).lower()
    if not token or token == "none":
        return None
    if token != surface:
        return token
    if _goal_backed_context_present(ctx):
        return token
    # Some providers echo the optional goal-origin marker on direct user
    # task/watch calls. Treat same-surface markers as advisory unless the
    # runtime explicitly marked this turn as goal-backed.
    return None


def _resolve_cron_store(ctx: RuntimeContext) -> Any:
    repository = resolve_cron_repository(ctx)
    if repository is not None:
        return repository
    cron_path = getattr(ctx.repositories, "cron_db_path", None)
    if cron_path is None:
        raise _tool_error(
            "DEPENDENCY_MISSING",
            message="Cron storage is not configured",
            reason_code=TASK_REASON_STORAGE_UNCONFIGURED,
        )
    raise _tool_error(
        "DEPENDENCY_MISSING",
        message="Cron storage is unavailable",
        reason_code=TASK_REASON_STORAGE_UNAVAILABLE,
        details={"cron_db_path": str(cron_path)},
    )


def _resolve_task_manager(ctx: RuntimeContext) -> TaskManager:
    if isinstance(ctx.task_manager, TaskManager):
        return ctx.task_manager
    store = _resolve_cron_store(ctx)
    try:
        return TaskManager.from_cron_repository(
            store,
            db_path=(
                resolve_tool_data_root(context=ctx) / DEFAULT_INTEGRATED_SQLITE_SUBPATH
            ).resolve(),
        )
    except ToolRuntimeError:
        raise
    except Exception as exc:
        raise _tool_error(
            "EXEC_ERROR",
            message="Failed to initialize task lifecycle manager",
            reason_code=TASK_REASON_STORAGE_EXEC_ERROR,
            details={"reason": str(exc)},
        ) from exc


@contextmanager
def _storage_operation(
    *,
    message: str,
    details: Mapping[str, Any] | None = None,
    passthrough: tuple[type[BaseException], ...] = (),
) -> Iterator[None]:
    try:
        yield
    except passthrough:
        raise
    except ToolRuntimeError:
        raise
    except Exception as exc:
        payload = dict(details or {})
        payload["reason"] = str(exc)
        raise _tool_error(
            "EXEC_ERROR",
            message=message,
            reason_code=TASK_REASON_STORAGE_EXEC_ERROR,
            details=payload,
        ) from exc


def _derive_task_name(*, name: str | None, instruction: str) -> str:
    if name:
        return name
    compact = " ".join(instruction.split())
    if len(compact) <= DEFAULT_TASK_NAME_MAX_CHARS:
        return compact
    return f"{compact[: DEFAULT_TASK_NAME_MAX_CHARS - 3].rstrip()}..."


def _owned_job_or_error(
    *,
    manager: TaskManager,
    task_id: str,
    caller_agent_id: str | None,
) -> dict[str, Any]:
    with _storage_operation(
        message="Failed to resolve scheduled task",
        details={"task_id": task_id},
    ):
        job = manager.get_scheduled_job(task_id)
    if job is None:
        raise _tool_error(
            "NOT_FOUND",
            message="Scheduled task not found",
            reason_code=TASK_REASON_RECORD_NOT_FOUND,
            details={"task_id": task_id},
        )
    owner = _safe_str(job, "agent_id")
    if not owner or owner != caller_agent_id:
        raise _tool_error(
            "POLICY_DENIED",
            message="Scheduled task is not owned by the current agent",
            reason_code=TASK_REASON_OWNERSHIP_DENIED,
            details={"task_id": task_id},
        )
    return cast(dict[str, Any], job)


def _owned_scheduled_job_or_none(
    *,
    manager: TaskManager,
    task_id: str,
    caller_agent_id: str | None,
) -> dict[str, Any] | None:
    with _storage_operation(
        message="Failed to resolve task",
        details={"task_id": task_id},
    ):
        job = manager.get_scheduled_job(task_id)
        record = manager.get_task(task_id) if job is None else None
    if job is None and record is None:
        raise _tool_error(
            "NOT_FOUND",
            message="Task not found",
            reason_code=TASK_REASON_RECORD_NOT_FOUND,
            details={"task_id": task_id},
        )
    owner = (
        _safe_str(job, "agent_id")
        if job is not None
        else str(getattr(record, "agent_id", "") or "").strip()
    )
    if not owner or owner != caller_agent_id:
        raise _tool_error(
            "POLICY_DENIED",
            message="Task is not owned by the current agent",
            reason_code=TASK_REASON_OWNERSHIP_DENIED,
            details={"task_id": task_id},
        )
    if job is None and not supports_generic_lifecycle_control(record):
        raise _tool_error(
            "INVALID_ARGUMENT",
            message="Task must be controlled through its specialized owner",
            reason_code=TASK_REASON_UNSUPPORTED_KIND,
            details={"task_id": task_id},
        )
    return cast(dict[str, Any] | None, job)


def _h_task_schedule(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskScheduleArgs.model_validate(args)
    _enforce_goal_execution_policy(
        ctx=ctx,
        goal_origin_action_type=validated.goal_origin_action_type,
        surface="task",
    )
    instruction = validated.instruction
    task_name = _derive_task_name(name=validated.name, instruction=instruction)

    try:
        raw_schedule = _coerce_schedule_aliases(validated.schedule or {})
        normalized_schedule = normalize_user_schedule(raw_schedule, now=utc_now())
    except TaskScheduleIntervalTooShortError as exc:
        raise _tool_error(
            "INVALID_ARGUMENT",
            message=str(exc),
            reason_code=TASK_REASON_SCHEDULE_INTERVAL_TOO_SHORT,
            details=exc.details,
        ) from exc
    except Exception as exc:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT",
            f"Invalid schedule: {exc}",
            {"field": "schedule"},
        ) from exc
    origin = _origin_delivery_context(ctx)
    agent_id = _agent_id_from_context(ctx)
    manager = _resolve_task_manager(ctx)
    scheduler_control = manager.scheduler_control_status()
    from openminion.tools.security.schedule import configured_admission

    scan_admission = configured_admission(agent_id=agent_id, ctx=ctx)
    if scan_admission is not None and scan_admission.baseline_ref:
        from openminion.tools.security.schedule import report_dependencies

        report_dependencies(
            ctx.artifactctl, scan_admission.baseline_ref, agent_id=agent_id
        )
    with _storage_operation(message="Failed to create scheduled task"):
        created = manager.schedule_user_task(
            name=task_name,
            instruction=instruction,
            schedule=normalized_schedule,
            agent_id=agent_id,
            origin=origin,
            security_scan=scan_admission.model_dump(mode="json")
            if scan_admission
            else None,
        )
        task_row = created["record"]
        job = created["job"]
        task_id = task_row.task_id
        deduped = bool(created["deduped"])
        if scan_admission is not None:
            from openminion.tools.security.schedule import pin_baseline

            pin_baseline(
                ctx.artifactctl, job_id=job["job_id"], admission=scan_admission
            )

    scheduler = resolve_scheduler_readiness(ctx.scheduler_readiness)
    scheduler_note = "Task scheduled. The OpenMinion daemon scheduler is ready."
    if scheduler["state"] != "ready":
        scheduler_note = (
            "Task scheduled. Runs will only execute while the OpenMinion daemon "
            "is running. Start it with: openminion daemon start"
        )
    if scheduler_control["paused"]:
        scheduler_note = "Task scheduled. Dispatch is paused; resume it to run tasks."

    return {
        "ok": True,
        "task_id": task_id,
        "deduped": deduped,
        "name": _safe_str(job, "name", task_name),
        "enabled": bool(job.get("enabled", True)),
        "schedule": dict(job.get("schedule") or normalized_schedule),
        "session_target": _safe_str(job, "session_target", "isolated"),
        "next_due_at": job.get("next_due_at"),
        "delete_after_run": bool(job.get("delete_after_run", False)),
        "scheduler": scheduler,
        "scheduler_note": scheduler_note,
    }


def _h_task_watch(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskWatchArgs.model_validate(args)
    # when the model marks this watch as backing a recalled
    _enforce_goal_execution_policy(
        ctx=ctx,
        goal_origin_action_type=validated.goal_origin_action_type,
        surface="watch",
    )
    write_authorized = bool(validated.write_authorized)
    if write_authorized and not _background_write_authorization_allowed(ctx):
        raise _tool_error(
            "POLICY_DENIED",
            message=(
                "Background write authorization is disabled for this agent. "
                "Enable runtime.allow_background_write_authorization or retry "
                "with an explicit confirmation context."
            ),
            reason_code="background_write_authorization_disabled",
            details={"field": "write_authorized"},
        )
    manager = _resolve_task_manager(ctx)
    agent_id = _agent_id_from_context(ctx)
    origin = _origin_delivery_context(ctx)
    allowed_tools = watch_profile_tools(ctx=ctx, validated=validated)
    job_id = uuid4().hex
    watch_session_id = f"watch:{job_id}"
    interval_minutes = int(validated.interval_minutes)
    timeout_seconds = int(validated.timeout_seconds)
    watch_metadata = _watch_metadata_from_args(
        validated,
        interval_minutes=interval_minutes,
        timeout_seconds=timeout_seconds,
        write_authorized=write_authorized,
        allowed_tools=allowed_tools,
    )
    if validated.routine is not None:
        watch_metadata["routine"] = validated.routine.model_dump(mode="json")
    payload: dict[str, Any] = {
        "kind": "agentTurn",
        "message": validated.check_instruction,
        "session_id": watch_session_id,
        WATCH_PAYLOAD_KEY: watch_metadata,
    }
    if origin:
        payload["_openminion_origin"] = origin
    schedule = {"kind": "every", "every_ms": interval_minutes * 60_000}
    with _storage_operation(message="Failed to create watch subscription"):
        task_row = manager.schedule_task(
            name=_derive_task_name(
                name=validated.description, instruction=validated.description
            ),
            schedule=schedule,
            payload=payload,
            description=validated.description,
            agent_id=agent_id,
            session_target="isolated",
            delivery=_watch_delivery_payload(validated.delivery, origin),
            delete_after_run=False,
            misfire_policy="skip",
            max_concurrency=1,
            job_id=job_id,
        )
        job = manager.get_scheduled_job(task_row.task_id) or {}
        stored_payload = dict(job.get("payload") or payload)
        watch_payload = _watch_payload(stored_payload) or {}
        watch_payload["created_at"] = job.get("created_at")
        stored_payload[WATCH_PAYLOAD_KEY] = watch_payload
        manager.replace_cron_job_payload(task_row.task_id, stored_payload)
        job = manager.get_scheduled_job(task_row.task_id) or job

    return {
        "ok": True,
        "task_id": task_row.task_id,
        "watch_created": True,
        "name": _safe_str(job, "name", validated.description),
        "enabled": bool(job.get("enabled", True)),
        "schedule": dict(job.get("schedule") or schedule),
        "delivery": validated.delivery,
        "on_condition_action": validated.on_condition_action,
        "write_authorized": write_authorized,
        "check_profile_id": validated.check_profile_id,
        "target_id": validated.target_id,
        "stop_on_condition": validated.stop_on_condition,
        "max_checks": int(validated.max_checks),
        "checks_completed": 0,
        "watch_session_id": watch_session_id,
        "next_due_at": job.get("next_due_at"),
        "scheduler_note": (
            "Watch scheduled. Checks run only while the openminion daemon is running. "
            "Start it with: openminion daemon start"
        ),
    }


def _watch_metadata_from_args(
    validated: TaskWatchArgs,
    *,
    interval_minutes: int,
    timeout_seconds: int,
    write_authorized: bool,
    allowed_tools: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "description": validated.description,
        "check_instruction": validated.check_instruction,
        "alert_condition": validated.alert_condition,
        "on_condition_action": validated.on_condition_action,
        "delivery": validated.delivery,
        "interval_minutes": interval_minutes,
        "max_checks": int(validated.max_checks),
        "checks_completed": 0,
        "ttl_minutes": int(validated.ttl_minutes),
        "timeout_seconds": timeout_seconds,
        "max_iterations": DEFAULT_WATCH_MAX_ITERATIONS,
        "allowed_tools": list(allowed_tools),
        "check_profile_id": validated.check_profile_id,
        "target_id": validated.target_id,
        "stop_on_condition": bool(validated.stop_on_condition),
        "delivery_cooldown_minutes": int(validated.delivery_cooldown_minutes),
        "deliver_resolution": bool(validated.deliver_resolution),
        "turn_kind": WATCH_TURN_KIND_CHECK,
        "write_authorized": write_authorized,
        "write_audit": [],
        "created_at": None,
        "last_check_at": None,
        "last_check_summary": None,
        "last_condition_met": False,
        "last_alert_requested_at": None,
        "last_terminal_reason": "",
    }


def _h_task_consolidate_memory(
    args: dict[str, Any], ctx: RuntimeContext
) -> dict[str, Any]:
    validated = TaskConsolidateMemoryArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    agent_id = _agent_id_from_context(ctx)
    interval_hours = int(validated.interval_hours)
    batch_limit = int(validated.batch_limit)
    job_id = uuid4().hex
    session_id = f"consolidate:{job_id}"
    target_scope = f"agent:{agent_id}"
    payload: dict[str, Any] = {
        "kind": "agentTurn",
        "message": (
            "Review the provided memory candidates, decide which to promote, "
            "discard, or defer, then provide a brief summary and the "
            "memory_consolidation trailer."
        ),
        "session_id": session_id,
        CONSOLIDATION_PAYLOAD_KEY: {
            "batch_limit": batch_limit,
            "max_iterations": DEFAULT_CONSOLIDATION_MAX_ITERATIONS,
            "timeout_seconds": DEFAULT_CONSOLIDATION_TIMEOUT_SECONDS,
            "target_scope": target_scope,
        },
    }
    schedule = {"kind": "every", "every_ms": interval_hours * 3_600_000}
    with _storage_operation(message="Failed to create memory consolidation task"):
        task_row = manager.schedule_task(
            name=_derive_task_name(
                name=validated.name,
                instruction="memory consolidation",
            ),
            schedule=schedule,
            payload=payload,
            description="Recurring memory consolidation",
            agent_id=agent_id,
            session_target="isolated",
            delivery={"mode": "none"},
            delete_after_run=False,
            misfire_policy="skip",
            max_concurrency=1,
            concurrency_key=f"memory-consolidation:{target_scope}",
            max_attempts=DEFAULT_CONSOLIDATION_MAX_ATTEMPTS,
            retry_backoff_s=DEFAULT_CONSOLIDATION_RETRY_BACKOFF_SECONDS,
            job_id=job_id,
            metadata={"kind": CONSOLIDATION_TASK_KIND},
        )
        job = manager.get_scheduled_job(task_row.task_id) or {}

    return {
        "ok": True,
        "task_id": task_row.task_id,
        "name": _safe_str(job, "name", "memory consolidation"),
        "enabled": bool(job.get("enabled", True)),
        "schedule": dict(job.get("schedule") or schedule),
        "batch_limit": batch_limit,
        "target_scope": target_scope,
        "consolidation_session_id": session_id,
        "next_due_at": job.get("next_due_at"),
        "scheduler_note": (
            "Memory consolidation scheduled. Runs execute only while the openminion daemon "
            "is running. Start it with: openminion daemon start"
        ),
    }


def _h_task_cancel(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskCancelArgs.model_validate(args)
    task_id = validated.task_id
    caller_agent_id = _agent_id_from_context(ctx)
    manager = _resolve_task_manager(ctx)
    job = _owned_scheduled_job_or_none(
        manager=manager,
        task_id=task_id,
        caller_agent_id=caller_agent_id,
    )

    with _storage_operation(
        message="Failed to cancel task",
        details={"task_id": task_id},
        passthrough=(KeyError,),
    ):
        if job is None:
            try:
                manager.transition_task(
                    task_id=task_id,
                    to_state=TaskLifecycleState.CANCELLED,
                )
            except ValueError as exc:
                _raise_task_control_error(exc)
        else:
            manager.cancel_task(task_id)

    return {
        "ok": True,
        "task_id": task_id,
        "cancelled": True,
        "task_cancelled": True,
    }


def _h_task_pause(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskPauseArgs.model_validate(args)
    task_id = validated.task_id
    caller_agent_id = _agent_id_from_context(ctx)
    manager = _resolve_task_manager(ctx)
    job = _owned_scheduled_job_or_none(
        manager=manager,
        task_id=task_id,
        caller_agent_id=caller_agent_id,
    )
    if job is None:
        try:
            with _storage_operation(
                message="Failed to pause task",
                details={"task_id": task_id},
                passthrough=(ValueError,),
            ):
                record = manager.transition_task(
                    task_id=task_id,
                    to_state=TaskLifecycleState.PAUSED,
                )
        except ValueError as exc:
            _raise_task_control_error(exc)
        return {
            "ok": True,
            "task_id": task_id,
            "paused": True,
            "lifecycle_state": record.state.value,
        }
    updated_payload = _apply_pause_metadata(
        job.get("payload"),
        reason=None,
        source="operator",
    )
    with _storage_operation(
        message="Failed to pause scheduled task",
        details={"task_id": task_id},
        passthrough=(KeyError,),
    ):
        if updated_payload != dict(job.get("payload") or {}):
            manager.replace_cron_job_payload(task_id, updated_payload)
        _, paused_job = manager.pause_task(task_id)
    latest_run_state, _, _ = _latest_run_fields(manager, job_id=task_id)
    return {
        "ok": True,
        "task_id": task_id,
        "paused": True,
        "enabled": bool(paused_job.get("enabled", False)),
        "schedule": dict(paused_job.get("schedule") or {}),
        "next_due_at": paused_job.get("next_due_at"),
        "last_run_state": latest_run_state,
    }


def _h_task_resume(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskResumeArgs.model_validate(args)
    task_id = validated.task_id
    caller_agent_id = _agent_id_from_context(ctx)
    manager = _resolve_task_manager(ctx)
    job = _owned_scheduled_job_or_none(
        manager=manager,
        task_id=task_id,
        caller_agent_id=caller_agent_id,
    )
    if job is None:
        try:
            with _storage_operation(
                message="Failed to resume task",
                details={"task_id": task_id},
                passthrough=(ValueError,),
            ):
                record = manager.transition_task(
                    task_id=task_id,
                    to_state=TaskLifecycleState.ACTIVE,
                )
        except ValueError as exc:
            _raise_task_control_error(exc)
        return {
            "ok": True,
            "task_id": task_id,
            "resumed": True,
            "lifecycle_state": record.state.value,
        }
    try:
        with _storage_operation(
            message="Failed to resume scheduled task",
            details={"task_id": task_id},
            passthrough=(KeyError, TaskResumeExpiredError),
        ):
            _, resumed_job = manager.resume_task(task_id)
    except TaskResumeExpiredError as exc:
        raise _tool_error(
            "INVALID_ARGUMENT",
            message=str(exc),
            reason_code=TASK_REASON_RESUME_EXPIRED_ONE_SHOT,
            details=exc.details,
        ) from exc
    return {
        "ok": True,
        "task_id": task_id,
        "resumed": True,
        "enabled": bool(resumed_job.get("enabled", False)),
        "schedule": dict(resumed_job.get("schedule") or {}),
        "next_due_at": resumed_job.get("next_due_at"),
    }


def _h_task_show(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskShowArgs.model_validate(args)
    task_id = validated.task_id
    caller_agent_id = _agent_id_from_context(ctx)
    manager = _resolve_task_manager(ctx)
    job = _owned_scheduled_job_or_none(
        manager=manager,
        task_id=task_id,
        caller_agent_id=caller_agent_id,
    )
    effective_runs_limit = max(1, min(int(validated.runs_limit), 20))
    if job is None:
        return lifecycle_task_result(
            manager,
            task_id=task_id,
            runs_limit=effective_runs_limit,
        )
    return {
        "ok": True,
        "task": _task_show_payload(
            manager=manager,
            job=job,
            runs_limit=effective_runs_limit,
            pause_reason=_paused_reason_from_payload(job.get("payload")),
        ),
        "runs_limit": effective_runs_limit,
    }


def _h_task_list(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskListArgs.model_validate(args)
    requested_limit = int(validated.limit)
    effective_limit = max(1, min(requested_limit, TASK_LIST_MAX_LIMIT))

    caller_agent_id = _agent_id_from_context(ctx)
    allow_cross_agent, include_unowned = task_list_policy(ctx)
    manager = _resolve_task_manager(ctx)
    with _storage_operation(message="Failed to list scheduled tasks"):
        jobs = manager.list_scheduled_jobs(
            limit=1000,
            agent_id=None if allow_cross_agent else caller_agent_id,
            include_unowned=include_unowned,
        )
    if allow_cross_agent and not include_unowned:
        jobs = [job for job in jobs if job.get("agent_id") is not None]
    jobs = jobs[:effective_limit]

    visible_jobs: list[dict[str, Any]] = []
    for job in jobs:
        manager.ensure_task_record_for_job(job)
        visible_jobs.append(dict(job))

    tasks = _task_list_payload(
        manager=manager,
        jobs=visible_jobs,
        effective_limit=effective_limit,
    )
    tasks = append_lifecycle_task_payloads(
        manager,
        tasks=tasks,
        agent_id=caller_agent_id,
        limit=effective_limit,
        allow_cross_agent=allow_cross_agent,
        include_unowned=include_unowned,
    )
    tasks = restrict_task_actions_to_owner(tasks, agent_id=caller_agent_id)

    return {
        "ok": True,
        "tasks": tasks,
        "count": len(tasks),
        "limit": effective_limit,
    }


def _raise_task_control_error(exc: ValueError) -> None:
    reason_code = str(getattr(exc, "code", "") or "invalid_task_action")
    details = getattr(exc, "details", None)
    raise _tool_error(
        "INVALID_ARGUMENT",
        message=str(exc),
        reason_code=reason_code,
        details=dict(details) if isinstance(details, Mapping) else None,
    ) from exc


def _h_task_run_now(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskRunNowArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    _owned_job_or_error(
        manager=manager,
        task_id=validated.task_id,
        caller_agent_id=_agent_id_from_context(ctx),
    )
    try:
        with _storage_operation(
            message="Failed to queue scheduled task",
            details={"task_id": validated.task_id},
            passthrough=(ValueError,),
        ):
            run = manager.run_task_now(validated.task_id)
    except ValueError as exc:
        _raise_task_control_error(exc)
    return {"ok": True, "task_id": validated.task_id, **dict(run)}


def _h_task_update(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskUpdateArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    _owned_job_or_error(
        manager=manager,
        task_id=validated.task_id,
        caller_agent_id=_agent_id_from_context(ctx),
    )
    try:
        normalized_schedule = normalize_user_schedule(validated.schedule, now=utc_now())
        with _storage_operation(
            message="Failed to update scheduled task",
            details={"task_id": validated.task_id},
            passthrough=(ValueError,),
        ):
            job = manager.update_scheduled_task(
                validated.task_id,
                instruction=validated.instruction,
                schedule=normalized_schedule,
                expected_updated_at=validated.expected_updated_at,
            )
    except ValueError as exc:
        _raise_task_control_error(exc)
    return {"ok": True, "task_id": validated.task_id, "task": dict(job)}


def _h_task_delete_history(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskDeleteHistoryArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    _owned_job_or_error(
        manager=manager,
        task_id=validated.task_id,
        caller_agent_id=_agent_id_from_context(ctx),
    )
    with _storage_operation(
        message="Failed to delete scheduled task history",
        details={"task_id": validated.task_id},
    ):
        deleted_count = manager.delete_terminal_run_history(validated.task_id)
    return {
        "ok": True,
        "task_id": validated.task_id,
        "deleted_count": deleted_count,
    }


def _scheduler_control_error(exc: ValueError) -> None:
    reason = str(getattr(exc, "code", "") or TASK_REASON_SCHEDULER_REVISION_CONFLICT)
    raise _tool_error(
        "INVALID_ARGUMENT",
        message=str(exc),
        reason_code=reason,
    ) from exc


def _h_task_scheduler_status(
    args: dict[str, Any], ctx: RuntimeContext
) -> dict[str, Any]:
    TaskSchedulerStatusArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    return {
        "ok": True,
        "scheduler_control": manager.scheduler_control_status(),
        "scheduler": resolve_scheduler_readiness(ctx.scheduler_readiness),
    }


def _h_task_scheduler_pause(
    args: dict[str, Any], ctx: RuntimeContext
) -> dict[str, Any]:
    validated = TaskSchedulerPauseArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    try:
        state = manager.pause_scheduler(
            reason=validated.reason,
            expected_updated_at=validated.expected_updated_at,
            actor=_agent_id_from_context(ctx),
        )
    except ValueError as exc:
        _scheduler_control_error(exc)
    return {"ok": True, "scheduler_control": state}


def _h_task_scheduler_resume(
    args: dict[str, Any], ctx: RuntimeContext
) -> dict[str, Any]:
    validated = TaskSchedulerResumeArgs.model_validate(args)
    manager = _resolve_task_manager(ctx)
    try:
        state = manager.resume_scheduler(
            expected_updated_at=validated.expected_updated_at,
            actor=_agent_id_from_context(ctx),
        )
    except ValueError as exc:
        _scheduler_control_error(exc)
    return {"ok": True, "scheduler_control": state}


def register(registry: ToolRegistry) -> None:
    from .registration import task_tool_specs

    for spec in task_tool_specs():
        registry.add(spec)


__all__ = [
    "TaskCancelArgs",
    "TaskConsolidateMemoryArgs",
    "TaskListArgs",
    "TaskPauseArgs",
    "TaskResumeArgs",
    "TaskScheduleArgs",
    "TaskShowArgs",
    "TaskRunNowArgs",
    "TaskUpdateArgs",
    "TaskDeleteHistoryArgs",
    "TaskSchedulerStatusArgs",
    "TaskSchedulerPauseArgs",
    "TaskSchedulerResumeArgs",
    "TaskWatchArgs",
    "_h_task_cancel",
    "_h_task_consolidate_memory",
    "_h_task_list",
    "_h_task_pause",
    "_h_task_resume",
    "_h_task_watch",
    "_h_task_show",
    "_resolve_cron_store",
    "_h_task_schedule",
    "register",
]
