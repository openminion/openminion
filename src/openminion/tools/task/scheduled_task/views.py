from collections.abc import Mapping
from typing import Any

from openminion.modules.task import TaskManager
from openminion.modules.task.scheduling.schedule import normalize_schedule
from openminion.modules.task.surface import build_task_surface

from ..constants import FIRST_RUN_PENDING_NOTE, FIRST_RUN_PENDING_STATE
from .runtime import (
    _consolidation_metadata_from_payload,
    _safe_str,
    _text,
    _watch_metadata_from_payload,
)


def _scheduler_note(name: str, *, paused: bool, state: str) -> str:
    if paused:
        return f"{name} scheduled. Dispatch is paused; resume it to allow runs."
    if state == "ready":
        return f"{name} scheduled. The OpenMinion daemon scheduler is ready."
    return (
        f"{name} scheduled. Runs will only execute while the OpenMinion daemon "
        "is running. Start it with: openminion daemon start"
    )


def _render_schedule_summary(schedule: Mapping[str, Any]) -> str:
    normalized = normalize_schedule(schedule)
    kind = _safe_str(normalized, "kind")
    if kind == "every":
        every_ms = int(normalized.get("every_ms", 0) or 0)
        return f"every:{every_ms}ms"
    if kind == "cron":
        expr = _safe_str(normalized, "expr")
        tz_name = _safe_str(normalized, "tz", "UTC")
        return f"cron:{expr} tz={tz_name}"
    return f"at:{normalized.get('at')}"


def _latest_run_fields(
    manager: TaskManager, *, job_id: str
) -> tuple[str | None, str | None, str | None]:
    runs = manager.list_scheduled_runs(job_id=job_id, limit=1)
    if not runs:
        return None, None, None
    latest = runs[0]
    state = _safe_str(latest, "state") or None
    timestamp = (
        latest.get("finished_at")
        or latest.get("started_at")
        or latest.get("due_at")
        or latest.get("created_at")
    )
    summary = _text(latest.get("summary")) or None
    return state, timestamp, summary


def _recent_runs(
    manager: TaskManager,
    *,
    job_id: str,
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    effective_limit = max(1, min(limit, 20))
    runs = manager.list_scheduled_runs(job_id=job_id, limit=effective_limit)
    recent: list[dict[str, Any]] = []
    failure_count = 0
    for run in runs:
        state = _safe_str(run, "state")
        if state in {"failed", "timed_out"}:
            failure_count += 1
        recent.append(
            {
                "run_id": _safe_str(run, "run_id"),
                "state": state,
                "due_at": run.get("due_at"),
                "available_at": run.get("available_at"),
                "started_at": run.get("started_at"),
                "finished_at": run.get("finished_at"),
                "summary": run.get("summary"),
                "attempts": int(run.get("attempts", 0) or 0),
                "error": run.get("error"),
                "output": run.get("output"),
            }
        )
    return recent, failure_count


def _task_show_payload(
    *,
    manager: TaskManager,
    job: Mapping[str, Any],
    runs_limit: int,
    pause_reason: str | None = None,
) -> dict[str, Any]:
    task_id = _safe_str(job, "job_id")
    canonical = (
        build_task_surface(
            manager,
            agent_id=_safe_str(job, "agent_id"),
            limit=100,
        ).show_task(task_id)
        or {}
    )
    schedule_obj = dict(job.get("schedule") or {})
    try:
        schedule_summary = _render_schedule_summary(schedule_obj)
    except Exception:
        schedule_summary = "invalid-schedule"
    latest_run_state, latest_run_at, _ = _latest_run_fields(manager, job_id=task_id)
    runs, failure_count = _recent_runs(manager, job_id=task_id, limit=runs_limit)
    watch = _watch_metadata_from_payload(job.get("payload"))
    consolidation = _consolidation_metadata_from_payload(job.get("payload"))
    return {
        "id": canonical.get("id", task_id),
        "task_id": task_id,
        "name": canonical.get("title") or _safe_str(job, "name"),
        "status": canonical.get("status"),
        "lifecycle_state": canonical.get("lifecycle_state"),
        "task_kind": canonical.get("task_kind"),
        "valid_actions": list(canonical.get("valid_actions") or []),
        "enabled": bool(canonical.get("enabled", job.get("enabled", False))),
        "agent_id": _safe_str(job, "agent_id") or None,
        "schedule": canonical.get("schedule") or schedule_obj,
        "schedule_summary": canonical.get("schedule_summary") or schedule_summary,
        "next_due_at": canonical.get("due_at") or job.get("next_due_at"),
        "session_target": _safe_str(job, "session_target"),
        "delete_after_run": bool(job.get("delete_after_run", False)),
        "concurrency_key": _safe_str(job, "concurrency_key") or None,
        "retry_policy": {
            "max_attempts": int(job.get("max_attempts", 3) or 3),
            "retry_backoff_s": int(job.get("retry_backoff_s", 30) or 30),
        },
        "latest_run_state": latest_run_state,
        "latest_run_at": latest_run_at,
        "failure_count": failure_count,
        "pause_reason": pause_reason,
        "runs": runs,
        "watch": watch,
        "consolidation": consolidation,
        **(
            {"security_scan": canonical["security_scan"]}
            if "security_scan" in canonical
            else {}
        ),
    }


def _task_list_payload(
    *,
    manager: TaskManager,
    jobs: list[dict[str, Any]],
    effective_limit: int,
) -> list[dict[str, Any]]:
    canonical_by_id: dict[str, dict[str, Any]] = {}
    for agent_id in {_safe_str(job, "agent_id") for job in jobs} - {""}:
        surface = build_task_surface(
            manager,
            agent_id=agent_id,
            limit=max(effective_limit, len(jobs)),
        )
        canonical_by_id.update(
            {
                _safe_str(task, "cron_job_id"): task
                for task in surface.list_tasks()
                if _safe_str(task, "cron_job_id")
            }
        )
    tasks: list[dict[str, Any]] = []
    for job in jobs:
        task_id = _safe_str(job, "job_id")
        canonical = canonical_by_id.get(task_id, {})
        schedule_obj = dict(job.get("schedule") or {})
        try:
            summary = _render_schedule_summary(schedule_obj)
        except Exception:
            summary = "invalid-schedule"

        last_run_state, last_run_at, last_run_summary = _latest_run_fields(
            manager,
            job_id=task_id,
        )
        pending_first_run = last_run_state is None and last_run_at is None
        watch = _watch_metadata_from_payload(job.get("payload"))
        consolidation = _consolidation_metadata_from_payload(job.get("payload"))
        tasks.append(
            {
                "id": canonical.get("id", task_id),
                "task_id": task_id,
                "name": canonical.get("title") or _safe_str(job, "name"),
                "status": canonical.get("status"),
                "lifecycle_state": canonical.get("lifecycle_state"),
                "task_kind": canonical.get("task_kind"),
                "valid_actions": list(canonical.get("valid_actions") or []),
                "agent_id": _safe_str(job, "agent_id") or None,
                "created_at": job.get("created_at"),
                "enabled": bool(canonical.get("enabled", job.get("enabled", False))),
                "next_due_at": canonical.get("due_at") or job.get("next_due_at"),
                "concurrency_key": _safe_str(job, "concurrency_key") or None,
                "retry_policy": {
                    "max_attempts": int(job.get("max_attempts", 3) or 3),
                    "retry_backoff_s": int(job.get("retry_backoff_s", 30) or 30),
                },
                "schedule": {
                    **schedule_obj,
                    "summary": summary,
                },
                "last_run_state": (
                    FIRST_RUN_PENDING_STATE if pending_first_run else last_run_state
                ),
                "last_run_at": last_run_at,
                "pending_first_run": pending_first_run,
                "last_run_note": (
                    FIRST_RUN_PENDING_NOTE if pending_first_run else None
                ),
                "watch": (
                    {
                        **watch,
                        "checks_completed": int(watch.get("checks_completed", 0) or 0),
                        "last_check_result": last_run_summary
                        or watch.get("last_check_summary"),
                    }
                    if watch is not None
                    else None
                ),
                "consolidation": consolidation,
            }
        )
        if len(tasks) >= effective_limit:
            break
    return tasks


__all__ = [
    "_latest_run_fields",
    "_task_list_payload",
    "_task_show_payload",
]
