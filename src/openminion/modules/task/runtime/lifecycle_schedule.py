# mypy: ignore-errors
from __future__ import annotations

import hashlib
import json

from typing import Any
from collections.abc import Mapping

from openminion.modules.task.constants import (
    TASK_INTERNAL_PAUSE_REASON_KEY,
    TASK_INTERNAL_PAUSE_SOURCE_KEY,
    TASK_REASON_NOT_ACTIVE,
)
from openminion.modules.task.errors import TaskControlError, TaskResumeExpiredError
from openminion.modules.task.scheduling.schedule import parse_iso_datetime, utc_now

from .lifecycle_models import (
    TaskLifecycleRecord,
    TaskLifecycleState,
    bounded_task_run_error,
)


class TaskManagerScheduleMixin:
    _TERMINAL_RUN_STATES = {"finished", "failed", "cancelled", "timed_out"}

    def schedule_task(
        self,
        *,
        name: str,
        schedule: Mapping[str, Any],
        payload: Mapping[str, Any],
        description: str | None = None,
        enabled: bool = True,
        agent_id: str | None = None,
        session_target: str | None = None,
        wake_mode: str | None = None,
        delivery: Mapping[str, Any] | None = None,
        delete_after_run: bool | None = None,
        misfire_policy: str | Mapping[str, Any] | None = None,
        max_lateness_s: int = 600,
        max_concurrency: int = 1,
        concurrency_key: str | None = None,
        max_attempts: int = 3,
        retry_backoff_s: int = 30,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskLifecycleRecord:
        created_job_id = self._cron_repository.add_cron_job(
            name=name,
            schedule=schedule,
            payload=payload,
            description=description,
            enabled=enabled,
            agent_id=agent_id,
            session_target=session_target,
            wake_mode=wake_mode,
            delivery=delivery,
            delete_after_run=False if delete_after_run is None else delete_after_run,
            misfire_policy=misfire_policy,
            max_lateness_s=max_lateness_s,
            max_concurrency=max_concurrency,
            concurrency_key=concurrency_key,
            max_attempts=max_attempts,
            retry_backoff_s=retry_backoff_s,
            job_id=job_id,
        )
        try:
            return self.ensure_task_record(
                cron_job_id=created_job_id,
                agent_id=agent_id,
                task_id=created_job_id,
                metadata=metadata,
            )
        except Exception:
            try:
                self._cron_repository.delete_cron_job(created_job_id)
            except Exception:
                pass
            raise

    def schedule_user_task(
        self,
        *,
        name: str,
        instruction: str,
        schedule: Mapping[str, Any],
        agent_id: str,
        origin: Mapping[str, str] | None = None,
        security_scan: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "agentTurn",
            "message": str(instruction).strip(),
        }
        if security_scan is not None:
            payload["security_scan"] = dict(security_scan)
        if origin:
            payload["_openminion_origin"] = dict(origin)
        for job in self.list_scheduled_jobs(limit=1000):
            if not bool(job.get("enabled")):
                continue
            if str(job.get("name") or "").strip() != str(name).strip():
                continue
            if str(job.get("agent_id") or "").strip() != str(agent_id).strip():
                continue
            if dict(job.get("schedule") or {}) != dict(schedule):
                continue
            if dict(job.get("payload") or {}) != payload:
                continue
            self.ensure_task_record_for_job(job)
            return {
                "record": self.get_task_by_job(str(job["job_id"])),
                "job": job,
                "deduped": True,
            }

        record = self.schedule_task(
            name=name,
            schedule=schedule,
            payload=payload,
            agent_id=agent_id,
            session_target="isolated",
            delete_after_run=False,
            misfire_policy="skip",
            max_attempts=1 if security_scan is not None else 3,
            metadata=(
                {
                    "security_scan_admission": hashlib.sha256(
                        json.dumps(
                            dict(security_scan),
                            separators=(",", ":"),
                            ensure_ascii=False,
                        ).encode()
                    ).hexdigest()
                }
                if security_scan is not None
                else None
            ),
        )
        return {
            "record": record,
            "job": self.get_scheduled_job(record.cron_job_id) or {},
            "deduped": False,
        }

    def get_scheduled_job(self, task_id: str) -> dict[str, Any] | None:
        return self._cron_repository.get_cron_job(task_id)

    def list_scheduled_jobs(
        self,
        *,
        limit: int,
        agent_id: str | None = None,
        include_unowned: bool = False,
    ) -> list[dict[str, Any]]:
        return self._cron_repository.list_cron_jobs(
            limit=limit,
            agent_id=agent_id,
            include_unowned=include_unowned,
        )

    def _require_scheduled_record(self, task_id: str) -> TaskLifecycleRecord:
        record = self.get_task(task_id) or self.get_task_by_job(task_id)
        if record is not None:
            return record
        job = self.get_scheduled_job(task_id)
        if job is None:
            raise KeyError(f"task not found: {task_id}")
        return self.ensure_task_record_for_job(job)

    def set_scheduled_job_enabled(
        self, task_id: str, *, enabled: bool
    ) -> dict[str, Any]:
        record = self._require_scheduled_record(task_id)
        self._cron_repository.set_cron_job_enabled(record.cron_job_id, enabled)
        refreshed = self.get_scheduled_job(record.cron_job_id)
        if refreshed is None:
            raise KeyError(f"task not found: {task_id}")
        return refreshed

    def list_scheduled_runs(
        self,
        *,
        job_id: str | None = None,
        limit: int = 100,
        states: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return self._cron_repository.list_cron_runs(
            job_id=job_id,
            limit=limit,
            states=states,
        )

    def create_cron_job(
        self,
        *,
        name: str,
        schedule: Mapping[str, Any],
        payload: Mapping[str, Any],
        description: str | None = None,
        enabled: bool = True,
        agent_id: str | None = None,
        session_target: str | None = None,
        wake_mode: str | None = None,
        delivery: Mapping[str, Any] | None = None,
        delete_after_run: bool | None = None,
        misfire_policy: str | Mapping[str, Any] | None = None,
        max_lateness_s: int = 600,
        max_concurrency: int = 1,
        concurrency_key: str | None = None,
        max_attempts: int = 3,
        retry_backoff_s: int = 30,
        job_id: str | None = None,
    ) -> str:
        return self._cron_repository.add_cron_job(
            name=name,
            schedule=schedule,
            payload=payload,
            description=description,
            enabled=enabled,
            agent_id=agent_id,
            session_target=session_target,
            wake_mode=wake_mode,
            delivery=delivery,
            delete_after_run=delete_after_run,
            misfire_policy=misfire_policy,
            max_lateness_s=max_lateness_s,
            max_concurrency=max_concurrency,
            concurrency_key=concurrency_key,
            max_attempts=max_attempts,
            retry_backoff_s=retry_backoff_s,
            job_id=job_id,
        )

    def replace_cron_job_payload(
        self,
        job_id: str,
        payload: Mapping[str, Any],
    ) -> None:
        replacer = getattr(self._cron_repository, "replace_cron_job_payload", None)
        if not callable(replacer):
            raise NotImplementedError("Cron payload replacement is unavailable")
        replacer(job_id, payload)

    def delete_scheduled_job(self, job_id: str) -> None:
        normalized = str(job_id or "").strip()
        if not normalized:
            return
        try:
            self._cron_repository.delete_cron_job(normalized)
        except Exception:
            pass

    def get_linked_cron_job(self, task_id: str) -> str | None:
        record = self.get_task(task_id)
        if record is None:
            return None
        linked = str(record.metadata.get("linked_cron_job_id") or "").strip()
        return linked or None

    def find_task_by_linked_cron_job(
        self, cron_job_id: str
    ) -> TaskLifecycleRecord | None:
        normalized = str(cron_job_id or "").strip()
        if not normalized:
            return None
        for record in self._lifecycle_repository.list(limit=1000):
            linked = str(record.metadata.get("linked_cron_job_id") or "").strip()
            if linked == normalized:
                return record
        return None

    def record_scheduled_outcome(
        self,
        *,
        cron_job_id: str,
        run: Mapping[str, Any],
    ) -> TaskLifecycleRecord | None:
        record = self.get_task_by_job(cron_job_id)
        if record is None:
            return None
        run_state = str(run.get("state") or "").strip()
        if run_state not in self._TERMINAL_RUN_STATES:
            return record

        if run_state == "cancelled" and int(run.get("attempts") or 0) == 0:
            return record

        job = self.get_scheduled_job(record.cron_job_id)
        schedule = dict((job or {}).get("schedule") or {})
        one_time = str(schedule.get("kind") or "").strip() == "at"
        output = run.get("output")
        terminal_watch = isinstance(output, Mapping) and bool(
            output.get("watch_terminal", False)
        )
        terminal_task = one_time or terminal_watch

        run_id = str(run.get("run_id") or "").strip()
        prior_run = record.metadata.get("last_run")
        if (
            isinstance(prior_run, Mapping)
            and prior_run.get("run_id") == run_id
            and (
                not terminal_task
                or record.state
                in {
                    TaskLifecycleState.CANCELLED,
                    TaskLifecycleState.DONE,
                    TaskLifecycleState.FAILED,
                }
            )
        ):
            return record
        error = run.get("error")
        normalized_error = bounded_task_run_error(error)
        metadata = dict(record.metadata)
        _project_security_scan_outcome(metadata, output, run_id, run_state, cron_job_id)
        metadata["last_run"] = {
            "run_id": run_id,
            "state": run_state,
            "due_at": run.get("due_at"),
            "finished_at": run.get("finished_at"),
            "summary": str(run.get("summary") or "")[:1000] or None,
            "last_error": normalized_error,
        }
        if terminal_task and job is not None and bool(job.get("enabled")):
            self._cron_repository.set_cron_job_enabled(record.cron_job_id, False)
        if record.state == TaskLifecycleState.CANCELLED:
            return self._lifecycle_repository.record_scheduled_outcome(
                task_id=record.task_id,
                expected_state=TaskLifecycleState.CANCELLED,
                to_state=TaskLifecycleState.CANCELLED,
                metadata=metadata,
            )

        target = record.state
        reason = None
        if terminal_task and record.state in {
            TaskLifecycleState.PAUSED,
            TaskLifecycleState.ACTIVE,
        }:
            target = (
                TaskLifecycleState.DONE
                if run_state == "finished"
                else TaskLifecycleState.FAILED
            )
            reason = (
                str((normalized_error or {}).get("code") or run_state)
                if target == TaskLifecycleState.FAILED
                else None
            )
        return self._lifecycle_repository.record_scheduled_outcome(
            task_id=record.task_id,
            expected_state=record.state,
            to_state=target,
            metadata=metadata,
            failure_reason=reason,
        )

    def reconcile_scheduled_outcomes(
        self,
        cron_job_id: str | None = None,
        *,
        limit: int = 100,
    ) -> int:
        normalized_job_id = str(cron_job_id or "").strip()
        if normalized_job_id:
            reconcile_limit = 1
        else:
            reconcile_limit = max(1, min(limit, 1000))
        reconciled = 0
        offset = 0
        while reconciled < reconcile_limit:
            if normalized_job_id:
                if offset:
                    break
                runs = self.list_scheduled_runs(
                    job_id=normalized_job_id,
                    limit=1,
                    states=sorted(self._TERMINAL_RUN_STATES),
                )
            else:
                runs = self._cron_repository.list_unresolved_task_runs(
                    limit=1000,
                    offset=offset,
                )
            if not runs:
                break
            for run in runs:
                job_id = str(run.get("job_id") or normalized_job_id).strip()
                before = self.get_task_by_job(job_id)
                if before is None:
                    continue
                last_run = before.metadata.get("last_run")
                last_run_id = (
                    str(last_run.get("run_id") or "").strip()
                    if isinstance(last_run, Mapping)
                    else ""
                )
                job = self.get_scheduled_job(job_id)
                schedule = dict(job.get("schedule") or {}) if job is not None else {}
                one_shot_is_open = str(
                    schedule.get("kind") or ""
                ).strip() == "at" and before.state in {
                    TaskLifecycleState.ACTIVE,
                    TaskLifecycleState.PAUSED,
                }
                if (
                    last_run_id == str(run.get("run_id") or "").strip()
                    and not one_shot_is_open
                ):
                    continue
                after = self.record_scheduled_outcome(cron_job_id=job_id, run=run)
                if after is not None and (
                    after.state != before.state or after.metadata != before.metadata
                ):
                    reconciled += 1
                    if reconciled >= reconcile_limit:
                        break
            offset += len(runs)
            if normalized_job_id or len(runs) < 1000:
                break
        return reconciled

    def cancel_task(self, task_id: str) -> TaskLifecycleRecord:
        record = self._require_scheduled_record(task_id)
        job = self.get_scheduled_job(record.cron_job_id)
        if job is None:
            raise KeyError(f"task not found: {task_id}")
        self._cron_repository.set_cron_job_enabled(
            record.cron_job_id,
            False,
            cancel_queued=False,
        )
        try:
            cancelled = self.transition_task(
                task_id=record.task_id,
                to_state=TaskLifecycleState.CANCELLED,
            )
        except Exception:  # noqa: BLE001 - compensate the cross-database update
            self._cron_repository.set_cron_job_enabled(
                record.cron_job_id,
                bool(job.get("enabled")),
                next_due_at_override=job.get("next_due_at"),
            )
            raise
        self._cron_repository.set_cron_job_enabled(
            record.cron_job_id,
            False,
            cancel_queued=True,
        )
        return cancelled

    def pause_task(self, task_id: str) -> tuple[TaskLifecycleRecord, dict[str, Any]]:
        record = self._require_scheduled_record(task_id)
        job = self.get_scheduled_job(record.cron_job_id)
        if job is None:
            raise KeyError(f"task not found: {task_id}")
        self._cron_repository.set_cron_job_enabled(
            record.cron_job_id,
            False,
            cancel_queued=False,
        )
        try:
            record = self.transition_task(
                task_id=record.task_id,
                to_state=TaskLifecycleState.PAUSED,
            )
        except Exception:  # noqa: BLE001 - compensate the cross-database update
            self._cron_repository.set_cron_job_enabled(
                record.cron_job_id,
                bool(job.get("enabled")),
                next_due_at_override=job.get("next_due_at"),
            )
            raise
        self._cron_repository.set_cron_job_enabled(
            record.cron_job_id,
            False,
            cancel_queued=True,
        )
        refreshed = self.get_scheduled_job(record.cron_job_id)
        if refreshed is None:
            raise KeyError(f"task not found: {task_id}")
        return record, refreshed

    def resume_task(self, task_id: str) -> tuple[TaskLifecycleRecord, dict[str, Any]]:
        record = self._require_scheduled_record(task_id)
        job = self.get_scheduled_job(record.cron_job_id)
        if job is None:
            raise KeyError(f"task not found: {task_id}")
        schedule = dict(job.get("schedule") or {})
        if (
            str(schedule.get("kind") or "").strip() == "at"
            and parse_iso_datetime(str(schedule.get("at") or "")) <= utc_now()
        ):
            raise TaskResumeExpiredError(task_id=record.task_id)
        if record.state not in {
            TaskLifecycleState.ACTIVE,
            TaskLifecycleState.PAUSED,
        }:
            raise ValueError(f"task cannot be resumed from {record.state.value}")

        payload = dict(job.get("payload") or {})
        payload.pop(TASK_INTERNAL_PAUSE_REASON_KEY, None)
        payload.pop(TASK_INTERNAL_PAUSE_SOURCE_KEY, None)
        if payload != dict(job.get("payload") or {}):
            self.replace_cron_job_payload(record.cron_job_id, payload)
        self._cron_repository.set_cron_job_enabled(record.cron_job_id, True)
        try:
            record = self.transition_task(
                task_id=record.task_id,
                to_state=TaskLifecycleState.ACTIVE,
            )
        except Exception:  # noqa: BLE001 - compensate the cross-database update
            self._cron_repository.set_cron_job_enabled(record.cron_job_id, False)
            self.replace_cron_job_payload(
                record.cron_job_id,
                dict(job.get("payload") or {}),
            )
            raise
        refreshed = self.get_scheduled_job(record.cron_job_id)
        if refreshed is None:
            raise KeyError(f"task not found: {task_id}")
        return record, refreshed

    def run_task_now(self, task_id: str) -> dict[str, Any]:
        record = self._require_scheduled_record(task_id)
        if record.state != TaskLifecycleState.ACTIVE:
            raise TaskControlError(
                TASK_REASON_NOT_ACTIVE,
                "task is not active",
                task_id=record.task_id,
            )
        return self._cron_repository.trigger_task_run_now(record.cron_job_id)

    def update_scheduled_task(
        self,
        task_id: str,
        *,
        instruction: str,
        schedule: Mapping[str, Any],
        expected_updated_at: str,
    ) -> dict[str, Any]:
        record = self._require_scheduled_record(task_id)
        if record.state not in {TaskLifecycleState.ACTIVE, TaskLifecycleState.PAUSED}:
            raise TaskControlError(
                TASK_REASON_NOT_ACTIVE,
                "task is not active or paused",
                task_id=record.task_id,
            )
        return self._cron_repository.update_task_cron_job(
            record.cron_job_id,
            instruction=instruction,
            schedule=schedule,
            expected_updated_at=expected_updated_at,
        )

    def delete_terminal_run_history(self, task_id: str) -> int:
        record = self._require_scheduled_record(task_id)
        deleted = self._cron_repository.delete_terminal_cron_runs(record.cron_job_id)

        def _remove_last_run(metadata: dict[str, Any]) -> dict[str, Any]:
            last_run = metadata.get("last_run")
            run_id = (
                str(last_run.get("run_id") or "").strip()
                if isinstance(last_run, Mapping)
                else ""
            )
            remaining = self._cron_repository.list_cron_runs(
                job_id=record.cron_job_id,
                limit=1,
                states=sorted(self._TERMINAL_RUN_STATES),
            )
            if not remaining or str(remaining[0].get("run_id") or "").strip() != run_id:
                metadata.pop("last_run", None)
            return metadata

        self.mutate_task_metadata(task_id=record.task_id, mutate=_remove_last_run)
        return deleted

    def scheduler_control_status(self) -> dict[str, Any]:
        return self._cron_repository.get_cron_scheduler_control()

    def pause_scheduler(
        self,
        *,
        reason: str,
        expected_updated_at: str,
        actor: str,
    ) -> dict[str, Any]:
        return self._cron_repository.set_cron_scheduler_control(
            paused=True,
            reason=reason,
            actor=actor,
            expected_updated_at=expected_updated_at,
        )

    def resume_scheduler(
        self,
        *,
        expected_updated_at: str,
        actor: str,
    ) -> dict[str, Any]:
        return self._cron_repository.set_cron_scheduler_control(
            paused=False,
            reason=None,
            actor=actor,
            expected_updated_at=expected_updated_at,
        )

    def _cleanup_linked_cron_job(self, *, task_id: str) -> None:
        job_id = self.get_linked_cron_job(task_id)
        if job_id is None:
            return

        def unlink(metadata: dict[str, Any]) -> dict[str, Any]:
            if str(metadata.get("linked_cron_job_id") or "").strip() == job_id:
                metadata.pop("linked_cron_job_id")
            return metadata

        try:
            self.delete_scheduled_job(job_id)
        finally:
            self.mutate_task_metadata(task_id=task_id, mutate=unlink)


def _project_security_scan_outcome(metadata, output, run_id, run_state, cron_job_id):
    if "security_scan_admission" in metadata:
        scan_state = dict(metadata.get("security_scan") or {})
        verified = (
            (output or {}).get("security_scan") if isinstance(output, Mapping) else None
        )
        scan_state.update(status=run_state, completed_run_id=run_id)
        if (
            isinstance(verified, Mapping)
            and verified.get("job_id") == cron_job_id
            and verified.get("run_id") == run_id
        ):
            scan_state["last_attempt"] = dict(verified)
            if run_state == "finished" and verified.get("status") == "completed":
                scan_state.update(verified)
        metadata["security_scan"] = scan_state
