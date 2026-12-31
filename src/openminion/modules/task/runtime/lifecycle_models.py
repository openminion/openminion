from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable
from collections.abc import Iterator, Mapping

from openminion.base.time import utc_now


@runtime_checkable
class TaskCronStoreProtocol(Protocol):
    def add_cron_job(self, **kwargs: Any) -> str: ...

    def delete_cron_job(self, job_id: str) -> None: ...

    def get_cron_job(self, job_id: str) -> dict[str, Any] | None: ...

    def list_cron_jobs(
        self,
        *,
        limit: int = 100,
        agent_id: str | None = None,
        include_unowned: bool = False,
    ) -> list[dict[str, Any]]: ...

    def list_unresolved_task_runs(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]: ...

    def set_cron_job_enabled(
        self,
        job_id: str,
        enabled: bool,
        *,
        cancel_queued: bool = False,
        next_due_at_override: str | None = None,
    ) -> None: ...

    def list_cron_runs(
        self,
        *,
        job_id: str | None = None,
        limit: int = 100,
        states: list[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    def trigger_task_run_now(self, job_id: str) -> dict[str, Any]: ...

    def update_task_cron_job(
        self,
        job_id: str,
        *,
        instruction: str,
        schedule: Mapping[str, Any],
        expected_updated_at: str,
    ) -> dict[str, Any]: ...

    def delete_terminal_cron_runs(self, job_id: str) -> int: ...

    def get_cron_scheduler_control(self) -> dict[str, Any]: ...

    def set_cron_scheduler_control(
        self,
        *,
        paused: bool,
        reason: str | None,
        actor: str,
        expected_updated_at: str,
    ) -> dict[str, Any]: ...


class TaskLifecycleState(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    DONE = "done"
    FAILED = "failed"


_TERMINAL_TASK_STATES = {
    TaskLifecycleState.CANCELLED,
    TaskLifecycleState.DONE,
    TaskLifecycleState.FAILED,
}


def bounded_task_run_error(error: Any) -> dict[str, Any] | None:
    if not isinstance(error, Mapping):
        return None
    result: dict[str, Any] = {
        "code": str(error.get("code") or "failed")[:100],
        "message": str(error.get("message") or "")[:500],
    }
    details = error.get("details")
    if isinstance(details, Mapping):
        result["details"] = dict(list(details.items())[:20])
    return result


_ALLOWED_STATE_TRANSITIONS: dict[TaskLifecycleState, set[TaskLifecycleState]] = {
    TaskLifecycleState.ACTIVE: {
        TaskLifecycleState.PAUSED,
        TaskLifecycleState.CANCELLED,
        TaskLifecycleState.DONE,
        TaskLifecycleState.FAILED,
    },
    TaskLifecycleState.PAUSED: {
        TaskLifecycleState.ACTIVE,
        TaskLifecycleState.CANCELLED,
        TaskLifecycleState.DONE,
        TaskLifecycleState.FAILED,
    },
    TaskLifecycleState.CANCELLED: set(),
    TaskLifecycleState.DONE: set(),
    TaskLifecycleState.FAILED: set(),
}


def _normalize_task_state(value: TaskLifecycleState | str) -> TaskLifecycleState:
    if isinstance(value, TaskLifecycleState):
        return value
    normalized = str(value or "").strip().lower()
    for candidate in TaskLifecycleState:
        if normalized in {candidate.value, candidate.name.lower()}:
            return candidate
    raise ValueError(f"unknown task state: {value!r}")


def _dump_metadata(metadata: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(metadata or {}), ensure_ascii=True, sort_keys=True)


def _load_metadata(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    if isinstance(raw, Mapping):
        return dict(raw)
    return {}


def _dump_state_blob(state: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(state or {}), ensure_ascii=True, sort_keys=True)


def _load_state_blob(raw: Any) -> dict[str, Any]:
    return _load_metadata(raw)


@dataclass(frozen=True)
class TaskLifecycleRecord:
    task_id: str
    cron_job_id: str
    agent_id: str | None
    state: TaskLifecycleState
    created_at: str
    updated_at: str
    cancelled_at: str | None
    completed_at: str | None
    failed_at: str | None
    failure_reason: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectCycleClaim:
    task_id: str
    owner_id: str
    fence_token: int
    expected_checkpoint_id: str | None
    expires_at: str

    def matches_live(self, current: ProjectCycleClaim | None) -> bool:
        return (
            current is not None
            and current.task_id == self.task_id
            and current.owner_id == self.owner_id
            and current.fence_token == self.fence_token
            and current.expected_checkpoint_id == self.expected_checkpoint_id
            and datetime.fromisoformat(current.expires_at) > utc_now()
        )

    def require_publication_binding(
        self,
        task: TaskLifecycleRecord | None,
        current: ProjectCycleClaim | None,
        agent_id: str,
        session_id: str | None,
    ) -> None:
        if (
            task is None
            or task.task_id != self.task_id
            or task.state in _TERMINAL_TASK_STATES
            or task.agent_id != agent_id
            or not session_id
            or session_id
            != (
                task.metadata.get("parent_session_id")
                or task.metadata.get("session_id")
            )
            or not self.matches_live(current)
        ):
            raise StaleProjectCycleClaim("Project publication binding changed")


_cycle_claim: ContextVar[ProjectCycleClaim | None] = ContextVar(
    "project_cycle_claim", default=None
)


def current_project_cycle_claim() -> ProjectCycleClaim | None:
    return _cycle_claim.get()


@contextmanager
def project_cycle_scope(claim: ProjectCycleClaim | None) -> Iterator[None]:
    token = _cycle_claim.set(claim)
    try:
        yield
    finally:
        _cycle_claim.reset(token)


class ProjectCycleClaimUnavailable(RuntimeError):
    """Raised when another live project cycle owns the expected checkpoint."""


class StaleProjectCycleClaim(RuntimeError):
    """Raised when a project cycle no longer has checkpoint commit authority."""


def _new_task_id() -> str:
    return str(uuid.uuid4())


class _NullCronRepository:
    def add_cron_job(self, **kwargs: Any) -> str:
        raise NotImplementedError("Cron scheduling is unavailable for linked tasks")

    def delete_cron_job(self, job_id: str) -> None:
        pass

    def get_cron_job(self, job_id: str) -> dict[str, Any] | None:
        return None

    def list_cron_jobs(
        self,
        *,
        limit: int = 100,
        agent_id: str | None = None,
        include_unowned: bool = False,
    ) -> list[dict[str, Any]]:
        del agent_id, include_unowned
        return []

    def list_unresolved_task_runs(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        del limit, offset
        return []

    def set_cron_job_enabled(
        self,
        job_id: str,
        enabled: bool,
        *,
        cancel_queued: bool = False,
        next_due_at_override: str | None = None,
    ) -> None:
        del cancel_queued, next_due_at_override
        pass

    def list_cron_runs(
        self,
        *,
        job_id: str | None = None,
        limit: int = 100,
        states: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return []

    def trigger_task_run_now(self, job_id: str) -> dict[str, Any]:
        raise NotImplementedError("Cron scheduling is unavailable")

    def update_task_cron_job(self, job_id: str, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Cron scheduling is unavailable")

    def delete_terminal_cron_runs(self, job_id: str) -> int:
        raise NotImplementedError("Cron scheduling is unavailable")

    def get_cron_scheduler_control(self) -> dict[str, Any]:
        raise NotImplementedError("Cron scheduling is unavailable")

    def set_cron_scheduler_control(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Cron scheduling is unavailable")


__all__ = [
    "ProjectCycleClaim",
    "ProjectCycleClaimUnavailable",
    "StaleProjectCycleClaim",
    "TaskCronStoreProtocol",
    "TaskLifecycleRecord",
    "TaskLifecycleState",
    "_ALLOWED_STATE_TRANSITIONS",
    "_NullCronRepository",
    "_TERMINAL_TASK_STATES",
    "_dump_metadata",
    "_dump_state_blob",
    "_load_metadata",
    "_load_state_blob",
    "_new_task_id",
    "_normalize_task_state",
    "current_project_cycle_claim",
    "project_cycle_scope",
]
