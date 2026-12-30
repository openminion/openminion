# mypy: ignore-errors
from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

from openminion.base.time import utc_now_iso as _utc_now_iso

from .lifecycle_models import (
    ProjectCycleClaim,
    ProjectCycleClaimUnavailable,
    StaleProjectCycleClaim,
    TaskLifecycleRecord,
    TaskLifecycleState,
    _TERMINAL_TASK_STATES,
    _dump_metadata,
    _dump_state_blob,
    _load_state_blob,
)


def _is_cancelled_check_settlement(state: Mapping[str, Any]) -> bool:
    match state:
        case {
            "kind": "project_run",
            "project_run": {
                "status": "cancelled",
                "phase": "closed",
                "task_state": "cancelled",
                "next_wake_job_id": None,
            },
            "payload": {
                "decision": "stop",
                "decision_reason": "repository_checks_cancelled",
            },
            "next_wake_job_id": None,
        }:
            return True
    return False


class TaskLifecycleRepositoryCheckpointMixin:
    @contextmanager
    def _project_cycle_write(self, now: datetime | None) -> Iterator[datetime]:
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            yield (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    def _claim_row_locked(self, task_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM project_cycle_claims WHERE task_id = ?", (task_id,)
        ).fetchone()

    def get_project_cycle_claim(self, task_id: str) -> ProjectCycleClaim | None:
        normalized_task_id = str(task_id or "").strip()
        if not normalized_task_id:
            raise ValueError("task_id is required")
        with self._lock:
            row = self._claim_row_locked(normalized_task_id)
        return self._claim_from_row(row) if row is not None else None

    def acquire_project_cycle_claim(
        self,
        *,
        task_id: str,
        owner_id: str,
        expected_checkpoint_id: str | None,
        ttl_seconds: int = 120,
        now: datetime | None = None,
    ) -> ProjectCycleClaim:
        normalized_task_id = str(task_id or "").strip()
        normalized_owner_id = str(owner_id or "").strip()
        expected = str(expected_checkpoint_id or "").strip() or None
        if not normalized_task_id:
            raise ValueError("task_id is required")
        if not normalized_owner_id:
            raise ValueError("owner_id is required")
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be greater than zero")

        with self._project_cycle_write(now) as acquired_at:
            expires_at = acquired_at + timedelta(seconds=ttl_seconds)
            self._require_checkpoint_locked(normalized_task_id, expected)
            row = self._claim_row_locked(normalized_task_id)
            if row is not None:
                existing = self._claim_from_row(row)
                if self._parse_claim_time(existing.expires_at) > acquired_at:
                    raise ProjectCycleClaimUnavailable(
                        f"project cycle is already claimed: {normalized_task_id}"
                    )
                fence_token = existing.fence_token + 1
            else:
                fence_token = 1
            self._conn.execute(
                """
                INSERT INTO project_cycle_claims(
                    task_id, owner_id, fence_token, expected_checkpoint_id, expires_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    owner_id = excluded.owner_id,
                    fence_token = excluded.fence_token,
                    expected_checkpoint_id = excluded.expected_checkpoint_id,
                    expires_at = excluded.expires_at
                """,
                (
                    normalized_task_id,
                    normalized_owner_id,
                    fence_token,
                    expected,
                    expires_at.isoformat(),
                ),
            )
        return ProjectCycleClaim(
            task_id=normalized_task_id,
            owner_id=normalized_owner_id,
            fence_token=fence_token,
            expected_checkpoint_id=expected,
            expires_at=expires_at.isoformat(),
        )

    def refresh_project_cycle_claim(
        self,
        claim: ProjectCycleClaim,
        *,
        ttl_seconds: int = 120,
        now: datetime | None = None,
    ) -> ProjectCycleClaim:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be greater than zero")
        with self._project_cycle_write(now) as refreshed_at:
            expires_at = refreshed_at + timedelta(seconds=ttl_seconds)
            row = self._claim_row_locked(claim.task_id)
            self._require_matching_claim(row, claim, at=refreshed_at)
            self._require_checkpoint_locked(claim.task_id, claim.expected_checkpoint_id)
            self._conn.execute(
                "UPDATE project_cycle_claims SET expires_at = ? WHERE task_id = ?",
                (expires_at.isoformat(), claim.task_id),
            )
        return ProjectCycleClaim(
            task_id=claim.task_id,
            owner_id=claim.owner_id,
            fence_token=claim.fence_token,
            expected_checkpoint_id=claim.expected_checkpoint_id,
            expires_at=expires_at.isoformat(),
        )

    def release_project_cycle_claim(
        self,
        claim: ProjectCycleClaim,
        *,
        now: datetime | None = None,
    ) -> None:
        with self._project_cycle_write(now) as released_at:
            row = self._claim_row_locked(claim.task_id)
            current = self._require_matching_claim(row, claim, at=None)
            if self._parse_claim_time(current.expires_at) <= released_at:
                return
            self._conn.execute(
                "UPDATE project_cycle_claims SET expires_at = ? WHERE task_id = ?",
                (released_at.isoformat(), claim.task_id),
            )

    def commit_project_cycle_checkpoint(
        self,
        claim: ProjectCycleClaim,
        *,
        checkpoint_id: str,
        state: Mapping[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        normalized_checkpoint_id = str(checkpoint_id or "").strip()
        if not normalized_checkpoint_id:
            raise ValueError("checkpoint_id is required")
        with self._project_cycle_write(now) as committed_at:
            row = self._claim_row_locked(claim.task_id)
            self._require_matching_claim(row, claim, at=committed_at)
            self._require_checkpoint_locked(claim.task_id, claim.expected_checkpoint_id)
            task = self.get(claim.task_id)
            if task is None:
                raise KeyError(f"task not found: {claim.task_id}")
            if task.state in _TERMINAL_TASK_STATES and not (
                task.state == TaskLifecycleState.CANCELLED
                and _is_cancelled_check_settlement(state)
            ):
                raise StaleProjectCycleClaim("project task is terminal")
            if claim.expected_checkpoint_id is not None:
                _, previous_state = self.get_latest_checkpoint(task_id=claim.task_id)
                if (
                    previous_state.get("kind") == "project_run"
                    and "project_run" in previous_state
                ):
                    from ..project.effects import carry_project_effects

                    state = carry_project_effects(previous_state, state)
            self._conn.execute(
                """
                INSERT INTO task_checkpoints(
                    task_id, checkpoint_id, created_at, state_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    claim.task_id,
                    normalized_checkpoint_id,
                    committed_at.isoformat(),
                    _dump_state_blob(state),
                ),
            )
            task.metadata["last_checkpoint_id"] = normalized_checkpoint_id
            self._conn.execute(
                """
                UPDATE scheduled_tasks
                SET metadata = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (
                    _dump_metadata(task.metadata),
                    committed_at.isoformat(),
                    claim.task_id,
                ),
            )
        return dict(state)

    @contextmanager
    def edit_project_effect(
        self, task_id: str, checkpoint_id: str, claim: ProjectCycleClaim | None
    ) -> Iterator[tuple[TaskLifecycleRecord, dict[str, Any]]]:
        with self._project_cycle_write(None) as now:
            latest = self.get_latest_checkpoint(task_id=task_id)
            if latest is None or latest[0] != checkpoint_id:
                raise StaleProjectCycleClaim("project checkpoint changed")
            row = self._claim_row_locked(task_id)
            if claim is not None:
                if (
                    claim.task_id != task_id
                    or claim.expected_checkpoint_id != checkpoint_id
                ):
                    raise StaleProjectCycleClaim("project cycle binding changed")
                self._require_matching_claim(row, claim, at=now)
            elif row and self._parse_claim_time(row["expires_at"]) > now:
                raise StaleProjectCycleClaim("project cycle is owned")

            record = self.get(task_id)
            if record is None:
                raise KeyError(f"task not found: {task_id}")
            before = dict(record.metadata)
            state = latest[1]
            yield record, state
            self._conn.execute(
                "UPDATE task_checkpoints SET state_json = ? WHERE task_id = ? AND checkpoint_id = ?",
                (_dump_state_blob(state), task_id, checkpoint_id),
            )
            if record.metadata != before:
                self._conn.execute(
                    "UPDATE scheduled_tasks SET metadata = ?, updated_at = ? WHERE task_id = ?",
                    (_dump_metadata(record.metadata), _utc_now_iso(), task_id),
                )

    def save_checkpoint(
        self,
        *,
        task_id: str,
        checkpoint_id: str,
        state: Mapping[str, Any],
    ) -> None:
        normalized_task_id = str(task_id or "").strip()
        normalized_checkpoint_id = str(checkpoint_id or "").strip()
        if not normalized_task_id:
            raise ValueError("task_id is required")
        if not normalized_checkpoint_id:
            raise ValueError("checkpoint_id is required")
        if self.get(normalized_task_id) is None:
            raise KeyError(f"task not found: {normalized_task_id}")
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO task_checkpoints(
                    task_id,
                    checkpoint_id,
                    created_at,
                    state_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    normalized_task_id,
                    normalized_checkpoint_id,
                    _utc_now_iso(),
                    _dump_state_blob(state),
                ),
            )
            self._conn.commit()

    def get_latest_checkpoint(
        self, *, task_id: str
    ) -> tuple[str, dict[str, Any]] | None:
        normalized = str(task_id or "").strip()
        if not normalized:
            raise ValueError("task_id is required")
        with self._lock:
            row = self._conn.execute(
                """
                SELECT checkpoint_id, state_json
                FROM task_checkpoints
                WHERE task_id = ?
                ORDER BY created_at DESC, checkpoint_id DESC
                LIMIT 1
                """,
                (normalized,),
            ).fetchone()
        if row is None:
            return None
        return str(row["checkpoint_id"]), _load_state_blob(row["state_json"])

    def get_checkpoint(
        self,
        *,
        task_id: str,
        checkpoint_id: str,
    ) -> dict[str, Any] | None:
        normalized_task_id = str(task_id or "").strip()
        normalized_checkpoint_id = str(checkpoint_id or "").strip()
        if not normalized_task_id:
            raise ValueError("task_id is required")
        if not normalized_checkpoint_id:
            raise ValueError("checkpoint_id is required")
        with self._lock:
            row = self._conn.execute(
                """
                SELECT state_json
                FROM task_checkpoints
                WHERE task_id = ?
                  AND checkpoint_id = ?
                LIMIT 1
                """,
                (normalized_task_id, normalized_checkpoint_id),
            ).fetchone()
        if row is None:
            return None
        return _load_state_blob(row["state_json"])

    def list_checkpoints(self, *, task_id: str) -> list[str]:
        normalized = str(task_id or "").strip()
        if not normalized:
            raise ValueError("task_id is required")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT checkpoint_id
                FROM task_checkpoints
                WHERE task_id = ?
                ORDER BY created_at ASC, checkpoint_id ASC
                """,
                (normalized,),
            ).fetchall()
        return [str(row["checkpoint_id"]) for row in rows]

    def _require_checkpoint_locked(self, task_id: str, expected: str | None) -> None:
        row = self._conn.execute(
            """
            SELECT checkpoint_id
            FROM task_checkpoints
            WHERE task_id = ?
            ORDER BY created_at DESC, checkpoint_id DESC
            LIMIT 1
            """,
            (task_id,),
        ).fetchone()
        latest = str(row["checkpoint_id"]) if row is not None else None
        if latest != expected:
            raise StaleProjectCycleClaim(
                f"expected checkpoint {expected!r}, found {latest!r}"
            )

    @staticmethod
    def _parse_claim_time(value: str) -> datetime:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _claim_from_row(row: Any) -> ProjectCycleClaim:
        return ProjectCycleClaim(
            task_id=str(row["task_id"]),
            owner_id=str(row["owner_id"]),
            fence_token=int(row["fence_token"]),
            expected_checkpoint_id=(
                str(row["expected_checkpoint_id"])
                if row["expected_checkpoint_id"] is not None
                else None
            ),
            expires_at=str(row["expires_at"]),
        )

    def _require_matching_claim(
        self,
        row: Any,
        claim: ProjectCycleClaim,
        *,
        at: datetime | None,
    ) -> ProjectCycleClaim:
        if row is None:
            raise StaleProjectCycleClaim("project cycle claim does not exist")
        current = self._claim_from_row(row)
        if (
            current.owner_id != claim.owner_id
            or current.fence_token != claim.fence_token
            or current.expected_checkpoint_id != claim.expected_checkpoint_id
        ):
            raise StaleProjectCycleClaim("project cycle claim is stale")
        if at is not None and self._parse_claim_time(current.expires_at) <= at:
            raise StaleProjectCycleClaim("project cycle claim expired")
        return current
