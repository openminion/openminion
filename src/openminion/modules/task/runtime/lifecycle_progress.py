# mypy: ignore-errors
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .lifecycle_models import TaskLifecycleRecord


class TaskManagerProgressMixin:
    def save_checkpoint(
        self,
        task_id: str,
        checkpoint_id: str,
        state: Mapping[str, Any],
    ) -> None:
        self._lifecycle_repository.save_checkpoint(
            task_id=task_id,
            checkpoint_id=checkpoint_id,
            state=state,
        )

        def link(metadata: dict[str, Any]) -> dict[str, Any]:
            if metadata.get("project_run_id"):
                latest = self.get_latest_checkpoint(task_id)
                if latest is None or latest[0] != checkpoint_id:
                    return metadata
            metadata["last_checkpoint_id"] = str(checkpoint_id)
            return metadata

        self.mutate_task_metadata(task_id=task_id, mutate=link)

    def get_latest_checkpoint(self, task_id: str) -> tuple[str, dict[str, Any]] | None:
        return self._lifecycle_repository.get_latest_checkpoint(task_id=task_id)

    def get_checkpoint(self, task_id: str, checkpoint_id: str) -> dict[str, Any] | None:
        return self._lifecycle_repository.get_checkpoint(
            task_id=task_id,
            checkpoint_id=checkpoint_id,
        )

    def list_checkpoints(self, task_id: str) -> list[str]:
        return self._lifecycle_repository.list_checkpoints(task_id=task_id)

    def update_progress(self, task_id: str, progress: Mapping[str, Any]) -> None:
        def update(metadata: dict[str, Any]) -> dict[str, Any]:
            current = dict(metadata.get("progress") or {})
            current.update(progress)
            metadata["progress"] = current
            checkpoint_id = str(progress.get("last_checkpoint_id") or "").strip()
            if checkpoint_id:
                metadata["last_checkpoint_id"] = checkpoint_id
            return metadata

        self.mutate_task_metadata(task_id=task_id, mutate=update)

    def update_task_metadata(
        self,
        *,
        task_id: str,
        metadata: Mapping[str, Any],
    ) -> TaskLifecycleRecord:
        return self._lifecycle_repository.update_metadata(
            task_id=task_id,
            metadata=metadata,
        )

    def mutate_task_metadata(
        self,
        *,
        task_id: str,
        mutate: Callable[[dict[str, Any]], Mapping[str, Any]],
    ) -> TaskLifecycleRecord:
        return self._lifecycle_repository.mutate_metadata(
            task_id=task_id,
            mutate=mutate,
        )
