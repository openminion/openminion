from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from openminion.modules.task.runtime.lifecycle import TaskManager
from openminion.modules.tool.contracts.model_ids import MODEL_GIT_PUSH, MODEL_GIT_TAG

from .checkpoints import load_latest_project_checkpoint
from .github import github_effect_confirmed
from ..runtime.lifecycle_models import (
    StaleProjectCycleClaim,
    TaskLifecycleState,
    current_project_cycle_claim,
)
from .models import (
    ProjectCheckpoint,
    ProjectPermissionCheckResult,
    ProjectPermissionGrant,
    ProjectPolicyState,
)
from .policy import debit_project_permission, policy_from_metadata, project_tool_denied


_PROJECT_EFFECTS_PAYLOAD_KEY = "project_effects"
_PROJECT_EFFECT_RECEIPTS_PAYLOAD_KEY = "project_effect_receipts"


class ProjectEffectStatus(StrEnum):
    STARTED = "started"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    NON_REVERSIBLE = "non_reversible"


class ProjectEffectReplayDecision(StrEnum):
    ALLOW = "allow"
    REUSE_EXISTING = "reuse_existing"
    BLOCK_DUPLICATE = "block_duplicate"
    BLOCK_STALE_PRECONDITION = "block_stale_precondition"


class ProjectEffectRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Only the admitting handler can finalize. Reopened records require readback.
    _admitted_grant: ProjectPermissionGrant | None = PrivateAttr(default=None)

    effect_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)
    actor_ref: str = Field(min_length=1)
    capability_ref: str = Field(min_length=1)
    precondition_refs: tuple[str, ...] = Field(min_length=1)
    approval_ref: str | None = None
    result_ref: str | None = None
    verification_refs: tuple[str, ...] = ()
    rollback_ref: str | None = None
    non_reversible_reason: str | None = None
    status: ProjectEffectStatus = ProjectEffectStatus.STARTED

    @model_validator(mode="after")
    def _terminal_effects_need_result_and_reversal_posture(
        self,
    ) -> "ProjectEffectRecord":
        if (
            self.status
            in {
                ProjectEffectStatus.SUCCEEDED,
                ProjectEffectStatus.NON_REVERSIBLE,
            }
            and not self.result_ref
        ):
            raise ValueError("successful effects require result_ref")
        if self.status == ProjectEffectStatus.SUCCEEDED and not (
            self.rollback_ref or self.non_reversible_reason
        ):
            raise ValueError(
                "successful effects require rollback_ref or non_reversible_reason"
            )
        if (
            self.status == ProjectEffectStatus.NON_REVERSIBLE
            and not self.non_reversible_reason
        ):
            raise ValueError("non-reversible effects require non_reversible_reason")
        if self.status == ProjectEffectStatus.ROLLED_BACK and not self.rollback_ref:
            raise ValueError("rolled-back effects require rollback_ref")
        return self


class ProjectEffectReplayResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: ProjectEffectReplayDecision
    reason: str
    existing_effect_ref: str | None = None

    @property
    def allowed(self) -> bool:
        return self.decision == ProjectEffectReplayDecision.ALLOW


def evaluate_project_effect_replay(
    existing: ProjectEffectRecord | None,
    *,
    idempotency_key: str,
    precondition_refs: tuple[str, ...],
) -> ProjectEffectReplayResult:
    if existing is None:
        return ProjectEffectReplayResult(
            decision=ProjectEffectReplayDecision.ALLOW,
            reason="no_existing_effect",
        )
    if existing.idempotency_key != idempotency_key:
        return ProjectEffectReplayResult(
            decision=ProjectEffectReplayDecision.ALLOW,
            reason="different_idempotency_key",
        )
    if existing.precondition_refs != precondition_refs:
        return ProjectEffectReplayResult(
            decision=ProjectEffectReplayDecision.BLOCK_STALE_PRECONDITION,
            reason="precondition_refs_changed",
            existing_effect_ref=existing.effect_id,
        )
    if existing.status in {
        ProjectEffectStatus.SUCCEEDED,
        ProjectEffectStatus.NON_REVERSIBLE,
        ProjectEffectStatus.ROLLED_BACK,
    }:
        return ProjectEffectReplayResult(
            decision=ProjectEffectReplayDecision.REUSE_EXISTING,
            reason="effect_already_completed",
            existing_effect_ref=existing.effect_id,
        )
    if existing.status == ProjectEffectStatus.STARTED:
        return ProjectEffectReplayResult(
            decision=ProjectEffectReplayDecision.BLOCK_DUPLICATE,
            reason="effect_in_progress",
            existing_effect_ref=existing.effect_id,
        )
    return ProjectEffectReplayResult(
        decision=ProjectEffectReplayDecision.ALLOW,
        reason="previous_effect_failed",
        existing_effect_ref=existing.effect_id,
    )


def load_project_effect_record(
    task_manager: TaskManager,
    *,
    task_id: str,
    effect_id: str,
) -> ProjectEffectRecord | None:
    checkpoint = load_latest_project_checkpoint(task_manager, task_id=task_id)
    if checkpoint is None:
        raise KeyError(f"project checkpoint not found: {task_id}")
    return checkpoint_effect_record(checkpoint, effect_id)


def checkpoint_replay_record(
    checkpoint: ProjectCheckpoint,
    effect_id: str,
    *,
    task_id: str,
    actor_ref: str,
    tool_name: str,
    idempotency_key: str,
) -> ProjectEffectRecord | None:
    """Only a genuinely empty slot can authorize a new action."""
    run = checkpoint.project_run
    if run.task_id != task_id:
        raise ValueError("Wrong project task")
    effects = checkpoint.payload.get(_PROJECT_EFFECTS_PAYLOAD_KEY, {})
    receipts = checkpoint.payload.get(_PROJECT_EFFECT_RECEIPTS_PAYLOAD_KEY, {})
    if not isinstance(effects, Mapping) or not isinstance(receipts, Mapping):
        raise ValueError("Invalid checkpoint effect index")
    if effect_id in receipts and not isinstance(receipts[effect_id], Mapping):
        raise ValueError("Invalid checkpoint receipt")
    record = checkpoint_effect_record(checkpoint, effect_id)
    if record is None and (
        effect_id in effects
        or effect_id in receipts
        or effect_id in checkpoint.project_run.effect_refs
    ):
        raise ValueError("Missing checkpoint effect")
    if record is not None and (
        effect_id not in run.effect_refs
        or record.effect_id != effect_id
        or record.task_id != task_id
        or record.actor_ref != actor_ref
        or record.capability_ref != tool_name
        or record.idempotency_key != idempotency_key
    ):
        raise ValueError("Mismatched project action")
    return record


def checkpoint_effect_record(
    checkpoint: ProjectCheckpoint, effect_id: str
) -> ProjectEffectRecord | None:
    raw_effects = checkpoint.payload.get(_PROJECT_EFFECTS_PAYLOAD_KEY)
    if not isinstance(raw_effects, Mapping):
        return None
    raw_effect = raw_effects.get(effect_id)
    if not isinstance(raw_effect, Mapping):
        return None
    return ProjectEffectRecord.model_validate(raw_effect)


def load_project_effect_receipt(
    task_manager: TaskManager,
    *,
    task_id: str,
    effect_id: str,
) -> dict[str, Any] | None:
    checkpoint = load_latest_project_checkpoint(task_manager, task_id=task_id)
    if checkpoint is None:
        raise KeyError(f"project checkpoint not found: {task_id}")
    return checkpoint_effect_receipt(checkpoint, effect_id)


def checkpoint_effect_receipt(
    checkpoint: ProjectCheckpoint, effect_id: str
) -> dict[str, Any] | None:
    raw_receipts = checkpoint.payload.get(_PROJECT_EFFECT_RECEIPTS_PAYLOAD_KEY)
    if not isinstance(raw_receipts, Mapping):
        return None
    raw_receipt = raw_receipts.get(effect_id)
    return dict(raw_receipt) if isinstance(raw_receipt, Mapping) else None


@dataclass(frozen=True)
class GitRemoteProjectAction:
    tool_name: str
    repository: str
    remote: str
    source_ref: str
    ref: str
    expected_oid: str
    previous_oid: str | None
    expected_target_oid: str | None = None

    @property
    def scope(self) -> str:
        fields = (
            f"repository={self.repository};remote={self.remote};"
            f"source_ref={self.source_ref};ref={self.ref};"
            f"expected_oid={self.expected_oid}"
        )
        if self.expected_target_oid:
            fields += f";expected_target_oid={self.expected_target_oid}"
        return fields

    @property
    def precondition_refs(self) -> tuple[str, ...]:
        refs = (
            f"git:repository:{self.repository}",
            f"git:local:{self.source_ref}@{self.expected_oid}",
            f"git:remote:{self.remote}:{self.ref}@{self.previous_oid or 'absent'}",
        )
        if self.expected_target_oid:
            return (*refs, f"git:target:{self.ref}@{self.expected_target_oid}")
        return refs

    @property
    def result_ref(self) -> str:
        return f"git:remote:{self.remote}:{self.ref}@{self.expected_oid}"

    def matches_readback(
        self, observed_oid: str | None, observed_target_oid: str | None
    ) -> bool:
        return observed_oid == self.expected_oid and (
            not self.expected_target_oid
            or observed_target_oid == self.expected_target_oid
        )


def valid_git_oid(value: object, *, length: int | None = None) -> bool:
    return (
        isinstance(value, str)
        and (len(value) == length if length is not None else len(value) in (40, 64))
        and re.fullmatch(r"[0-9a-f]+", value) is not None
        and bool(value.strip("0"))
    )


def confirmed_git_action(
    effect: ProjectEffectRecord, receipt: Mapping[str, Any]
) -> GitRemoteProjectAction | None:
    if (
        effect.status != ProjectEffectStatus.SUCCEEDED
        or effect.rollback_ref is not None
    ):
        return None
    if (
        receipt.get("tool_name") != effect.capability_ref
        or "previous_remote_oid" not in receipt
    ):
        return None
    for key in ("repository", "remote", "source_ref", "ref"):
        if not isinstance(receipt.get(key), str) or not receipt[key].strip():
            return None
    if not valid_git_oid(receipt.get("expected_oid")):
        return None
    length = len(receipt["expected_oid"])
    previous = receipt["previous_remote_oid"]
    if previous is not None and not valid_git_oid(previous, length=length):
        return None
    target = receipt.get("expected_target_oid")
    if effect.capability_ref == MODEL_GIT_TAG:
        if (
            not valid_git_oid(target, length=length)
            or receipt["source_ref"] != receipt["ref"]
            or not receipt["ref"].startswith("refs/tags/")
        ):
            return None
    elif target is not None or receipt.get("remote_target_oid") is not None:
        return None
    action = GitRemoteProjectAction(
        tool_name=effect.capability_ref,
        repository=receipt["repository"],
        remote=receipt["remote"],
        source_ref=receipt["source_ref"],
        ref=receipt["ref"],
        expected_oid=receipt["expected_oid"],
        previous_oid=previous,
        expected_target_oid=target,
    )
    if (
        action.scope != effect.idempotency_key
        or action.precondition_refs != effect.precondition_refs
        or action.result_ref != effect.result_ref
        or not action.matches_readback(
            receipt.get("remote_oid"), receipt.get("remote_target_oid")
        )
    ):
        return None
    return action


def checkpoint_effect_confirmed(
    checkpoint: ProjectCheckpoint,
    effect: ProjectEffectRecord,
    receipt: Mapping[str, Any],
) -> bool:
    if effect.status != ProjectEffectStatus.SUCCEEDED:
        return False
    if effect.capability_ref not in (MODEL_GIT_PUSH, MODEL_GIT_TAG):
        return github_effect_confirmed(effect, receipt)
    action = confirmed_git_action(effect, receipt)
    workspace = checkpoint.project_run.workspace_ref or ""
    return (
        action is not None
        and workspace.partition("#")[0] == f"local:{action.repository}"
    )


def project_effect_checkpoint_payload(
    checkpoint: ProjectCheckpoint,
) -> dict[str, object]:
    return {
        key: checkpoint.payload[key]
        for key in (
            _PROJECT_EFFECTS_PAYLOAD_KEY,
            _PROJECT_EFFECT_RECEIPTS_PAYLOAD_KEY,
        )
        if key in checkpoint.payload
    }


def carry_project_effects(
    previous: Mapping[str, Any], successor: Mapping[str, Any]
) -> dict[str, Any]:
    prior = ProjectCheckpoint.model_validate(previous)
    following = ProjectCheckpoint.model_validate(successor)
    old, new = prior.project_run, following.project_run
    if (old.task_id, old.project_run_id) != (new.task_id, new.project_run_id):
        raise StaleProjectCycleClaim("project run changed")
    for key in new.effect_refs:
        proposed = checkpoint_effect_record(following, key)
        saved = checkpoint_effect_record(prior, key)
        if (
            proposed
            and saved
            and (
                proposed.task_id != saved.task_id
                or proposed.actor_ref != saved.actor_ref
                or proposed.capability_ref != saved.capability_ref
                or proposed.idempotency_key != saved.idempotency_key
                or proposed.precondition_refs != saved.precondition_refs
            )
        ):
            raise StaleProjectCycleClaim("project effect binding changed")
    new.effect_refs = tuple(dict.fromkeys((*old.effect_refs, *new.effect_refs)))
    for name, entries in project_effect_checkpoint_payload(prior).items():
        proposed_entries = following.payload.get(name, {})
        if not isinstance(entries, Mapping) or not isinstance(
            proposed_entries, Mapping
        ):
            raise StaleProjectCycleClaim("invalid project effect index")
        following.payload[name] = {**proposed_entries, **entries}
    return following.model_dump(mode="json")


def save_project_effect_record(
    task_manager: TaskManager,
    effect: ProjectEffectRecord,
    *,
    checkpoint: ProjectCheckpoint | None = None,
    permission: ProjectPermissionCheckResult | None = None,
    preflight: ProjectPolicyState | None = None,
    started: ProjectEffectRecord | None = None,
    receipt: Mapping[str, Any] | None = None,
) -> ProjectEffectRecord:
    task_id = effect.task_id
    key = effect.effect_id
    if checkpoint is None:
        checkpoint = load_latest_project_checkpoint(task_manager, task_id=task_id)
        if checkpoint is None:
            raise KeyError(f"project checkpoint not found: {task_id}")

    repo = task_manager.lifecycle_repository
    claim = current_project_cycle_claim()
    admitted = started._admitted_grant if started else None
    if started:
        started._admitted_grant = None
    reservation = None
    with repo.edit_project_effect(task_id, checkpoint.checkpoint_id, claim) as (
        task,
        state,
    ):
        current = ProjectCheckpoint.model_validate(state)
        run = current.project_run
        if (
            current.checkpoint_id != checkpoint.checkpoint_id
            or run.task_id != task_id
            or run.project_run_id != checkpoint.project_run.project_run_id
            or run.project_run_id != task.metadata.get("project_run_id")
        ):
            raise StaleProjectCycleClaim("project run changed")

        if claim:
            session_id = task.metadata.get("parent_session_id") or task.metadata.get(
                "session_id"
            )
            if (
                not session_id
                or session_id != run.session_id
                or run.session_id != checkpoint.project_run.session_id
                or effect.actor_ref != f"agent:{task.agent_id}"
            ):
                raise StaleProjectCycleClaim("project session changed")

        saved = checkpoint_effect_record(current, key)
        prior = started or checkpoint_effect_record(checkpoint, key)
        expected_receipt = (
            None if started else checkpoint_effect_receipt(checkpoint, key)
        )
        if (
            saved != prior
            or (saved is not None and "status" not in saved.model_fields_set)
            or (key in run.effect_refs) != (prior is not None)
            or checkpoint_effect_receipt(current, key) != expected_receipt
        ):
            raise StaleProjectCycleClaim("project effect changed")
        if permission is not None:
            if (
                task.state != TaskLifecycleState.ACTIVE
                and not (claim and task.state == TaskLifecycleState.PAUSED)
            ) or (task.agent_id and effect.actor_ref != f"agent:{task.agent_id}"):
                raise StaleProjectCycleClaim("project task cannot start a write")
            if prior and prior.status != ProjectEffectStatus.FAILED:
                raise StaleProjectCycleClaim("project action already admitted")
            reservation = debit_project_permission(task, permission, preflight)
        else:
            policy = policy_from_metadata(task.metadata)
            if started:
                if not policy or not any(
                    grant.covers_use(admitted) for grant in policy.grants
                ):
                    raise StaleProjectCycleClaim("project approval changed")
            elif project_tool_denied(policy, effect.capability_ref):
                raise StaleProjectCycleClaim("project action denied")

        payload = state["payload"]
        payload.setdefault(_PROJECT_EFFECTS_PAYLOAD_KEY, {})[key] = effect.model_dump(
            mode="json"
        )
        if receipt is not None:
            payload.setdefault(_PROJECT_EFFECT_RECEIPTS_PAYLOAD_KEY, {})[key] = dict(
                receipt
            )
        if key not in run.effect_refs:
            state["project_run"]["effect_refs"] = [*run.effect_refs, key]
    effect._admitted_grant = reservation
    return effect


__all__ = [
    "GitRemoteProjectAction",
    "ProjectEffectRecord",
    "ProjectEffectReplayDecision",
    "ProjectEffectReplayResult",
    "ProjectEffectStatus",
    "checkpoint_effect_confirmed",
    "checkpoint_effect_receipt",
    "checkpoint_effect_record",
    "checkpoint_replay_record",
    "evaluate_project_effect_replay",
    "confirmed_git_action",
    "load_project_effect_receipt",
    "load_project_effect_record",
    "project_effect_checkpoint_payload",
    "save_project_effect_record",
    "valid_git_oid",
]
