from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from openminion.modules.task.autonomy import AutonomyRunStatus
from openminion.modules.task.runtime.lifecycle import (
    ProjectCycleClaim,
    TaskLifecycleRecord,
    TaskLifecycleState,
)

from openminion.tools.github.interfaces import TOOL_GITHUB_OPEN_PR

from .effects import (
    ProjectEffectStatus,
    checkpoint_effect_confirmed,
    checkpoint_effect_receipt,
    checkpoint_effect_record,
)
from .github import open_pr_display_id, open_pr_receipt_scope
from .models import ProjectCheckpoint, ProjectRun


UNCERTAIN_EFFECT_HINT = "Verify uncertain effects; do not repeat them."


class ProjectOperatorWorkState(StrEnum):
    RUNNING = "running"
    WAITING = "waiting"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class ProjectOperatorResumeAction(StrEnum):
    CONTINUE = "continue"
    APPROVE = "approve"
    ANSWER_INPUT = "answer-input-request"
    INSPECT_BLOCKER = "inspect-blocker"
    NONE = "none"


class ProjectOperatorInboxItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    state: ProjectOperatorWorkState
    project_run_id: str | None = None
    autonomy_run_id: str | None = None
    goal_id: str | None = None
    phase: str | None = None
    current_step_ref: str | None = None
    last_checkpoint_id: str | None = None
    blocker: str | None = None
    resume_action: ProjectOperatorResumeAction
    resume_hint: str | None = None
    artifact_refs: tuple[str, ...] = ()
    current_milestone: str | None = None
    committed_cycle_count: int = Field(default=0, ge=0)
    remaining_cycle_count: int = Field(default=0, ge=0)
    progress_refs: tuple[str, ...] = ()
    verifier_refs: tuple[str, ...] = ()
    effect_refs: tuple[str, ...] = ()
    completed_effect_refs: tuple[str, ...] = ()
    uncertain_effect_refs: tuple[str, ...] = ()
    next_wake_job_id: str | None = None
    claim_owner_id: str | None = None
    claim_fence_token: int | None = Field(default=None, ge=1)
    claim_expires_at: str | None = None

    @model_validator(mode="after")
    def _waiting_and_blocked_need_resume_hint(self) -> "ProjectOperatorInboxItem":
        if self.state in {
            ProjectOperatorWorkState.WAITING,
            ProjectOperatorWorkState.BLOCKED,
        } and not (self.resume_hint or self.blocker):
            raise ValueError("waiting or blocked work requires resume_hint or blocker")
        return self


def inspect_project_checkpoint(
    checkpoint: ProjectCheckpoint,
    record: TaskLifecycleRecord,
) -> tuple[ProjectRun, tuple[str, ...], tuple[str, ...]]:
    run = checkpoint.project_run
    session_id = record.metadata.get("parent_session_id") or record.metadata.get(
        "session_id"
    )
    if run.task_id != record.task_id or (session_id and run.session_id != session_id):
        raise ValueError("Project checkpoint belongs to another task or session.")
    project_id = record.metadata.get("project_run_id")
    autonomy_id = record.metadata.get("autonomy_run_id")
    if (project_id and project_id != run.project_run_id) or (
        autonomy_id and autonomy_id != run.autonomy_run_id
    ):
        raise ValueError("Project checkpoint belongs to another run.")

    display_refs = []
    completed = []
    uncertain = []
    for ref in run.effect_refs:
        try:
            effect = checkpoint_effect_record(checkpoint, ref)
        except ValidationError:
            effect = None
        if effect is not None and (
            effect.task_id != run.task_id or effect.effect_id != ref
        ):
            effect = None
        receipt = checkpoint_effect_receipt(checkpoint, ref)
        scope = None
        confirmed = False
        if effect is not None and receipt is not None:
            confirmed = checkpoint_effect_confirmed(checkpoint, effect, receipt)
            if confirmed and effect.capability_ref == TOOL_GITHUB_OPEN_PR:
                scope = (
                    effect.idempotency_key
                    if receipt.get("draft")
                    else open_pr_receipt_scope(receipt)
                )
        display = open_pr_display_id(ref, scope)
        display_refs.append(display)
        if confirmed:
            completed.append(display)
        elif effect is None or effect.status not in (
            ProjectEffectStatus.FAILED,
            ProjectEffectStatus.ROLLED_BACK,
        ):
            uncertain.append(display)
    projected = run.model_copy(update={"effect_refs": tuple(display_refs)})
    return projected, tuple(completed), tuple(uncertain)


def build_project_operator_inbox_item(
    project_run: ProjectRun,
    *,
    task_record: TaskLifecycleRecord | None = None,
    current_step_ref: str | None = None,
    next_resume_action: str | None = None,
    artifact_refs: tuple[str, ...] = (),
    completed_effect_refs: tuple[str, ...] = (),
    uncertain_effect_refs: tuple[str, ...] = (),
    claim: ProjectCycleClaim | None = None,
) -> ProjectOperatorInboxItem:
    state = _operator_state(project_run.status, task_record)
    action = _resume_action(project_run.status)
    if state in {
        ProjectOperatorWorkState.CANCELLED,
        ProjectOperatorWorkState.COMPLETED,
        ProjectOperatorWorkState.FAILED,
    }:
        action = ProjectOperatorResumeAction.NONE
    elif uncertain_effect_refs:
        action = ProjectOperatorResumeAction.INSPECT_BLOCKER
        next_resume_action = UNCERTAIN_EFFECT_HINT
    return ProjectOperatorInboxItem(
        task_id=project_run.task_id,
        state=state,
        project_run_id=project_run.project_run_id,
        autonomy_run_id=project_run.autonomy_run_id,
        goal_id=project_run.goal_id,
        phase=project_run.phase.value,
        current_step_ref=current_step_ref,
        last_checkpoint_id=project_run.last_checkpoint_id,
        blocker=project_run.blocked_reason,
        resume_action=action,
        resume_hint=_resume_hint(
            task_record=task_record,
            next_resume_action=next_resume_action,
            blocked_reason=project_run.blocked_reason,
        ),
        artifact_refs=artifact_refs,
        current_milestone=project_run.current_milestone,
        committed_cycle_count=project_run.committed_cycle_count,
        remaining_cycle_count=max(
            0,
            project_run.cycle_limit - project_run.committed_cycle_count,
        ),
        progress_refs=project_run.progress_refs,
        verifier_refs=project_run.verifier_refs,
        effect_refs=project_run.effect_refs,
        completed_effect_refs=completed_effect_refs,
        uncertain_effect_refs=uncertain_effect_refs,
        next_wake_job_id=project_run.next_wake_job_id,
        claim_owner_id=claim.owner_id if claim is not None else None,
        claim_fence_token=claim.fence_token if claim is not None else None,
        claim_expires_at=claim.expires_at if claim is not None else None,
    )


def _operator_state(
    status: AutonomyRunStatus,
    task_record: TaskLifecycleRecord | None,
) -> ProjectOperatorWorkState:
    if task_record is not None:
        if task_record.state == TaskLifecycleState.CANCELLED:
            return ProjectOperatorWorkState.CANCELLED
        if task_record.state == TaskLifecycleState.FAILED:
            return ProjectOperatorWorkState.FAILED
        if task_record.state == TaskLifecycleState.DONE:
            return ProjectOperatorWorkState.COMPLETED
        if task_record.state == TaskLifecycleState.PAUSED:
            return ProjectOperatorWorkState.WAITING

    if status in {
        AutonomyRunStatus.WAITING_FOR_APPROVAL,
        AutonomyRunStatus.WAITING_FOR_INPUT,
    }:
        return ProjectOperatorWorkState.WAITING
    if status == AutonomyRunStatus.BLOCKED:
        return ProjectOperatorWorkState.BLOCKED
    if status == AutonomyRunStatus.COMPLETED:
        return ProjectOperatorWorkState.COMPLETED
    if status == AutonomyRunStatus.CANCELLED:
        return ProjectOperatorWorkState.CANCELLED
    if status == AutonomyRunStatus.FAILED:
        return ProjectOperatorWorkState.FAILED
    return ProjectOperatorWorkState.RUNNING


def _resume_action(status: AutonomyRunStatus) -> ProjectOperatorResumeAction:
    if status == AutonomyRunStatus.WAITING_FOR_APPROVAL:
        return ProjectOperatorResumeAction.APPROVE
    if status == AutonomyRunStatus.WAITING_FOR_INPUT:
        return ProjectOperatorResumeAction.ANSWER_INPUT
    if status == AutonomyRunStatus.BLOCKED:
        return ProjectOperatorResumeAction.INSPECT_BLOCKER
    if status in {AutonomyRunStatus.QUEUED, AutonomyRunStatus.RUNNING}:
        return ProjectOperatorResumeAction.CONTINUE
    return ProjectOperatorResumeAction.NONE


def _resume_hint(
    *,
    task_record: TaskLifecycleRecord | None,
    next_resume_action: str | None,
    blocked_reason: str | None,
) -> str | None:
    explicit = (next_resume_action or "").strip()
    if explicit:
        return explicit
    blocker = (blocked_reason or "").strip()
    if blocker:
        return blocker
    if task_record is not None and task_record.state == TaskLifecycleState.PAUSED:
        return "resume project task"
    return None


__all__ = [
    "UNCERTAIN_EFFECT_HINT",
    "ProjectOperatorInboxItem",
    "ProjectOperatorResumeAction",
    "ProjectOperatorWorkState",
    "build_project_operator_inbox_item",
    "inspect_project_checkpoint",
]
