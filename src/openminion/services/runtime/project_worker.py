"""Run bounded project cycles through existing task and verification owners."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from openminion.base.logging import format_structured_event, get_logger
from openminion.modules.brain import LongRunningGoalRuntime
from openminion.modules.brain.execution.worktree_children import project_child_scope
from openminion.modules.brain.loop.strategies.coding.contracts import (
    select_project_allowed_tools,
)
from openminion.modules.config import resolve_module_data_root, resolve_module_home_root
from openminion.modules.task import (
    AutonomyRun,
    AutonomyRunPhase,
    AutonomyRunStatus,
    AutonomyRunStore,
    ProjectCycleDecision,
    ProjectCheckpoint,
    ProjectRun,
    ProjectVerificationState,
    TaskLifecycleRecord,
    TaskLifecycleRepository,
    TaskLifecycleState,
    TaskManager,
    TestEvidence,
    build_local_workspace_ref,
    load_latest_project_checkpoint,
)
from openminion.modules.task.autonomy import now_ms
from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH
from openminion.modules.task.scheduling import CronError
from openminion.modules.task.project import (
    AutonomyLoopConditionKind,
    ProjectCycleClaim,
    ProjectCycleClaimUnavailable,
    StaleProjectCycleClaim,
    ProjectTurnRequest,
    ProjectTurnResult,
    commit_project_run_checkpoint,
    evaluate_project_turn_verification,
    project_condition_from_metadata,
    project_checkpoint_guidance,
    project_cycle_checkpoint_payload,
    project_cycle_prompt,
    project_metadata_refs,
    project_runtime_payload,
    project_turn_from_payload,
    project_turn_inbound_metadata,
    project_workspace,
    run_project_verification_commands,
    write_project_terminal_proof,
)
from openminion.modules.task.project.budget import evaluate_continuation_budget
from openminion.modules.task.project.budget import project_cycle_claim_ttl_seconds
from openminion.modules.task.project import (
    checkpoints as project_cp,
    effects as project_effects,
)
from openminion.modules.task.project.verification import project_verification_refs
from openminion.modules.task.project import policy as project_policy
from openminion.modules.task.project import progress as project_progress
from openminion.modules.task.project.models import (
    ProjectBudgetCheckResult,
    SecurityRepairContext,
)
from openminion.modules.task.project.verification import (
    check_security_repair_baseline,
    check_security_repair_files,
    ProjectVerificationClosure,
    project_verification_scope,
)
from openminion.services.runtime.routine_context import ToolRegistryPreTurnContext
from openminion.tools.github.interfaces import TOOL_GITHUB_FETCH_CHECKS

_LOGGER = get_logger("project_worker")


@dataclass(frozen=True)
class ProjectWorkerResult:
    run: AutonomyRun
    project_run: ProjectRun
    decision: ProjectCycleDecision
    verification: tuple[TestEvidence, ...]
    reconciled_only: bool = False
    check_events: tuple[dict[str, object], ...] = ()


def build_cron_project_worker(
    *,
    runtime: Any,
    cron_store: Any,
    run_id: str,
    payload: Mapping[str, object],
    execute: Callable[[dict[str, object]], Mapping[str, object]],
    owner_id: str,
) -> tuple[ProjectWorker, TaskManager]:
    autonomy_store = AutonomyRunStore()
    autonomy_run = autonomy_store.require(run_id)
    runtime_env = getattr(runtime.config.runtime, "env", None)
    raw_home_root = str(getattr(runtime, "home_root", "") or "").strip()
    home_root = resolve_module_home_root(
        Path(raw_home_root) if raw_home_root else None,
        runtime_env,
        fallback_to_cwd=True,
    )
    data_root = resolve_module_data_root(home_root=home_root, env=runtime_env)
    assert data_root is not None
    task_manager = TaskManager(
        cron_repository=cron_store,
        lifecycle_repository=TaskLifecycleRepository(
            db_path=(data_root / DEFAULT_INTEGRATED_SQLITE_SUBPATH).resolve()
        ),
    )
    workspace = project_workspace(autonomy_run.workspace_ref)
    project_payload = project_runtime_payload(
        payload,
        permission_profile_id=autonomy_run.permission_profile_id,
        workspace=workspace,
        turn_timeout_seconds=autonomy_run.execution_selectors.turn_timeout_seconds,
    )
    check_context = ToolRegistryPreTurnContext(
        registry=runtime.tools,
        routine_id=autonomy_run.run_id,
        session_id=autonomy_run.session_id,
        agent_id=autonomy_run.execution_selectors.agent_id,
    )

    def fetch_checks(args: Mapping[str, object]) -> Mapping[str, object]:
        result = check_context.invoke_tool(name=TOOL_GITHUB_FETCH_CHECKS, args=args)
        data: Mapping[str, object] = project_progress.repository_check_data(result)
        return data

    worker = ProjectWorker(
        task_manager=task_manager,
        storage_path=runtime.storage_path,
        autonomy_store=autonomy_store,
        turn=lambda request: project_turn_from_payload(
            request,
            payload=project_payload,
            execute=execute,
        ),
        verify=lambda: run_project_verification_commands(
            autonomy_run.execution_selectors.verification_commands,
            workspace=workspace,
            timeout_seconds=autonomy_run.execution_selectors.verification_timeout_seconds,
        ),
        claim_ttl_seconds=project_cycle_claim_ttl_seconds(autonomy_run),
        owner_id=owner_id,
        fetch_checks=fetch_checks,
    )
    return worker, task_manager


@dataclass(frozen=True)
class _CycleEvaluation:
    cycle_id: str
    turn: ProjectTurnResult
    verification: tuple[TestEvidence, ...]
    closure: ProjectVerificationClosure
    next_milestone: str | None
    decision: ProjectCycleDecision
    status: AutonomyRunStatus
    phase: AutonomyRunPhase
    verification_state: ProjectVerificationState
    replan_count: int
    reason: str
    cycle_limit: int


def _merge_refs(existing: tuple[str, ...], added: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(existing + added))


class ProjectWorker:
    def __init__(
        self,
        *,
        task_manager: TaskManager,
        autonomy_store: AutonomyRunStore,
        turn: Callable[[ProjectTurnRequest], ProjectTurnResult],
        verify: Callable[[], tuple[TestEvidence, ...]],
        storage_path: Path | None = None,
        claim_ttl_seconds: int = 120,
        owner_id: str | None = None,
        fetch_checks: Callable[[Mapping[str, object]], Mapping[str, object]]
        | None = None,
    ) -> None:
        self._task_manager = task_manager
        self._storage_path = storage_path
        self._autonomy_store = autonomy_store
        self._turn = turn
        self._verify = verify
        self._claim_ttl_seconds = max(1, int(claim_ttl_seconds))
        self._owner_id = owner_id or f"project-worker-{uuid4().hex}"
        self._fetch_checks = fetch_checks

    def run(
        self,
        run_id: str,
        *,
        max_cycles: int,
        triggering_cron_job_id: str | None = None,
    ) -> ProjectWorkerResult:
        if max_cycles < 1:
            raise ValueError("max_cycles must be greater than zero")
        result: ProjectWorkerResult
        for _ in range(max_cycles):
            result = self.run_cycle(
                run_id,
                triggering_cron_job_id=triggering_cron_job_id,
            )
            if result.decision != ProjectCycleDecision.CONTINUE:
                return result
            triggering_cron_job_id = None
        return result

    def run_cycle(
        self,
        run_id: str,
        *,
        triggering_cron_job_id: str | None = None,
    ) -> ProjectWorkerResult:
        run, checkpoint, task = self._load_cycle(run_id)
        if (
            task.state != TaskLifecycleState.CANCELLED
            or checkpoint.project_run.status == AutonomyRunStatus.CANCELLED
        ):
            terminal = self._terminal_checkpoint_result(run, checkpoint)
            if terminal is not None:
                return terminal
        inactive = self._inactive_task_result(
            run, checkpoint, task, triggering_cron_job_id=triggering_cron_job_id
        )
        if inactive is not None:
            return inactive
        run = project_progress.reconcile_run_projection(
            run, checkpoint.project_run, autonomy_store=self._autonomy_store
        )
        reconciled = self._reconciled_cron_cycle(
            run, checkpoint, triggering_cron_job_id=triggering_cron_job_id
        )
        if reconciled is not None:
            return reconciled
        try:
            return self._run_active_cycle(run, checkpoint, task, triggering_cron_job_id)
        except StaleProjectCycleClaim:
            run, latest, task = self._load_cycle(run_id)
            if latest.checkpoint_id != checkpoint.checkpoint_id:
                raise
            # A cancelled check settles under its own claim after the prior release.
            stopped = self._inactive_task_result(
                run, latest, task, triggering_cron_job_id=triggering_cron_job_id
            )
            if stopped is None:
                raise
            return stopped

    def _run_active_cycle(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        task: TaskLifecycleRecord,
        triggering_cron_job_id: str | None,
    ) -> ProjectWorkerResult:
        if run.execution_selectors.verification_domain not in {"coding", "research"}:
            blocked = project_progress.block_unconfigured_project_domain(
                task_manager=self._task_manager,
                autonomy_store=self._autonomy_store,
                run=run,
                project_run=checkpoint.project_run,
            )
            return ProjectWorkerResult(
                run=blocked,
                project_run=checkpoint.project_run,
                decision=ProjectCycleDecision.BLOCKED,
                verification=(),
            )
        checkpoint, check_event, waiting = project_progress.observe_repository_checks(
            run,
            checkpoint,
            self._fetch_checks,
            task_manager=self._task_manager,
            autonomy_store=self._autonomy_store,
            owner_id=self._owner_id,
            claim_ttl_seconds=self._claim_ttl_seconds,
            triggering_cron_job_id=triggering_cron_job_id,
            task_state=task.state,
        )
        if check_event is not None:
            if check_event["overall_result"] == "expired":
                return self._terminal_repository_check_result(
                    run,
                    checkpoint,
                    outcome="expired",
                    triggering_cron_job_id=triggering_cron_job_id,
                )
            if waiting is not None:
                updated_run, committed = waiting
                return ProjectWorkerResult(
                    run=updated_run,
                    project_run=committed.project_run,
                    decision=ProjectCycleDecision.CONTINUE,
                    verification=(),
                    check_events=(check_event,),
                )
        metrics = project_cp.repository_lifecycle_metrics(checkpoint)
        budget = evaluate_continuation_budget(
            run.continuation_policy,
            metadata=task.metadata,
            iterations=metrics["cycle_count"],
            wall_clock_ms=max(0, now_ms() - run.created_at_ms),
            tool_calls=metrics["tool_call_count"],
        )
        if not budget.allowed or 0 in budget.remaining.values():
            return self._budget_blocked(run, checkpoint.project_run)
        return self._run_claimed_cycle(
            run=run,
            checkpoint=checkpoint,
            task_id=task.task_id,
            check_event=check_event,
            budget=budget,
            triggering_cron_job_id=triggering_cron_job_id,
        )

    def _run_claimed_cycle(
        self,
        *,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        task_id: str,
        check_event: dict[str, object] | None,
        budget: ProjectBudgetCheckResult,
        triggering_cron_job_id: str | None,
    ) -> ProjectWorkerResult:
        repository = self._task_manager.lifecycle_repository
        claim = repository.acquire_project_cycle_claim(
            task_id=task_id,
            owner_id=self._owner_id,
            expected_checkpoint_id=checkpoint.checkpoint_id,
            ttl_seconds=self._claim_ttl_seconds,
        )
        try:
            current_task = self._task_manager.get_task(task_id)
            if current_task is None:
                raise KeyError(f"task not found: {task_id}")
            if current_task.state != TaskLifecycleState.ACTIVE:
                raise StaleProjectCycleClaim("Project is no longer active")
            if checkpoint.payload.get("security_repair") is not None:
                repair = SecurityRepairContext.model_validate(
                    checkpoint.payload["security_repair"]
                )
                check_security_repair_baseline(checkpoint)
                check_security_repair_files(
                    repair, project_workspace(run.workspace_ref)
                )
            guidance, revision = project_checkpoint_guidance(
                current_task.metadata, checkpoint
            )
            evaluation = self._evaluate_cycle(
                run,
                checkpoint,
                claim=claim,
                operator_guidance=guidance,
                cycle_number=checkpoint.project_run.committed_cycle_count + 1,
                project_tool_calls_remaining=budget.remaining.get("tool_calls"),
                cycle_limit=budget.limits["iterations"],
            )
            committed, evaluation, next_event = self._commit_cycle(
                run=run,
                observed_checkpoint=checkpoint if check_event is not None else None,
                task=current_task,
                claim=claim,
                evaluation=evaluation,
                guidance_revision=revision,
                triggering_cron_job_id=triggering_cron_job_id,
                check_event=check_event,
            )
        except (StaleProjectCycleClaim, ProjectCycleClaimUnavailable):
            raise
        except (CronError, OSError, RuntimeError, ValueError) as exc:
            try:
                self._check_cycle(claim)
                project_progress.record_project_cycle_interruption_if_current(
                    task_manager=self._task_manager,
                    autonomy_store=self._autonomy_store,
                    run=run,
                    checkpoint=checkpoint,
                    claim=claim,
                    error=exc,
                    triggering_cron_job_id=triggering_cron_job_id,
                )
            except StaleProjectCycleClaim as stale:
                current = self._task_manager.get_task(claim.task_id)
                if (
                    current is not None
                    and current.state == TaskLifecycleState.CANCELLED
                ):
                    raise
                raise exc from stale
            raise
        else:
            return self._finalize_cycle(
                run,
                evaluation,
                committed=committed,
                check_events=tuple(
                    event for event in (check_event, next_event) if event is not None
                ),
            )
        finally:
            with suppress(StaleProjectCycleClaim):
                repository.release_project_cycle_claim(claim)

    def _check_cycle(
        self, claim: ProjectCycleClaim, *, starting: bool = False
    ) -> ProjectCheckpoint:
        task = self._task_manager.get_task(claim.task_id)
        latest = load_latest_project_checkpoint(
            self._task_manager, task_id=claim.task_id
        )
        current = self._task_manager.lifecycle_repository.get_project_cycle_claim(
            claim.task_id
        )
        if (
            task is None
            or task.state not in {TaskLifecycleState.ACTIVE, TaskLifecycleState.PAUSED}
            or latest is None
            or latest.checkpoint_id != claim.expected_checkpoint_id
            or not claim.matches_live(current)
        ):
            raise StaleProjectCycleClaim("Project cycle is no longer current")
        if starting and task.state == TaskLifecycleState.PAUSED:
            raise StaleProjectCycleClaim("Project is paused")
        return latest

    def _commit_cycle(
        self,
        *,
        run: AutonomyRun,
        observed_checkpoint: ProjectCheckpoint | None,
        task: TaskLifecycleRecord,
        claim: ProjectCycleClaim,
        evaluation: _CycleEvaluation,
        guidance_revision: int,
        triggering_cron_job_id: str | None,
        check_event: dict[str, object] | None,
    ) -> tuple[ProjectCheckpoint, _CycleEvaluation, dict[str, object] | None]:
        checkpoint = self._check_cycle(claim)
        checkpoint, next_check_event = project_progress.begin_next_repository_check(
            checkpoint,
            observed_checkpoint=observed_checkpoint,
            enabled=self._fetch_checks is not None,
        )
        if next_check_event is not None:
            evaluation = replace(
                evaluation,
                decision=ProjectCycleDecision.CONTINUE,
                status=AutonomyRunStatus.RUNNING,
                phase=AutonomyRunPhase.VALIDATE,
                verification_state=ProjectVerificationState.IN_PROGRESS,
                reason="waiting_for_checks",
            )
        elif check_event is not None and check_event["overall_result"] == "failure":
            evaluation = replace(
                evaluation,
                decision=ProjectCycleDecision.BLOCKED,
                status=AutonomyRunStatus.BLOCKED,
                phase=AutonomyRunPhase.RECOVER,
                verification_state=ProjectVerificationState.BLOCKED,
                reason="repository_checks_failed",
            )
        updated_project = self._updated_project_run(
            run,
            checkpoint,
            task,
            evaluation,
            triggering_cron_job_id=triggering_cron_job_id,
        )
        plan_payload = project_cp.plan_checkpoint_payload(checkpoint, evaluation.turn)
        committed = commit_project_run_checkpoint(
            self._task_manager,
            updated_project,
            claim=claim,
            checkpoint_id=evaluation.cycle_id,
            triggering_cron_job_id=triggering_cron_job_id,
            next_wake_job_id=updated_project.next_wake_job_id,
            payload=project_cycle_checkpoint_payload(
                checkpoint,
                evaluation.turn,
                effect_payload=project_effects.project_effect_checkpoint_payload(
                    checkpoint
                ),
                plan_payload=plan_payload,
                repository_payload=project_cp.advance_repository_lifecycle_payload(
                    checkpoint,
                    updated_project,
                    turn=evaluation.turn,
                    verification_count=len(evaluation.verification),
                    next_action=evaluation.decision.value,
                ),
                decision=evaluation.decision,
                verification=evaluation.verification,
                verification_closure=evaluation.closure.model_dump(mode="json"),
                decision_reason=evaluation.reason,
                replan_count=evaluation.replan_count,
                waiting_for_checks=next_check_event is not None,
                operator_guidance_consumed_revision=guidance_revision,
            ),
        )
        return committed, evaluation, next_check_event

    def _terminal_repository_check_result(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        *,
        outcome: str,
        triggering_cron_job_id: str | None,
    ) -> ProjectWorkerResult:
        updated_run, committed = project_progress.finish_repository_check(
            run,
            checkpoint,
            task_manager=self._task_manager,
            autonomy_store=self._autonomy_store,
            owner_id=self._owner_id,
            claim_ttl_seconds=self._claim_ttl_seconds,
            triggering_cron_job_id=triggering_cron_job_id,
            outcome=outcome,
        )
        return ProjectWorkerResult(
            run=updated_run,
            project_run=committed.project_run,
            decision=project_progress.checkpoint_decision(committed.payload),
            verification=(),
            check_events=(project_cp.repository_check_event(committed),),
        )

    def _load_cycle(
        self, run_id: str
    ) -> tuple[AutonomyRun, ProjectCheckpoint, TaskLifecycleRecord]:
        run = self._autonomy_store.require(run_id)
        if not run.task_id:
            raise ValueError("autonomy run is missing task_id")
        checkpoint = load_latest_project_checkpoint(
            self._task_manager, task_id=run.task_id
        )
        if checkpoint is None:
            raise ValueError("project worker requires an initial checkpoint")
        task = self._task_manager.get_task(run.task_id)
        if task is None:
            raise KeyError(f"task not found: {run.task_id}")
        return run, checkpoint, task

    def _terminal_checkpoint_result(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
    ) -> ProjectWorkerResult | None:
        recovered = project_progress.recover_terminal_checkpoint(
            task_manager=self._task_manager,
            autonomy_store=self._autonomy_store,
            run=run,
            checkpoint=checkpoint,
            cycle_summaries=project_cp.project_cycle_summaries(
                self._task_manager, task_id=run.task_id or ""
            ),
            workspace=project_workspace(checkpoint.project_run.workspace_ref),
        )
        if recovered is None:
            return None
        terminal_run, terminal_checkpoint, decision, verification = recovered
        LongRunningGoalRuntime.complete_verified_project(
            terminal_checkpoint, self._storage_path
        )
        return ProjectWorkerResult(
            run=terminal_run,
            project_run=terminal_checkpoint.project_run,
            decision=decision,
            verification=verification,
            reconciled_only=True,
        )

    def _reconciled_cron_cycle(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        *,
        triggering_cron_job_id: str | None,
    ) -> ProjectWorkerResult | None:
        expected = checkpoint.project_run.next_wake_job_id
        if not triggering_cron_job_id:
            if not expected or project_cp.repository_check_request(checkpoint) is None:
                return None
        elif triggering_cron_job_id != checkpoint.triggering_cron_job_id and (
            not expected or triggering_cron_job_id == expected
        ):
            return None
        return ProjectWorkerResult(
            run=run,
            project_run=checkpoint.project_run,
            decision=project_progress.checkpoint_decision(checkpoint.payload),
            verification=(),
            reconciled_only=True,
        )

    def _inactive_task_result(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        task: TaskLifecycleRecord,
        *,
        triggering_cron_job_id: str | None,
    ) -> ProjectWorkerResult | None:
        if task.state == TaskLifecycleState.PAUSED:
            return ProjectWorkerResult(
                run=run,
                project_run=checkpoint.project_run,
                decision=ProjectCycleDecision.NEEDS_INPUT,
                verification=(),
            )
        terminal_status = {
            TaskLifecycleState.CANCELLED: AutonomyRunStatus.CANCELLED,
            TaskLifecycleState.DONE: AutonomyRunStatus.COMPLETED,
            TaskLifecycleState.FAILED: AutonomyRunStatus.FAILED,
        }.get(task.state)
        if terminal_status is None:
            return None
        if (
            task.state == TaskLifecycleState.CANCELLED
            and project_cp.repository_check_request(checkpoint) is not None
        ):
            return self._terminal_repository_check_result(
                run,
                checkpoint,
                outcome="cancelled",
                triggering_cron_job_id=triggering_cron_job_id,
            )
        if run.status != terminal_status or run.phase != AutonomyRunPhase.CLOSED:
            run = run.model_copy(
                update={
                    "status": terminal_status,
                    "phase": AutonomyRunPhase.CLOSED,
                    "updated_at_ms": now_ms(),
                }
            )
            self._autonomy_store.save(run)
        return ProjectWorkerResult(
            run=run,
            project_run=checkpoint.project_run,
            decision=(
                ProjectCycleDecision.BLOCKED
                if task.state == TaskLifecycleState.FAILED
                else ProjectCycleDecision.STOP
            ),
            verification=(),
        )

    def _verify_turn(
        self,
        checkpoint: ProjectCheckpoint,
        turn_result: ProjectTurnResult,
        *,
        revision_required: bool,
    ) -> tuple[TestEvidence, ...]:
        if checkpoint.payload.get("security_repair") is not None:
            check_security_repair_files(
                SecurityRepairContext.model_validate(
                    checkpoint.payload["security_repair"]
                ),
                project_workspace(checkpoint.project_run.workspace_ref),
            )
        confirmation_pending = (
            turn_result.condition == AutonomyLoopConditionKind.WAITING
            and bool(turn_result.pending_confirmation_command_id)
        )
        return () if revision_required or confirmation_pending else self._verify()

    def _evaluate_cycle(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        *,
        claim: ProjectCycleClaim,
        operator_guidance: dict[str, object],
        cycle_number: int,
        project_tool_calls_remaining: int | None,
        cycle_limit: int,
    ) -> _CycleEvaluation:
        project_run = checkpoint.project_run
        cycle_id = f"{project_run.project_run_id}:cycle:{cycle_number}"
        milestone = project_run.current_milestone or run.goal_text
        revision_required = checkpoint.payload.get("plan_revision_required") is True
        request = ProjectTurnRequest(
            run_id=run.run_id,
            project_run_id=project_run.project_run_id,
            task_id=project_run.task_id,
            goal_id=project_run.goal_id,
            session_id=run.session_id,
            cycle_id=cycle_id,
            milestone=milestone,
            prompt=project_cycle_prompt(
                run,
                checkpoint,
                milestone,
                repository_check_observation=(
                    project_cp.repository_check_observation(checkpoint)
                ),
                operator_guidance=operator_guidance,
            ),
            act_profile=run.execution_selectors.verification_domain,
            allowed_tools=select_project_allowed_tools(
                verification_domain=run.execution_selectors.verification_domain,
                plan_revision_required=revision_required,
                project_launch_approved=project_policy.repository_project_launch_approved(
                    checkpoint
                ),
                release_approved=project_policy.repository_release_tools_approved(
                    checkpoint
                ),
            ),
            project_tool_calls_remaining=project_tool_calls_remaining,
            plan_revision_required=revision_required,
        )
        self._check_cycle(claim, starting=True)
        self._log_cycle("project.cycle.started", run, project_run, cycle_id=cycle_id)
        with project_child_scope(claim):
            turn_result = self._turn(request)
        self._check_cycle(claim)
        with project_verification_scope(lambda: self._check_cycle(claim)):
            verification = self._verify_turn(
                checkpoint, turn_result, revision_required=revision_required
            )
        closure = evaluate_project_turn_verification(run, turn_result, verification)
        raw_replan_count = checkpoint.payload.get("replan_count", 0)
        previous_replans = raw_replan_count if isinstance(raw_replan_count, int) else 0
        existing_progress_refs = {*project_run.progress_refs, *project_run.effect_refs}
        has_new_progress = any(
            ref not in existing_progress_refs
            for ref in (*turn_result.evidence_refs, *turn_result.effect_refs)
        )
        task_plan_incomplete, next_milestone = (
            project_progress.repository_task_plan_progress(checkpoint, turn_result)
        )
        if revision_required and not (
            turn_result.task_plan_revisions or turn_result.task_plan_revision
        ):
            task_plan_incomplete = True
        disposition = project_progress.cycle_disposition(
            cycle_limit,
            cycle_number=cycle_number,
            condition=turn_result.condition,
            has_error=turn_result.error is not None,
            condition_evidence_refs=turn_result.evidence_refs,
            closure_status=closure.status,
            previous_replans=previous_replans,
            has_new_progress=has_new_progress,
            verification_waived=bool(
                run.execution_selectors.verification_waiver_reason
            ),
            task_plan_incomplete=task_plan_incomplete,
        )
        decision, status, phase, verification_state, replan_count, reason = disposition
        return _CycleEvaluation(
            cycle_id=cycle_id,
            turn=turn_result,
            verification=verification,
            closure=closure,
            next_milestone=next_milestone,
            decision=decision,
            status=status,
            phase=phase,
            verification_state=verification_state,
            replan_count=replan_count,
            reason=reason,
            cycle_limit=cycle_limit,
        )

    def _updated_project_run(
        self,
        run: AutonomyRun,
        checkpoint: ProjectCheckpoint,
        task: TaskLifecycleRecord,
        evaluation: _CycleEvaluation,
        *,
        triggering_cron_job_id: str | None,
    ) -> ProjectRun:
        project_run = checkpoint.project_run
        turn = evaluation.turn
        next_wake_job_id = (
            f"{project_run.project_run_id}:wake:{project_run.committed_cycle_count + 1}"
            if evaluation.decision == ProjectCycleDecision.CONTINUE
            else None
        )
        verification = evaluation.verification
        validation_refs = project_verification_refs(evaluation.cycle_id, verification)
        latest_verification_ms = max(
            (item.ended_at_ms for item in verification), default=0
        )
        return project_run.model_copy(
            update={
                "workspace_ref": build_local_workspace_ref(
                    project_workspace(run.workspace_ref)
                ),
                "status": evaluation.status,
                "phase": evaluation.phase,
                "updated_at_ms": max(
                    project_run.updated_at_ms, latest_verification_ms, now_ms()
                ),
                "last_checkpoint_id": evaluation.cycle_id,
                "blocked_reason": (
                    None
                    if evaluation.decision
                    in {ProjectCycleDecision.CONTINUE, ProjectCycleDecision.STOP}
                    else evaluation.reason
                ),
                "verification_state": evaluation.verification_state,
                "task_state": task.state,
                "committed_cycle_count": project_run.committed_cycle_count + 1,
                "cycle_limit": evaluation.cycle_limit,
                "progress_refs": _merge_refs(
                    project_run.progress_refs, turn.evidence_refs
                ),
                "artifact_refs": _merge_refs(
                    project_run.artifact_refs, turn.artifact_refs
                ),
                "effect_refs": _merge_refs(project_run.effect_refs, turn.effect_refs),
                "verifier_refs": _merge_refs(
                    project_run.verifier_refs, validation_refs
                ),
                "triggering_cron_job_id": triggering_cron_job_id,
                "next_wake_job_id": next_wake_job_id,
                "current_milestone": evaluation.next_milestone,
            }
        )

    def _finalize_cycle(
        self,
        run: AutonomyRun,
        evaluation: _CycleEvaluation,
        *,
        committed: ProjectCheckpoint,
        check_events: tuple[dict[str, object], ...] = (),
    ) -> ProjectWorkerResult:
        project_run = committed.project_run
        operator_summary = evaluation.turn.summary
        if (
            evaluation.status == AutonomyRunStatus.COMPLETED
            and evaluation.turn.condition != AutonomyLoopConditionKind.PRODUCTIVE
        ):
            operator_summary = "Configured project verification passed."
        updated_run = run.model_copy(
            update={
                "checkpoint_id": committed.checkpoint_id,
                "workspace_ref": project_run.workspace_ref,
                "status": evaluation.status,
                "phase": evaluation.phase,
                "operator_summary": operator_summary,
                "next_action_hint": (
                    (
                        "Resume with a model-produced task plan."
                        if evaluation.reason == "task_plan_incomplete"
                        else "Resume the project after resolving the verifier blocker."
                    )
                    if evaluation.decision == ProjectCycleDecision.BLOCKED
                    else None
                ),
                "updated_at_ms": project_run.updated_at_ms,
                "completed_at_ms": (
                    project_run.updated_at_ms
                    if evaluation.status == AutonomyRunStatus.COMPLETED
                    else None
                ),
            }
        )
        if evaluation.decision != ProjectCycleDecision.CONTINUE:
            updated_run = write_project_terminal_proof(
                self._autonomy_store,
                updated_run,
                project_run,
                verification=evaluation.verification,
                cycle_summaries=project_cp.project_cycle_summaries(
                    self._task_manager, task_id=run.task_id or ""
                ),
                workspace=project_workspace(project_run.workspace_ref),
            )
        self._autonomy_store.save(updated_run)
        project_progress.transition_project_task(
            self._task_manager,
            project_run.task_id,
            decision=evaluation.decision,
            status=evaluation.status,
        )
        LongRunningGoalRuntime.complete_verified_project(committed, self._storage_path)
        self._log_cycle(
            "project.cycle.finished",
            run,
            project_run,
            cycle_id=evaluation.cycle_id,
            decision=evaluation.decision.value,
            verification=evaluation.closure.status.value,
        )
        return ProjectWorkerResult(
            run=updated_run,
            project_run=project_run,
            decision=evaluation.decision,
            verification=evaluation.verification,
            check_events=check_events,
        )

    @staticmethod
    def _log_cycle(
        event: str,
        run: AutonomyRun,
        project_run: ProjectRun,
        *,
        cycle_id: str,
        **facts: object,
    ) -> None:
        _LOGGER.info(
            format_structured_event(
                event,
                run_id=run.run_id,
                task_id=project_run.task_id,
                project_run_id=project_run.project_run_id,
                cycle_id=cycle_id,
                **facts,
            )
        )

    def _budget_blocked(
        self,
        run: AutonomyRun,
        project_run: ProjectRun,
    ) -> ProjectWorkerResult:
        blocked = run.model_copy(
            update={
                "status": AutonomyRunStatus.BLOCKED,
                "phase": AutonomyRunPhase.CLOSED,
                "operator_summary": "Project budget exhausted.",
                "next_action_hint": "Resume with an explicitly extended project budget.",
            }
        )
        self._autonomy_store.save(blocked)
        return ProjectWorkerResult(
            run=blocked,
            project_run=project_run,
            decision=ProjectCycleDecision.BLOCKED,
            verification=(),
        )


__all__ = [
    "ProjectTurnRequest",
    "ProjectTurnResult",
    "ProjectWorker",
    "ProjectWorkerResult",
    "build_cron_project_worker",
    "project_cycle_claim_ttl_seconds",
    "project_condition_from_metadata",
    "project_metadata_refs",
    "project_turn_inbound_metadata",
    "project_turn_from_payload",
]
