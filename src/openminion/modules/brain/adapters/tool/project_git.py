from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from openminion.modules.brain.constants import BRAIN_ACTION_STATUS_SUCCESS
from openminion.modules.task.project.checkpoints import load_latest_project_checkpoint
from openminion.modules.task.project.effects import (
    GitRemoteProjectAction,
    ProjectEffectRecord,
    ProjectEffectStatus,
    checkpoint_effect_receipt,
    checkpoint_replay_record,
    confirmed_git_action,
    valid_git_oid,
    save_project_effect_record,
)
from openminion.modules.task.project.models import (
    ProjectCheckpoint,
    ProjectPolicyState,
    ProjectPermissionCheckResult,
)
from openminion.modules.task.project.policy import (
    evaluate_project_permission,
    load_project_policy_state,
    project_tool_denied,
)
from openminion.modules.task.project.turn import project_workspace
from openminion.modules.tool.contracts.model_ids import MODEL_GIT_PUSH, MODEL_GIT_TAG
from openminion.modules.tool.diagnostics.events import (
    emit_tool_invoke_operation_for_context,
)
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.contracts.schemas import ErrorCode
from openminion.tools.git.errors import GIT_REMOTE_OUTCOME_UNCERTAIN
from openminion.tools.git.runtime import (
    require_configured_git_remote,
    resolve_git_ref_oid,
    resolve_git_remote_ref_oid,
    resolve_git_repo_root,
)


from .results import tool_result_envelope


@dataclass(frozen=True)
class GitRemoteProjectEffect:
    task_id: str
    checkpoint: ProjectCheckpoint
    action: GitRemoteProjectAction
    effect: ProjectEffectRecord

    def facts(self) -> dict[str, Any]:
        return {
            "project_task_id": self.task_id,
            "project_run_id": self.checkpoint.project_run.project_run_id,
            "project_permission_grant_id": self.effect.approval_ref,
            "project_effect_id": self.effect.effect_id,
            "project_effect_status": self.effect.status.value,
            "repository_action_scope": self.action.scope,
            "repository_ref": self.action.ref,
            "repository_expected_oid": self.action.expected_oid,
        }


def is_git_remote_project_action(tool_name: str, args: Mapping[str, Any]) -> bool:
    return tool_name == MODEL_GIT_PUSH or (
        tool_name == MODEL_GIT_TAG and args.get("action") == "push"
    )


def git_push_action_scope(args: Mapping[str, Any], ctx: Any) -> str:
    return cast(str, _git_push_action(args, ctx).scope)


def git_tag_push_action_scope(args: Mapping[str, Any], ctx: Any) -> str:
    return cast(str, _git_tag_push_action(args, ctx).scope)


def _git_push_action(args: Mapping[str, Any], ctx: Any) -> GitRemoteProjectAction:
    repository = str(resolve_git_repo_root(ctx))
    remote = str(args.get("remote") or "").strip()
    source_ref = str(args.get("source_ref") or "").strip()
    target_ref = str(args.get("target_ref") or "").strip()
    require_configured_git_remote(repository, remote)
    return GitRemoteProjectAction(
        tool_name=MODEL_GIT_PUSH,
        repository=repository,
        remote=remote,
        source_ref=source_ref,
        ref=target_ref,
        expected_oid=resolve_git_ref_oid(repository, source_ref),
        previous_oid=resolve_git_remote_ref_oid(
            repository,
            remote=remote,
            ref=target_ref,
        ),
    )


def _git_tag_push_action(args: Mapping[str, Any], ctx: Any) -> GitRemoteProjectAction:
    repository = str(resolve_git_repo_root(ctx))
    remote = str(args.get("remote") or "").strip()
    tag_ref = f"refs/tags/{str(args.get('name') or '').strip()}"
    require_configured_git_remote(repository, remote)
    return GitRemoteProjectAction(
        tool_name=MODEL_GIT_TAG,
        repository=repository,
        remote=remote,
        source_ref=tag_ref,
        ref=tag_ref,
        expected_oid=resolve_git_ref_oid(repository, tag_ref),
        previous_oid=resolve_git_remote_ref_oid(
            repository,
            remote=remote,
            ref=tag_ref,
        ),
        expected_target_oid=resolve_git_ref_oid(repository, f"{tag_ref}^{{}}"),
    )


def _project_action(
    tool_name: str,
    args: Mapping[str, Any],
    ctx: Any,
) -> GitRemoteProjectAction:
    if tool_name == MODEL_GIT_PUSH:
        return _git_push_action(args, ctx)
    if tool_name == MODEL_GIT_TAG and args.get("action") == "push":
        return _git_tag_push_action(args, ctx)
    raise ValueError(f"unsupported project Git action: {tool_name}")


def _require_git_project_access(
    task_manager: Any, task_id: str, tool_name: str, ctx: Any
) -> tuple[ProjectCheckpoint, ProjectPolicyState | None]:
    checkpoint = load_latest_project_checkpoint(task_manager, task_id=task_id)
    if checkpoint is None:
        raise ToolRuntimeError(
            "NOT_FOUND",
            "Project tool execution requires a current project checkpoint.",
            {"reason_code": "project_checkpoint_missing", "project_task_id": task_id},
        )
    repository = str(resolve_git_repo_root(ctx))
    _require_project_repository(checkpoint, repository)
    policy = load_project_policy_state(task_manager, task_id=task_id)
    if project_tool_denied(policy, tool_name):
        emit_tool_invoke_operation_for_context(
            ctx=ctx,
            operation="blocked_by_policy",
            tool_name=tool_name,
            status="error",
            error_code="POLICY_DENIED",
            extra={"project_task_id": task_id, "project_permission_decision": "denied"},
        )
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Tool is denied by project policy.",
            {"reason_code": "denied"},
        )
    return checkpoint, policy


def _require_project_repository(
    checkpoint: ProjectCheckpoint,
    repository: str,
) -> None:
    expected = project_workspace(checkpoint.project_run.workspace_ref)
    if Path(repository) != expected:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Git action is outside the project execution repository.",
            {
                "reason_code": "project_repository_mismatch",
                "project_repository": str(expected),
                "requested_repository": repository,
            },
        )


def _raise_policy_denial(
    *,
    checkpoint: ProjectCheckpoint,
    permission: ProjectPermissionCheckResult,
    action: GitRemoteProjectAction,
    task_id: str,
    ctx: Any,
) -> None:
    facts = {
        "project_task_id": task_id,
        "project_run_id": checkpoint.project_run.project_run_id,
        "project_permission_decision": permission.decision.value,
        "project_permission_grant_id": permission.grant_id,
        "repository_action_scope": action.scope,
        "repository_ref": action.ref,
        "repository_expected_oid": action.expected_oid,
    }
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="blocked_by_policy",
        tool_name=action.tool_name,
        status="error",
        error_code="POLICY_DENIED",
        extra=facts,
    )
    raise ToolRuntimeError(
        "POLICY_DENIED",
        permission.reason,
        {"reason_code": permission.decision.value, **facts},
    )


def begin_git_remote_project_effect(
    *,
    task_manager: Any,
    task_id: str,
    tool_name: str,
    actor_ref: str,
    args: Mapping[str, Any],
    ctx: Any,
) -> GitRemoteProjectEffect:
    checkpoint, policy = _require_git_project_access(
        task_manager, task_id, tool_name, ctx
    )
    action = _project_action(tool_name, args, ctx)
    action_key = action.scope
    effect_id = f"effect:{action.tool_name}:{action_key}"
    try:
        existing = checkpoint_replay_record(
            checkpoint,
            effect_id,
            task_id=task_id,
            actor_ref=actor_ref,
            tool_name=tool_name,
            idempotency_key=action_key,
        )
        if existing is not None and "status" not in existing.model_fields_set:
            raise ValueError("Missing publication status")
    except ValueError:
        raise ToolRuntimeError(
            "INTERNAL_ERROR",
            "The saved project action does not match this invocation.",
            {"reason_code": "project_effect_identity_mismatch"},
        ) from None
    if existing is not None:
        receipt = checkpoint_effect_receipt(checkpoint, effect_id)
        action = _check_saved_publication(existing, action, receipt)
        if existing.status != ProjectEffectStatus.FAILED:
            if existing.status == ProjectEffectStatus.STARTED:
                existing = _reconcile_git_effect(
                    task_manager, checkpoint, existing, action
                )
            return GitRemoteProjectEffect(task_id, checkpoint, action, existing)

    permission = evaluate_project_permission(
        task_manager,
        task_id=task_id,
        tool_name=action.tool_name,
        scope=action.scope,
    )
    if not permission.allowed:
        _raise_policy_denial(
            checkpoint=checkpoint,
            permission=permission,
            action=action,
            task_id=task_id,
            ctx=ctx,
        )

    effect = ProjectEffectRecord(
        effect_id=effect_id,
        task_id=task_id,
        idempotency_key=action_key,
        actor_ref=actor_ref,
        capability_ref=action.tool_name,
        precondition_refs=action.precondition_refs,
        approval_ref=permission.grant_id,
    )
    save_project_effect_record(
        task_manager,
        effect,
        checkpoint=checkpoint,
        permission=permission,
        preflight=policy,
    )
    started = GitRemoteProjectEffect(
        task_id=task_id,
        checkpoint=checkpoint,
        action=action,
        effect=effect,
    )
    ctx.git_remote_expected_before_oid = action.previous_oid
    ctx.git_remote_expected_oid = action.expected_oid
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="invoke",
        tool_name=action.tool_name,
        extra=started.facts(),
    )
    return started


def _check_saved_publication(
    effect: ProjectEffectRecord,
    action: GitRemoteProjectAction,
    receipt: dict[str, Any] | None,
) -> GitRemoteProjectAction:
    if effect.status != ProjectEffectStatus.SUCCEEDED and (
        effect.status not in (ProjectEffectStatus.STARTED, ProjectEffectStatus.FAILED)
        or receipt is not None
        or effect.result_ref is not None
        or effect.rollback_ref is not None
        or effect.non_reversible_reason is not None
        or effect.verification_refs
    ):
        raise ToolRuntimeError(
            "INTERNAL_ERROR",
            "The stored Git publication cannot be resumed in this state.",
            {"reason_code": "project_effect_status_unsupported"},
        )
    # Only a prior send can account for a changed remote. A failed retry needs the live ref.
    if (
        effect.status != ProjectEffectStatus.FAILED
        and len(effect.precondition_refs) >= 3
    ):
        prior = effect.precondition_refs[2].rpartition("@")[2]
        if prior == "absent" or valid_git_oid(prior, length=len(action.expected_oid)):
            action = replace(action, previous_oid=None if prior == "absent" else prior)
    if effect.precondition_refs != action.precondition_refs:
        raise ToolRuntimeError(
            "INVALID_REQUEST",
            "The repository state changed since this project action was recorded.",
            {
                "reason_code": "precondition_refs_changed",
                "project_task_id": effect.task_id,
                "project_effect_id": effect.effect_id,
                "repository_action_scope": action.scope,
            },
        )
    if effect.status == ProjectEffectStatus.SUCCEEDED:
        if receipt is None:
            raise ToolRuntimeError(
                "INTERNAL_ERROR",
                "The completed project effect has no Git receipt.",
                {"reason_code": "project_effect_receipt_missing"},
            )
        if confirmed_git_action(effect, receipt) != action:
            raise ToolRuntimeError(
                "INTERNAL_ERROR",
                "The stored Git receipt does not match the publication.",
                {"reason_code": "project_effect_receipt_mismatch"},
            )
    return action


def execute_git_remote_project_effect(
    *,
    task_manager: Any,
    task_id: str,
    tool_name: str,
    actor_ref: str,
    args: Mapping[str, Any],
    ctx: Any,
    start_time: float,
    background_write_authorized: bool,
    invoke: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    started = begin_git_remote_project_effect(
        task_manager=task_manager,
        task_id=task_id,
        tool_name=tool_name,
        actor_ref=actor_ref,
        args=args,
        ctx=ctx,
    )
    if started.effect.status == ProjectEffectStatus.SUCCEEDED:
        outputs = _git_completion(started, _reconciled_result(started.action), ctx)
        return tool_result_envelope(
            outputs,
            context=ctx,
            start_time=start_time,
            tool_name=tool_name,
            background_write_authorized=background_write_authorized,
        )
    try:
        return _finalize_git_project_result(
            task_manager,
            started,
            result=invoke(),
            ctx=ctx,
        )
    except ToolRuntimeError as exc:
        facts = _fail_git_project_effect(
            task_manager,
            started,
            error=exc,
            ctx=ctx,
        )
        exc.details.update(facts)
        raise


def _finalize_git_project_result(
    task_manager: Any,
    started: GitRemoteProjectEffect,
    *,
    result: dict[str, Any],
    ctx: Any,
) -> dict[str, Any]:
    outputs = result.get("outputs")
    if result.get("status") == BRAIN_ACTION_STATUS_SUCCESS and isinstance(
        outputs, Mapping
    ):
        result["outputs"] = _complete_git_project_effect(
            task_manager,
            started,
            result=outputs,
            ctx=ctx,
        )
        return result

    raw_error = result.get("error")
    error = raw_error if isinstance(raw_error, Mapping) else {}
    raw_details = error.get("details")
    failure = ToolRuntimeError(
        cast(ErrorCode, str(error.get("code") or "INTERNAL_ERROR")),
        str(result.get("summary") or "Git remote action failed"),
        dict(raw_details) if isinstance(raw_details, Mapping) else {},
    )
    facts = _fail_git_project_effect(
        task_manager,
        started,
        error=failure,
        ctx=ctx,
    )
    if isinstance(raw_error, dict):
        raw_error["details"] = {
            **(dict(raw_details) if isinstance(raw_details, Mapping) else {}),
            **facts,
        }
    return result


def _complete_git_project_effect(
    task_manager: Any,
    started: GitRemoteProjectEffect,
    *,
    result: Mapping[str, Any],
    ctx: Any,
) -> dict[str, Any]:
    receipt = _git_receipt(started.action, result)
    terminal = started.effect.model_copy(
        update={
            "status": ProjectEffectStatus.SUCCEEDED,
            "result_ref": started.action.result_ref,
            "non_reversible_reason": (
                "OpenMinion does not automatically reverse published Git refs."
            ),
        }
    )
    save_project_effect_record(
        task_manager,
        terminal,
        checkpoint=started.checkpoint,
        started=started.effect,
        receipt=receipt,
    )
    return _git_completion(replace(started, effect=terminal), result, ctx)


def _git_completion(
    completed: GitRemoteProjectEffect, result: Mapping[str, Any], ctx: Any
) -> dict[str, Any]:
    facts = completed.facts()
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="completed",
        tool_name=completed.action.tool_name,
        extra=facts,
    )
    enriched = dict(result)
    raw_parsed = result.get("parsed")
    parsed = dict(raw_parsed) if isinstance(raw_parsed, Mapping) else {}
    enriched["parsed"] = {**parsed, **facts}
    return enriched


def _fail_git_project_effect(
    task_manager: Any,
    started: GitRemoteProjectEffect,
    *,
    error: BaseException,
    ctx: Any,
) -> dict[str, Any]:
    uncertain = isinstance(error, ToolRuntimeError) and (
        error.code == GIT_REMOTE_OUTCOME_UNCERTAIN
    )
    effect = started.effect
    if not uncertain:
        effect = effect.model_copy(update={"status": ProjectEffectStatus.FAILED})
        save_project_effect_record(
            task_manager, effect, checkpoint=started.checkpoint, started=started.effect
        )
    facts = {
        **replace(started, effect=effect).facts(),
        "project_effect_uncertain": uncertain,
    }
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="completed",
        tool_name=started.action.tool_name,
        status="error",
        error_code="PROJECT_EFFECT_UNCERTAIN" if uncertain else "PROJECT_EFFECT_FAILED",
        extra=facts,
    )
    return facts


def _reconcile_git_effect(
    task_manager: Any,
    checkpoint: ProjectCheckpoint,
    existing: ProjectEffectRecord,
    action: GitRemoteProjectAction,
) -> ProjectEffectRecord:
    observed_oid = resolve_git_remote_ref_oid(
        action.repository,
        remote=action.remote,
        ref=action.ref,
    )
    observed_target_oid = (
        resolve_git_remote_ref_oid(
            action.repository,
            remote=action.remote,
            ref=f"{action.ref}^{{}}",
        )
        if action.expected_target_oid
        else None
    )
    if not action.matches_readback(observed_oid, observed_target_oid):
        raise ToolRuntimeError(
            GIT_REMOTE_OUTCOME_UNCERTAIN,
            "The prior Git remote update is still uncertain; it was not repeated.",
            {
                "reason_code": "git_remote_readback_mismatch",
                "project_task_id": existing.task_id,
                "project_effect_id": existing.effect_id,
                "project_effect_status": existing.status.value,
                "repository_action_scope": action.scope,
            },
        )
    receipt = _readback_receipt(
        action,
        observed_oid=observed_oid,
        observed_target_oid=observed_target_oid,
    )
    existing = existing.model_copy(
        update={
            "status": ProjectEffectStatus.SUCCEEDED,
            "result_ref": action.result_ref,
            "verification_refs": (f"{action.tool_name}:readback",),
            "non_reversible_reason": (
                "OpenMinion does not automatically reverse published Git refs."
            ),
        }
    )
    return save_project_effect_record(
        task_manager, existing, checkpoint=checkpoint, receipt=receipt
    )


def _git_receipt(
    action: GitRemoteProjectAction,
    result: Mapping[str, Any],
) -> dict[str, Any]:
    raw_parsed = result.get("parsed")
    parsed = raw_parsed if isinstance(raw_parsed, Mapping) else {}
    return _readback_receipt(
        action,
        observed_oid=str(parsed.get("remote_oid") or ""),
        observed_target_oid=(
            str(parsed.get("remote_target_oid") or "")
            if action.expected_target_oid
            else None
        ),
    )


def _readback_receipt(
    action: GitRemoteProjectAction,
    *,
    observed_oid: str | None,
    observed_target_oid: str | None,
) -> dict[str, Any]:
    return {
        "tool_name": action.tool_name,
        "repository": action.repository,
        "remote": action.remote,
        "source_ref": action.source_ref,
        "ref": action.ref,
        "expected_oid": action.expected_oid,
        "previous_remote_oid": action.previous_oid,
        "remote_oid": observed_oid or "",
        "expected_target_oid": action.expected_target_oid,
        "remote_target_oid": observed_target_oid,
    }


def _reconciled_result(action: GitRemoteProjectAction) -> dict[str, Any]:
    parsed = {
        "action": "push",
        "repository": action.repository,
        "remote": action.remote,
        "previous_remote_oid": action.previous_oid,
        "remote_oid": action.expected_oid,
        "reconciled": True,
    }
    if action.tool_name == MODEL_GIT_TAG:
        parsed.update(
            name=action.ref.removeprefix("refs/tags/"),
            tag_ref=action.ref,
            tag_oid=action.expected_oid,
            target_oid=action.expected_target_oid,
            remote_target_oid=action.expected_target_oid,
        )
    else:
        parsed.update(
            source_ref=action.source_ref,
            source_oid=action.expected_oid,
            target_ref=action.ref,
        )
    return {
        "command": [],
        "exit_code": 0,
        "parsed": parsed,
        "raw_stdout": "",
        "raw_stderr": "",
    }


__all__ = [
    "GitRemoteProjectAction",
    "GitRemoteProjectEffect",
    "begin_git_remote_project_effect",
    "execute_git_remote_project_effect",
    "git_push_action_scope",
    "git_tag_push_action_scope",
    "is_git_remote_project_action",
]
