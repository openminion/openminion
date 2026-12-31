from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from openminion.modules.brain.constants import BRAIN_ACTION_STATUS_SUCCESS
from openminion.modules.task.project.checkpoints import (
    load_latest_project_checkpoint,
)
from openminion.modules.task.project.effects import (
    ProjectEffectRecord,
    ProjectEffectReplayDecision,
    ProjectEffectStatus,
    checkpoint_effect_receipt,
    checkpoint_replay_record,
    evaluate_project_effect_replay,
    save_project_effect_record,
)
from openminion.modules.task.project.github import (
    github_effect_id,
    github_open_pr_action_scope,
    github_success_consistent,
    open_pr_display_id,
    open_pr_preconditions,
    pull_result_ref,
    workflow_request_bound,
)
from openminion.modules.task.project.policy import (
    evaluate_project_permission,
    load_project_policy_state,
    project_tool_denied,
)
from openminion.modules.tool import RuntimeContext, ToolSpec
from openminion.modules.task.project.models import (
    ProjectCheckpoint,
    ProjectPolicyState,
    ProjectPermissionCheckResult,
)
from openminion.modules.tool.diagnostics.events import (
    emit_tool_invoke_operation_for_context,
)
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.tools.github.constants import DEFAULT_GITHUB_PROVIDER_ID
from openminion.tools.github.interfaces import (
    TOOL_GITHUB_DISPATCH_WORKFLOW,
    TOOL_GITHUB_OPEN_PR,
)
from openminion.tools.github.plugin import (
    find_open_pr,
    resolve_open_pr_head_sha,
)
from openminion.tools.github.pull_requests import (
    open_pr_matches,
    require_open_pr_result,
)

from .results import run_tool_spec, tool_result_envelope


@dataclass(frozen=True)
class GithubOpenPrProjectEffect:
    task_id: str
    checkpoint: ProjectCheckpoint
    scope: str
    effect: ProjectEffectRecord
    head_sha: str

    def facts(self) -> dict[str, Any]:
        return {
            "project_task_id": self.task_id,
            "project_run_id": self.checkpoint.project_run.project_run_id,
            "project_permission_grant_id": self.effect.approval_ref,
            "project_effect_id": open_pr_display_id(self.effect.effect_id, self.scope),
            "project_effect_status": self.effect.status.value,
            "repository_action_scope": self.scope,
            "repository_head_sha": self.head_sha,
        }


def _require_project_checkpoint(
    task_manager: Any, task_id: str, ctx: RuntimeContext
) -> tuple[ProjectCheckpoint, ProjectPolicyState | None]:
    checkpoint = load_latest_project_checkpoint(task_manager, task_id=task_id)
    if checkpoint is None:
        raise ToolRuntimeError(
            "NOT_FOUND",
            "Project tool execution requires a current project checkpoint.",
            {"reason_code": "project_checkpoint_missing", "project_task_id": task_id},
        )
    policy = load_project_policy_state(task_manager, task_id=task_id)
    if project_tool_denied(policy, ctx.tool_name):
        emit_tool_invoke_operation_for_context(
            ctx=ctx,
            operation="blocked_by_policy",
            tool_name=ctx.tool_name,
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


def github_replay_effect(
    checkpoint: ProjectCheckpoint,
    *,
    task_id: str,
    effect_id: str,
    actor_ref: str,
    tool_name: str,
    idempotency_key: str,
    precondition_refs: tuple[str, ...],
) -> ProjectEffectRecord | None:
    try:
        effect = checkpoint_replay_record(
            checkpoint,
            effect_id,
            task_id=task_id,
            actor_ref=actor_ref,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
        )
    except ValueError:
        raise _identity_mismatch() from None
    if effect is None:
        return None
    if "status" not in effect.model_fields_set:
        raise _identity_mismatch()

    replay = evaluate_project_effect_replay(
        effect, idempotency_key=idempotency_key, precondition_refs=precondition_refs
    )
    if replay.decision == ProjectEffectReplayDecision.BLOCK_STALE_PRECONDITION:
        raise ToolRuntimeError(
            "INVALID_REQUEST",
            "The GitHub action changed since it was recorded.",
            {"reason_code": replay.reason, "project_task_id": task_id},
        )
    if effect.status == ProjectEffectStatus.SUCCEEDED:
        if not github_success_consistent(effect):
            raise _unsupported_status()
        return effect

    receipt = checkpoint_effect_receipt(checkpoint, effect_id)
    pending_workflow = (
        tool_name == TOOL_GITHUB_DISPATCH_WORKFLOW
        and effect.status == ProjectEffectStatus.STARTED
        and receipt is not None
        and receipt.get("provider_id") == DEFAULT_GITHUB_PROVIDER_ID
        and receipt.get("match") in ("ambiguous", "not_found")
        and receipt.get("run_id") is None
        and receipt.get("run") == {}
        and workflow_request_bound(effect, receipt)
    )
    if (
        effect.status not in (ProjectEffectStatus.STARTED, ProjectEffectStatus.FAILED)
        or effect.result_ref is not None
        or effect.rollback_ref is not None
        or effect.non_reversible_reason is not None
        or effect.verification_refs
        or (receipt is not None and not pending_workflow)
    ):
        raise _unsupported_status()
    return effect if effect.status == ProjectEffectStatus.STARTED else None


def _unsupported_status() -> ToolRuntimeError:
    return ToolRuntimeError(
        "INTERNAL_ERROR",
        "The stored GitHub action cannot be resumed in this state.",
        {"reason_code": "project_effect_status_unsupported"},
    )


def _identity_mismatch() -> ToolRuntimeError:
    return ToolRuntimeError(
        "INTERNAL_ERROR",
        "The saved project action does not match this invocation.",
        {"reason_code": "project_effect_identity_mismatch"},
    )


def completed_github_receipt(
    checkpoint: ProjectCheckpoint, effect: ProjectEffectRecord
) -> dict[str, Any]:
    receipt: dict[str, Any] | None = checkpoint_effect_receipt(
        checkpoint, effect.effect_id
    )
    if receipt is None:
        raise ToolRuntimeError(
            "INTERNAL_ERROR",
            "The completed GitHub action has no receipt.",
            {"reason_code": "project_effect_receipt_missing"},
        )
    if receipt.get("provider_id") != DEFAULT_GITHUB_PROVIDER_ID:
        raise github_receipt_mismatch()
    return receipt


def github_receipt_mismatch() -> ToolRuntimeError:
    return ToolRuntimeError(
        "INTERNAL_ERROR",
        "The stored GitHub receipt does not match the project action.",
        {"reason_code": "project_effect_receipt_mismatch"},
    )


def github_replay_result(
    data: dict[str, Any],
    *,
    facts: dict[str, Any],
    ctx: RuntimeContext,
    start_time: float,
    background_write_authorized: bool,
) -> dict[str, Any]:
    result = tool_result_envelope(
        data,
        context=ctx,
        tool_name=ctx.tool_name,
        start_time=start_time,
        background_write_authorized=background_write_authorized,
    )
    result["outputs"] = _with_project_facts(result["outputs"], facts)
    emit_tool_invoke_operation_for_context(
        ctx=ctx, operation="completed", tool_name=ctx.tool_name, extra=facts
    )
    return result


def _raise_github_policy_denial(
    *,
    checkpoint: ProjectCheckpoint,
    permission: ProjectPermissionCheckResult,
    task_id: str,
    scope: str,
    head_sha: str,
    ctx: Any,
    tool_name: str,
    number: int | None = None,
) -> None:
    facts = {
        "project_task_id": task_id,
        "project_run_id": checkpoint.project_run.project_run_id,
        "project_permission_decision": permission.decision.value,
        "project_permission_grant_id": permission.grant_id,
        "repository_action_scope": scope,
        "repository_head_sha": head_sha,
    }
    if number is not None:
        facts["repository_pr_number"] = number
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="blocked_by_policy",
        tool_name=tool_name,
        status="error",
        error_code="POLICY_DENIED",
        extra=facts,
    )
    raise ToolRuntimeError(
        "POLICY_DENIED",
        permission.reason,
        {"reason_code": permission.decision.value, **facts},
    )


def _open_pr_effect_identity(
    args: Mapping[str, Any],
    ctx: Any,
    idempotency_key: str,
) -> tuple[str, str, str, str, tuple[str, ...]]:
    owner = str(args.get("owner") or "")
    repo = str(args.get("repo") or "")
    head = str(args.get("head") or "")
    base = str(args.get("base") or "")
    head_sha = resolve_open_pr_head_sha(args, ctx)
    draft = bool(args.get("draft"))
    scope = github_open_pr_action_scope(
        owner=owner,
        repo=repo,
        head=head,
        base=base,
        head_sha=head_sha,
        draft=draft,
        title=args["title"],
        body=args["body"],
    )
    action_key = scope if draft else idempotency_key.strip() or scope
    return (
        head_sha,
        scope,
        action_key,
        github_effect_id(TOOL_GITHUB_OPEN_PR, action_key),
        open_pr_preconditions(args, head_sha, scope),
    )


def begin_github_open_pr_project_effect(
    *,
    task_manager: Any,
    task_id: str,
    idempotency_key: str,
    actor_ref: str,
    args: Mapping[str, Any],
    ctx: Any,
) -> GithubOpenPrProjectEffect:
    checkpoint, policy = _require_project_checkpoint(task_manager, task_id, ctx)
    head_sha, scope, action_key, effect_id, precondition_refs = (
        _open_pr_effect_identity(args, ctx, idempotency_key)
    )
    existing = github_replay_effect(
        checkpoint,
        task_id=task_id,
        effect_id=effect_id,
        actor_ref=actor_ref,
        tool_name=TOOL_GITHUB_OPEN_PR,
        idempotency_key=action_key,
        precondition_refs=precondition_refs,
    )
    if existing is not None:
        effect = _reuse_or_reconcile_open_pr_effect(
            task_manager=task_manager,
            checkpoint=checkpoint,
            existing=existing,
            scope=scope,
            head_sha=head_sha,
            args=args,
            ctx=ctx,
        )
    else:
        permission = evaluate_project_permission(
            task_manager,
            task_id=task_id,
            tool_name=TOOL_GITHUB_OPEN_PR,
            scope=scope,
        )
        if not permission.allowed:
            _raise_github_policy_denial(
                checkpoint=checkpoint,
                permission=permission,
                task_id=task_id,
                scope=scope,
                head_sha=head_sha,
                ctx=ctx,
                tool_name=TOOL_GITHUB_OPEN_PR,
            )
        effect = ProjectEffectRecord(
            effect_id=effect_id,
            task_id=task_id,
            idempotency_key=action_key,
            actor_ref=actor_ref,
            capability_ref=TOOL_GITHUB_OPEN_PR,
            precondition_refs=precondition_refs,
            approval_ref=permission.grant_id,
        )
        save_project_effect_record(
            task_manager,
            effect,
            checkpoint=checkpoint,
            permission=permission,
            preflight=policy,
        )

    started = GithubOpenPrProjectEffect(
        task_id=task_id,
        checkpoint=checkpoint,
        scope=scope,
        effect=effect,
        head_sha=head_sha,
    )
    ctx.github_open_pr_head_sha = head_sha
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="invoke",
        tool_name=TOOL_GITHUB_OPEN_PR,
        extra=started.facts(),
    )
    return started


def complete_github_open_pr_project_effect(
    task_manager: Any,
    started: GithubOpenPrProjectEffect,
    *,
    result: Mapping[str, Any],
    ctx: Any,
) -> dict[str, Any]:
    receipt = _open_pr_receipt(result)
    terminal = _save_open_pr_success(
        task_manager, started.checkpoint, started.effect, receipt
    )
    completed = GithubOpenPrProjectEffect(
        task_id=started.task_id,
        checkpoint=started.checkpoint,
        scope=started.scope,
        effect=terminal,
        head_sha=started.head_sha,
    )
    facts = completed.facts()
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="completed",
        tool_name=TOOL_GITHUB_OPEN_PR,
        extra=facts,
    )
    return _with_project_facts(result, facts)


def execute_github_open_pr_project_effect(
    *,
    task_manager: Any | None,
    task_id: str,
    idempotency_key: str,
    actor_ref: str,
    args: dict[str, Any],
    ctx: RuntimeContext,
    spec: ToolSpec,
    start_time: float,
    background_write_authorized: bool,
) -> dict[str, Any]:
    if task_manager is None:
        raise ToolRuntimeError(
            "INVALID_REQUEST",
            "Project tool execution requires the task manager.",
            {
                "reason_code": "project_task_manager_unavailable",
                "project_task_id": task_id,
            },
        )
    started = begin_github_open_pr_project_effect(
        task_manager=task_manager,
        task_id=task_id,
        idempotency_key=idempotency_key,
        actor_ref=actor_ref,
        args=args,
        ctx=ctx,
    )
    if started.effect.status == ProjectEffectStatus.SUCCEEDED:
        return github_replay_result(
            getattr(ctx, "github_open_pr_reconciled_result"),
            facts=started.facts(),
            ctx=ctx,
            start_time=start_time,
            background_write_authorized=background_write_authorized,
        )
    try:
        return finalize_github_open_pr_project_result(
            task_manager,
            started,
            result=run_tool_spec(
                spec=spec,
                validated_args=args,
                context=ctx,
                start_time=start_time,
                background_write_authorized=background_write_authorized,
                tool_name=TOOL_GITHUB_OPEN_PR,
            ),
            ctx=ctx,
        )
    except ToolRuntimeError as exc:
        facts = fail_github_open_pr_project_effect(
            task_manager,
            started,
            error=exc,
            ctx=ctx,
        )
        exc.details.update(facts)
        raise


def fail_github_open_pr_project_effect(
    task_manager: Any,
    started: GithubOpenPrProjectEffect,
    *,
    error: ToolRuntimeError,
    ctx: Any,
) -> dict[str, Any]:
    uncertain = _is_uncertain_github_error(error)
    effect = started.effect
    if not uncertain:
        effect = effect.model_copy(update={"status": ProjectEffectStatus.FAILED})
        save_project_effect_record(
            task_manager, effect, checkpoint=started.checkpoint, started=started.effect
        )
    current = GithubOpenPrProjectEffect(
        task_id=started.task_id,
        checkpoint=started.checkpoint,
        scope=started.scope,
        effect=effect,
        head_sha=started.head_sha,
    )
    facts = {**current.facts(), "project_effect_uncertain": uncertain}
    emit_tool_invoke_operation_for_context(
        ctx=ctx,
        operation="completed",
        tool_name=TOOL_GITHUB_OPEN_PR,
        status="error",
        error_code="PROJECT_EFFECT_UNCERTAIN" if uncertain else "PROJECT_EFFECT_FAILED",
        extra=facts,
    )
    return facts


def finalize_github_open_pr_project_result(
    task_manager: Any,
    started: GithubOpenPrProjectEffect,
    *,
    result: dict[str, Any],
    ctx: Any,
) -> dict[str, Any]:
    outputs = result.get("outputs")
    if result.get("status") == BRAIN_ACTION_STATUS_SUCCESS and isinstance(
        outputs, Mapping
    ):
        result["outputs"] = complete_github_open_pr_project_effect(
            task_manager,
            started,
            result=outputs,
            ctx=ctx,
        )
        return result

    failure = _github_result_error(result, "GitHub pull request failed")
    facts = fail_github_open_pr_project_effect(
        task_manager, started, error=failure, ctx=ctx
    )
    raw_error = result.get("error")
    if isinstance(raw_error, dict):
        raw_error["code"] = failure.code
        raw_error["details"] = {**failure.details, **facts}
    return result


def _reuse_or_reconcile_open_pr_effect(
    *,
    task_manager: Any,
    checkpoint: ProjectCheckpoint,
    existing: ProjectEffectRecord,
    scope: str,
    head_sha: str,
    args: Mapping[str, Any],
    ctx: Any,
) -> ProjectEffectRecord:
    if existing.status == ProjectEffectStatus.STARTED:
        result = find_open_pr(args, ctx, head_sha=head_sha)
        if result is None:
            raise ToolRuntimeError(
                "UPSTREAM_ERROR",
                "The prior pull-request request is still uncertain; it was not repeated.",
                {
                    "reason_code": "github_open_pr_readback_not_found",
                    "project_task_id": existing.task_id,
                    "project_effect_id": open_pr_display_id(existing.effect_id, scope),
                    "project_effect_status": existing.status.value,
                    "repository_action_scope": scope,
                },
            )
        require_open_pr_result(result, args, head_sha)
        receipt = _open_pr_receipt(result)
        existing = _save_open_pr_success(
            task_manager, checkpoint, existing, receipt, readback=True
        )
    else:
        receipt = completed_github_receipt(checkpoint, existing)
        if not open_pr_matches(
            receipt, args, head_sha
        ) or existing.result_ref != pull_result_ref(receipt):
            raise github_receipt_mismatch()
    ctx.github_open_pr_reconciled_result = {
        "ok": True,
        "data": {**_open_pr_data(receipt), "reconciled": True},
        "source": {"provider_id": receipt["provider_id"]},
    }
    return existing


def _save_open_pr_success(
    task_manager: Any,
    checkpoint: ProjectCheckpoint,
    effect: ProjectEffectRecord,
    receipt: Mapping[str, Any],
    *,
    readback: bool = False,
) -> ProjectEffectRecord:
    terminal = effect.model_copy(
        update={
            "status": ProjectEffectStatus.SUCCEEDED,
            "result_ref": pull_result_ref(receipt),
            "verification_refs": (
                ("github.open_pr:readback",) if readback else effect.verification_refs
            ),
            "non_reversible_reason": (
                "OpenMinion does not automatically close a created pull request."
            ),
        }
    )
    return save_project_effect_record(
        task_manager,
        terminal,
        checkpoint=checkpoint,
        started=None if readback else effect,
        receipt=receipt,
    )


def _open_pr_receipt(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **_open_pr_data(result["data"]),
        "provider_id": result["source"]["provider_id"],
    }


def _open_pr_data(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "owner": data["owner"],
        "repo": data["repo"],
        "number": data["number"],
        "html_url": str(data.get("html_url") or ""),
        "head": data["head"],
        "base": data["base"],
        "head_sha": data["head_sha"],
        "state": str(data.get("state") or ""),
        **(
            {"draft": True, "title": data["title"], "body": data["body"]}
            if data.get("draft")
            else {}
        ),
    }


def _with_project_facts(
    result: Mapping[str, Any], facts: Mapping[str, Any]
) -> dict[str, Any]:
    enriched = dict(result)
    raw_data = result.get("data")
    data: Mapping[str, Any] = raw_data if isinstance(raw_data, Mapping) else {}
    enriched["data"] = {**dict(data), **dict(facts)}
    return enriched


def _github_result_error(result: Mapping[str, Any], message: str) -> ToolRuntimeError:
    raw_error = result.get("error")
    error = raw_error if isinstance(raw_error, Mapping) else {}
    raw_details = error.get("details")
    details = dict(raw_details) if isinstance(raw_details, Mapping) else {}
    code = error.get("code")
    if code == "INVALID_RESPONSE" or not details.get("provider_error_code"):
        details["provider_error_code"] = code
    return ToolRuntimeError("UPSTREAM_ERROR", message, details)


def _github_failure_details(error: ToolRuntimeError) -> dict[str, Any]:
    details = error.details
    safe = {
        key: details[key]
        for key in ("reason_code", "provider_error_code")
        if isinstance(details.get(key), str)
    }
    if type(details.get("status_code")) is int:
        safe["status_code"] = details["status_code"]
    return safe


def _is_uncertain_github_error(error: ToolRuntimeError) -> bool:
    status_code = error.details.get("status_code")
    return (
        error.details.get("reason_code") == "github_api_unreachable"
        or error.code == "INVALID_RESPONSE"
        or error.details.get("provider_error_code") == "INVALID_RESPONSE"
        or (
            error.details.get("reason_code") == "github_api_error"
            and isinstance(status_code, int)
            and 500 <= status_code < 600
        )
    )


__all__ = [
    "GithubOpenPrProjectEffect",
    "begin_github_open_pr_project_effect",
    "complete_github_open_pr_project_effect",
    "execute_github_open_pr_project_effect",
    "fail_github_open_pr_project_effect",
    "finalize_github_open_pr_project_result",
    "github_open_pr_action_scope",
]
