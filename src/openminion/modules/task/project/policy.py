from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
from typing import Any, cast

from pydantic import ValidationError
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.contracts.model_ids import MODEL_TASK_DELEGATE
from .checkpoints import load_latest_project_checkpoint
from .turn import project_workspace

from openminion.modules.task.autonomy import now_ms
from openminion.modules.task.runtime.lifecycle import TaskLifecycleRecord, TaskManager

from .constants import (
    REPOSITORY_LIFECYCLE_PAYLOAD_KEY,
    SECURITY_REPAIR_TOOLS,
    SECURITY_REPAIR_WRITE_TOOLS,
)
from .models import (
    ProjectBudgetPolicy,
    ProjectCheckpoint,
    ProjectPermissionCheckResult,
    ProjectPermissionDecision,
    ProjectPermissionGrant,
    ProjectPolicyState,
)


_PROJECT_POLICY_METADATA_KEY = "project_policy"


def code_bearing_project_inputs(
    task_manager: TaskManager | None,
    project_task_id: str,
) -> tuple[Path, tuple[str, ...], int]:
    if task_manager is None or not project_task_id:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Code-bearing delegation requires an approved project.",
            {"reason_code": "project_context_unavailable"},
        )
    try:
        checkpoint = load_latest_project_checkpoint(
            task_manager,
            task_id=project_task_id,
        )
    except ValidationError:
        raise
    except ValueError as exc:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Code-bearing delegation requires an approved project checkpoint.",
            {"reason_code": "project_checkpoint_unavailable"},
        ) from exc
    if checkpoint is None:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Code-bearing delegation requires an approved project checkpoint.",
            {"reason_code": "project_checkpoint_unavailable"},
        )
    if not repository_project_launch_approved(checkpoint):
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Code-bearing delegation requires an approved project.",
            {"reason_code": "project_launch_unapproved"},
        )
    repository = project_workspace(checkpoint.project_run.workspace_ref)
    if not (repository / ".git").exists():
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Code-bearing delegation requires an approved Git project.",
            {"reason_code": "project_repository_unavailable"},
        )
    verification_commands = (
        checkpoint.project_run.execution_selectors.verification_commands
    )
    if not verification_commands:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Code-bearing delegation requires approved project verification.",
            {"reason_code": "project_verifier_unavailable"},
        )
    return (
        repository,
        verification_commands,
        checkpoint.project_run.execution_selectors.verification_timeout_seconds,
    )


def allowed_security_repair_tools(*, child: bool, readonly: bool) -> frozenset[str]:
    tools = SECURITY_REPAIR_TOOLS
    if child:
        tools = tools - {MODEL_TASK_DELEGATE}
    if readonly:
        tools = tools - SECURITY_REPAIR_WRITE_TOOLS
    return tools


def security_repair_tool_names(
    manager: TaskManager | None,
    *,
    task_id: str | None,
    agent_id: str,
    child_binding: str | None = None,
) -> frozenset[str] | None:
    binding = json.loads(child_binding) if child_binding else None
    if binding is not None:
        task_id = binding["task_id"]
    if manager is None or not task_id:
        return None
    task = manager.get_task(task_id)
    if task is None:
        return None
    latest = manager.get_latest_checkpoint(task_id)
    if latest is None or "security_repair" not in latest[1].get("payload", {}):
        return None
    if binding is not None:
        if not security_repair_child_matches(
            task, latest[1]["checkpoint_id"], agent_id, binding
        ):
            return None
        readonly = task.metadata["security_repair_child"]["readonly"]
    else:
        if task.agent_id != agent_id:
            return None
        readonly = True
    return allowed_security_repair_tools(child=binding is not None, readonly=readonly)


def security_repair_child_matches(
    task: TaskLifecycleRecord,
    checkpoint_id: str,
    agent_id: str,
    binding: Mapping[str, str],
) -> bool:
    active = task.metadata.get("security_repair_child")
    return (
        isinstance(active, dict)
        and binding
        == {
            "task_id": task.task_id,
            "binding_id": active["binding_id"],
            "parent_agent_id": active["parent_agent_id"],
            "target_agent_id": active["target_agent_id"],
        }
        and active["checkpoint_id"] == checkpoint_id
        and active["target_agent_id"] == agent_id
    )


@contextmanager
def security_repair_child_scope(
    manager: TaskManager,
    task_id: str,
    parent_agent_id: str,
    target_agent_id: str,
    workspace: Path,
    *,
    readonly: bool = False,
) -> Iterator[dict[str, str]]:
    latest = manager.get_latest_checkpoint(task_id)
    checkpoint = ProjectCheckpoint.model_validate(latest[1])
    binding_id = uuid4().hex
    active = {
        "binding_id": binding_id,
        "checkpoint_id": checkpoint.checkpoint_id,
        "parent_agent_id": parent_agent_id,
        "target_agent_id": target_agent_id,
        "workspace": str(workspace.resolve()),
        "readonly": readonly,
    }
    manager.mutate_task_metadata(
        task_id=task_id,
        mutate=lambda metadata: {**metadata, "security_repair_child": active},
    )

    def clear_binding(metadata: dict[str, Any]) -> dict[str, Any]:
        if metadata.get("security_repair_child") == active:
            metadata.pop("security_repair_child")
        return metadata

    try:
        yield {"task_id": task_id, "binding_id": binding_id}
    finally:
        manager.mutate_task_metadata(task_id=task_id, mutate=clear_binding)


def _repository_decision_approved(
    checkpoint: ProjectCheckpoint,
    decision_name: str,
) -> bool:
    lifecycle = checkpoint.payload.get(REPOSITORY_LIFECYCLE_PAYLOAD_KEY)
    if not isinstance(lifecycle, Mapping):
        return False
    objective = lifecycle.get(checkpoint.project_run.objective_ledger_ref)
    log = lifecycle.get(checkpoint.project_run.operator_decision_log_ref)
    if not isinstance(objective, Mapping) or not isinstance(log, Mapping):
        return False
    approved_objective = objective.get("objective")
    return objective.get("approval") == "approved" and any(
        isinstance(decision, Mapping)
        and decision.get("decision") == decision_name
        and decision.get("objective") == approved_objective
        for decision in cast(list[object], log.get("decisions") or [])
    )


def repository_project_launch_approved(checkpoint: ProjectCheckpoint) -> bool:
    return _repository_decision_approved(checkpoint, "project_launch_approved")


def repository_release_tools_approved(checkpoint: ProjectCheckpoint) -> bool:
    return repository_project_launch_approved(
        checkpoint
    ) and _repository_decision_approved(
        checkpoint,
        "project_release_tools_approved",
    )


def load_project_policy_state(
    task_manager: TaskManager,
    *,
    task_id: str,
) -> ProjectPolicyState | None:
    record = task_manager.get_task(task_id)
    if record is None:
        raise KeyError(f"task not found: {task_id}")
    return policy_from_metadata(record.metadata)


def policy_from_metadata(metadata: Mapping[str, Any]) -> ProjectPolicyState | None:
    raw = metadata.get(_PROJECT_POLICY_METADATA_KEY)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("project policy metadata must be an object")
    return ProjectPolicyState.model_validate(raw)


def save_project_policy_state(
    task_manager: TaskManager,
    policy_state: ProjectPolicyState,
) -> ProjectPolicyState:
    def replace(current: ProjectPolicyState) -> ProjectPolicyState:
        if current.updated_at_ms != policy_state.updated_at_ms:
            raise ValueError("project policy changed")
        return policy_state

    return _mutate_policy(
        task_manager, policy_state.task_id, replace, initial=policy_state
    )


def _store_policy(metadata: dict[str, Any], state: ProjectPolicyState) -> None:
    if state.project_run_id != metadata.get("project_run_id"):
        raise ValueError("project policy belongs to a different run")
    refreshed = state.model_copy(
        update={"updated_at_ms": max(now_ms(), state.updated_at_ms + 1)}
    )
    metadata[_PROJECT_POLICY_METADATA_KEY] = refreshed.model_dump(mode="json")


def _mutate_policy(
    task_manager: TaskManager,
    task_id: str,
    change: Callable[[ProjectPolicyState], ProjectPolicyState],
    *,
    initial: ProjectPolicyState | None = None,
) -> ProjectPolicyState:
    def mutate(metadata: dict[str, Any]) -> dict[str, Any]:
        state = policy_from_metadata(metadata)
        if state is None:
            state = initial or build_project_policy_state(task_manager, task_id=task_id)
        _store_policy(metadata, change(state))
        return metadata

    record = task_manager.mutate_task_metadata(task_id=task_id, mutate=mutate)
    return ProjectPolicyState.model_validate(
        record.metadata[_PROJECT_POLICY_METADATA_KEY]
    )


def build_project_policy_state(
    task_manager: TaskManager,
    *,
    task_id: str,
    budget: ProjectBudgetPolicy | None = None,
    denied_tool_names: tuple[str, ...] = (),
) -> ProjectPolicyState:
    record = task_manager.get_task(task_id)
    if record is None:
        raise KeyError(f"task not found: {task_id}")
    project_run_id = str(record.metadata.get("project_run_id") or "").strip()
    if not project_run_id:
        raise ValueError("task is not linked to a project run")
    return ProjectPolicyState(
        task_id=task_id,
        project_run_id=project_run_id,
        denied_tool_names=tuple(
            sorted({name.strip() for name in denied_tool_names if name.strip()})
        ),
        budget=budget or ProjectBudgetPolicy(),
    )


def issue_project_permission_grant(
    task_manager: TaskManager,
    *,
    task_id: str,
    grant_id: str,
    tool_name: str,
    scope: str,
    expires_at_ms: int,
    destructive_allowed: bool = False,
    max_uses: int | None = None,
    reason: str | None = None,
    issued_at_ms: int | None = None,
) -> ProjectPolicyState:
    issued = now_ms() if issued_at_ms is None else int(issued_at_ms)
    grant = ProjectPermissionGrant(
        grant_id=grant_id,
        tool_name=_normalize_project_tool_name(tool_name),
        scope=str(scope or "").strip(),
        issued_at_ms=issued,
        expires_at_ms=expires_at_ms,
        destructive_allowed=destructive_allowed,
        max_uses=max_uses,
        reason=str(reason or "").strip() or None,
    )

    def issue(state: ProjectPolicyState) -> ProjectPolicyState:
        grants = tuple(
            existing for existing in state.grants if existing.grant_id != grant.grant_id
        ) + (grant,)
        return state.model_copy(update={"grants": grants})

    return _mutate_policy(task_manager, task_id, issue)


def project_tool_denied(state: ProjectPolicyState | None, tool_name: str) -> bool:
    if state is None:
        return False
    return _normalize_project_tool_name(tool_name) in {
        _normalize_project_tool_name(name) for name in state.denied_tool_names
    }


def evaluate_project_permission(
    task_manager: TaskManager,
    *,
    task_id: str,
    tool_name: str,
    scope: str,
    destructive: bool = False,
    at_ms: int | None = None,
) -> ProjectPermissionCheckResult:
    return _check_permission(
        load_project_policy_state(task_manager, task_id=task_id),
        tool_name,
        scope,
        destructive=destructive,
        at_ms=at_ms,
    )


def _check_permission(
    state: ProjectPolicyState | None,
    tool_name: str,
    scope: str,
    *,
    destructive: bool = False,
    at_ms: int | None = None,
) -> ProjectPermissionCheckResult:
    normalized_tool = _normalize_project_tool_name(tool_name)
    normalized_scope = str(scope or "").strip()
    if not normalized_scope:
        raise ValueError("scope is required")
    if state is None:
        return ProjectPermissionCheckResult(
            decision=ProjectPermissionDecision.APPROVAL_REQUIRED,
            tool_name=normalized_tool,
            scope=normalized_scope,
            reason="project policy state is not configured",
        )
    if project_tool_denied(state, normalized_tool):
        return ProjectPermissionCheckResult(
            decision=ProjectPermissionDecision.DENIED,
            tool_name=normalized_tool,
            scope=normalized_scope,
            reason="tool is denied by project policy",
        )

    now = now_ms() if at_ms is None else int(at_ms)
    grant = _matching_grant(state, normalized_tool, normalized_scope)
    if grant is not None:
        if now >= grant.expires_at_ms:
            return ProjectPermissionCheckResult(
                decision=ProjectPermissionDecision.EXPIRED,
                tool_name=normalized_tool,
                scope=normalized_scope,
                grant_id=grant.grant_id,
                reason="grant expired",
                expires_at_ms=grant.expires_at_ms,
            )
        if grant.max_uses is not None and grant.uses >= grant.max_uses:
            return ProjectPermissionCheckResult(
                decision=ProjectPermissionDecision.EXPIRED,
                tool_name=normalized_tool,
                scope=normalized_scope,
                grant_id=grant.grant_id,
                reason="grant use limit exhausted",
                expires_at_ms=grant.expires_at_ms,
            )
        if destructive and (
            state.budget.destructive_requires_confirmation
            and not grant.destructive_allowed
        ):
            return ProjectPermissionCheckResult(
                decision=ProjectPermissionDecision.DENIED,
                tool_name=normalized_tool,
                scope=normalized_scope,
                grant_id=grant.grant_id,
                reason="destructive action requires an explicit destructive grant",
                expires_at_ms=grant.expires_at_ms,
            )
        return ProjectPermissionCheckResult(
            decision=ProjectPermissionDecision.ALLOWED,
            tool_name=normalized_tool,
            scope=normalized_scope,
            grant_id=grant.grant_id,
            reason="matched project permission grant",
            expires_at_ms=grant.expires_at_ms,
        )

    return ProjectPermissionCheckResult(
        decision=ProjectPermissionDecision.APPROVAL_REQUIRED,
        tool_name=normalized_tool,
        scope=normalized_scope,
        reason="no matching project permission grant",
    )


def consume_project_permission_grant(
    task_manager: TaskManager,
    *,
    task_id: str,
    grant_id: str,
) -> ProjectPolicyState:
    return _mutate_policy(task_manager, task_id, lambda state: _debit(state, grant_id))


def debit_project_permission(
    record: TaskLifecycleRecord,
    permission: ProjectPermissionCheckResult,
    preflight: ProjectPolicyState | None,
) -> ProjectPermissionGrant:
    state = policy_from_metadata(record.metadata)
    tool, scope = permission.tool_name, permission.scope
    current = _check_permission(state, tool, scope)
    grant = _matching_grant(state, tool, scope) if state else None
    if (
        current != permission
        or not current.allowed
        or not current.grant_id
        or state is None
        or preflight is None
        or grant is None
        or not grant.covers_use(_matching_grant(preflight, tool, scope))
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Project permission changed.",
            {"reason_code": "project_permission_changed"},
        )
    debited = _debit(state, current.grant_id)
    _store_policy(record.metadata, debited)
    return next(grant for grant in debited.grants if grant.grant_id == current.grant_id)


def _matching_grant(
    state: ProjectPolicyState, tool: str, scope: str
) -> ProjectPermissionGrant | None:
    return next(
        (
            grant
            for grant in reversed(state.grants)
            if grant.tool_name == tool and grant.scope == scope
        ),
        None,
    )


def _debit(state: ProjectPolicyState, grant_id: str) -> ProjectPolicyState:
    grants: list[ProjectPermissionGrant] = []
    found = False
    for grant in state.grants:
        if grant.grant_id != grant_id:
            grants.append(grant)
            continue
        found = True
        if grant.max_uses is not None and grant.uses >= grant.max_uses:
            raise ValueError("project permission grant use limit exhausted")
        grants.append(grant.model_copy(update={"uses": grant.uses + 1}))
    if not found:
        raise KeyError(f"project permission grant not found: {grant_id}")
    return state.model_copy(update={"grants": tuple(grants)})


def _normalize_project_tool_name(tool_name: str) -> str:
    normalized = str(tool_name or "").strip().lower()
    if not normalized:
        raise ValueError("tool_name is required")
    return normalized


__all__ = [
    "build_project_policy_state",
    "consume_project_permission_grant",
    "evaluate_project_permission",
    "issue_project_permission_grant",
    "load_project_policy_state",
    "project_tool_denied",
    "repository_project_launch_approved",
    "repository_release_tools_approved",
    "save_project_policy_state",
]
