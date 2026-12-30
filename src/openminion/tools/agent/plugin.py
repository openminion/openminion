import hashlib
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from openminion.base.logging import get_logger
from openminion.modules.artifact.errors import ArtifactCtlError
from openminion.modules.runtime.sync import is_turn_cancelled
from openminion.modules.tool.contracts.model_ids import (
    MODEL_AGENT_GET,
    MODEL_AGENT_LIST,
    MODEL_TASK_DELEGATE,
)
from openminion.modules.tool.contracts.schemas import ErrorCode
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.registry import ToolRegistry
from openminion.modules.tool.registry.catalog import ToolSpec
from openminion.modules.tool.runtime import RuntimeContext
from openminion.modules.tool.runtime.environment import (
    storage_path_from_context,
)
from openminion.modules.brain.execution.worktree_children import (
    ChildWorktreeLease,
    accept_child_worktree_artifact,
    allocate_delegated_worktree,
    finalize_delegated_worktree,
    load_child_worktree_record,
    reject_child_worktree_artifact,
    require_child_parent,
    require_project_cycle_fence,
    save_child_worktree_record,
)
from openminion.modules.task import (
    TestEvidence,
    TestEvidenceStatus,
)
from openminion.modules.task.project.policy import (
    code_bearing_project_inputs,
    security_repair_child_scope,
)
from openminion.modules.task.project.models import SecurityRepairContext
from openminion.modules.task.project.verification import (
    check_security_repair_files,
    run_project_verification_commands,
)
from openminion.modules.telemetry.events.catalog import (
    AGENT_HANDOFF_COMPLETED,
    AGENT_HANDOFF_FAILED,
    AGENT_HANDOFF_STARTED,
)
from openminion.modules.telemetry.events.module import emit_module_telemetry


_LOG = get_logger("tools.agent")


class AgentListArgs(BaseModel):
    status: str = Field(
        default="",
        description=(
            "Optional status filter (e.g. 'registered', 'stopped'). "
            "Empty string returns all agents."
        ),
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Max agents to return (1..200).",
    )


class AgentGetArgs(BaseModel):
    agent_id: str = Field(
        ...,
        min_length=1,
        description="Exact agent identifier to look up.",
    )


class TaskDelegateArgs(BaseModel):
    """Delegate the instruction to exactly agent_id, without capability inference."""

    mode: str = Field(
        default="sync",
        description=(
            'Omitting mode starts sync work; for artifact review set mode="review". '
            "child_artifact and review_criteria do not select mode. "
            'After passing review, mode="accept" integrates; mode="reject" discards. '
            "Use sync or async to start child work with agent_id and instruction. "
            "list shows recent work; status/result/cancel require task_id; resume is unsupported. "
            "review requires agent_id, instruction, child_artifact, and review_criteria; "
            "accept/reject require child_artifact. There is no create mode."
        ),
    )
    agent_id: str = Field(
        default="",
        description=(
            "Exact sync/async/review agent_id. Call agent.list first unless an exact "
            "visible agent_id is supplied; never invent a role name or alias."
        ),
    )
    instruction: str = Field(
        default="",
        description=(
            "Required for sync, async, and review: the work instruction or exact "
            "review objective, supplied separately from review_criteria. For "
            "code_bearing work, name files relative to the repository; do not "
            "prescribe the parent workspace path. The runtime supplies the "
            "isolated checkout. Request edits and a change summary from the child; "
            "the runtime creates the child artifact after the child returns."
        ),
    )
    task_id: str = Field(
        default="",
        description="An async task/job handle for status, result, resume, or cancel.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Maximum recent owned delegations returned by list (1..200).",
    )
    timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=3600,
        description="Per-call timeout for the delegated turn.",
    )
    child_permission_mode: str = Field(
        default="",
        description=(
            "Optional narrower permission mode for sync/async child work. "
            "The only explicit value is readonly; omission inherits the parent mode."
        ),
    )
    child_artifact: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "JSON object returned as child_artifact, not an alias string. "
            "record_alias is required for review/accept/reject."
        ),
        json_schema_extra={
            "properties": {
                "record_alias": {"type": "string"},
                "target_digest": {"type": "string"},
                "integration_status": {"type": "string"},
            }
        },
    )
    workspace_root: str = Field(
        default="",
        description=(
            "Legacy input; artifact disposition uses its owner-bound repository."
        ),
    )
    review_criteria: list[str] = Field(
        default_factory=list,
        description=(
            "Required nonempty criteria for read-only review; these do not replace "
            "instruction, which supplies the review objective."
        ),
    )
    repository_instructions: str = Field(
        default="",
        description="Repository instructions the reviewer must apply.",
    )
    code_bearing: bool = Field(
        default=False,
        description=(
            "Set true for synchronous repository edits that must run in an isolated "
            "child worktree and return a durable child_artifact for review. "
            "Child edits remain isolated and the parent checkout is unchanged "
            "until review succeeds and accept is explicitly called."
        ),
    )

    @model_validator(mode="after")
    def _validate_action_fields(self) -> "TaskDelegateArgs":
        normalized_mode = self.mode.strip().lower()
        allowed = frozenset(
            "sync async list status result inspect resume cancel review accept reject".split()
        )
        if normalized_mode not in allowed:
            raise ValueError(
                "mode must be one of: sync, async, list, status, result, inspect, "
                "resume, cancel, review, accept, reject"
            )
        self.mode = normalized_mode
        child_permission_mode = self.child_permission_mode.strip().lower()
        if child_permission_mode and child_permission_mode != "readonly":
            raise ValueError("child_permission_mode must be readonly when provided")
        if child_permission_mode and normalized_mode not in {"sync", "async"}:
            raise ValueError(
                "child_permission_mode is only valid for sync/async delegation"
            )
        if child_permission_mode and self.code_bearing:
            raise ValueError(
                "child_permission_mode is not valid for code-bearing delegation"
            )
        self.child_permission_mode = child_permission_mode
        if normalized_mode in {"sync", "async"}:
            if not self.agent_id.strip() or not self.instruction.strip():
                raise ValueError(
                    "agent_id and instruction are required for sync/async delegation"
                )
            if self.code_bearing and normalized_mode != "sync":
                raise ValueError("code-bearing delegation requires sync mode")
        elif normalized_mode == "review":
            if (
                not self.agent_id.strip()
                or not self.instruction.strip()
                or not self.child_artifact
                or not self.review_criteria
            ):
                raise ValueError(
                    "agent_id, instruction, child_artifact, and review_criteria are "
                    "required for review"
                )
        elif normalized_mode in {"accept", "reject"}:
            if not self.child_artifact:
                raise ValueError("child_artifact is required for accept/reject")
        elif normalized_mode != "list" and not self.task_id.strip():
            raise ValueError(
                "task_id is required for status/result/inspect/resume/cancel"
            )
        return self


def _agent_record_to_dict(record: Any) -> dict[str, Any]:
    status = str(getattr(record, "status", "") or "").strip()
    return {
        "agent_id": getattr(record, "agent_id", ""),
        "display_name": getattr(record, "display_name", ""),
        "description": getattr(record, "description", ""),
        "config_path": getattr(record, "config_path", ""),
        "workspace_root": getattr(record, "workspace_root", ""),
        "tags": list(getattr(record, "tags", []) or []),
        "status": status,
        "configured": False,
        "registry_present": True,
        "hot": False,
        "heartbeat_active": False,
        "available": True,
        "running": False,
        "stopped": status in {"", "registered", "stopped", "starting", "stopping"},
        "unknown": False,
        "state": status or "registered",
        "capabilities": ["delegate.sync"],
        "registered_at": getattr(record, "registered_at", ""),
        "updated_at": getattr(record, "updated_at", ""),
    }


def _agent_payload_matches_status(agent: dict[str, Any], status: str) -> bool:
    normalized = status.lower()
    if not normalized:
        return True
    state = str(agent.get("state") or agent.get("status") or "").strip().lower()
    if state == normalized:
        return True
    value = agent.get(normalized)
    return bool(value) if isinstance(value, bool) else False


def _agents_from_runtime_query(ctx: RuntimeContext) -> list[dict[str, Any]] | None:
    query = getattr(ctx, "agent_query", None)
    if query is None:
        return None
    try:
        raw_agents = query()
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ToolRuntimeError(
            "EXEC_ERROR",
            f"Failed to query runtime agent discovery snapshot: {exc}",
            {"reason_code": "agent_query_exec_error"},
        ) from exc
    agents: list[dict[str, Any]] = []
    for raw in raw_agents or []:
        if isinstance(raw, dict):
            agents.append(dict(raw))
    return agents


def _resolve_agent_registry(ctx: RuntimeContext) -> Any | None:
    storage_path = storage_path_from_context(ctx)
    if not storage_path:
        return None
    try:
        from openminion.modules.storage.runtime.registry_store import (
            AgentRegistryStore,
        )
    except Exception:
        return None
    try:
        return AgentRegistryStore(storage_path)
    except Exception:
        return None


def _h_agent_list(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = AgentListArgs.model_validate(args)
    effective_limit = max(1, min(int(validated.limit), 200))
    status_filter = validated.status.strip()
    runtime_agents = _agents_from_runtime_query(ctx)
    if runtime_agents is not None:
        agents = [
            agent
            for agent in runtime_agents
            if _agent_payload_matches_status(agent, status_filter)
        ][:effective_limit]
        return {
            "ok": True,
            "agents": agents,
            "count": len(agents),
            "limit": effective_limit,
            "source": "runtime_agent_discovery",
        }

    registry = _resolve_agent_registry(ctx)
    if registry is None:
        return {
            "ok": True,
            "agents": [],
            "count": 0,
            "limit": int(validated.limit),
            "storage_unavailable": True,
            "source": "registry_compatibility_fallback",
        }
    try:
        rows = registry.list_agents(status=status_filter or None)
    except Exception as exc:
        raise ToolRuntimeError(
            "EXEC_ERROR",
            f"Failed to list agents: {exc}",
            {"reason_code": "agent_registry_exec_error"},
        ) from exc
    agents = [_agent_record_to_dict(row) for row in rows[:effective_limit]]
    return {
        "ok": True,
        "agents": agents,
        "count": len(agents),
        "limit": effective_limit,
        "source": "registry_compatibility_fallback",
    }


def _h_agent_get(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = AgentGetArgs.model_validate(args)
    agent_id = validated.agent_id.strip()
    runtime_agents = _agents_from_runtime_query(ctx)
    if runtime_agents is not None:
        for agent in runtime_agents:
            if str(agent.get("agent_id", "") or "").strip() == agent_id:
                return {
                    "ok": True,
                    "agent": agent,
                    "source": "runtime_agent_discovery",
                }
        raise ToolRuntimeError(
            "NOT_FOUND",
            f"Agent {agent_id!r} is not visible in the current runtime",
            {"reason_code": "agent_not_found", "agent_id": agent_id},
        )

    registry = _resolve_agent_registry(ctx)
    if registry is None:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Agent registry storage is not configured",
            {
                "reason_code": "agent_registry_unconfigured",
                "agent_id": agent_id,
            },
        )
    try:
        record = registry.get_agent(agent_id)
    except Exception as exc:
        raise ToolRuntimeError(
            "EXEC_ERROR",
            f"Failed to look up agent: {exc}",
            {"reason_code": "agent_registry_exec_error", "agent_id": agent_id},
        ) from exc
    if record is None:
        raise ToolRuntimeError(
            "NOT_FOUND",
            f"Agent {agent_id!r} is not registered",
            {"reason_code": "agent_not_found", "agent_id": agent_id},
        )
    return {
        "ok": True,
        "agent": _agent_record_to_dict(record),
        "source": "registry_compatibility_fallback",
    }


_TASK_DELEGATE_NOT_FOUND_CODES = frozenset(
    {
        "AGENT_NOT_FOUND",
        "ROUTE_NOT_FOUND",
        "A2A_ROUTE_NOT_FOUND",
        "TARGET_NOT_FOUND",
        "NO_ROUTE",
        "A2A_JOB_NOT_FOUND",
        "A2A_JOB_POLL_FAILED",
        "A2A_JOB_CANCEL_FAILED",
    }
)


def _task_delegate_error_code(result_error_code: str, *, status: str) -> ErrorCode:
    code = result_error_code.strip()
    if code in _TASK_DELEGATE_NOT_FOUND_CODES:
        return "NOT_FOUND"
    if code == "TASK_DELEGATE_INVALID_ARGS":
        return "INVALID_ARGUMENT"
    if status.strip() == "running":
        return "EXEC_ERROR"
    return "UPSTREAM_ERROR"


def _validate_delegate_target(args: TaskDelegateArgs, ctx: RuntimeContext) -> None:
    if args.mode not in {"sync", "async", "review"}:
        return
    runtime_agents = _agents_from_runtime_query(ctx)
    if runtime_agents is None:
        return
    available_agent_ids = sorted(
        {
            str(agent.get("agent_id", "") or "").strip()
            for agent in runtime_agents
            if str(agent.get("agent_id", "") or "").strip()
        }
    )
    if args.agent_id in available_agent_ids:
        return
    raise ToolRuntimeError(
        "NOT_FOUND",
        (
            f"Target agent {args.agent_id!r} is not visible. "
            "Call agent.list and retry with one exact agent_id. "
            f"Available agent_ids: {available_agent_ids}"
        ),
        {
            "reason_code": "agent_not_found",
            "agent_id": args.agent_id,
            "available_agent_ids": available_agent_ids,
        },
    )


def _bind_delegate_observability(ctx: RuntimeContext, seam: Any) -> None:
    policy = getattr(ctx, "policy", None)
    context_metadata = getattr(policy, "raw", {}).get("context_metadata", {})
    if not isinstance(context_metadata, dict):
        context_metadata = {}
    bind = getattr(seam, "bind_observability", None)
    if callable(bind):
        bind(
            session_id=str(
                getattr(ctx, "telemetry_session_id", "")
                or getattr(ctx, "session_id", "")
                or ""
            ),
            turn_id=str(getattr(ctx, "telemetry_turn_id", "") or ""),
            invocation_id=str(context_metadata.get("invocation_id") or ""),
            execution_id=str(context_metadata.get("execution_id") or ""),
            traceparent=str(context_metadata.get("traceparent") or ""),
            tracestate=str(context_metadata.get("tracestate") or ""),
        )


def _h_task_delegate(args: dict[str, Any], ctx: RuntimeContext) -> dict[str, Any]:
    validated = TaskDelegateArgs.model_validate(args)
    if validated.mode in {"accept", "reject"}:
        return _handle_child_artifact_disposition(validated, ctx)

    seam = getattr(ctx, "a2a_delegate_api", None)
    if seam is None:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            (
                "Sub-agent delegation is not available in this runtime. "
                "task.delegate requires an A2A delegation seam, which is not "
                "configured here."
            ),
            {
                "reason_code": "task_delegate_seam_unavailable",
                "agent_id": validated.agent_id,
            },
        )

    _validate_delegate_target(validated, ctx)
    _bind_delegate_observability(ctx, seam)

    if validated.mode == "review":
        return _handle_child_artifact_review(validated, ctx, seam)
    if validated.mode == "list":
        result = seam.list_recent(limit=validated.limit)
    elif validated.mode == "inspect":
        result = seam.inspect(task_id=validated.task_id)
    elif validated.mode in {"status", "result"}:
        result = seam.status(task_id=validated.task_id)
    elif validated.mode == "resume":
        result = seam.resume(task_id=validated.task_id)
    elif validated.mode == "cancel":
        result = seam.cancel(task_id=validated.task_id)
    else:
        if validated.code_bearing:
            return _handle_code_bearing_delegate(validated, ctx, seam)
        delegate_kwargs = {
            "agent_id": validated.agent_id,
            "instruction": validated.instruction,
            "timeout_seconds": validated.timeout_seconds,
            "permission_mode": validated.child_permission_mode
            or str(getattr(ctx, "permission_mode", "ask") or "ask"),
            "workspace_root": str(getattr(ctx, "workspace", "") or "").strip(),
            "cwd": str(getattr(ctx, "workspace", "") or "").strip(),
        }
        if validated.mode != "sync":
            delegate_kwargs["mode"] = validated.mode
        result = seam.delegate(**delegate_kwargs)

    if result.ok:
        payload = {
            "ok": True,
            "agent_id": result.target_agent_id or validated.agent_id,
            "mode": validated.mode,
            "status": result.status,
            "content": result.content,
            "outputs": dict(result.outputs or {}),
            "trace_id": result.trace_id,
            "task_id": result.task_id,
        }
        if validated.child_permission_mode:
            payload["child_permission_mode"] = validated.child_permission_mode
        return payload

    raise ToolRuntimeError(
        _task_delegate_error_code(result.error_code, status=result.status),
        result.error_message or "Delegation failed.",
        {
            "reason_code": "task_delegate_failed",
            "agent_id": validated.agent_id,
            "target_agent_id": result.target_agent_id,
            "delegate_status": result.status,
            "delegate_error_code": result.error_code,
            "trace_id": result.trace_id,
            "task_id": result.task_id,
        },
    )


def _handle_code_bearing_delegate(
    args: TaskDelegateArgs,
    ctx: RuntimeContext,
    seam: Any,
) -> dict[str, Any]:
    artifactctl, repository, verification_commands, verification_timeout = (
        _code_bearing_project_inputs(ctx)
    )
    fence = require_project_cycle_fence(
        ctx.task_manager, ctx.project_task_id, ctx.agent_id
    )
    subtask_id = f"delegate-{uuid4().hex[:12]}"
    lease = allocate_delegated_worktree(
        workspace_root=str(repository),
        subtask_id=subtask_id,
    )
    result, evidence = _delegate_and_verify_code(
        args,
        ctx,
        seam,
        lease,
        verification_commands,
        verification_timeout,
    )
    passed = bool(evidence) and all(
        item.status == TestEvidenceStatus.PASSED for item in evidence
    )
    verifier_refs = [
        "child-verifier:"
        + hashlib.sha256(item.model_dump_json().encode("utf-8")).hexdigest()
        for item in evidence
    ]
    trace_id = str(
        getattr(ctx, "telemetry_turn_id", None) or result.trace_id or subtask_id
    ).strip()
    child_record = finalize_delegated_worktree(
        lease=lease,
        artifactctl=artifactctl,
        session_id=str(ctx.session_id or "").strip(),
        trace_id=trace_id,
        agent_id=args.agent_id,
        status="completed" if passed else "verification_failed",
        validation={
            "passed": passed,
            "verifier_refs": verifier_refs,
            "evidence": [item.model_dump(mode="json") for item in evidence],
        },
    )
    if child_record["integration_status"] == "pending_parent_review":
        child_record.update(
            parent_agent_id=ctx.agent_id,
            project_task_id=ctx.project_task_id,
            cycle_fence=fence,
            parent_joined=passed and not is_turn_cancelled(),
        )
        save_child_worktree_record(artifactctl, child_record)
    child_artifact = {
        "record_alias": child_record.get("record_alias", ""),
        "target_digest": child_record.get("target_digest", ""),
        "integration_status": child_record.get("integration_status", ""),
    }
    if not passed:
        raise ToolRuntimeError(
            "EXEC_ERROR",
            "Code-bearing delegated work did not pass its verifier.",
            {
                "reason_code": "child_verification_failed",
                "child_artifact": child_artifact,
            },
        )
    if child_record.get("integration_status") != "pending_parent_review":
        raise ToolRuntimeError(
            "EXEC_ERROR",
            "Code-bearing delegated work did not produce a reviewable artifact.",
            {
                "reason_code": "child_artifact_unavailable",
                "child_artifact": child_artifact,
            },
        )
    return {
        "ok": True,
        "agent_id": args.agent_id,
        "mode": "sync",
        "status": "success",
        "summary": (
            "Child edits passed verification in an isolated checkout; the parent "
            "checkout is unchanged. Use the returned child_artifact with "
            "task.delegate mode=review, then explicit mode=accept after a passing review."
        ),
        "child_artifact": child_artifact,
        "content": result.content,
        "outputs": {**dict(result.outputs or {}), "child_artifact": child_artifact},
        "trace_id": result.trace_id,
        "task_id": result.task_id,
    }


def _code_bearing_project_inputs(
    ctx: RuntimeContext,
) -> tuple[Any, Path, tuple[str, ...], int]:
    artifactctl = getattr(ctx, "artifactctl", None)
    if artifactctl is None:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Code-bearing delegation requires ArtifactCtl.",
            {"reason_code": "artifactctl_unavailable"},
        )
    repository, commands, timeout = code_bearing_project_inputs(
        getattr(ctx, "task_manager", None),
        str(getattr(ctx, "project_task_id", "") or "").strip(),
    )
    return artifactctl, repository, commands, timeout


def _delegate_and_verify_code(
    args: TaskDelegateArgs,
    ctx: RuntimeContext,
    seam: Any,
    lease: ChildWorktreeLease,
    verification_commands: tuple[str, ...],
    verification_timeout_seconds: int,
) -> tuple[Any, tuple[TestEvidence, ...]]:
    instruction = (
        f"{args.instruction}\n\n"
        f"The authoritative workspace for this task is {lease.worktree}. "
        "Use repository-relative file paths in this isolated checkout. Parent "
        "source paths are references only; do not use them as the working directory. "
        "You are the implementation child. Make the requested edits directly "
        "without delegating further, then return a concise change summary. "
        "After you return, the runtime verifies the checkout and creates the "
        "child artifact; the parent owns review and acceptance."
    )
    completed = False
    try:
        with (
            security_repair_child_scope(
                ctx.task_manager,
                ctx.project_task_id,
                ctx.agent_id,
                args.agent_id,
                lease.worktree,
            )
            if _security_repair_context(ctx) is not None
            else nullcontext(None)
        ) as binding:
            result = seam.delegate(
                agent_id=args.agent_id,
                instruction=instruction,
                timeout_seconds=args.timeout_seconds,
                permission_mode=ctx.base_permission_mode,
                permission_overrides=ctx.permission_overrides,
                workspace_root=str(lease.worktree),
                cwd=str(lease.worktree),
                **({"security_repair_binding": binding} if binding is not None else {}),
            )
        if not result.ok:
            raise ToolRuntimeError(
                _task_delegate_error_code(result.error_code, status=result.status),
                result.error_message or "Delegation failed.",
                {
                    "reason_code": "task_delegate_failed",
                    "agent_id": args.agent_id,
                    "delegate_error_code": result.error_code,
                    "trace_id": result.trace_id,
                },
            )
        repair = _security_repair_context(ctx)
        if repair is not None:
            check_security_repair_files(repair, lease.worktree)
        evidence = run_project_verification_commands(
            verification_commands,
            workspace=lease.worktree,
            timeout_seconds=verification_timeout_seconds,
        )
        completed = True
        return result, evidence
    finally:
        if not completed:
            lease.isolator.release()


def _security_repair_context(ctx: RuntimeContext) -> SecurityRepairContext | None:
    policy = getattr(ctx, "policy", None)
    raw = getattr(policy, "raw", {}).get("context_metadata", {}).get("security_repair")
    return SecurityRepairContext.model_validate(raw) if raw is not None else None


def _handle_child_artifact_disposition(
    args: TaskDelegateArgs, ctx: RuntimeContext
) -> dict[str, Any]:
    artifactctl = getattr(ctx, "artifactctl", None)
    if artifactctl is None:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Child artifact disposition requires ArtifactCtl.",
            {"reason_code": "artifactctl_unavailable"},
        )
    record = _load_owned_child_record(args.child_artifact, ctx, artifactctl)
    review = record.get("review_receipt")
    disposition_payload = {
        "handoff_id": str(uuid4()),
        "handoff_kind": "child_artifact_disposition",
        "handoff_role": "caller",
        "target_agent": str(
            review.get("reviewer_agent_id") if isinstance(review, dict) else ""
        ),
        "target_digest": str(record.get("target_digest") or ""),
        "disposition_outcome": args.mode,
    }
    _emit_child_disposition(
        ctx, AGENT_HANDOFF_STARTED, disposition_payload, status="started"
    )
    if args.mode == "reject":
        result = reject_child_worktree_artifact(record=record, artifactctl=artifactctl)
    else:
        repair = _security_repair_context(ctx)
        if repair is not None:
            if (
                Path(str(record.get("repository") or "")).resolve()
                != Path(repair.repository).resolve()
            ):
                raise ToolRuntimeError(
                    "POLICY_DENIED",
                    "Child artifact belongs to another repair workspace",
                )
            check_security_repair_files(repair, Path(repair.repository))
        result = accept_child_worktree_artifact(
            repo_root=record["repository"],
            record=record,
            artifactctl=artifactctl,
            task_manager=getattr(ctx, "task_manager", None),
            allowed_paths=repair.write_paths if repair is not None else None,
        )
    if result.get("ok") is True:
        record_alias = save_child_worktree_record(artifactctl, record)
        record_ref = artifactctl.alias_resolve(record_alias).ref
        _emit_child_disposition(
            ctx, AGENT_HANDOFF_COMPLETED, disposition_payload, status="completed"
        )
        return {"ok": True, "mode": args.mode, **result, "artifact_refs": [record_ref]}
    _emit_child_disposition(
        ctx,
        AGENT_HANDOFF_FAILED,
        {
            **disposition_payload,
            "disposition_outcome": "denied",
            "reason": str(result.get("status") or "disposition_blocked"),
        },
        status="failed",
    )
    raise ToolRuntimeError(
        "POLICY_DENIED",
        "Child artifact disposition was blocked.",
        {"reason_code": str(result.get("status") or "disposition_blocked"), **result},
    )


def _handle_child_artifact_review(
    args: TaskDelegateArgs,
    ctx: RuntimeContext,
    seam: Any,
) -> dict[str, Any]:
    artifactctl = getattr(ctx, "artifactctl", None)
    if artifactctl is None:
        raise ToolRuntimeError(
            "DEPENDENCY_MISSING",
            "Child artifact review requires ArtifactCtl.",
            {"reason_code": "artifactctl_unavailable"},
        )
    record = _load_owned_child_record(args.child_artifact, ctx, artifactctl)
    if record.get("integration_status") != "pending_parent_review":
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Child artifact was already accepted or rejected.",
            {"reason_code": "artifact_already_disposed"},
        )
    validation = record.get("validation")
    verifier_refs = (
        list(validation.get("verifier_refs") or [])
        if isinstance(validation, dict) and validation.get("passed") is True
        else []
    )
    if not verifier_refs:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Child artifact review requires passing verifier evidence.",
            {"reason_code": "verification_failed"},
        )
    artifact = record["artifact"]
    with (
        security_repair_child_scope(
            ctx.task_manager,
            ctx.project_task_id,
            ctx.agent_id,
            args.agent_id,
            Path(str(record["repository"])),
            readonly=True,
        )
        if _security_repair_context(ctx) is not None
        else nullcontext(None)
    ) as binding:
        result = seam.review_readonly(
            reviewer_agent_id=args.agent_id,
            objective=args.instruction,
            criteria=args.review_criteria,
            readable_base_repository=str(record.get("repository") or ""),
            bundle_ref=str(artifact.get("bundle_ref") or ""),
            target_digest=str(record.get("target_digest") or ""),
            diff=str(record.get("diff") or ""),
            verifier_refs=verifier_refs,
            repository_instructions=args.repository_instructions,
            timeout_seconds=args.timeout_seconds,
            **({"security_repair_binding": binding} if binding is not None else {}),
        )
    if not result.ok:
        raise ToolRuntimeError(
            _task_delegate_error_code(result.error_code, status=result.status),
            result.error_message or "Child artifact review failed.",
            {
                "reason_code": "child_artifact_review_failed",
                "delegate_error_code": result.error_code,
                "target_digest": str(record.get("target_digest") or ""),
            },
        )
    receipt = dict(result.outputs["review_receipt"])
    if record.get("project_task_id"):
        require_child_parent(ctx, record)
    record["review_receipt"] = receipt
    save_child_worktree_record(artifactctl, record)
    status = "passed" if receipt["passed"] is True else "correction_required"
    return {
        "ok": True,
        "mode": "review",
        "status": status,
        "summary": f"Review {status}; parent checkout unchanged until explicit mode=accept.",
        "agent_id": args.agent_id,
        "child_artifact": {
            "record_alias": record["record_alias"],
            "target_digest": record["target_digest"],
            "integration_status": record["integration_status"],
        },
        "review_receipt": receipt,
    }


def _load_owned_child_record(
    supplied: dict[str, Any],
    ctx: RuntimeContext,
    artifactctl: Any,
) -> dict[str, Any]:
    record_alias = str(supplied.get("record_alias") or "").strip()
    if not record_alias:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Child artifact operation requires its durable record alias.",
            {"reason_code": "missing_record_alias"},
        )
    try:
        record = load_child_worktree_record(artifactctl, record_alias)
    except (ArtifactCtlError, ValueError, OSError, KeyError) as exc:
        raise ToolRuntimeError(
            "NOT_FOUND",
            "Child artifact record was not found.",
            {"reason_code": "child_artifact_record_not_found"},
        ) from exc
    require_child_parent(ctx, record)
    digest = record.get("target_digest")
    if supplied.get("target_digest", digest) != digest:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Child artifact does not match the supplied digest.",
            {"reason_code": "target_digest_mismatch"},
        )
    return cast(dict[str, Any], record)


def _emit_child_disposition(
    ctx: RuntimeContext,
    event_type: str,
    payload: dict[str, Any],
    *,
    status: str,
) -> None:
    emit_module_telemetry(
        getattr(ctx, "telemetryctl", None),
        "emit_canonical_event",
        str(getattr(ctx, "telemetry_session_id", "") or ""),
        str(getattr(ctx, "telemetry_turn_id", "") or ""),
        event_type,
        payload,
        status=status,
        logger=_LOG,
    )


def register(registry: ToolRegistry) -> None:
    for name, args_model, handler in (
        (MODEL_AGENT_LIST, AgentListArgs, _h_agent_list),
        (MODEL_AGENT_GET, AgentGetArgs, _h_agent_get),
    ):
        registry.add(
            ToolSpec(
                name=name,
                args_model=args_model,
                handler=handler,
                min_scope="READ_ONLY",
                dangerous=False,
                idempotent=True,
                tags=("plugin", "agent", "delegation"),
                capabilities=("agent", "delegation"),
            )
        )
    registry.add(
        ToolSpec(
            name=MODEL_TASK_DELEGATE,
            args_model=TaskDelegateArgs,
            min_scope="WRITE_SAFE",
            handler=_h_task_delegate,
            dangerous=False,
            idempotent=False,
            tags=("plugin", "agent", "delegation"),
            capabilities=("agent", "delegation"),
            block_under_readonly=True,
        )
    )


__all__ = [
    "AgentGetArgs",
    "AgentListArgs",
    "TaskDelegateArgs",
    "_h_agent_get",
    "_h_agent_list",
    "_h_task_delegate",
    "register",
]
