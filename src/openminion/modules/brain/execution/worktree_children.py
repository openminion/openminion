"""Worktree isolation bridge for code-bearing orchestrate children."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
import copy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, cast

from openminion.base.time import utc_now
from openminion.modules.brain.execution.child_tasks import SubtaskResult, SubtaskSpec
from openminion.modules.brain.execution.loop_contracts import ExecutionContext
from openminion.modules.brain.loop.services import runner_from_context
from openminion.modules.brain.loop.rollouts import WorktreeIsolator
from openminion.modules.brain.loop.strategies.coding.verification import (
    CODING_VERIFIER_VERDICT_COMPLETE,
)
from openminion.modules.brain.schemas import WorkingState
from openminion.modules.runtime.sync import is_turn_cancelled
from openminion.modules.task.project.policy import code_bearing_project_inputs
from openminion.modules.tool.errors import ToolRuntimeError

if TYPE_CHECKING:
    from openminion.modules.task import TaskManager
    from openminion.modules.task.runtime.lifecycle import ProjectCycleClaim
    from openminion.modules.tool.runtime import RuntimeContext

_MODULE_STATE_KEY = "worktree_children"
_CHILD_STATE_KEY = "worktree_child"
_cycle_claim: ContextVar[ProjectCycleClaim | None] = ContextVar(
    "worktree_project_claim", default=None
)


@dataclass(slots=True)
class ChildWorktreeLease:
    isolator: WorktreeIsolator
    worktree: Path
    subtask_id: str
    base_revision: str
    cycle_fence: int | None = None


_MISSING = object()


def child_verifier_evidence(result: Any) -> dict[str, Any]:
    """Return verification evidence issued by the existing coding owner."""
    outputs = getattr(getattr(result, "action_result", None), "outputs", None)
    if not isinstance(outputs, dict):
        return {}
    verdict = str(outputs.get("coding.verifier_verdict") or "").strip()
    goal_id = str(outputs.get("coding.verifier_goal_id") or "").strip()
    result_count = int(outputs.get("coding.verifier_result_count") or 0)
    if verdict != CODING_VERIFIER_VERDICT_COMPLETE or not goal_id or result_count < 1:
        return {}
    return {"passed": True, "verifier_refs": [f"coding-verifier:{goal_id}"]}


def _module_bucket(state: WorkingState) -> dict[str, Any]:
    module_state = state.module_state
    bucket = module_state.get(_MODULE_STATE_KEY)
    if not isinstance(bucket, dict):
        bucket = {"version": 1, "children": [], "conflicts": []}
        module_state[_MODULE_STATE_KEY] = bucket
    bucket.setdefault("children", [])
    bucket.setdefault("conflicts", [])
    return bucket


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _git_input(
    repo: Path, *args: str, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        input=input_text,
        timeout=30,
    )


def _status_paths(worktree: Path) -> list[str]:
    result = _git(worktree, "status", "--short")
    paths: list[str] = []
    for line in result.stdout.splitlines():
        path = line[3:].strip()
        if path:
            paths.append(path)
    return sorted(dict.fromkeys(paths))


def _committed_paths(lease: ChildWorktreeLease) -> list[str]:
    result = _git(
        lease.worktree,
        "diff",
        "--name-only",
        lease.base_revision,
        "HEAD",
        "--",
    )
    return sorted(dict.fromkeys(result.stdout.splitlines()))


def _diff_text(worktree: Path) -> str:
    result = _git(worktree, "diff", "--")
    return result.stdout if result.returncode == 0 else ""


def _revision_diff(worktree: Path, base_revision: str, child_revision: str) -> str:
    result = _git(
        worktree,
        "diff",
        "--binary",
        base_revision,
        child_revision,
        "--",
    )
    return result.stdout if result.returncode == 0 else ""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_child_worktree_record(
    artifactctl: Any,
    record: dict[str, Any],
) -> str:
    """Persist the current child record through the existing artifact owner."""
    owner_id = str(record.get("artifact", {}).get("owner_id") or "").strip()
    if not owner_id:
        raise ValueError("child artifact record requires its artifact owner")
    record_alias = f"a2a-child:{owner_id}"
    record["record_alias"] = record_alias
    ref = artifactctl.ingest_bytes(
        json.dumps(record, ensure_ascii=True, sort_keys=True).encode("utf-8"),
        mime="application/json",
        original_name="child-worktree-record.json",
        label=f"maer-child-record:{record.get('subtask_id', '')}",
        meta={
            "owner_type": "a2a",
            "owner_id": owner_id,
            "target_digest": str(record.get("target_digest") or ""),
            "integration_status": str(record.get("integration_status") or ""),
        },
        session_id=str(record.get("session_id") or "") or None,
        trace_id=str(record.get("trace_id") or "") or None,
        agent_id=str(record.get("agent_id") or "") or None,
    )
    artifactctl.ref_add("a2a", owner_id, ref.ref)
    artifactctl.alias_set(record_alias, ref.ref)
    return record_alias


def load_child_worktree_record(
    artifactctl: Any,
    record_alias: str,
) -> dict[str, Any]:
    """Load the latest owner-issued child record for review or disposition."""
    alias = str(record_alias or "").strip()
    ref = artifactctl.alias_resolve(alias)
    if ref is None:
        raise ValueError("child artifact record was not found")
    payload = json.loads(artifactctl.read_bytes(ref.ref))
    if not isinstance(payload, dict):
        raise ValueError("child artifact record is invalid")
    owner_id = str(payload.get("artifact", {}).get("owner_id") or "")
    if alias != f"a2a-child:{owner_id}" or payload.get("record_alias") != alias:
        raise ValueError("child artifact record is invalid")
    return cast(dict[str, Any], payload)


@contextmanager
def _artifactctl_from_context(ctx: ExecutionContext) -> Iterator[Any | None]:
    runner = runner_from_context(ctx)
    candidates = [
        getattr(runner, "artifactctl", None),
        getattr(getattr(runner, "tool_api", None), "artifactctl", None),
        getattr(getattr(ctx, "_services", None), "artifactctl", None),
    ]
    for candidate in candidates:
        if candidate is not None:
            yield candidate
            return
    try:
        from openminion.modules.artifact.refs import create_default_artifactctl

        artifactctl = create_default_artifactctl()
    except (ImportError, OSError, RuntimeError, ValueError):
        yield None
        return
    try:
        yield artifactctl
    finally:
        artifactctl.close()


def _stage_child_commit(lease: ChildWorktreeLease) -> str | None:
    if _status_paths(lease.worktree):
        _git(lease.worktree, "add", "-A", "--")
        result = _git(
            lease.worktree,
            "-c",
            "user.email=openminion-child@example.invalid",
            "-c",
            "user.name=OpenMinion Child",
            "commit",
            "-m",
            f"openminion child handoff {lease.subtask_id}",
        )
        if result.returncode != 0:
            return None
    head = _git(lease.worktree, "rev-parse", "HEAD")
    child_revision = head.stdout.strip() if head.returncode == 0 else ""
    return child_revision if child_revision != lease.base_revision else None


def _create_delegated_artifacts(
    *,
    artifactctl: Any | None,
    lease: ChildWorktreeLease,
    touched_paths: list[str],
    status: str,
    validation: dict[str, Any],
    session_id: str,
    trace_id: str,
    agent_id: str,
) -> tuple[dict[str, Any], str]:
    if artifactctl is None:
        return {"status": "artifact_unavailable"}, _diff_text(lease.worktree)
    owner_id = f"{session_id}:{trace_id}:{lease.subtask_id}"
    with tempfile.TemporaryDirectory(prefix="openminion-child-handoff-") as tmp:
        scratch = Path(tmp)
        child_revision = _stage_child_commit(lease)
        if not child_revision:
            return {"status": "no_commit"}, _diff_text(lease.worktree)
        diff = _revision_diff(lease.worktree, lease.base_revision, child_revision)
        if not diff:
            return {"status": "diff_failed"}, ""
        target_digest = _sha256_text(diff)
        if validation.get("passed") is True:
            validation["target_digest"] = target_digest
        bundle_path = scratch / "child.bundle"
        bundle = _git(
            lease.worktree,
            "bundle",
            "create",
            str(bundle_path),
            "HEAD",
            f"^{lease.base_revision}",
        )
        if bundle.returncode != 0:
            return (
                {"status": "bundle_failed", "stderr": bundle.stderr.strip()[:500]},
                diff,
            )
        bundle_sha = _sha256_path(bundle_path)
        manifest = {
            "schema_version": 1,
            "owner_type": "a2a",
            "owner_id": owner_id,
            "subtask_id": lease.subtask_id,
            "base_revision": lease.base_revision,
            "child_revision": child_revision,
            "touched_paths": touched_paths,
            "status": status,
            "validation": validation,
            "bundle_sha256": bundle_sha,
            "target_digest": target_digest,
        }
        manifest_path = scratch / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=True, sort_keys=True),
            encoding="utf-8",
        )
        bundle_ref = artifactctl.ingest_file(
            bundle_path,
            mime="application/vnd.git.bundle",
            label=f"maer-child-bundle:{lease.subtask_id}",
            meta=manifest,
            session_id=session_id,
            trace_id=trace_id,
            agent_id=agent_id,
        )
        manifest_ref = artifactctl.ingest_file(
            manifest_path,
            mime="application/json",
            label=f"maer-child-manifest:{lease.subtask_id}",
            meta={"bundle_ref": bundle_ref.ref, **manifest},
            session_id=session_id,
            trace_id=trace_id,
            agent_id=agent_id,
        )
        artifactctl.ref_add("a2a", owner_id, bundle_ref.ref)
        artifactctl.ref_add("a2a", owner_id, manifest_ref.ref)
        return (
            {
                "status": "stored",
                "owner_type": "a2a",
                "owner_id": owner_id,
                "bundle_ref": bundle_ref.ref,
                "manifest_ref": manifest_ref.ref,
                "bundle_sha256": bundle_sha,
                "child_revision": child_revision,
                "target_digest": target_digest,
            },
            diff,
        )


def _record_conflicts(bucket: dict[str, Any]) -> None:
    by_path: dict[str, list[str]] = {}
    for child in list(bucket.get("children", []) or []):
        child_id = str(child.get("subtask_id") or "")
        for path in list(child.get("touched_paths", []) or []):
            by_path.setdefault(str(path), []).append(child_id)
    bucket["conflicts"] = [
        {"path": path, "subtask_ids": ids}
        for path, ids in sorted(by_path.items())
        if len(ids) > 1
    ]


@contextmanager
def project_child_scope(claim: ProjectCycleClaim) -> Iterator[None]:
    token = _cycle_claim.set(claim)
    try:
        yield
    finally:
        _cycle_claim.reset(token)


def project_cycle_fence(
    manager: TaskManager | None, project_id: str, agent_id: str | None
) -> int | None:
    claim = _cycle_claim.get()
    if manager is None or claim is None or claim.task_id != project_id or not agent_id:
        return None
    task = manager.get_task(project_id)
    if task is None or task.state != "active" or task.agent_id != agent_id:
        return None
    fence: int = claim.fence_token
    current: ProjectCycleClaim | None = (
        manager.lifecycle_repository.get_project_cycle_claim(claim.task_id)
    )
    if (
        current is None
        or current.owner_id != claim.owner_id
        or current.fence_token != fence
        or datetime.fromisoformat(current.expires_at) <= utc_now()
    ):
        return None
    return fence


def require_project_cycle_fence(
    manager: TaskManager | None, project_id: str, agent_id: str | None
) -> int:
    fence = project_cycle_fence(manager, project_id, agent_id)
    if fence is None:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Code-bearing delegation requires the invoking project's active cycle.",
            {"reason_code": "child_parent_mismatch"},
        )
    return fence


def allocate_child_worktree(
    *,
    subtask: SubtaskSpec,
    child_state: WorkingState,
    task_manager: TaskManager | None = None,
) -> ChildWorktreeLease | None:
    inputs = subtask.inputs
    if not bool(inputs.get("code_bearing") or inputs.get("worktree_required")):
        return None
    workspace_root = str(inputs.get("workspace_root") or "").strip()
    if not workspace_root:
        raise ValueError(
            "code-bearing orchestrate subtask requires inputs.workspace_root"
        )
    revision = str(inputs.get("base_revision") or "HEAD").strip() or "HEAD"
    project_id = child_state.resume_task_id_hint
    fence = (
        require_project_cycle_fence(task_manager, project_id, child_state.agent_id)
        if project_id
        else None
    )
    lease = allocate_delegated_worktree(
        workspace_root=workspace_root,
        subtask_id=subtask.subtask_id,
        revision=revision,
    )
    lease.cycle_fence = fence
    _module_bucket(child_state)[_CHILD_STATE_KEY] = {
        "workspace": str(lease.worktree),
        "base_revision": lease.base_revision,
        "subtask_id": subtask.subtask_id,
    }
    return lease


def allocate_delegated_worktree(
    *,
    workspace_root: str,
    subtask_id: str,
    revision: str = "HEAD",
) -> ChildWorktreeLease:
    isolator = WorktreeIsolator(parent_root=Path(workspace_root), revision=revision)
    worktree = isolator.allocate(1)[0]
    base_result = _git(Path(workspace_root), "rev-parse", revision)
    base_revision = (
        base_result.stdout.strip() if base_result.returncode == 0 else revision
    )
    return ChildWorktreeLease(
        isolator=isolator,
        worktree=worktree,
        subtask_id=subtask_id,
        base_revision=base_revision,
    )


@contextmanager
def bind_runner_tool_workspace(
    runner: Any,
    *,
    lease: ChildWorktreeLease | None,
) -> Iterator[None]:
    """Temporarily route production tool execution into a child worktree."""
    if lease is None:
        yield
        return

    tool_api = getattr(runner, "tool_api", None)
    if tool_api is None:
        yield
        return

    workspace_override = getattr(tool_api, "workspace_override", None)
    if callable(workspace_override):
        from openminion.modules.runtime.project_instructions import (
            resolve_repository_root,
        )

        with workspace_override(
            lease.worktree, repository_root=resolve_repository_root(lease.worktree)
        ):
            yield
        return

    previous_workspace_root = getattr(tool_api, "workspace_root", _MISSING)
    policy = getattr(tool_api, "policy", None)
    policy_raw = getattr(policy, "raw", None)
    previous_policy_raw = (
        copy.deepcopy(policy_raw) if isinstance(policy_raw, dict) else None
    )
    worktree_text = str(lease.worktree)

    try:
        if hasattr(tool_api, "workspace_root"):
            tool_api.workspace_root = lease.worktree
        if isinstance(policy_raw, dict):
            policy_raw["workspace_root"] = worktree_text
            context_metadata = policy_raw.get("context_metadata")
            if not isinstance(context_metadata, dict):
                context_metadata = {}
                policy_raw["context_metadata"] = context_metadata
            context_metadata["workspace_root"] = worktree_text
            context_metadata["cwd"] = worktree_text
        yield
    finally:
        if previous_workspace_root is _MISSING:
            try:
                delattr(tool_api, "workspace_root")
            except AttributeError:
                pass
        else:
            tool_api.workspace_root = previous_workspace_root
        if isinstance(policy_raw, dict) and previous_policy_raw is not None:
            policy_raw.clear()
            policy_raw.update(previous_policy_raw)


def finalize_child_worktree(
    ctx: ExecutionContext,
    *,
    lease: ChildWorktreeLease | None,
    status: str,
    validation: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if lease is None:
        return None
    with _artifactctl_from_context(ctx) as artifactctl:
        child_record = finalize_delegated_worktree(
            lease=lease,
            artifactctl=artifactctl,
            session_id=str(ctx.state.runtime_session_id or ctx.state.session_id),
            trace_id=ctx.state.trace_id,
            agent_id=ctx.state.agent_id,
            status=status,
            validation=validation,
        )
        if child_record["integration_status"] == "pending_parent_review":
            child_record.update(
                brain_session_id=ctx.state.session_id,
                parent_agent_id=ctx.state.agent_id,
                project_task_id=ctx.state.resume_task_id_hint or "",
                cycle_fence=lease.cycle_fence,
            )
            save_child_worktree_record(artifactctl, child_record)
    bucket = _module_bucket(ctx.state)
    bucket["children"].append(child_record)
    _record_conflicts(bucket)
    return child_record


def worktree_records(ctx: ExecutionContext) -> list[dict[str, Any]]:
    bucket = ctx.state.module_state.get(_MODULE_STATE_KEY, {})
    records: list[dict[str, Any]] = bucket.get("children", [])
    return records


def joined_worktrees(
    ctx: ExecutionContext, start: int, results: list[SubtaskResult]
) -> list[dict[str, Any]] | None:
    issued = {child["subtask_id"]: child for child in worktree_records(ctx)[start:]}
    returned = {
        item.subtask_id: item.child_artifact
        for item in results
        if item.child_artifact is not None
    }
    if issued != returned:
        return None
    return list(issued.values())


def bind_joined_worktrees(ctx: ExecutionContext, records: list[dict[str, Any]]) -> None:
    with _artifactctl_from_context(ctx) as artifactctl:
        for record in records:
            if record["integration_status"] == "pending_parent_review":
                record["parent_joined"] = True
                save_child_worktree_record(artifactctl, record)


def finalize_delegated_worktree(
    *,
    lease: ChildWorktreeLease,
    artifactctl: Any | None,
    session_id: str,
    trace_id: str,
    agent_id: str,
    status: str,
    validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    touched_paths = sorted({*_status_paths(lease.worktree), *_committed_paths(lease)})
    validation_payload = dict(validation or {})
    if touched_paths:
        artifact_record, diff = _create_delegated_artifacts(
            artifactctl=artifactctl,
            lease=lease,
            touched_paths=touched_paths,
            status=status,
            validation=validation_payload,
            session_id=session_id,
            trace_id=trace_id,
            agent_id=agent_id,
        )
    else:
        artifact_record, diff = {"status": "not_applicable"}, ""
    child_record: dict[str, Any] = {
        "session_id": session_id,
        "trace_id": trace_id,
        "agent_id": agent_id,
        "subtask_id": lease.subtask_id,
        "base_revision": lease.base_revision,
        "repository": str(lease.isolator.parent_root),
        "workspace": str(lease.worktree),
        "touched_paths": touched_paths,
        "diff": diff,
        "target_digest": str(artifact_record.get("target_digest") or ""),
        "validation": validation_payload,
        "status": status,
        "integration_status": (
            "pending_parent_review"
            if artifact_record.get("status") == "stored"
            else "artifact_failed"
            if touched_paths
            else "read_only"
        ),
        "artifact": artifact_record,
    }
    if not touched_paths or artifact_record.get("status") == "stored":
        lease.isolator.release()
    child_record["cleaned_up"] = not lease.worktree.exists()
    return child_record


def require_child_parent(ctx: RuntimeContext, record: dict[str, Any]) -> None:
    session_id = getattr(ctx, "session_id", None)
    brain_session = record.get("brain_session_id", record["session_id"])
    if not session_id or session_id != brain_session:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Child artifact belongs to a different session.",
            {"reason_code": "child_artifact_session_mismatch"},
        )
    if (
        is_turn_cancelled()
        or not record.get("parent_agent_id")
        or record["parent_agent_id"] != getattr(ctx, "agent_id", None)
        or record.get("project_task_id") != getattr(ctx, "project_task_id", "")
        or not _matches_parent_execution(ctx, record)
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "Child artifact requires its assigned parent execution.",
            {"reason_code": "child_parent_mismatch"},
        )


def _matches_parent_execution(ctx: RuntimeContext, record: dict[str, Any]) -> bool:
    repository = Path(record["repository"]).resolve()
    project_id = record["project_task_id"]
    if not project_id:
        trace_id: str = getattr(ctx, "trace_id", "")
        return (
            bool(trace_id)
            and trace_id == record["trace_id"]
            and repository == ctx.workspace.resolve()
        )
    if not _project_parent_active(ctx.task_manager, record):
        return False
    approved: Path
    approved, _, _ = code_bearing_project_inputs(ctx.task_manager, project_id)
    return repository == approved.resolve()


def _project_parent_active(manager: TaskManager | None, record: dict[str, Any]) -> bool:
    fence: int | None = record.get("cycle_fence")
    if fence is None:
        return False
    project_id = record["project_task_id"]
    return project_cycle_fence(manager, project_id, record["parent_agent_id"]) == fence


def _within_write_scope(
    repo: Path, base: str, target: str, allowed_paths: tuple[str, ...]
) -> bool:
    changed = _git(repo, "diff", "--name-only", "--no-renames", "-z", base, target)
    return changed.returncode == 0 and set(
        changed.stdout.rstrip("\0").split("\0")
    ).issubset(allowed_paths)


def accept_child_worktree_artifact(
    *,
    repo_root: str | Path,
    record: dict[str, Any],
    artifactctl: Any,
    allowed_paths: tuple[str, ...] | None = None,
    task_manager: TaskManager | None = None,
) -> dict[str, Any]:
    """Apply a stored child bundle to the parent checkout after safety checks."""
    artifact = record.get("artifact")
    if not isinstance(artifact, dict) or artifact.get("status") != "stored":
        return {"ok": False, "status": "missing_artifact"}
    if record.get("integration_status") != "pending_parent_review":
        return {"ok": False, "status": "artifact_already_disposed"}
    target_digest = str(record.get("target_digest") or "").strip()
    if not target_digest or target_digest != artifact.get("target_digest"):
        return {"ok": False, "status": "target_digest_mismatch"}
    if _sha256_text(str(record.get("diff") or "")) != target_digest:
        return {"ok": False, "status": "target_digest_mismatch"}
    review = record.get("review_receipt")
    if not isinstance(review, dict):
        return {"ok": False, "status": "missing_review"}
    if str(review.get("target_digest") or "") != target_digest:
        return {"ok": False, "status": "stale_review"}
    if str(review.get("bundle_ref") or "") != artifact.get("bundle_ref"):
        return {"ok": False, "status": "stale_review"}
    if review.get("passed") is not True:
        return {"ok": False, "status": "review_failed"}
    validation = record.get("validation")
    if not isinstance(validation, dict) or validation.get("passed") is not True:
        return {"ok": False, "status": "verification_failed"}
    if str(validation.get("target_digest") or "") != target_digest:
        return {"ok": False, "status": "stale_verification"}
    verifier_refs = validation.get("verifier_refs")
    if (
        not isinstance(verifier_refs, list)
        or not verifier_refs
        or any(not isinstance(ref, str) or not ref.strip() for ref in verifier_refs)
    ):
        return {"ok": False, "status": "verification_failed"}
    if review.get("verifier_refs") != verifier_refs:
        return {"ok": False, "status": "stale_review"}
    if record.get("parent_joined") is not True or record.get("status") not in {
        "done",
        "completed",
    }:
        return {"ok": False, "status": "child_not_assigned"}
    repo = Path(record["repository"]).resolve(strict=True)
    if repo != Path(repo_root).expanduser().resolve():
        return {"ok": False, "status": "child_parent_mismatch"}
    base_revision = str(record.get("base_revision") or "").strip()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if not base_revision or head != base_revision:
        return {"ok": False, "status": "stale_base", "head": head}
    touched_paths = [str(item) for item in record.get("touched_paths", []) or []]
    if _git(repo, "status", "--porcelain", "--", *touched_paths).stdout.strip():
        return {"ok": False, "status": "dirty_affected_paths"}

    with tempfile.TemporaryDirectory(prefix="openminion-child-accept-") as tmp:
        bundle_path = Path(tmp) / "child.bundle"
        bundle_path.write_bytes(artifactctl.read_bytes(str(artifact["bundle_ref"])))
        if _sha256_path(bundle_path) != str(artifact.get("bundle_sha256")):
            return {"ok": False, "status": "digest_mismatch"}
        temp_ref = f"refs/openminion/child/{artifact['bundle_sha256'][:16]}"
        fetch = _git(repo, "fetch", str(bundle_path), f"HEAD:{temp_ref}")
        if fetch.returncode != 0:
            return {"ok": False, "status": "bundle_fetch_failed"}
        try:
            diff = _git(repo, "diff", "--binary", base_revision, temp_ref)
            if diff.returncode != 0:
                return {"ok": False, "status": "diff_failed"}
            if _sha256_text(diff.stdout) != target_digest:
                return {"ok": False, "status": "target_digest_mismatch"}
            if allowed_paths is not None and not _within_write_scope(
                repo, base_revision, temp_ref, allowed_paths
            ):
                return {"ok": False, "status": "write_scope_mismatch"}
            if is_turn_cancelled() or (
                record.get("project_task_id")
                and not _project_parent_active(task_manager, record)
            ):
                return {"ok": False, "status": "child_parent_mismatch"}
            apply = _git_input(
                repo, "apply", "--index", "--binary", "-", input_text=diff.stdout
            )
        finally:
            _git(repo, "update-ref", "-d", temp_ref)
        if apply.returncode != 0:
            return {"ok": False, "status": "apply_failed"}
    record["integration_status"] = "accepted"
    return {
        "ok": True,
        "status": "accepted",
        "target_digest": target_digest,
        "reviewer_agent_id": str(review.get("reviewer_agent_id") or ""),
        "verifier_refs": verifier_refs,
        "touched_paths": touched_paths,
    }


def reject_child_worktree_artifact(
    *, record: dict[str, Any], artifactctl: Any | None = None
) -> dict[str, Any]:
    del artifactctl
    artifact = record.get("artifact")
    target_digest = str(record.get("target_digest") or "").strip()
    if record.get("integration_status") != "pending_parent_review":
        return {"ok": False, "status": "artifact_already_disposed"}
    if (
        not isinstance(artifact, dict)
        or artifact.get("status") != "stored"
        or target_digest != artifact.get("target_digest")
    ):
        return {"ok": False, "status": "target_digest_mismatch"}
    record["integration_status"] = "rejected"
    return {
        "ok": True,
        "status": "rejected",
        "target_digest": target_digest,
        "bundle_ref": str(artifact.get("bundle_ref") or ""),
    }


__all__ = [
    "ChildWorktreeLease",
    "accept_child_worktree_artifact",
    "allocate_child_worktree",
    "allocate_delegated_worktree",
    "bind_runner_tool_workspace",
    "child_verifier_evidence",
    "finalize_child_worktree",
    "finalize_delegated_worktree",
    "load_child_worktree_record",
    "reject_child_worktree_artifact",
    "save_child_worktree_record",
]
