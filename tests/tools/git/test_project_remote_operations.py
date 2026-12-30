from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import subprocess
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.brain.adapters.tool.project_git import (
    git_push_action_scope,
    git_tag_push_action_scope,
)
from openminion.modules.task import (
    AutonomyRunPhase,
    AutonomyRunStatus,
    TaskManager,
    build_autonomy_run,
    build_project_run_projection,
    load_latest_project_checkpoint,
    save_project_run_checkpoint,
)
from openminion.modules.task.autonomy import build_local_workspace_ref, now_ms
from openminion.modules.task.project.effects import (
    ProjectEffectStatus,
    load_project_effect_receipt,
    load_project_effect_record,
)
from openminion.modules.task.project.policy import (
    issue_project_permission_grant,
    load_project_policy_state,
    save_project_policy_state,
)
from openminion.modules.task.project.reports import build_project_report_from_task
from openminion.modules.tool.registry import ToolRegistry
from openminion.tools.git import register
from openminion.tools.git import remote as git_remote
from openminion.tools.git import runtime as git_runtime

_GIT = shutil.which("git")


def _run(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_GIT, *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _remote_repo(tmp_path: Path, name: str = "repo") -> tuple[Path, Path]:
    remote = tmp_path / f"{name}-remote.git"
    remote.mkdir()
    _run(["init", "-q", "--bare", "-b", "main"], cwd=remote)
    local = tmp_path / name
    local.mkdir()
    _run(["init", "-q", "-b", "main"], cwd=local)
    _run(["config", "user.email", "test@example.com"], cwd=local)
    _run(["config", "user.name", "Test User"], cwd=local)
    _run(["config", "commit.gpgsign", "false"], cwd=local)
    (local / "README.md").write_text("initial\n", encoding="utf-8")
    _run(["add", "README.md"], cwd=local)
    _run(["commit", "-q", "-m", "initial"], cwd=local)
    _run(["remote", "add", "origin", str(remote)], cwd=local)
    return local, remote


def _scope_context(workspace: Path) -> SimpleNamespace:
    return SimpleNamespace(
        policy=SimpleNamespace(raw={"workspace_root": str(workspace)}),
        workspace=workspace,
    )


def _project_manager(tmp_path: Path, workspace: Path) -> TaskManager:
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    manager.create_task(
        session_id="session-1",
        mode_name="project",
        goal="publish repository changes",
        agent_id="agent-1",
        task_id="task-1",
    )
    autonomy_run = build_autonomy_run(
        goal_text="publish repository changes",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref=build_local_workspace_ref(workspace),
        max_iterations=3,
    ).model_copy(
        update={
            "task_id": "task-1",
            "checkpoint_id": "checkpoint-1",
            "status": AutonomyRunStatus.RUNNING,
            "phase": AutonomyRunPhase.EXECUTE,
        }
    )
    project_run = build_project_run_projection(
        autonomy_run,
        objective_ledger_ref="project:objective",
        evidence_ledger_ref="project:evidence",
        resume_packet_ref="project:resume",
        operator_decision_log_ref="project:decisions",
        capability_plan_ref="project:capabilities",
        metrics_summary_ref="project:metrics",
    )
    save_project_run_checkpoint(
        manager,
        project_run,
        checkpoint_id="checkpoint-1",
    )
    return manager


@dataclass
class _Telemetry:
    operations: list[dict[str, Any]] = field(default_factory=list)
    emit_canonical_event: Mock = field(default_factory=Mock)

    def emit_module_operation(
        self,
        session_id: str,
        turn_id: str,
        module_id: str,
        operation: str,
        **kwargs: Any,
    ) -> None:
        self.operations.append(
            {
                "session_id": session_id,
                "turn_id": turn_id,
                "module_id": module_id,
                "operation": operation,
                **kwargs,
            }
        )


def _adapter(
    workspace: Path,
    manager: TaskManager,
    *,
    telemetry: _Telemetry | None = None,
) -> ToolAdapter:
    registry = ToolRegistry()
    register(registry)
    return ToolAdapter(
        workspace_root=workspace,
        runtime_registry=registry,
        policy={
            "workspace_root": str(workspace),
            "tools": {"allow_exact": ["git.push", "git.tag"]},
        },
        task_manager=manager,
        telemetryctl=telemetry,
        agent_id="agent-1",
    )


def _command(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool_name": tool_name,
        "args": args,
        "idempotency_key": f"{tool_name}-1",
        "meta": {"orchestration": {"project_task_id": "task-1"}},
    }


def _issue_grant(
    manager: TaskManager,
    *,
    tool_name: str,
    scope: str,
    grant_id: str | None = None,
) -> None:
    issued = now_ms()
    issue_project_permission_grant(
        manager,
        task_id="task-1",
        grant_id=grant_id or f"grant:{tool_name}",
        tool_name=tool_name,
        scope=scope,
        issued_at_ms=issued,
        expires_at_ms=issued + 60_000,
        max_uses=1,
    )


def _publication(workspace, op):
    if op == "tag":
        _run(["tag", "-a", "-m", "Release", "v1.0.0-rc1", "main"], cwd=workspace)
        args = {"action": "push", "name": "v1.0.0-rc1", "remote": "origin"}
        scope = git_tag_push_action_scope(args, _scope_context(workspace))
    else:
        args = {
            "remote": "origin",
            "source_ref": "refs/heads/main",
            "target_ref": "refs/heads/main",
        }
        scope = git_push_action_scope(args, _scope_context(workspace))
    ref = "refs/tags/v1.0.0-rc1" if op == "tag" else args["target_ref"]
    return _command(f"git.{op}", args), scope, ref


def _turn(workspace, manager, command, turn, *, dispatch=False, saves=0, pushes=None):
    telemetry = _Telemetry()
    adapter = _adapter(workspace, manager, telemetry=telemetry)
    spec = adapter.registry.get(command["tool_name"])
    before = manager.get_latest_checkpoint("task-1")
    policy = load_project_policy_state(manager, task_id="task-1")
    with (
        patch.object(spec, "handler", wraps=spec.handler) as handler,
        patch.object(manager, "save_checkpoint", wraps=manager.save_checkpoint) as save,
        patch.object(git_remote, "run_git", wraps=git_remote.run_git) as git,
        patch.object(git_runtime, "run_git", wraps=git_runtime.run_git) as lookup,
    ):
        result = adapter.execute(command=command, session_id="session-1", trace_id=turn)
    sent = sum(call.args[0][0] == "push" for call in git.call_args_list)
    grants = load_project_policy_state(manager, task_id="task-1").grants
    uses = sum(g.uses for g in grants) - sum(g.uses for g in policy.grants)
    events = [call.args[2] for call in telemetry.emit_canonical_event.call_args_list]
    success = result["status"] == "success"
    assert (handler.call_count, sent, uses, save.call_count) == (
        dispatch,
        dispatch if pushes is None else pushes,
        dispatch,
        saves,
    )
    assert (
        events.count("tool.execution.started"),
        events.count("tool.execution.completed"),
        events.count("tool.execution.failed"),
    ) == (dispatch, dispatch and success, dispatch and not success)
    if not saves:
        assert manager.get_latest_checkpoint("task-1") == before
    if not dispatch:
        assert grants == policy.grants
    lookups = sum(call.args[0][0] == "ls-remote" for call in lookup.call_args_list)
    if dispatch:
        assert lookups > 0
    if result.get("error", {}).get("code") == "POLICY_DENIED":
        assert lookups == 0
        assert any(e["operation"] == "blocked_by_policy" for e in telemetry.operations)
    completed = [
        event
        for event in telemetry.operations
        if event["operation"] == "completed" and event["status"] == "ok"
    ]
    if success:
        (event,) = completed
        assert (event["session_id"], event["turn_id"]) == ("session-1", turn)
        parsed = result["outputs"]["parsed"]
        assert event["extra"]["project_effect_id"] == parsed["project_effect_id"]
        assert parsed["project_effect_status"] == "succeeded"
        if not dispatch:
            assert parsed["reconciled"] is True
    else:
        assert not completed
    assert "private-foreign-value" not in str(
        telemetry.emit_canonical_event.call_args_list
    )
    assert "private-foreign-value" not in str(result)
    return result


@pytest.fixture
def published(tmp_path, monkeypatch, op):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, _ = _remote_repo(tmp_path)
    command, scope, _ = _publication(workspace, op)
    manager = _project_manager(tmp_path, workspace)
    tool = command["tool_name"]
    _issue_grant(manager, tool_name=tool, scope=scope)
    first = _turn(workspace, manager, command, "turn-1", dispatch=True, saves=2)
    assert first["status"] == "success"
    _issue_grant(manager, tool_name=tool, scope=scope, grant_id="spare")
    cid, checkpoint = manager.get_latest_checkpoint("task-1")
    key = f"effect:{tool}:{scope}"

    def reopen():
        manager.save_checkpoint("task-1", cid, checkpoint)
        manager.close()
        return closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db"))

    def repeat(*, denied=False):
        with reopen() as db:
            if denied:
                policy = load_project_policy_state(db, task_id="task-1")
                save_project_policy_state(
                    db, policy.model_copy(update={"denied_tool_names": (tool.upper(),)})
                )
            command["idempotency_key"] = "private-foreign-value"
            result = _turn(workspace, db, command, "turn-2")
            if result["status"] == "success":
                assert result.keys() == first.keys()
                assert result["outputs"]["parsed"] == {
                    **first["outputs"]["parsed"],
                    "reconciled": True,
                }
            return result

    def inspect(confirmed, effect_id=key):
        with reopen() as db:
            task = db.get_task("task-1")
            with (
                patch.object(db, "save_checkpoint", wraps=db.save_checkpoint) as save,
                patch.object(git_runtime, "run_git", wraps=git_runtime.run_git) as git,
            ):
                report = build_project_report_from_task(db, task_id="task-1")
            git.assert_not_called()
            save.assert_not_called()
            assert db.get_task("task-1") == task
            assert db.get_latest_checkpoint("task-1") == (cid, checkpoint)
            assert report.completed_effect_refs == ((effect_id,) if confirmed else ())
            assert report.uncertain_effect_refs == (() if confirmed else (effect_id,))

    return checkpoint, key, repeat, inspect


@pytest.mark.parametrize(
    "op,case",
    [
        pytest.param(op, case, id=f"{op}-{case}")
        for op in ("push", "tag")
        for case in ("clean", "missing", "key", "actor", "oid", "ref")
    ],
)
def test_publication_replay(published, op, case):
    checkpoint, key, repeat, _ = published
    payload = checkpoint["payload"]
    effects = payload["project_effects"]
    if case == "missing":
        del effects[key]
    elif case in ("key", "actor"):
        field = "actor_ref" if case == "actor" else "idempotency_key"
        effects[key][field] = "private-foreign-value"
    elif case == "oid":
        payload["project_effect_receipts"][key]["remote_oid"] = "0" * 40
    elif case == "ref":
        effects[key]["result_ref"] = "git:remote:origin:refs/heads/other@" + "1" * 40
    result = repeat()
    if case == "clean":
        assert result["status"] == "success"
    else:
        assert result["error"]["code"] == "INTERNAL_ERROR"
        assert result["error"]["details"]["reason_code"] == (
            "project_effect_receipt_mismatch"
            if case in ("oid", "ref")
            else "project_effect_identity_mismatch"
        )


@pytest.mark.parametrize(
    "op,case",
    [
        pytest.param(op, case, id=f"{op}-{case}")
        for op in ("push", "tag")
        for case in ("confirmed", "conflict")
    ],
)
def test_publication_inspection(published, op, case):
    checkpoint, key, _, inspect = published
    if case == "conflict":
        checkpoint["payload"]["project_effects"][key]["result_ref"] = "other"
    inspect(case == "confirmed")


def _incomplete(payload, key, status="started"):
    effect = payload["project_effects"][key]
    effect.update(status=status, result_ref=None, non_reversible_reason=None)
    del payload["project_effect_receipts"][key]


@pytest.mark.parametrize("op", ["push", "tag"])
@pytest.mark.parametrize("state", ["succeeded", "started", "missing-status"])
def test_publication_policy_and_explicit_status(published, op, state):
    checkpoint, key, repeat, _ = published
    payload = checkpoint["payload"]
    if state != "succeeded":
        _incomplete(payload, key)
    if state == "missing-status":
        del payload["project_effects"][key]["status"]
        error = repeat()["error"]
        assert error["code"] == "INTERNAL_ERROR"
        assert error["details"]["reason_code"] == "project_effect_identity_mismatch"
    else:
        assert repeat(denied=True)["error"]["code"] == "POLICY_DENIED"


@pytest.mark.parametrize(
    "op,field",
    [
        ("push", "task_id"),
        ("tag", "effect_id"),
        ("push", "capability_ref"),
        ("tag", "membership"),
        ("push", "run-task"),
        ("tag", "project_effects"),
        ("push", "project_effect_receipts"),
        ("tag", "malformed"),
        ("push", "ref-only"),
    ],
)
def test_publication_slot_identity(published, op, field):
    checkpoint, key, repeat, _ = published
    payload = checkpoint["payload"]
    effects = payload["project_effects"]
    if field == "membership":
        checkpoint["project_run"]["effect_refs"] = []
    elif field == "run-task":
        checkpoint["project_run"]["task_id"] = "task-2"
    elif field in ("project_effects", "project_effect_receipts"):
        payload[field] = []
    elif field == "malformed":
        effects[key] = {"status": "started"}
    elif field == "ref-only":
        del effects[key], payload["project_effect_receipts"][key]
    else:
        effects[key][field] = "private-foreign-value"
    error = repeat()["error"]
    assert error["code"] == "INTERNAL_ERROR"
    assert error["details"]["reason_code"] == "project_effect_identity_mismatch"


@pytest.mark.parametrize(
    "op,status",
    [
        ("push", "started"),
        ("tag", "failed"),
        ("tag", "rolled_back"),
        ("push", "non_reversible"),
    ],
)
def test_publication_contradictory_status(published, op, status):
    checkpoint, key, repeat, _ = published
    payload = checkpoint["payload"]
    effect = payload["project_effects"][key]
    if status in ("started", "failed"):
        _incomplete(payload, key, status)
        payload["project_effect_receipts"][key] = {}
    else:
        effect["status"] = status
        if status == "rolled_back":
            effect["rollback_ref"] = "undo"
    error = repeat()["error"]
    assert error["code"] == "INTERNAL_ERROR"
    assert error["details"]["reason_code"] == "project_effect_status_unsupported"


@pytest.mark.parametrize(
    "op,field",
    [
        ("push", "missing"),
        ("tag", "remote_target_oid"),
        ("tag", "expected_target_oid"),
        ("push", "ref"),
        ("tag", "source_ref"),
        ("push", "previous_remote_oid"),
        ("tag", "repository"),
        ("push", "remote"),
        ("tag", "tool_name"),
    ],
)
def test_publication_receipt_binding(published, op, field):
    checkpoint, key, repeat, _ = published
    receipts = checkpoint["payload"]["project_effect_receipts"]
    if field == "missing":
        del receipts[key]
    elif field.endswith("target_oid"):
        del receipts[key][field]
    else:
        receipts[key][field] = (
            "1" * 40 if field == "previous_remote_oid" else "private-foreign-value"
        )
    error = repeat()["error"]
    assert error["code"] == "INTERNAL_ERROR"
    assert error["details"]["reason_code"] == (
        "project_effect_receipt_missing"
        if field == "missing"
        else "project_effect_receipt_mismatch"
    )


@pytest.mark.parametrize("op", ["push", "tag"])
@pytest.mark.parametrize("case", ["false", "empty", "absent", "workspace", "deleted"])
def test_inspection_requires_bound_workspace_and_prior_oid(
    published, op, case, tmp_path
):
    checkpoint, key, _, inspect = published
    if case == "workspace":
        checkpoint["project_run"]["workspace_ref"] = build_local_workspace_ref(tmp_path)
    elif case == "deleted":
        (tmp_path / "repo").rename(tmp_path / "moved")
    else:
        receipt = checkpoint["payload"]["project_effect_receipts"][key]
        receipt["previous_remote_oid"] = {
            "false": False,
            "empty": "",
            "absent": "absent",
        }[case]
    inspect(case == "deleted")


@pytest.mark.parametrize("op", ["push", "tag"])
def test_inspection_accepts_legacy_display_ids(published, op):
    checkpoint, key, _, inspect = published
    legacy = f"effect:git.{op}:legacy"
    checkpoint["project_run"]["effect_refs"] = [legacy]
    payload = checkpoint["payload"]
    for index in (payload["project_effects"], payload["project_effect_receipts"]):
        index[legacy] = index.pop(key)
    payload["project_effects"][legacy]["effect_id"] = legacy
    inspect(True, legacy)


@pytest.mark.parametrize("op", ["tag"])
def test_inspection_requires_peeled_tag_target(published, op):
    checkpoint, key, _, inspect = published
    del checkpoint["payload"]["project_effect_receipts"][key]["remote_target_oid"]
    inspect(False)


@pytest.mark.parametrize("op", ["push", "tag"])
@pytest.mark.parametrize("state", ["started", "succeeded", "inspection"])
@pytest.mark.parametrize("prior", ["0" * 40, "1" * 64], ids=["null", "mixed-length"])
def test_publication_rejects_matching_invalid_prior_oid(published, op, state, prior):
    checkpoint, key, repeat, inspect = published
    payload = checkpoint["payload"]
    refs = payload["project_effects"][key]["precondition_refs"]
    refs[2] = refs[2].removesuffix("absent") + prior
    if state == "started":
        _incomplete(payload, key)
    else:
        payload["project_effect_receipts"][key]["previous_remote_oid"] = prior
    if state == "inspection":
        inspect(False)
    else:
        error = repeat()["error"]
        assert error["code"] == "INVALID_REQUEST"
        assert error["details"]["reason_code"] == "precondition_refs_changed"


@pytest.mark.parametrize("op", ["push", "tag"])
@pytest.mark.parametrize("case", ["retry", "appeared", "removed", "pre-send"])
def test_failed_publication_requires_unchanged_remote(monkeypatch, tmp_path, op, case):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, remote = _remote_repo(tmp_path)
    command, scope, ref = _publication(workspace, op)
    tool = command["tool_name"]
    if case == "removed":
        _run(["push", "origin", ref], cwd=workspace)
    original = git_remote.run_git

    def reject_push(args, **kwargs):
        if args[0] == "push":
            return git_runtime.GitCommandResult(
                ("git", *args), 1, "", "non-fast-forward", str(workspace)
            )
        return original(args, **kwargs)

    with closing(_project_manager(tmp_path, workspace)) as manager:
        _issue_grant(manager, tool_name=tool, scope=scope)
        if case == "pre-send":
            with patch.object(
                git_remote,
                "resolve_git_remote_ref_oid",
                side_effect=subprocess.TimeoutExpired(["git", "ls-remote"], 30),
            ):
                result = _turn(
                    workspace,
                    manager,
                    command,
                    "turn-1",
                    dispatch=True,
                    pushes=0,
                    saves=2,
                )
            assert result["error"]["code"] == "EXEC_ERROR"
        else:
            with patch.object(git_remote, "run_git", reject_push):
                result = _turn(
                    workspace, manager, command, "turn-1", dispatch=True, saves=2
                )
            assert result["error"]["code"] == "GIT_NON_FAST_FORWARD"
        key = {"task_id": "task-1", "effect_id": f"effect:{tool}:{scope}"}
        assert (
            load_project_effect_record(manager, **key).status
            == ProjectEffectStatus.FAILED
        )
        assert load_project_effect_receipt(manager, **key) is None
        if case == "pre-send":
            return
        _issue_grant(manager, tool_name=tool, scope=scope, grant_id="spare")
    if case == "appeared":
        _run(["push", "origin", ref], cwd=workspace)
    elif case == "removed":
        _run(["update-ref", "-d", ref], cwd=remote)
    with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as db:
        if case == "retry":
            result = _turn(workspace, db, command, "turn-2", dispatch=True, saves=2)
            assert result["status"] == "success"
            assert result["outputs"]["parsed"]["project_permission_grant_id"] == "spare"
        else:
            error = _turn(workspace, db, command, "turn-2")["error"]
            assert error["code"] == "INVALID_REQUEST"
            assert error["details"]["reason_code"] == "precondition_refs_changed"


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
def test_git_publication_requires_project_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, remote = _remote_repo(tmp_path)
    manager = _project_manager(tmp_path, workspace)
    adapter = _adapter(workspace, manager)
    push = _command(
        "git.push",
        {
            "remote": "origin",
            "source_ref": "refs/heads/main",
            "target_ref": "refs/heads/main",
        },
    )
    push.pop("meta")

    denied_push = adapter.execute(
        command=push,
        session_id="session-1",
        trace_id="turn-1",
    )
    _run(["tag", "-a", "-m", "Release", "v1.0.0", "main"], cwd=workspace)
    publish_tag = _command(
        "git.tag",
        {"action": "push", "name": "v1.0.0", "remote": "origin"},
    )
    publish_tag.pop("meta")
    denied_tag = adapter.execute(
        command=publish_tag,
        session_id="session-1",
        trace_id="turn-2",
    )

    assert denied_push["error"]["details"]["reason_code"] == "project_context_required"
    assert denied_tag["error"]["details"]["reason_code"] == "project_context_required"
    assert not (remote / "refs" / "heads" / "main").exists()
    assert not (remote / "refs" / "tags" / "v1.0.0").exists()


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
def test_project_push_denial_then_approved_receipt_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, remote = _remote_repo(tmp_path)
    manager = _project_manager(tmp_path, workspace)
    args = {
        "remote": "origin",
        "source_ref": "refs/heads/main",
        "target_ref": "refs/heads/main",
    }
    scope = git_push_action_scope(args, _scope_context(workspace))
    effect_id = f"effect:git.push:{scope}"
    command = _command("git.push", args)
    denied = _adapter(workspace, manager).execute(
        command=command,
        session_id="session-1",
        trace_id="turn-1",
    )
    assert denied["error"]["code"] == "POLICY_DENIED"
    assert not (remote / "refs" / "heads" / "main").exists()

    _issue_grant(manager, tool_name="git.push", scope=scope)
    telemetry = _Telemetry()

    original = git_remote.run_git
    observed: dict[str, Any] = {}

    def observe_started(args, **kwargs):
        if args[0] == "push":
            effect = load_project_effect_record(
                manager,
                task_id="task-1",
                effect_id=effect_id,
            )
            policy = load_project_policy_state(manager, task_id="task-1")
            observed.update(
                status=effect.status if effect else None,
                grant_uses=policy.grants[0].uses if policy else None,
            )
        return original(args, **kwargs)

    monkeypatch.setattr(git_remote, "run_git", observe_started)
    result = _adapter(workspace, manager, telemetry=telemetry).execute(
        command=command,
        session_id="session-1",
        trace_id="turn-2",
    )

    assert result["status"] == "success"
    assert observed == {"status": ProjectEffectStatus.STARTED, "grant_uses": 1}
    parsed = result["outputs"]["parsed"]
    assert parsed["project_effect_status"] == "succeeded"
    assert parsed["repository_action_scope"] == scope
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=effect_id,
    )
    assert effect is not None and effect.status == ProjectEffectStatus.SUCCEEDED
    checkpoint = load_latest_project_checkpoint(manager, task_id="task-1")
    assert (
        checkpoint is not None
        and effect.effect_id in checkpoint.project_run.effect_refs
    )
    assert telemetry.operations[-1]["extra"]["project_effect_id"] == effect.effect_id
    receipts = checkpoint.payload["project_effect_receipts"]
    receipt = receipts[effect_id]
    for change in (
        {"ref": "refs/heads/other"},
        {"remote_oid": "0" * 40},
        {"expected_oid": "0" * 40, "remote_oid": "0" * 40},
        {"previous_remote_oid": "1" * 40},
        {"source_ref": "refs/heads/other"},
    ):
        receipts[effect_id] = {**receipt, **change}
        manager.save_checkpoint(
            "task-1", checkpoint.checkpoint_id, checkpoint.model_dump(mode="json")
        )
        report = build_project_report_from_task(manager, task_id="task-1")
        assert report.uncertain_effect_refs == (effect_id,), change
        assert not report.completed_effect_refs
        assert "do not repeat" in report.next_action


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
def test_project_push_stops_when_source_moves_after_effect_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, remote = _remote_repo(tmp_path)
    manager = _project_manager(tmp_path, workspace)
    args = {
        "remote": "origin",
        "source_ref": "refs/heads/main",
        "target_ref": "refs/heads/main",
    }
    scope = git_push_action_scope(args, _scope_context(workspace))
    _issue_grant(manager, tool_name="git.push", scope=scope)

    original = git_remote.resolve_git_remote_ref_oid
    moved = False

    def move_source_then_read_remote(*args, **kwargs):
        nonlocal moved
        if not moved:
            moved = True
            (workspace / "README.md").write_text("moved\n", encoding="utf-8")
            _run(["add", "README.md"], cwd=workspace)
            _run(["commit", "-q", "-m", "move source"], cwd=workspace)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        git_remote,
        "resolve_git_remote_ref_oid",
        move_source_then_read_remote,
    )
    result = _adapter(workspace, manager).execute(
        command=_command("git.push", args),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["details"]["reason_code"] == "git_local_ref_changed"
    assert not (remote / "refs" / "heads" / "main").exists()
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=f"effect:git.push:{scope}",
    )
    assert effect is not None and effect.status == ProjectEffectStatus.FAILED


def _record_push_event(witness: Path, event: str) -> None:
    with witness.open("a", encoding="utf-8") as log:
        log.write(f"{event} {os.getpid()}\n")


def _watch_push(monkeypatch: pytest.MonkeyPatch, witness: Path, barrier: str) -> None:
    original = git_remote.run_git
    lookup = git_remote.resolve_git_remote_ref_oid

    def verification(cwd, *, remote, ref):
        if ref.endswith("^{}") == (barrier == "peeled"):
            raise subprocess.TimeoutExpired(["git", "ls-remote", remote, ref], 30)
        return lookup(cwd, remote=remote, ref=ref)

    def observe_push(args, **kwargs):
        if args[0] != "push":
            return original(args, **kwargs)
        _record_push_event(witness, "push")
        result = original(args, **kwargs)
        assert result.exit_code == 0
        if barrier == "ref":
            _record_push_event(witness, "ref")
            os._exit(0)
        if barrier == "timeout":
            raise subprocess.TimeoutExpired(args, 30)
        if barrier in ("verify", "peeled"):
            monkeypatch.setattr(git_remote, "resolve_git_remote_ref_oid", verification)
        return result

    monkeypatch.setattr(git_remote, "run_git", observe_push)


def _push_before_restart(workspace, command, scope, barrier):
    tmp_path = workspace.parent
    _watch_push(pytest.MonkeyPatch(), tmp_path / "pushes", barrier)
    manager = _project_manager(tmp_path, workspace)
    _issue_grant(manager, tool_name=command["tool_name"], scope=scope)
    first = _turn(
        workspace,
        manager,
        command,
        "turn-1",
        dispatch=True,
        saves=2 if barrier == "receipt" else 1,
    )
    if barrier == "receipt":
        assert first["status"] == "success"
    else:
        assert first["error"]["code"] == "GIT_REMOTE_OUTCOME_UNCERTAIN"
    _record_push_event(tmp_path / "pushes", barrier)
    os._exit(0)


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
@pytest.mark.parametrize(
    "case", ["timeout", "receipt", "matching-ref", "mismatched-ref"]
)
def test_uncertain_project_push_reconciles_after_restart_without_repeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
) -> None:
    _restart(monkeypatch, tmp_path, "push", case)


@pytest.mark.parametrize("op", ["push", "tag"])
@pytest.mark.parametrize("case", ["verify", "missing-ref"])
def test_publication_verification_after_restart(monkeypatch, tmp_path, op, case):
    _restart(monkeypatch, tmp_path, op, case)


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
@pytest.mark.parametrize(
    "case", ["timeout", "peeled", "mismatched-ref", "lookup-error"]
)
def test_uncertain_project_tag_publication_reconciles_without_repeat(
    monkeypatch, tmp_path, case
):
    _restart(monkeypatch, tmp_path, "tag", case)


def _restart(monkeypatch, tmp_path, op, case):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, remote = _remote_repo(tmp_path)
    if case == "mismatched-ref":
        _run(["commit", "-q", "--allow-empty", "-m", "publish"], cwd=workspace)
    command, scope, ref = _publication(workspace, op)
    tool = command["tool_name"]
    expected = _run(["rev-parse", ref], cwd=workspace).stdout.strip()
    barrier = "ref" if case.endswith("-ref") or case == "lookup-error" else case
    writer = mp.get_context("spawn").Process(
        target=_push_before_restart, args=(workspace, command, scope, barrier)
    )
    writer.start()
    writer.join(30)
    if writer.is_alive():
        writer.terminate()
        writer.join(10)
    assert writer.exitcode == 0
    assert _run(["rev-parse", ref], cwd=remote).stdout.strip() == expected
    if case == "mismatched-ref":
        _run(["update-ref", ref, f"{ref}^", expected], cwd=remote)
    elif case == "missing-ref":
        _run(["update-ref", "-d", ref, expected], cwd=remote)
    elif case == "lookup-error":
        original = git_runtime.run_git

        def fail_peeled_lookup(args, **kwargs):
            if args[0] == "ls-remote" and args[-1].endswith("^{}"):
                raise subprocess.TimeoutExpired(args, 30)
            return original(args, **kwargs)

        monkeypatch.setattr(git_runtime, "run_git", fail_peeled_lookup)

    witness = tmp_path / "pushes"
    _watch_push(monkeypatch, witness, "reader")
    _record_push_event(witness, "reader")
    with closing(
        TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    ) as restarted:
        checkpoint = load_latest_project_checkpoint(restarted, task_id="task-1")
        assert checkpoint is not None and checkpoint.checkpoint_id == "checkpoint-1"
        key = {"task_id": "task-1", "effect_id": f"effect:{tool}:{scope}"}
        before = load_project_effect_record(restarted, **key)
        receipt = load_project_effect_receipt(restarted, **key)
        assert before is not None
        if case == "receipt":
            assert before.status == ProjectEffectStatus.SUCCEEDED
            assert receipt is not None
        else:
            assert before.status == ProjectEffectStatus.STARTED
            assert receipt is None

        task = restarted.get_task("task-1")
        policy = load_project_policy_state(restarted, task_id="task-1")
        report = build_project_report_from_task(restarted, task_id="task-1")
        assert restarted.get_task("task-1") == task
        assert load_project_policy_state(restarted, task_id="task-1") == policy
        assert load_latest_project_checkpoint(restarted, task_id="task-1") == checkpoint
        if case == "receipt":
            assert report.completed_effect_refs == (before.effect_id,)
            assert not report.uncertain_effect_refs
        else:
            assert report.uncertain_effect_refs == (before.effect_id,)
            assert not report.completed_effect_refs
            assert "do not repeat" in report.next_action

        command["idempotency_key"] = f"{tool}-after-restart"
        unresolved = case in ("missing-ref", "mismatched-ref", "lookup-error")
        second = _turn(
            workspace,
            restarted,
            command,
            "turn-2",
            saves=int(not unresolved and case != "receipt"),
        )
        effect = load_project_effect_record(restarted, **key)
        saved = load_project_effect_receipt(restarted, **key)
        if not unresolved:
            third = _turn(workspace, restarted, command, "turn-3")
            assert third["outputs"] == second["outputs"]
    assert witness.read_text().splitlines() == [
        f"push {writer.pid}",
        f"{barrier} {writer.pid}",
        f"reader {os.getpid()}",
    ]
    if unresolved:
        assert second["status"] == "error"
        if case != "lookup-error":
            assert second["error"]["code"] == "GIT_REMOTE_OUTCOME_UNCERTAIN"
            assert (
                second["error"]["details"]["reason_code"]
                == "git_remote_readback_mismatch"
            )
        assert effect == before and saved is None
        return

    assert second["status"] == "success"
    parsed = second["outputs"]["parsed"]
    assert parsed["reconciled"] is True
    assert parsed["repository_action_scope"] == scope
    assert effect is not None and effect.status == ProjectEffectStatus.SUCCEEDED
    assert saved is not None and saved["remote_oid"] == parsed["remote_oid"] == expected
    if op == "tag":
        assert (
            saved["remote_target_oid"]
            == _run(["rev-parse", "main"], cwd=workspace).stdout.strip()
        )
    if case == "receipt":
        assert effect == before and saved == receipt
    else:
        assert effect.verification_refs == (f"{tool}:readback",)


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
def test_project_tag_publication_uses_its_own_grant_and_effect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, _ = _remote_repo(tmp_path)
    manager = _project_manager(tmp_path, workspace)
    adapter = _adapter(workspace, manager)
    created = adapter.execute(
        command=_command(
            "git.tag",
            {
                "action": "create",
                "name": "v1.0.0-rc1",
                "target_ref": "refs/heads/main",
                "message": "Release candidate 1",
            },
        ),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert created["status"] == "success"
    args = {"action": "push", "name": "v1.0.0-rc1", "remote": "origin"}
    scope = git_tag_push_action_scope(args, _scope_context(workspace))
    effect_id = f"effect:git.tag:{scope}"
    _issue_grant(manager, tool_name="git.tag", scope=scope)

    published = adapter.execute(
        command=_command("git.tag", args),
        session_id="session-1",
        trace_id="turn-2",
    )

    assert published["status"] == "success"
    assert published["outputs"]["parsed"]["repository_action_scope"] == scope
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=effect_id,
    )
    assert effect is not None and effect.capability_ref == "git.tag"
    report = build_project_report_from_task(manager, task_id="task-1")
    assert report.completed_effect_refs == (effect_id,)
    checkpoint_id, state = manager.get_latest_checkpoint("task-1")
    receipt = state["payload"]["project_effect_receipts"][effect_id]
    receipt["remote_target_oid"] = "0" * 40
    manager.save_checkpoint("task-1", checkpoint_id, state)
    report = build_project_report_from_task(manager, task_id="task-1")
    assert report.uncertain_effect_refs == (effect_id,)
    assert not report.completed_effect_refs


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
def test_project_tag_push_stops_when_tag_moves_after_effect_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    workspace, remote = _remote_repo(tmp_path)
    _run(["tag", "-a", "-m", "Release", "v1.0.0", "main"], cwd=workspace)
    _run(["tag", "-a", "-m", "Replacement", "replacement", "main"], cwd=workspace)
    manager = _project_manager(tmp_path, workspace)
    args = {"action": "push", "name": "v1.0.0", "remote": "origin"}
    scope = git_tag_push_action_scope(args, _scope_context(workspace))
    _issue_grant(manager, tool_name="git.tag", scope=scope)
    replacement = _run(
        ["rev-parse", "refs/tags/replacement"], cwd=workspace
    ).stdout.strip()
    original = git_remote.resolve_git_remote_ref_oid
    moved = False

    def move_tag_then_read_remote(*args, **kwargs):
        nonlocal moved
        if not moved:
            moved = True
            _run(["update-ref", "refs/tags/v1.0.0", replacement], cwd=workspace)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        git_remote,
        "resolve_git_remote_ref_oid",
        move_tag_then_read_remote,
    )
    result = _adapter(workspace, manager).execute(
        command=_command("git.tag", args),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["details"]["reason_code"] == "git_local_ref_changed"
    assert not (remote / "refs" / "tags" / "v1.0.0").exists()
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=f"effect:git.tag:{scope}",
    )
    assert effect is not None and effect.status == ProjectEffectStatus.FAILED


@pytest.mark.skipif(_GIT is None, reason="git binary not on PATH")
def test_project_git_action_cannot_escape_bound_repository(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    project_repo, _ = _remote_repo(tmp_path, "project")
    other_repo, other_remote = _remote_repo(tmp_path, "other")
    manager = _project_manager(tmp_path, project_repo)
    args = {
        "remote": "origin",
        "source_ref": "refs/heads/main",
        "target_ref": "refs/heads/main",
    }
    _issue_grant(
        manager,
        tool_name="git.push",
        scope=git_push_action_scope(args, _scope_context(other_repo)),
    )

    result = _adapter(other_repo, manager).execute(
        command=_command("git.push", args),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["code"] == "POLICY_DENIED"
    assert result["error"]["details"]["reason_code"] == "project_repository_mismatch"
    assert not (other_remote / "refs" / "heads" / "main").exists()
