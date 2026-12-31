from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from http.client import BadStatusLine, IncompleteRead
from io import BytesIO
from typing import Any
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import pytest

from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.brain.adapters.tool.github_release import (
    github_release_action_scope,
)
from openminion.modules.brain.adapters.tool.github_workflow import (
    github_workflow_action_scope,
)
from openminion.modules.task import (
    AutonomyRunPhase,
    AutonomyRunStatus,
    TaskManager,
    build_autonomy_run,
    build_project_run_projection,
    save_project_run_checkpoint,
)
from openminion.modules.task.autonomy import now_ms
from openminion.modules.task.project.effects import (
    ProjectEffectStatus,
    load_project_effect_receipt,
    load_project_effect_record,
)
from openminion.modules.task.project.policy import (
    issue_project_permission_grant,
    load_project_policy_state,
)
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.registry import ToolRegistry
from openminion.tools.github.constants import DEFAULT_GITHUB_PROVIDER_ID
from openminion.tools.github.plugin import register
from openminion.tools.github.providers import provider_registry, register_provider

from ..project_effects import checkpoint_writes
from . import test_release_provider as rest


_WORKFLOW_ARGS = {
    "owner": "openminion",
    "repo": "release-test",
    "workflow": "release.yml",
    "ref": "v1.2.3-rc1",
    "request_id": "release-123",
    "target": "testpypi",
    "inputs": {"request_id": "release-123", "target": "testpypi"},
}
_RELEASE_ARGS = {
    "owner": "openminion",
    "repo": "release-test",
    "tag": "v1.2.3-rc1",
    "expected_commit_sha": "a" * 40,
    "title": "v1.2.3-rc1",
    "notes": "RC notes",
    "draft": True,
    "prerelease": True,
}


@dataclass
class _Telemetry:
    operations: list[dict[str, Any]] = field(default_factory=list)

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
                "operation": operation,
                **kwargs,
            }
        )


class _Provider:
    provider_id = DEFAULT_GITHUB_PROVIDER_ID

    def __init__(self) -> None:
        self.workflow_match = "exact"
        self.workflow_mutations = 0
        self.workflow_status_code: int | None = None
        self.workflow_data_overrides: dict[str, Any] = {"truncated": False}
        self.workflow_run_overrides: dict[str, Any] = {}
        self.release: dict[str, Any] | None = None
        self.release_mutations = 0
        self.release_status_code: int | None = None
        self.release_preflight_overrides: dict[str, Any] = {}
        self.release_result_overrides: dict[str, Any] = {}
        self.tag_sha = "a" * 40

    def _workflow_result(self, args: Mapping[str, Any]) -> dict[str, Any]:
        runs = []
        if self.workflow_match in {"exact", "ambiguous"}:
            count = 1 if self.workflow_match == "exact" else 2
            runs = []
            for index in range(count):
                run = {
                    "run_id": index + 10,
                    "workflow_id": 7,
                    "request_id": args["request_id"],
                    "head_branch": args["ref"],
                    "head_sha": "a" * 40,
                    "event": "workflow_dispatch",
                    "status": "queued",
                    "conclusion": "",
                    "html_url": f"https://github.com/o/r/actions/runs/{index + 10}",
                }
                run.update(self.workflow_run_overrides)
                runs.append(run)
        data = {
            "owner": args["owner"],
            "repo": args["repo"],
            "workflow": args["workflow"],
            "ref": args["ref"],
            "request_id": args["request_id"],
            "target": args.get("target", ""),
            "match": self.workflow_match,
            "runs": runs,
        }
        data.update(self.workflow_data_overrides)
        return {
            "ok": True,
            "data": data,
            "source": {"provider_id": self.provider_id},
        }

    def dispatch_workflow(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        reconciled = getattr(ctx, "github_dispatch_workflow_reconciled_result", None)
        if isinstance(reconciled, Mapping):
            return dict(reconciled)
        self.workflow_mutations += 1
        if self.workflow_status_code is not None:
            raise ToolRuntimeError(
                "UPSTREAM_ERROR",
                "GitHub unavailable",
                {
                    "reason_code": "github_api_error",
                    "status_code": self.workflow_status_code,
                },
            )
        return self._workflow_result(args)

    def read_dispatch_workflow(
        self, *, args: Mapping[str, Any], ctx: Any
    ) -> dict[str, Any]:
        del ctx
        return self._workflow_result(args)

    def list_workflow_runs(
        self, *, args: Mapping[str, Any], ctx: Any
    ) -> dict[str, Any]:
        del ctx
        return self._workflow_result(args)

    def read_release(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        del ctx
        data = {
            "owner": args["owner"],
            "repo": args["repo"],
            "tag": args["tag"],
            "tag_sha": self.tag_sha,
            "release": self.release,
        }
        data.update(self.release_preflight_overrides)
        return {
            "ok": True,
            "data": data,
            "source": {"provider_id": self.provider_id},
        }

    def create_release(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        reconciled = getattr(ctx, "github_create_release_reconciled_result", None)
        if isinstance(reconciled, Mapping):
            return dict(reconciled)
        self.release_mutations += 1
        if self.release_status_code is not None:
            raise ToolRuntimeError(
                "UPSTREAM_ERROR",
                "GitHub unavailable",
                {
                    "reason_code": "github_api_error",
                    "status_code": self.release_status_code,
                },
            )
        self.release = {
            "release_id": 17,
            "tag": args["tag"],
            "title": args["title"],
            "notes": args["notes"],
            "draft": args["draft"],
            "prerelease": args["prerelease"],
            "html_url": "https://github.com/o/r/releases/tag/v1.2.3-rc1",
        }
        self.release.update(self.release_result_overrides)
        return self.read_release(args=args, ctx=ctx)


@pytest.fixture(autouse=True)
def _reset_provider_registry() -> None:
    provider_registry().reset()
    yield
    provider_registry().reset()


def _manager(tmp_path: Any) -> TaskManager:
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    manager.create_task(
        session_id="session-1",
        mode_name="project",
        goal="release",
        agent_id="agent-1",
        task_id="task-1",
    )
    run = build_autonomy_run(
        goal_text="release",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref="local:/workspace#commit=abc;dirty=clean",
        max_iterations=3,
    ).model_copy(
        update={
            "task_id": "task-1",
            "checkpoint_id": "checkpoint-1",
            "status": AutonomyRunStatus.RUNNING,
            "phase": AutonomyRunPhase.EXECUTE,
        }
    )
    save_project_run_checkpoint(
        manager,
        build_project_run_projection(
            run,
            objective_ledger_ref="project:objective",
            evidence_ledger_ref="project:evidence",
            resume_packet_ref="project:resume",
            operator_decision_log_ref="project:decisions",
            capability_plan_ref="project:capabilities",
            metrics_summary_ref="project:metrics",
        ),
        checkpoint_id="checkpoint-1",
    )
    return manager


def _adapter(
    tmp_path: Any,
    manager: TaskManager,
    telemetry: _Telemetry | None = None,
    *,
    github_policy: dict[str, Any] | None = None,
) -> ToolAdapter:
    registry = ToolRegistry()
    register(registry)
    profile = rest._ctx().agent_profile
    if github_policy:
        profile.provider_config_overrides["github"].update(github_policy)
    return ToolAdapter(
        workspace_root=tmp_path,
        runtime_registry=registry,
        policy={
            "tools": {
                "allow_exact": ["github.dispatch_workflow", "github.create_release"]
            }
        },
        task_manager=manager,
        telemetryctl=telemetry,
        agent_id="agent-1",
        agent_profile=profile,
    )


def _command(tool: str, args: Mapping[str, Any], command_id: str) -> dict[str, Any]:
    return {
        "tool_name": tool,
        "args": dict(args),
        "idempotency_key": command_id,
        "meta": {"orchestration": {"project_task_id": "task-1"}},
    }


def _grant(manager: TaskManager, tool: str, scope: str, *, max_uses: int = 1) -> None:
    issued = now_ms()
    issue_project_permission_grant(
        manager,
        task_id="task-1",
        grant_id=f"grant-{tool}",
        tool_name=tool,
        scope=scope,
        issued_at_ms=issued,
        expires_at_ms=issued + 60_000,
        max_uses=max_uses,
    )


def _effect(tool: str, scope: str) -> str:
    return f"effect:{tool}:{hashlib.sha256(scope.encode()).hexdigest()}"


def _approved_action(
    tmp_path: Any, manager: TaskManager, tool: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    if tool == "github.dispatch_workflow":
        command = _command(tool, _WORKFLOW_ARGS, "dispatch-1")
        scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    else:
        command = _command(tool, _RELEASE_ARGS, "release-1")
        scope = github_release_action_scope(_RELEASE_ARGS)
    _grant(manager, tool, scope)
    result = _adapter(tmp_path, manager).execute(
        command=command, session_id="session-1", trace_id="turn-1"
    )
    assert result["status"] == "success"
    checkpoint = manager.get_checkpoint("task-1", "checkpoint-1")
    assert checkpoint is not None
    effect = checkpoint["payload"]["project_effects"][_effect(tool, scope)]
    assert effect["status"] == "succeeded"
    policy = load_project_policy_state(manager, task_id="task-1")
    assert policy is not None and policy.grants[0].uses == 1
    return command, checkpoint


def test_checkpoint_writes_count_commits_only(tmp_path):
    with closing(_manager(tmp_path)) as manager:
        cid, checkpoint = manager.get_latest_checkpoint("task-1")
        conn = manager.lifecycle_repository._conn
        update = "UPDATE task_checkpoints SET state_json = state_json"
        with checkpoint_writes(manager, 0):
            conn.execute(update)
            conn.rollback()
        with checkpoint_writes(manager, 2):
            manager.save_checkpoint("task-1", cid, checkpoint)
            with conn:
                conn.execute(update)


def _replay_after_restart(
    tmp_path: Any,
    manager: TaskManager,
    command: dict[str, Any],
    checkpoint: dict[str, Any],
    *,
    telemetry: _Telemetry | None = None,
    github_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manager.save_checkpoint("task-1", "checkpoint-1", checkpoint)
    manager.close()
    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    try:
        adapter = _adapter(tmp_path, restarted, telemetry, github_policy=github_policy)
        with checkpoint_writes(restarted, 0):
            result = adapter.execute(
                command=command, session_id="session-1", trace_id="turn-2"
            )
        assert result["status"] == "error"
        with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as db:
            assert db.get_checkpoint("task-1", "checkpoint-1") == checkpoint
        return result["error"]
    finally:
        restarted.close()


@pytest.mark.parametrize("status", ["succeeded", "started"])
@pytest.mark.parametrize(
    ("github_policy", "reason"),
    [
        ({"allowed_workflow_targets": ["pypi"]}, "POLICY_DENIED_WORKFLOW_TARGET"),
        (
            {"allowed_workflow_inputs": {"target": ["testpypi"]}},
            "POLICY_DENIED_WORKFLOW_INPUT",
        ),
        ({"allowed_repositories": ["openminion/other"]}, "POLICY_DENIED_REPO"),
    ],
)
def test_changed_policy_denies_replay_without_rewriting_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    status: str,
    github_policy: dict[str, Any],
    reason: str,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    if reason == "POLICY_DENIED_REPO":
        tool = "github.create_release"
        tag = {"object": {"type": "commit", "sha": "a" * 40}}
        provider = rest._Provider([rest._release()], [tag, None, tag, rest._release()])
    else:
        tool = "github.dispatch_workflow"
        runs = {"workflow_runs": [rest._run(10)]}
        provider = rest._Provider([None, runs, runs])
    register_provider(provider)
    command, checkpoint = _approved_action(tmp_path, manager, tool)
    if status == "started":
        payload = checkpoint["payload"]
        (effect,) = payload["project_effects"].values()
        effect.update(
            status=status,
            result_ref=None,
            verification_refs=[],
            non_reversible_reason=None,
        )
        payload["project_effect_receipts"].clear()

    telemetry = _Telemetry()
    error = _replay_after_restart(
        tmp_path,
        manager,
        command,
        checkpoint,
        telemetry=telemetry,
        github_policy=github_policy,
    )
    assert error["code"] == "POLICY_DENIED"
    assert error["details"]["reason_code"] == reason
    if tool == "github.dispatch_workflow":
        key = "target" if reason == "POLICY_DENIED_WORKFLOW_TARGET" else "request_id"
        assert error["details"]["input_key"] == key
        assert "input_value" not in error["details"]
        assert _WORKFLOW_ARGS[key] not in str((error, telemetry.operations))
    assert sum(call.get("method") == "POST" for call in provider.calls) == 1


@pytest.mark.parametrize("approved", [False, True])
def test_denied_workflow_input_stays_private_before_grant_or_invoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, approved: bool
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    if approved:
        scope = github_workflow_action_scope(_WORKFLOW_ARGS)
        _grant(manager, "github.dispatch_workflow", scope)
    provider = rest._Provider([])
    register_provider(provider)
    telemetry = _Telemetry()
    adapter = _adapter(
        tmp_path,
        manager,
        telemetry,
        github_policy={"allowed_workflow_inputs": {"target": ["testpypi"]}},
    )
    before = manager.get_latest_checkpoint("task-1")
    result = adapter.execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-1"),
        session_id="session-1",
        trace_id="turn-1",
    )

    error = result["error"]
    assert error["code"] == "POLICY_DENIED"
    assert error["details"]["reason_code"] == "POLICY_DENIED_WORKFLOW_INPUT"
    assert error["details"]["input_key"] == "request_id"
    assert _WORKFLOW_ARGS["request_id"] not in str((result, telemetry.operations))
    assert not any(row["operation"] == "invoke" for row in telemetry.operations)
    assert manager.get_latest_checkpoint("task-1") == before
    assert provider.calls == []


def test_approved_workflow_dispatch_persists_receipt_and_telemetry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", scope)
    provider = _Provider()
    telemetry = _Telemetry()
    register_provider(provider)

    result = _adapter(tmp_path, manager, telemetry).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-1"),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["status"] == "success"
    assert provider.workflow_mutations == 1
    effect = load_project_effect_record(
        manager, task_id="task-1", effect_id=_effect("github.dispatch_workflow", scope)
    )
    assert effect is not None and effect.status == ProjectEffectStatus.SUCCEEDED
    assert [row["operation"] for row in telemetry.operations] == ["invoke", "completed"]
    assert telemetry.operations[-1]["session_id"] == "session-1"
    assert telemetry.operations[-1]["turn_id"] == "turn-1"
    assert telemetry.operations[-1]["extra"]["project_effect_reconciled"] is False


def test_pypi_dispatch_requires_exact_final_release_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    test_scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", test_scope)
    provider = _Provider()
    register_provider(provider)
    pypi_args = {
        **_WORKFLOW_ARGS,
        "target": "pypi",
        "inputs": {"request_id": "release-123", "target": "pypi"},
    }
    telemetry = _Telemetry()
    result = _adapter(tmp_path, manager, telemetry).execute(
        command=_command("github.dispatch_workflow", pypi_args, "dispatch-pypi"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert result["error"]["code"] == "POLICY_DENIED"
    assert provider.workflow_mutations == 0
    assert telemetry.operations[-1]["operation"] == "blocked_by_policy"


def test_pypi_dispatch_accepts_exact_final_release_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    args = {
        **_WORKFLOW_ARGS,
        "target": "pypi",
        "inputs": {"request_id": "release-123", "target": "pypi"},
    }
    _grant(manager, "github.dispatch_workflow", github_workflow_action_scope(args))
    provider = _Provider()
    register_provider(provider)
    result = _adapter(tmp_path, manager).execute(
        command=_command("github.dispatch_workflow", args, "dispatch-pypi"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert result["status"] == "success"
    assert provider.workflow_mutations == 1


@pytest.mark.parametrize(
    ("input_name", "input_value"),
    [("request_id", "different-request"), ("target", "pypi")],
)
def test_workflow_identity_input_mismatch_stops_before_approval_or_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    input_name: str,
    input_value: str,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    args = {
        **_WORKFLOW_ARGS,
        "inputs": {**_WORKFLOW_ARGS["inputs"], input_name: input_value},
    }
    _grant(manager, "github.dispatch_workflow", github_workflow_action_scope(args))
    provider = _Provider()
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command("github.dispatch_workflow", args, "dispatch-mismatch"),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["code"] == "INVALID_ARGUMENT"
    assert provider.workflow_mutations == 0
    policy = load_project_policy_state(manager, task_id="task-1")
    assert policy is not None and policy.grants[0].uses == 0
    scope = github_workflow_action_scope(args)
    assert (
        load_project_effect_record(
            manager,
            task_id="task-1",
            effect_id=_effect("github.dispatch_workflow", scope),
        )
        is None
    )


@pytest.mark.parametrize(
    ("location", "field", "value", "reason"),
    [
        ("data", "target", "pypi", "github_workflow_result_mismatch"),
        ("run", "request_id", "different-request", "github_workflow_result_mismatch"),
        ("run", "head_branch", "different-ref", "github_workflow_result_mismatch"),
        ("run", "event", "push", "github_workflow_result_mismatch"),
        ("run", "run_id", True, "github_workflow_result_incomplete"),
        ("run", "run_id", 0, "github_workflow_result_incomplete"),
        ("run", "workflow_id", False, "github_workflow_result_incomplete"),
        ("run", "workflow_id", -1, "github_workflow_result_incomplete"),
        ("data", "truncated", True, "github_workflow_result_invalid"),
        ("data", "truncated", None, "github_workflow_result_invalid"),
    ],
)
def test_workflow_rejects_mismatched_exact_provider_receipt_without_repeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    location: str,
    field: str,
    value: Any,
    reason: str,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", scope)
    provider = _Provider()
    overrides = (
        provider.workflow_data_overrides
        if location == "data"
        else provider.workflow_run_overrides
    )
    if value is None:
        del overrides[field]
    else:
        overrides[field] = value
    register_provider(provider)

    for command_id in ("dispatch-1", "dispatch-2"):
        result = _adapter(tmp_path, manager).execute(
            command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, command_id),
            session_id="session-1",
            trace_id=command_id,
        )
        assert result["error"]["details"]["reason_code"] == reason
        assert result["error"]["details"]["project_effect_uncertain"] is True

    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=_effect("github.dispatch_workflow", scope),
    )
    assert effect is not None and effect.status == ProjectEffectStatus.STARTED
    assert provider.workflow_mutations == 1


@pytest.mark.parametrize("readback", ["not_found", "ambiguous"])
def test_workflow_uncertainty_never_repeats_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, readback: str
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", scope)
    provider = _Provider()
    provider.workflow_match = "not_found"
    register_provider(provider)
    telemetry = _Telemetry()
    first = _adapter(tmp_path, manager, telemetry).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert first["outputs"]["data"]["project_effect_status"] == "started"
    assert any(
        row.get("extra", {}).get("error_code") == "PROJECT_EFFECT_UNCERTAIN"
        for row in telemetry.operations
    )
    provider.workflow_match = readback
    second = _adapter(tmp_path, manager).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-2"),
        session_id="session-1",
        trace_id="turn-2",
    )
    assert second["error"]["details"]["project_effect_uncertain"] is True
    assert provider.workflow_mutations == 1


def test_foreign_pending_receipt_is_not_saved(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    provider = _Provider()
    provider.workflow_match = "ambiguous"
    register_provider(provider)
    tool = "github.dispatch_workflow"
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    response = provider._workflow_result(_WORKFLOW_ARGS)
    response["source"]["provider_id"] = "foreign"
    with closing(_manager(tmp_path)) as manager:
        _grant(manager, tool, scope)
        with patch.object(
            provider, "dispatch_workflow", return_value=response
        ) as write:
            result = _adapter(tmp_path, manager).execute(
                command=_command(tool, _WORKFLOW_ARGS, "dispatch"),
                session_id="session-1",
                trace_id="dispatch",
            )
        write.assert_called_once()
        assert result["error"]["code"] == "INVALID_RESPONSE"
        assert result["error"]["details"]["project_effect_uncertain"] is True
    with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as db:
        payload = db.get_latest_checkpoint("task-1")[1]["payload"]
        key = _effect(tool, scope)
        assert payload["project_effects"][key]["status"] == "started"
        assert key not in payload.get("project_effect_receipts", {})


def test_workflow_started_reconciles_after_restart_without_repeat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", scope)
    provider = _Provider()
    provider.workflow_match = "not_found"
    register_provider(provider)
    _adapter(tmp_path, manager).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    manager.close()
    provider.workflow_match = "exact"
    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    telemetry = _Telemetry()
    result = _adapter(tmp_path, restarted, telemetry).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-2"),
        session_id="session-1",
        trace_id="turn-2",
    )
    assert result["outputs"]["data"]["reconciled"] is True
    assert provider.workflow_mutations == 1
    assert telemetry.operations[-1]["extra"]["project_effect_reconciled"] is True


@pytest.mark.parametrize(
    "status", [403, 404, 422, ConnectionResetError(), BadStatusLine("private")]
)
def test_workflow_lookup_refusal_after_dispatch(monkeypatch, tmp_path, status):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    register_provider(rest.GithubRestProvider())
    tool = "github.dispatch_workflow"
    command = _command(tool, _WORKFLOW_ARGS, "dispatch")
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    responses = [
        BytesIO(),
        HTTPError("https://example.invalid", status, "private", {}, BytesIO())
        if isinstance(status, int)
        else status,
        BytesIO(b'{"workflow_runs": []}'),
    ]
    with (
        patch("openminion.tools.github.rest.require_github_pat", return_value="test"),
        patch("openminion.tools.github.rest.urlopen", side_effect=responses) as send,
    ):
        with closing(_manager(tmp_path)) as manager:
            _grant(manager, tool, scope, max_uses=2)
            first = _adapter(tmp_path, manager).execute(
                command=command, session_id="session-1", trace_id="dispatch"
            )
        with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as db:
            second = _adapter(tmp_path, db).execute(
                command=command, session_id="session-1", trace_id="lookup"
            )
            (grant,) = load_project_policy_state(db, task_id="task-1").grants
            assert grant.uses == 1
        methods = [call.args[0].method for call in send.call_args_list]
        assert methods == ["POST", "GET", "GET"]
        if isinstance(status, int):
            assert first["error"]["details"]["status_code"] == status
        for result in (first, second):
            assert result["error"]["details"]["project_effect_uncertain"] is True


@pytest.mark.parametrize(
    "failure", [TimeoutError("private"), IncompleteRead(b"private")]
)
def test_interrupted_release_response(monkeypatch, tmp_path, failure):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    provider = rest.GithubRestProvider()
    register_provider(provider)
    tool = "github.create_release"
    scope = github_release_action_scope(_RELEASE_ARGS)
    with (
        closing(_manager(tmp_path)) as manager,
        patch.object(provider, "read_release", _Provider().read_release),
        patch("openminion.tools.github.rest.require_github_pat", return_value="test"),
        patch("openminion.tools.github.rest.urlopen") as send,
    ):
        send.return_value.__enter__.return_value.read.side_effect = failure
        _grant(manager, tool, scope)
        result = _adapter(tmp_path, manager).execute(
            command=_command(tool, _RELEASE_ARGS, "release"),
            session_id="session-1",
            trace_id="release",
        )
        send.assert_called_once()
        assert send.call_args.args[0].method == "POST"
        details = result["error"]["details"]
        assert details["project_effect_uncertain"] is True
        assert details["reason_code"] == "github_api_unreachable"
        assert "private" not in str(result)
        effect = load_project_effect_record(
            manager, task_id="task-1", effect_id=_effect(tool, scope)
        )
        assert effect is not None and effect.status == ProjectEffectStatus.STARTED


@pytest.mark.parametrize(
    "action,args,scope",
    [
        (
            "dispatch_workflow",
            _WORKFLOW_ARGS,
            github_workflow_action_scope(_WORKFLOW_ARGS),
        ),
        ("create_release", _RELEASE_ARGS, github_release_action_scope(_RELEASE_ARGS)),
    ],
    ids=["workflow", "release"],
)
@pytest.mark.parametrize("raised", [True, False], ids=["raised", "returned"])
@pytest.mark.parametrize(
    "code,details,uncertain",
    [
        (
            "UPSTREAM_ERROR",
            {"reason_code": "github_api_error", "status_code": 503},
            True,
        ),
        ("INVALID_RESPONSE", {"reason_code": "github_provider_bad_result"}, True),
        ("UPSTREAM_ERROR", {"provider_error_code": "INVALID_RESPONSE"}, True),
        ("UPSTREAM_ERROR", {"reason_code": "github_api_unreachable"}, True),
        (
            "UPSTREAM_ERROR",
            {"reason_code": "github_api_error", "status_code": 422},
            False,
        ),
    ],
    ids=["503", "invalid", "nested-invalid", "unreachable", "422"],
)
def test_provider_failure_after_restart(
    monkeypatch, tmp_path, action, args, scope, raised, code, details, uncertain
):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    provider = _Provider()
    register_provider(provider)
    tool = f"github.{action}"
    command = _command(tool, args, "publish")
    key = _effect(tool, scope)
    path = tmp_path / "tasks.db"
    telemetry = _Telemetry()
    telemetry.emit_canonical_event = Mock()
    raw_details = {**details, "body_excerpt": "private-body", "other": "private-data"}
    with closing(_manager(tmp_path)) as manager:
        _grant(manager, tool, scope)
        with patch.object(provider, action) as write:
            if raised:
                write.side_effect = ToolRuntimeError(
                    code, "private-message", raw_details
                )
            else:
                write.return_value = {
                    "ok": False,
                    "content": "private-content",
                    "data": {"raw": "private-output"},
                    "error": {
                        "code": code,
                        "message": "private-message",
                        "details": raw_details,
                    },
                }
            first = _adapter(tmp_path, manager, telemetry).execute(
                command=command, session_id="session-1", trace_id="publish"
            )
        write.assert_called_once()
        error = first["error"]
        assert error["code"] == (code if raised else "UPSTREAM_ERROR")
        assert error["details"]["project_effect_uncertain"] is uncertain
        if not raised:
            assert error["details"]["provider_error_code"] == details.get(
                "provider_error_code", code
            )
        assert details.items() <= error["details"].items()
        events = telemetry.emit_canonical_event.call_args_list
        assert events and telemetry.operations
        assert "private-" not in str((first, telemetry.operations, events))
        issue_project_permission_grant(
            manager,
            task_id="task-1",
            tool_name=tool,
            scope=scope,
            grant_id="spare",
            max_uses=1,
            expires_at_ms=now_ms() + 60_000,
        )

    with (
        closing(TaskManager.for_lifecycle_db(db_path=path)) as db,
        patch.object(provider, action, wraps=getattr(provider, action)) as retry,
    ):
        before = db.get_latest_checkpoint("task-1")
        payload = before[1]["payload"]
        assert payload["project_effects"][key]["status"] == (
            "started" if uncertain else "failed"
        )
        assert key not in payload.get("project_effect_receipts", {})
        adapter = _adapter(tmp_path, db)
        if uncertain:
            provider.workflow_match = "not_found"
            with checkpoint_writes(db, 0):
                unresolved = adapter.execute(
                    command=command, session_id="session-1", trace_id="absent"
                )
                assert unresolved["error"]["code"] == "UPSTREAM_ERROR"
                provider.workflow_match = "exact"
                provider.workflow_run_overrides["request_id"] = "other"
                provider.release = {**_RELEASE_ARGS, "release_id": 17, "notes": "other"}
                conflict = adapter.execute(
                    command=command, session_id="session-1", trace_id="conflict"
                )
                assert conflict["error"]["code"] == "INVALID_RESPONSE"
            assert db.get_latest_checkpoint("task-1") == before
            provider.workflow_run_overrides.clear()
            provider.release["notes"] = _RELEASE_ARGS["notes"]
        with checkpoint_writes(db, 1 if uncertain else 2):
            result = adapter.execute(
                command=command, session_id="session-1", trace_id="exact-or-retry"
            )
        assert result["status"] == "success", result
        assert retry.call_count == int(not uncertain)
        assert provider.workflow_mutations + provider.release_mutations == int(
            not uncertain
        )

    with closing(TaskManager.for_lifecycle_db(db_path=path)) as db:
        grants = load_project_policy_state(db, task_id="task-1").grants
        assert [grant.uses for grant in grants] == [1, int(not uncertain)]
        payload = db.get_latest_checkpoint("task-1")[1]["payload"]
        assert payload["project_effects"][key]["status"] == "succeeded"
        assert key in payload["project_effect_receipts"]


def test_workflow_5xx_reconciles_after_restart_without_repeat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", scope)
    provider = _Provider()
    provider.workflow_status_code = 500
    register_provider(provider)

    first = _adapter(tmp_path, manager).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert first["error"]["details"]["project_effect_uncertain"] is True
    manager.close()
    provider.workflow_status_code = None
    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    result = _adapter(tmp_path, restarted).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-2"),
        session_id="session-1",
        trace_id="turn-2",
    )

    assert result["outputs"]["data"]["reconciled"] is True
    assert provider.workflow_mutations == 1


def test_workflow_4xx_is_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_workflow_action_scope(_WORKFLOW_ARGS)
    _grant(manager, "github.dispatch_workflow", scope)
    provider = _Provider()
    provider.workflow_status_code = 422
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command("github.dispatch_workflow", _WORKFLOW_ARGS, "dispatch-1"),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["details"]["project_effect_uncertain"] is False
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=_effect("github.dispatch_workflow", scope),
    )
    assert effect is not None and effect.status == ProjectEffectStatus.FAILED


def test_release_rejects_tag_sha_mismatch_before_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    provider = _Provider()
    provider.tag_sha = "b" * 40
    register_provider(provider)
    result = _adapter(tmp_path, manager).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert (
        result["error"]["details"]["reason_code"] == "github_release_tag_sha_mismatch"
    )
    assert provider.release_mutations == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [("owner", "other"), ("repo", "other"), ("tag", "v9.9.9")],
)
def test_release_rejects_mismatched_preflight_identity_before_effect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    field: str,
    value: str,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_release_action_scope(_RELEASE_ARGS)
    _grant(manager, "github.create_release", scope)
    provider = _Provider()
    provider.release_preflight_overrides[field] = value
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["details"]["reason_code"] == (
        "github_release_result_mismatch"
    )
    assert provider.release_mutations == 0
    assert (
        load_project_effect_record(
            manager,
            task_id="task-1",
            effect_id=_effect("github.create_release", scope),
        )
        is None
    )
    policy = load_project_policy_state(manager, task_id="task-1")
    assert policy is not None and policy.grants[0].uses == 0


def test_approved_draft_prerelease_persists_exact_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_release_action_scope(_RELEASE_ARGS)
    _grant(manager, "github.create_release", scope)
    provider = _Provider()
    provider.release_result_overrides = {
        "owner": "other",
        "repo": "other",
        "tag_sha": "b" * 40,
        "provider_id": "other",
        "extra": "untrusted",
    }
    telemetry = _Telemetry()
    register_provider(provider)
    result = _adapter(tmp_path, manager, telemetry).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert result["status"] == "success"
    assert result["outputs"]["data"]["release"]["draft"] is True
    assert result["outputs"]["data"]["release"]["prerelease"] is True
    assert provider.release_mutations == 1
    effect = load_project_effect_record(
        manager, task_id="task-1", effect_id=_effect("github.create_release", scope)
    )
    assert effect is not None and effect.status == ProjectEffectStatus.SUCCEEDED
    receipt = load_project_effect_receipt(
        manager, task_id="task-1", effect_id=effect.effect_id
    )
    assert receipt is not None
    assert receipt["owner"] == _RELEASE_ARGS["owner"]
    assert receipt["repo"] == _RELEASE_ARGS["repo"]
    assert receipt["tag_sha"] == _RELEASE_ARGS["expected_commit_sha"]
    assert receipt["provider_id"] == DEFAULT_GITHUB_PROVIDER_ID
    assert "extra" not in receipt
    assert telemetry.operations[-1]["session_id"] == "session-1"
    assert telemetry.operations[-1]["turn_id"] == "turn-1"


@pytest.mark.parametrize(
    "overrides",
    [
        {"draft": "false", "prerelease": "false"},
        {"release_id": True},
        {"release_id": 0},
    ],
)
def test_release_rejects_invalid_custom_provider_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, overrides: dict[str, Any]
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_release_action_scope(_RELEASE_ARGS)
    _grant(manager, "github.create_release", scope)
    provider = _Provider()
    provider.release_result_overrides = overrides
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["code"] == "INVALID_RESPONSE"
    assert provider.release_mutations == 1
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=_effect("github.create_release", scope),
    )
    assert effect is not None and effect.status == ProjectEffectStatus.STARTED


def test_project_release_denies_without_exact_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    provider = _Provider()
    register_provider(provider)
    telemetry = _Telemetry()
    result = _adapter(tmp_path, manager, telemetry).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert result["error"]["code"] == "POLICY_DENIED"
    assert provider.release_mutations == 0
    assert telemetry.operations[-1]["operation"] == "blocked_by_policy"


def test_approved_release_and_uncertain_restart_readback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_release_action_scope(_RELEASE_ARGS)
    _grant(manager, "github.create_release", scope)
    provider = _Provider()
    provider.release_status_code = 500
    register_provider(provider)
    initial_telemetry = _Telemetry()
    first = _adapter(tmp_path, manager, initial_telemetry).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )
    assert first["error"]["details"]["project_effect_uncertain"] is True
    assert any(
        row.get("extra", {}).get("error_code") == "PROJECT_EFFECT_UNCERTAIN"
        for row in initial_telemetry.operations
    )
    manager.close()
    provider.release_status_code = None
    provider.release = {
        "release_id": 17,
        "tag": _RELEASE_ARGS["tag"],
        "title": _RELEASE_ARGS["title"],
        "notes": _RELEASE_ARGS["notes"],
        "draft": True,
        "prerelease": True,
        "html_url": "https://github.com/o/r/releases/tag/v1.2.3-rc1",
    }
    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    telemetry = _Telemetry()
    result = _adapter(tmp_path, restarted, telemetry).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-2"),
        session_id="session-1",
        trace_id="turn-2",
    )
    assert result["outputs"]["data"]["reconciled"] is True
    assert provider.release_mutations == 1
    assert telemetry.operations[-1]["extra"]["project_effect_reconciled"] is True


def test_release_4xx_is_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    scope = github_release_action_scope(_RELEASE_ARGS)
    _grant(manager, "github.create_release", scope)
    provider = _Provider()
    provider.release_status_code = 422
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command("github.create_release", _RELEASE_ARGS, "release-1"),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["details"]["project_effect_uncertain"] is False
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=_effect("github.create_release", scope),
    )
    assert effect is not None and effect.status == ProjectEffectStatus.FAILED


def test_release_only_actions_deny_non_project_invocation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _manager(tmp_path)
    register_provider(_Provider())
    result = _adapter(tmp_path, manager).execute(
        command={"tool_name": "github.create_release", "args": dict(_RELEASE_ARGS)},
        session_id="session-1",
        trace_id="turn-1",
    )
    assert (
        result["error"]["details"]["reason_code"] == "github_release_project_required"
    )
