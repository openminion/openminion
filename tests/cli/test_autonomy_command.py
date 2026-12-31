from __future__ import annotations

import argparse
import asyncio
import io
import json
import shlex
import sys
from contextlib import closing, nullcontext, redirect_stdout
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from threading import get_ident
from unittest.mock import patch
from types import SimpleNamespace

import pytest

from tests._csc_fixtures import _csc_install_default_agent
from tests.brain.tools.test_readonly_gate import dispatch_project_pr
from tests.tools.github import test_project_open_pr as opening
from openminion.base.config import OpenMinionConfig
from openminion.modules.task.runtime.lifecycle_models import current_project_cycle_claim
from tests.tools.security.test_audit_report import audit_context as audit_context
from tests.tools.security.test_repair_preflight import (
    repair_admission as repair_admission,
)

from openminion.cli.main import main
from openminion.cli.commands.autonomy_project import (
    apply_resume_overrides,
    run_project_turn,
    schedule_project_wake,
)
from openminion.cli.parser.base import build_parser
from openminion.modules.brain.adapters.tool.project_git import (
    GitRemoteProjectAction,
    _readback_receipt,
)
from openminion.modules.task import (
    AutonomyRunError,
    AutonomyRunStatus,
    AutonomyRunStore,
    TaskLifecycleState,
    TaskManager,
    build_project_run_projection,
    build_autonomy_run,
    load_latest_project_checkpoint,
    record_project_cycle,
    resolve_autonomy_state_root,
    ProjectCycleDecision,
)
from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH
from openminion.modules.task.project import (
    AutonomyLoopConditionKind,
    StaleProjectCycleClaim,
)
from openminion.modules.task.project.effects import (
    ProjectEffectRecord,
    ProjectEffectStatus,
    save_project_effect_record,
)
from openminion.modules.task.project.policy import issue_project_permission_grant
from openminion.modules.task.plan import TaskPlan, TaskPlanStep
from openminion.modules.llm.providers.contracts import ProviderError
from openminion.services.runtime.project_worker import (
    ProjectTurnRequest,
    ProjectTurnResult,
)


def _run_cli(
    args: list[str],
    *,
    typed_replay: bool = True,
) -> tuple[int, str]:
    buf = io.StringIO()
    replay = (
        args[args.index("--replay-response") + 1]
        if "--replay-response" in args
        else None
    )
    turn = ProjectTurnResult(
        summary=replay or "replay",
        task_plan=TaskPlan(
            plan_id="replay-plan",
            objective="Replay fixture",
            status="completed",
            steps=[
                TaskPlanStep(
                    step_id="replay",
                    description="Complete the replay fixture",
                    status="completed",
                )
            ],
        ),
    )
    context = (
        patch("openminion.cli.commands.autonomy.run_project_turn", return_value=turn)
        if replay is not None and typed_replay
        else nullcontext()
    )
    with context, redirect_stdout(buf):
        try:
            code = main(args)
        except SystemExit as exc:
            code = int(exc.code) if exc.code is not None else 0
    return code, buf.getvalue()


def _root_args(tmp_path: Path) -> list[str]:
    home = tmp_path / "home"
    data = tmp_path / "data"
    return ["--home-root", str(home), "--data-root", str(data), "--no-interactive"]


def _run_project_cli(
    tmp_path: Path,
    db_path: Path,
    command: str,
    *args: str,
    task_id: str = "task-1",
) -> tuple[int, str]:
    return _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "project",
            "--task-db",
            str(db_path),
            command,
            task_id,
            *args,
            "--json",
        ]
    )


def test_autonomy_parser_registers_list_show_start_resume_cancel() -> None:
    parser = build_parser()

    list_args = parser.parse_args(["autonomy", "list", "--json"])
    show_args = parser.parse_args(["autonomy", "show", "awrk_1", "--json"])
    start_args = parser.parse_args(["autonomy", "start", "--goal", "ship"])
    resume_args = parser.parse_args(["autonomy", "resume", "awrk_1"])
    cancel_args = parser.parse_args(["autonomy", "cancel", "awrk_1"])
    project_args = parser.parse_args(
        [
            "autonomy",
            "project",
            "--task-db",
            "/tmp/tasks.db",
            "reprioritize",
            "task-1",
            "--priority",
            "high",
        ]
    )

    assert list_args.autonomy_command == "list"
    assert show_args.autonomy_command == "show"
    assert start_args.autonomy_command == "start"
    assert resume_args.autonomy_command == "resume"
    assert cancel_args.autonomy_command == "cancel"
    assert project_args.autonomy_command == "project"
    assert project_args.project_command == "reprioritize"
    assert callable(list_args.handler)


def test_autonomy_parser_rejects_unconfigured_project_domains() -> None:
    parser = build_parser()

    for domain in ("operations", "cross_application"):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "autonomy",
                    "start",
                    "--goal",
                    "ship",
                    "--verification-domain",
                    domain,
                ]
            )


def test_foreground_project_claim_reaches_gateway_dispatch(tmp_path):
    config = OpenMinionConfig()
    _csc_install_default_agent(config, name="agent-1")
    provider = opening._ProjectGithubProvider()
    observed = []

    async def run_once(*, session_id, inbound_metadata):
        task_id = inbound_metadata["linked_task_id"]
        with closing(
            TaskManager.for_lifecycle_db(
                db_path=tmp_path / "data" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
            )
        ) as manager:
            issue_project_permission_grant(
                manager,
                task_id=task_id,
                grant_id="approval",
                tool_name="github.open_pr",
                scope=opening._scope(),
                expires_at_ms=opening.now_ms() + 60_000,
                max_uses=1,
            )
            result = dispatch_project_pr(
                opening._adapter(tmp_path, manager),
                task_id=task_id,
                session_id=session_id,
                agent_id="agent-1",
            )
            observed.append(
                (get_ident(), current_project_cycle_claim(), result, inbound_metadata)
            )
        return SimpleNamespace(body="published", metadata={})

    runtime = SimpleNamespace(
        config=config,
        sessions=SimpleNamespace(get_session=lambda _: None),
        resolve_gateway=lambda agent, overrides: SimpleNamespace(run_once=run_once),
        close=lambda: None,
    )

    async def start():
        return _run_cli(
            [
                *_root_args(tmp_path),
                "autonomy",
                "start",
                "--goal",
                "publish",
                "--agent",
                "agent-1",
                "--workspace",
                str(tmp_path),
                "--max-iterations",
                "1",
                "--verify-command",
                "true",
                "--json",
            ]
        )

    opening.register_provider(provider)
    try:
        with patch(
            "openminion.api.turns.APIRuntime.from_config_path", return_value=runtime
        ):
            _, output = asyncio.run(start())
    finally:
        opening.provider_registry().reset()
    run = json.loads(output)["run"]
    assert len(observed) == 1, run
    thread, claim, result, metadata = observed[0]
    assert thread != get_ident()
    assert claim.task_id == run["task_id"]
    assert claim.owner_id not in str(metadata)
    assert result.status == "success", result
    assert provider.mutation_calls == 1
    assert current_project_cycle_claim() is None


@pytest.mark.parametrize("failure", [False, True])
def test_foreground_lost_claim_does_not_fail_successor(tmp_path, monkeypatch, failure):
    db = tmp_path / "data" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    successors = []

    def take_over(*args, **kwargs):
        claim = current_project_cycle_claim()
        with closing(TaskManager.for_lifecycle_db(db_path=db)) as other:
            successors.append(
                other.lifecycle_repository.acquire_project_cycle_claim(
                    task_id=claim.task_id,
                    owner_id="successor",
                    expected_checkpoint_id=claim.expected_checkpoint_id,
                    now=datetime.fromisoformat(claim.expires_at),
                )
            )
        if failure:
            raise RuntimeError("turn failed after takeover")
        return ProjectTurnResult(summary="superseded")

    monkeypatch.setattr("openminion.cli.commands.autonomy.run_project_turn", take_over)
    _, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "work",
            "--workspace",
            str(tmp_path),
            "--verify-command",
            "true",
            "--json",
        ]
    )
    run = json.loads(output)["run"]
    assert run["status"] == "running" and not run["proof_packet_ref"]
    (successor,) = successors
    with closing(TaskManager.for_lifecycle_db(db_path=db)) as reader:
        assert (
            reader.lifecycle_repository.get_project_cycle_claim(run["task_id"])
            == successor
        )
        assert (
            reader.get_latest_checkpoint(run["task_id"])[0]
            == successor.expected_checkpoint_id
        )


def test_direct_start_persists_goal_and_success_criteria(tmp_path: Path) -> None:
    goal = "Ship the exact requested behavior"
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            goal,
            "--success-criterion",
            "focused tests pass",
            "--replay-response",
            "completed",
            "--verification-waiver",
            "deterministic local replay",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    manager = TaskManager.for_lifecycle_db(
        db_path=tmp_path / "data" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    )
    checkpoint = load_latest_project_checkpoint(manager, task_id=run["task_id"])
    objective = checkpoint.payload["repository_lifecycle"][
        checkpoint.project_run.objective_ledger_ref
    ]
    manager.close()

    assert code == 0
    assert objective["source_request"] == goal
    assert objective["success_criteria"] == ["focused tests pass"]
    assert len(objective["criterion_ids"]) == 1


@pytest.mark.parametrize(
    ("waiver_reason", "required_evidence_kinds", "expected"),
    (
        (None, ("verification", "repository_status"), ("verification",)),
        ("approved waiver", ("waiver", "repository_status"), ("waiver",)),
    ),
)
def test_resume_as_research_drops_coding_repository_evidence(
    tmp_path: Path,
    waiver_reason: str | None,
    required_evidence_kinds: tuple[str, ...],
    expected: tuple[str, ...],
) -> None:
    store = AutonomyRunStore(root=tmp_path / "autonomy")
    run = build_autonomy_run(
        goal_text="ship",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref=f"local:{tmp_path}#commit=abc;dirty=clean",
        max_iterations=1,
        verification_domain="coding",
        verification_commands=("verify",),
        verification_waiver_reason=waiver_reason,
        required_evidence_kinds=required_evidence_kinds,
    )
    store.create(run)
    args = argparse.Namespace(
        verification_domain="research",
        verify_command=(),
    )

    updated = apply_resume_overrides(args, store, run, waiver=None)

    assert updated.execution_selectors.required_evidence_kinds == expected


def test_resume_with_verifier_replaces_persisted_waiver(tmp_path: Path) -> None:
    store = AutonomyRunStore(root=tmp_path / "autonomy")
    run = build_autonomy_run(
        goal_text="ship",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref=f"local:{tmp_path}#commit=abc;dirty=clean",
        max_iterations=1,
        verification_domain="coding",
        verification_waiver_reason="approved waiver",
        required_evidence_kinds=("waiver", "repository_status"),
    )
    store.create(run)
    args = argparse.Namespace(
        verification_domain=None,
        verify_command=("verify",),
    )

    updated = apply_resume_overrides(args, store, run, waiver=None)

    assert updated.execution_selectors.verification_waiver_reason is None
    assert updated.execution_selectors.required_evidence_kinds == (
        "verification",
        "repository_status",
    )


def test_resume_git_coding_project_preserves_explicit_repository_semantics(
    tmp_path: Path,
) -> None:
    (tmp_path / ".git").mkdir()
    store = AutonomyRunStore(root=tmp_path / "autonomy")
    run = build_autonomy_run(
        goal_text="ship",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref=f"local:{tmp_path}#commit=abc;dirty=clean",
        max_iterations=1,
        verification_domain="coding",
        verification_waiver_reason="approved waiver",
        required_evidence_kinds=("waiver",),
    )
    store.create(run)

    updated = apply_resume_overrides(
        argparse.Namespace(verification_domain=None, verify_command=("verify",)),
        store,
        run,
        waiver=None,
    )

    assert updated.execution_selectors.required_evidence_kinds == ("verification",)


def test_resume_git_research_project_as_coding_requires_repository_status(
    tmp_path: Path,
) -> None:
    (tmp_path / ".git").mkdir()
    store = AutonomyRunStore(root=tmp_path / "autonomy")
    run = build_autonomy_run(
        goal_text="ship",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref=f"local:{tmp_path}#commit=abc;dirty=clean",
        max_iterations=1,
        verification_domain="research",
        verification_commands=("verify",),
        required_evidence_kinds=("verification",),
    )
    store.create(run)
    args = argparse.Namespace(
        verification_domain="coding",
        verify_command=(),
    )

    updated = apply_resume_overrides(args, store, run, waiver=None)

    assert updated.execution_selectors.required_evidence_kinds == (
        "verification",
        "repository_status",
    )


def test_summary_only_replay_does_not_fake_task_plan_completion(tmp_path: Path) -> None:
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "prove replay semantics",
            "--replay-response",
            "done",
            "--verification-waiver",
            "deterministic fixture",
            "--json",
        ],
        typed_replay=False,
    )

    run = json.loads(output)["run"]
    assert code == 0
    assert run["status"] == "blocked"
    assert run["last_error"]["code"] == "PROJECT_TASK_PLAN_INCOMPLETE"
    assert run["next_action_hint"] == "Resume with a model-produced task plan."


def test_project_turn_uses_canonical_successful_tool_results_as_progress(
    monkeypatch,
) -> None:
    run = build_autonomy_run(
        goal_text="finish the project",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref="local:/workspace#commit=abc;dirty=clean",
        max_iterations=3,
    )
    captured_payloads: list[dict[str, object]] = []

    def run_turn(**kwargs):  # noqa: ANN003
        captured_payloads.append(kwargs["payload"])
        return {
            "body": "worked",
            "metadata": {
                "run_id": "gateway-run-1",
                "task_plan": json.dumps(
                    {
                        "plan_id": "plan-1",
                        "objective": "finish the project",
                        "criterion_ids": ["criterion-tests"],
                        "steps": [{"step_id": "build", "description": "Build it"}],
                    }
                ),
                "task_plan.revision": json.dumps(
                    {
                        "plan_id": "plan-1",
                        "revision_id": "revision-1",
                        "verifier_refs": ["verify:failed-1"],
                        "revised_steps": [
                            {"step_id": "build", "description": "Repair it"}
                        ],
                    }
                ),
                "tool_calls_cumulative": json.dumps(
                    [
                        {"tool_name": "file.write", "ok": True, "call_id": "write-1"},
                        {"tool_name": "exec.run", "ok": False, "call_id": "test-1"},
                    ]
                ),
            },
        }

    monkeypatch.setattr("openminion.cli.commands.autonomy_project.run_turn", run_turn)

    result = run_project_turn(
        run,
        ProjectTurnRequest(
            run_id=run.run_id,
            project_run_id="project-1",
            task_id="task-1",
            goal_id="goal-1",
            session_id="session-1",
            cycle_id="cycle-1",
            milestone="finish the project",
            prompt="work",
        ),
    )

    assert result.evidence_refs == ()
    assert result.evidence_kinds == ()
    assert result.tool_call_count == 2
    assert result.gateway_run_id == "gateway-run-1"
    assert result.task_plan is not None
    assert result.task_plan.criterion_ids == ["criterion-tests"]
    assert result.task_plan_revision is not None
    assert result.task_plan_revision.revision_id == "revision-1"
    assert captured_payloads[0]["inbound_metadata"]["workspace_root"] == "/workspace"
    assert captured_payloads[0]["inbound_metadata"]["caller_handles_delivery"] == (
        "true"
    )
    assert captured_payloads[0]["inbound_metadata"]["conversation_id"] == "project-1"
    assert captured_payloads[0]["inbound_metadata"]["resume"] == "true"
    assert captured_payloads[0]["target"] == "autonomy"
    assert captured_payloads[0]["timeout_seconds"] == 300
    assert captured_payloads[0]["inbound_metadata"]["turn_timeout_seconds"] == "300"
    assert json.loads(
        captured_payloads[0]["inbound_metadata"]["permission_overrides"]
    ) == {
        "file.copy": "bypass",
        "file.move": "bypass",
        "file.write": "bypass",
    }


def test_project_turn_maps_waiting_brain_status_to_project_condition(
    monkeypatch,
) -> None:
    run = build_autonomy_run(
        goal_text="finish the project",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref="local:/workspace#commit=abc;dirty=clean",
        max_iterations=3,
    )
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.run_turn",
        lambda **_kwargs: {
            "body": "Approval is required before writing files.",
            "metadata": {"brain_status": "waiting_user"},
        },
    )

    result = run_project_turn(
        run,
        ProjectTurnRequest(
            run_id=run.run_id,
            project_run_id="project-1",
            task_id="task-1",
            goal_id="goal-1",
            session_id="session-1",
            cycle_id="cycle-1",
            milestone="finish the project",
            prompt="work",
        ),
    )

    assert result.condition == AutonomyLoopConditionKind.WAITING


def test_project_turn_preserves_cli_error_payload(monkeypatch) -> None:
    run = build_autonomy_run(
        goal_text="finish the project",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref="local:/workspace#commit=abc;dirty=clean",
        max_iterations=3,
    )
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.run_turn",
        lambda **_kwargs: {
            "error": {"code": "context_overflow", "message": "budget exceeded"},
            "body": "budget exceeded",
            "metadata": {"project_condition": "retryable_failure"},
        },
    )

    result = run_project_turn(
        run,
        ProjectTurnRequest(
            run_id=run.run_id,
            project_run_id="project-1",
            task_id="task-1",
            goal_id="goal-1",
            session_id="session-1",
            cycle_id="cycle-1",
            milestone="finish the project",
            prompt="work",
        ),
    )

    assert result.error is not None
    assert result.error.code == "context_overflow"
    assert result.error.message == "budget exceeded"
    assert result.condition == AutonomyLoopConditionKind.RETRYABLE_FAILURE


def _seed_project_task(db_path: Path) -> None:
    manager = TaskManager.for_lifecycle_db(db_path=db_path)
    manager.create_task(
        session_id="session-1",
        mode_name="project",
        goal="ship project controls",
        agent_id="agent-1",
        task_id="task-1",
    )
    autonomy_run = build_autonomy_run(
        goal_text="ship project controls",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref="local:/workspace#commit=abc;dirty=clean",
        max_iterations=3,
    ).model_copy(update={"task_id": "task-1"})
    project_run = build_project_run_projection(
        autonomy_run,
        objective_ledger_ref="artifact:objective.json",
        evidence_ledger_ref="artifact:evidence.jsonl",
        resume_packet_ref="artifact:resume.json",
        operator_decision_log_ref="artifact:operator-decisions.jsonl",
        capability_plan_ref="artifact:capabilities.json",
        metrics_summary_ref="artifact:metrics.json",
    )
    record_project_cycle(
        manager,
        project_run,
        cycle_id="cycle-1",
        milestone="control proof",
        intended_action="exercise operator controls",
        evidence_refs=("artifact:evidence.jsonl#cycle-1",),
        validation_refs=("pytest:tests/cli/test_autonomy_command.py",),
        decision=ProjectCycleDecision.CONTINUE,
    )


@pytest.mark.parametrize(
    ("changes", "has_receipt"),
    [
        pytest.param({"status": "started", "result_ref": None}, False, id="started"),
        pytest.param({"result_ref": None}, True, id="incomplete"),
        pytest.param({}, False, id="missing-receipt"),
        pytest.param({"task_id": "other-task"}, True, id="foreign-task"),
    ],
)
def test_project_status_inspects_effects_without_resuming(
    tmp_path: Path, changes: dict, has_receipt: bool
) -> None:
    db_path = tmp_path / "tasks.db"
    _seed_project_task(db_path)
    with closing(TaskManager.for_lifecycle_db(db_path=db_path)) as manager:
        for branch in ("first", "second"):
            action = GitRemoteProjectAction(
                tool_name="git.push",
                repository="/workspace",
                remote="origin",
                source_ref="refs/heads/main",
                ref=f"refs/heads/{branch}",
                expected_oid="a" * 40,
                previous_oid=None,
            )
            effect = ProjectEffectRecord(
                task_id="task-1",
                effect_id=f"effect:git.push:{branch}",
                idempotency_key=action.scope,
                actor_ref="private-actor",
                capability_ref=action.tool_name,
                precondition_refs=action.precondition_refs,
                result_ref=action.result_ref,
                non_reversible_reason="published",
                status=ProjectEffectStatus.SUCCEEDED,
            )
            receipt = _readback_receipt(
                action, observed_oid=action.expected_oid, observed_target_oid=None
            )
            save_project_effect_record(
                manager,
                effect,
                receipt=receipt if branch == "first" or has_receipt else None,
            )
        checkpoint_id, state = manager.get_latest_checkpoint("task-1")
        state["payload"]["project_effects"]["effect:git.push:second"].update(changes)
        manager.save_checkpoint("task-1", checkpoint_id, state)
        issue_project_permission_grant(
            manager,
            task_id="task-1",
            grant_id="private-grant",
            tool_name="git.push",
            scope=action.scope,
            issued_at_ms=1,
            expires_at_ms=4_000_000_000_000,
            max_uses=1,
        )
        task = manager.get_task("task-1")
        checkpoint = manager.get_latest_checkpoint("task-1")
        code, output = _run_project_cli(tmp_path, db_path, "status")
        assert code == 0
        inbox = json.loads(output)["operator_inbox"]
        assert inbox["resume_action"] == "inspect-blocker"
        assert "do not repeat" in inbox["resume_hint"]
        assert inbox["completed_effect_refs"] == ["effect:git.push:first"]
        assert inbox["uncertain_effect_refs"] == ["effect:git.push:second"]
        command = [*_root_args(tmp_path), "autonomy", "project", "--task-db"]
        code, shown = _run_cli([*command, str(db_path), "show", "task-1"])
        assert code == 0
        assert "completed_effect_refs: effect:git.push:first" in shown
        assert "uncertain_effect_refs: effect:git.push:second" in shown
        assert "private-" not in output + shown
        assert manager.get_task("task-1") == task
        assert manager.get_latest_checkpoint("task-1") == checkpoint


def _save_private_pr(manager, task_id, case):
    from tests.tools.github.test_project_open_pr import _open_pr_result

    key = "private-pr-key"
    ref = f"effect:github.open_pr:{key}"
    result = _open_pr_result()
    data = result["data"]
    repo = f"{data['owner']}/{data['repo']}"
    effect = ProjectEffectRecord(
        task_id=task_id,
        effect_id=ref,
        idempotency_key=key,
        actor_ref="agent:writer",
        capability_ref="github.open_pr",
        precondition_refs=(
            f"github:repository:{repo}",
            f"github:head:{data['head']}@{data['head_sha']}",
            f"github:base:{data['base']}",
        ),
        result_ref=f"github:pull:{repo}#17",
        non_reversible_reason="published",
        status=ProjectEffectStatus.SUCCEEDED,
    )
    save_project_effect_record(manager, effect, receipt={**data, **result["source"]})
    cid, state = manager.get_latest_checkpoint(task_id)
    if case == "missing":
        del state["payload"]["project_effects"][ref]
    elif case == "conflict":
        state["payload"]["project_effect_receipts"][ref]["number"] = 18
    elif case == "mixed":
        state["project_run"]["effect_refs"].append("effect:git.push:missing")
    manager.save_checkpoint(task_id, cid, state)
    return f"effect:github.open_pr:sha256:{sha256(key.encode()).hexdigest()}"


@pytest.mark.parametrize("case", ["confirmed", "conflict", "missing", "mixed"])
def test_private_pr_projection(tmp_path, case):
    db_path = tmp_path / "tasks.db"
    _seed_project_task(db_path)
    with closing(TaskManager.for_lifecycle_db(db_path=db_path)) as manager:
        display = _save_private_pr(manager, "task-1", case)
        checkpoint = manager.get_latest_checkpoint("task-1")
        task = manager.get_task("task-1")
    confirmed = case in ("confirmed", "mixed")
    completed = [display] if confirmed else []
    uncertain = [] if confirmed else [display]
    if case == "mixed":
        uncertain.append("effect:git.push:missing")
    for action in ("status", "show", "report"):
        code, output = _run_project_cli(tmp_path, db_path, action)
        assert code == 0 and "private-pr-key" not in output
        report = action == "report"
        view = json.loads(output)["project_report" if report else "operator_inbox"]
        assert view["completed_effect_refs"] == completed
        assert view["uncertain_effect_refs"] == uncertain
        run = view["project_run"] if report else view
        assert run["effect_refs"] == completed + uncertain
        code, text = _run_cli(
            [
                *_root_args(tmp_path),
                "autonomy",
                "project",
                "--task-db",
                str(db_path),
                action,
                "task-1",
            ]
        )
        assert code == 0 and display in text and "private-pr-key" not in text
        assert ("do not repeat" in text) == bool(uncertain)
    with closing(TaskManager.for_lifecycle_db(db_path=db_path)) as manager:
        assert manager.get_latest_checkpoint("task-1") == checkpoint
        assert manager.get_task("task-1") == task
        if uncertain:
            manager.transition_task(task_id="task-1", to_state="cancelled")
            code, output = _run_project_cli(tmp_path, db_path, "report")
            assert (
                code == 0
                and json.loads(output)["project_report"]["next_action"] == "stop"
            )


def test_project_status_without_task_session_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.db"
    _seed_project_task(db_path)
    with closing(TaskManager.for_lifecycle_db(db_path=db_path)) as manager:
        metadata = manager.get_task("task-1").metadata
        del metadata["parent_session_id"]
        manager.update_task_metadata(task_id="task-1", metadata=metadata)
    code, output = _run_project_cli(tmp_path, db_path, "status")
    assert code == 0
    assert json.loads(output)["operator_inbox"]["resume_action"] == "continue"


def test_autonomy_project_operator_controls_use_task_lifecycle_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tasks.db"
    _seed_project_task(db_path)

    pause_code, pause_output = _run_project_cli(tmp_path, db_path, "pause")
    redirect_code, redirect_output = _run_project_cli(
        tmp_path,
        db_path,
        "redirect",
        "--direction",
        "finish the release notes first",
    )
    resume_code, _resume_output = _run_project_cli(tmp_path, db_path, "resume")
    priority_code, _priority_output = _run_project_cli(
        tmp_path,
        db_path,
        "reprioritize",
        "--priority",
        "high",
    )
    answer_code, _answer_output = _run_project_cli(
        tmp_path,
        db_path,
        "answer-input-request",
        "--input-request-id",
        "input-1",
        "--answer",
        "continue",
    )
    budget_code, budget_output = _run_project_cli(
        tmp_path,
        db_path,
        "extend-budget",
        "--extra-iterations",
        "2",
        "--extra-tool-calls",
        "5",
    )
    report_code, report_output = _run_project_cli(tmp_path, db_path, "report")

    paused = json.loads(pause_output)["project"]
    paused_payload = json.loads(pause_output)
    budget = json.loads(budget_output)["project"]
    redirected = json.loads(redirect_output)["project"]
    budget_payload = json.loads(budget_output)
    report = json.loads(report_output)["project_report"]

    assert pause_code == 0
    assert resume_code == 0
    assert priority_code == 0
    assert redirect_code == 0
    assert answer_code == 0
    assert budget_code == 0
    assert report_code == 0
    assert paused["state"] == "paused"
    assert paused_payload["operator_inbox"]["state"] == "waiting"
    assert paused_payload["operator_inbox"]["resume_action"] == "continue"
    assert paused_payload["operator_inbox"]["last_checkpoint_id"].endswith(":cycle-1")
    assert budget["state"] == "active"
    assert budget_payload["operator_inbox"]["state"] == "running"
    assert budget_payload["operator_inbox"]["resume_action"] == "continue"
    assert budget["priority"] == "high"
    assert redirected["direction"] == "finish the release notes first"
    assert budget["operator_answer_count"] == 1
    assert budget["budget_extensions"]["extra_iterations"] == 2
    assert budget["budget_extensions"]["extra_tool_calls"] == 5
    assert budget["cycle_count"] == 1
    assert report["project_run"]["task_id"] == "task-1"
    assert report["outcome"] == "in_progress"
    assert report["metrics"]["operator_intervention_count"] is None
    assert report["metrics"]["proof_packet_completeness_percent"] is None


def test_autonomy_start_replay_writes_terminal_proof(tmp_path: Path) -> None:
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "ship the proof packet",
            "--replay-response",
            "completed from replay",
            "--verification-waiver",
            "replay fixture has no external verifier",
            "--turn-timeout-seconds",
            "600",
            "--verification-timeout-seconds",
            "900",
            "--json",
        ]
    )

    payload = json.loads(output)
    run = payload["run"]

    assert code == 0
    assert run["status"] == "completed"
    assert run["phase"] == "closed"
    proof_path = Path(run["proof_packet_ref"])
    assert proof_path.exists()
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    assert proof["final_operator_summary"] == "completed from replay"
    assert proof["commands_run"][0]["status"] == "succeeded"
    assert proof["workspace_ref"].startswith("local:")
    assert run["execution_selectors"]["turn_timeout_seconds"] == 600
    assert run["execution_selectors"]["verification_timeout_seconds"] == 900


def test_autonomy_start_persists_repository_lifecycle_refs(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    repository = workspace / "repository"
    repository.mkdir()
    (repository / ".git").mkdir()
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "persist the repository lifecycle",
            "--workspace",
            str(workspace),
            "--repository",
            str(repository),
            "--expected-check",
            "lint",
            "--expected-check",
            "tests (3.11)",
            "--replay-response",
            "completed from replay",
            "--verification-waiver",
            "repository lifecycle fixture",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "data/task/task.db")
    checkpoint = load_latest_project_checkpoint(restarted, task_id=run["task_id"])

    assert code == 0
    assert checkpoint is not None
    lifecycle = checkpoint.payload["repository_lifecycle"]
    project_run = checkpoint.project_run
    assert set(lifecycle) == {
        project_run.objective_ledger_ref,
        project_run.evidence_ledger_ref,
        project_run.resume_packet_ref,
        project_run.operator_decision_log_ref,
        project_run.capability_plan_ref,
        project_run.metrics_summary_ref,
    }
    resume = lifecycle[project_run.resume_packet_ref]
    assert project_run.workspace_ref == run["workspace_ref"]
    assert str(repository) in project_run.workspace_ref
    assert str(workspace) in resume["workspace_boundary"]
    assert resume["execution_repository"] == run["workspace_ref"]
    assert resume["task_plan_required"] is True
    assert resume["expected_checks"] == ["lint", "tests (3.11)"]
    assert "workspace_boundary" not in type(project_run).model_fields


def test_autonomy_start_rejects_repository_outside_boundary(
    tmp_path: Path, capsys
) -> None:
    boundary = tmp_path / "boundary"
    repository = tmp_path / "repository"
    boundary.mkdir()
    repository.mkdir()
    (repository / ".git").mkdir()

    rc, _output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "reject ambiguous repository",
            "--workspace",
            str(boundary),
            "--repository",
            str(repository),
        ]
    )

    assert rc == 1
    assert "inside the workspace boundary" in capsys.readouterr().err


def test_autonomy_start_rejects_non_git_repository(tmp_path: Path, capsys) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()

    rc, _output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "require exact repository",
            "--workspace",
            str(tmp_path),
            "--repository",
            str(repository),
        ]
    )

    assert rc == 1
    assert "does not contain .git" in capsys.readouterr().err


def test_autonomy_start_with_verify_command_records_test_evidence(
    tmp_path: Path,
) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'print(\"verify ok\")'"

    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "ship with verification",
            "--replay-response",
            "completed from replay",
            "--verify-command",
            verify_command,
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))

    assert code == 0
    assert run["status"] == "completed"
    assert proof["validation_summary"].endswith("verification commands passed.")
    assert proof["tests_run"][0]["status"] == "passed"
    assert proof["tests_run"][0]["summary"] == "verify ok"


def test_invalid_project_config_closes_foreground_run(tmp_path: Path) -> None:
    config = tmp_path / "broken.json"
    config.write_text("{", encoding="utf-8")
    with patch("openminion.cli.commands.autonomy.run_project_turn") as turn:
        _run_cli(
            [
                *_root_args(tmp_path),
                "--config",
                str(config),
                "autonomy",
                "start",
                "--goal",
                "Check configuration",
                "--verify-command",
                f"{shlex.quote(sys.executable)} -V",
                "--json",
            ]
        )
    turn.assert_not_called()
    store = AutonomyRunStore(root=resolve_autonomy_state_root(tmp_path / "home"))
    (run,) = store.list_runs()
    assert run.status == AutonomyRunStatus.FAILED
    assert Path(run.proof_packet_ref).is_file()


def test_autonomy_start_blocks_when_verify_command_fails(tmp_path: Path) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(7)'"

    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "ship with failing verification",
            "--replay-response",
            "completed from replay",
            "--verify-command",
            verify_command,
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))

    assert code == 0
    assert run["status"] == "blocked"
    assert run["last_error"]["code"] == "VERIFICATION_FAILED"
    assert proof["failure_or_blocker"]["code"] == "VERIFICATION_FAILED"
    assert proof["tests_run"][0]["status"] == "failed"
    assert proof["tests_run"][0]["exit_code"] == 7
    assert proof["validation_summary"].endswith("verification commands did not pass.")


def test_autonomy_start_require_verification_blocks_without_check(
    tmp_path: Path,
) -> None:
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "must verify",
            "--replay-response",
            "completed from replay",
            "--require-verification",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))

    assert code == 0
    assert run["status"] == "blocked"
    assert run["last_error"]["code"] == "VERIFICATION_REQUIRED"
    assert proof["failure_or_blocker"]["code"] == "VERIFICATION_REQUIRED"
    assert proof["tests_run"] == []


def test_autonomy_start_verification_waiver_records_failed_check(
    tmp_path: Path,
) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(9)'"

    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "waived verification",
            "--replay-response",
            "completed from replay",
            "--verify-command",
            verify_command,
            "--verification-waiver",
            "operator accepted failing fixture for local proof",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))

    assert code == 0
    assert run["status"] == "completed"
    assert proof["tests_run"][0]["status"] == "failed"
    assert proof["verification_waiver"]["reason"] == (
        "operator accepted failing fixture for local proof"
    )
    assert proof["failure_or_blocker"] is None


def test_autonomy_list_and_show_use_same_store(tmp_path: Path) -> None:
    start_code, start_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "inspect me",
            "--replay-response",
            "done",
            "--verification-waiver",
            "replay fixture has no external verifier",
            "--json",
        ]
    )
    run_id = json.loads(start_output)["run"]["run_id"]

    list_code, list_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "list", "--json"]
    )
    show_code, show_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "show", run_id, "--json"]
    )

    assert start_code == 0
    assert list_code == 0
    assert show_code == 0
    assert json.loads(list_output)["runs"][0]["run_id"] == run_id
    assert json.loads(show_output)["run"]["run_id"] == run_id


def test_autonomy_show_can_include_terminal_proof(tmp_path: Path) -> None:
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "inspect proof",
            "--replay-response",
            "done",
            "--verification-waiver",
            "replay fixture has no external verifier",
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    code, show_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "show",
            run_id,
            "--include-proof",
            "--json",
        ]
    )

    payload = json.loads(show_output)
    assert code == 0
    assert payload["run"]["run_id"] == run_id
    assert payload["proof"]["run_id"] == run_id
    assert payload["proof"]["status"] == "completed"


def test_autonomy_start_records_delegated_role_evidence(tmp_path: Path) -> None:
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "synthesize delegated proof",
            "--replay-response",
            "base summary",
            "--delegate-result",
            "worker:success:patched implementation",
            "--delegate-result",
            "explorer:success:checked owner surfaces",
            "--delegate-result",
            "reviewer:success:reviewed verification evidence",
            "--verification-waiver",
            "replay fixture has no external verifier",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))

    assert code == 0
    assert run["status"] == "completed"
    assert "Delegation evidence:" in run["operator_summary"]
    assert [item["role"] for item in proof["delegation_results"]] == [
        "worker",
        "explorer",
        "reviewer",
    ]
    assert proof["delegation_aggregation"]["total_children"] == 3
    assert proof["delegation_aggregation"]["success_count"] == 3


def test_autonomy_start_records_context_budget_evidence(tmp_path: Path) -> None:
    long_goal = " ".join(["preserve context while trimming older details"] * 80)

    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            long_goal,
            "--replay-response",
            "done",
            "--delegate-result",
            "worker:success:" + "worker detail " * 80,
            "--context-budget-tokens",
            "40",
            "--context-required-fact",
            "must keep sqlite migration note",
            "--verification-waiver",
            "replay fixture has no external verifier",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))
    budget = proof["context_budget"]

    assert code == 0
    assert run["status"] == "completed"
    assert budget["max_tokens"] == 40
    assert budget["estimated_tokens_after"] < budget["estimated_tokens_before"]
    assert budget["retained_required_facts"] == ["must keep sqlite migration note"]


def test_autonomy_start_with_zero_iterations_blocks_with_proof(
    tmp_path: Path,
) -> None:
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "blocked goal",
            "--max-iterations",
            "0",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))

    assert code == 0
    assert run["status"] == "blocked"
    assert proof["failure_or_blocker"]["code"] == "BUDGET_EXHAUSTED"
    assert "Resume with --max-iterations" in run["next_action_hint"]


def test_autonomy_resume_blocked_run_completes_with_replay(tmp_path: Path) -> None:
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "resume me",
            "--max-iterations",
            "0",
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            run_id,
            "--replay-response",
            "resumed successfully",
            "--max-iterations",
            "1",
            "--verification-waiver",
            "replay fixture has no external verifier",
            "--json",
        ]
    )

    run = json.loads(resume_output)["run"]
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "data/task/task.db")
    checkpoint = load_latest_project_checkpoint(manager, task_id=run["task_id"])
    manager.close()
    assert code == 0
    assert run["status"] == "completed"
    assert run["operator_summary"] == "resumed successfully"
    assert checkpoint is not None
    resume_packet = checkpoint.payload["repository_lifecycle"][
        checkpoint.project_run.resume_packet_ref
    ]
    assert resume_packet["task_plan_required"] is True


def test_autonomy_resume_blocks_when_durable_task_is_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "preserve the original project task",
            "--max-iterations",
            "0",
            "--json",
        ]
    )
    original = json.loads(output)["run"]
    replacement_db = tmp_path / "replacement-task.db"

    def reject_provider_call(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("provider must not run without the durable project task")

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.run_project_turn",
        reject_provider_call,
    )
    code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            original["run_id"],
            "--max-iterations",
            "1",
            "--task-db",
            str(replacement_db),
            "--verification-waiver",
            "local missing-task fixture",
            "--json",
        ]
    )

    resumed = json.loads(resume_output)["run"]
    replacement = TaskManager.for_lifecycle_db(db_path=replacement_db)
    try:
        assert code == 0
        assert resumed["status"] == "blocked"
        assert resumed["checkpoint_id"] == original["checkpoint_id"]
        assert resumed["last_error"]["code"] == "PROJECT_TASK_MISSING"
        assert replacement.get_task(original["task_id"]) is None
    finally:
        replacement.close()


def test_autonomy_resume_preserves_cycle_summaries(tmp_path: Path) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(1)'"
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "summarize every cycle",
            "--replay-response",
            "first cycle",
            "--verify-command",
            verify_command,
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            run_id,
            "--replay-response",
            "second cycle",
            "--max-iterations",
            "2",
            "--verification-waiver",
            "local cumulative-summary fixture",
            "--json",
        ]
    )

    run = json.loads(resume_output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text())
    assert code == 0
    assert run["status"] == "completed"
    assert proof["cycle_summaries"] == ["first cycle", "second cycle"]


def test_autonomy_resume_preflight_preserves_cycle_summaries(
    tmp_path: Path,
    monkeypatch,
) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(1)'"
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "preserve summary through blocked resume",
            "--replay-response",
            "first cycle",
            "--verify-command",
            verify_command,
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.verifier_preflight_error",
        lambda *_args, **_kwargs: AutonomyRunError(
            code="VERIFIER_UNAVAILABLE",
            message="verifier unavailable",
        ),
    )

    code, resume_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "resume", run_id, "--json"]
    )

    run = json.loads(resume_output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))
    assert code == 0
    assert run["status"] == "blocked"
    assert proof["cycle_summaries"] == ["first cycle"]


def test_autonomy_resume_preserves_provider_error_after_blocked_checkpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(1)'"
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "resume after provider interruption",
            "--replay-response",
            "first cycle",
            "--verify-command",
            verify_command,
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    def fail_turn(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise ProviderError(
            "empty after retries",
            code="EMPTY_PROVIDER_RESPONSE",
        )

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.run_project_turn",
        fail_turn,
    )
    code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            run_id,
            "--max-iterations",
            "2",
            "--json",
        ]
    )

    resumed = json.loads(resume_output)["run"]
    assert code == 0
    assert resumed["status"] == "blocked"
    assert resumed["last_error"] == {
        "code": "EMPTY_PROVIDER_RESPONSE",
        "detail": None,
        "message": "empty after retries",
    }


def test_autonomy_start_interrupts_to_resumable_blocked_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def interrupt_turn(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.run_project_turn",
        interrupt_turn,
    )
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "resume after operator interruption",
            "--verification-waiver",
            "local interruption fixture",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "data/task/task.db")
    task = manager.get_task(run["task_id"])

    assert code == 130
    assert run["status"] == "blocked"
    assert run["phase"] == "closed"
    assert run["last_error"]["code"] == "OPERATOR_INTERRUPTED"
    assert run["next_action_hint"].endswith(f"autonomy resume {run['run_id']}`.")
    assert task is not None
    assert task.state.value == "paused"
    released_claim = manager.lifecycle_repository.acquire_project_cycle_claim(
        task_id=task.task_id,
        owner_id="replacement-worker",
        expected_checkpoint_id=run["checkpoint_id"],
    )
    manager.lifecycle_repository.release_project_cycle_claim(released_claim)

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.run_project_turn",
        lambda *_args, **_kwargs: ProjectTurnResult(
            summary="resumed successfully",
            task_plan=TaskPlan(
                plan_id="resume-plan",
                objective="resume after operator interruption",
                status="completed",
                steps=[
                    TaskPlanStep(
                        step_id="resume",
                        description="Resume the interrupted project",
                        status="completed",
                    )
                ],
            ),
        ),
    )
    resume_code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            run["run_id"],
            "--verification-waiver",
            "local interruption fixture",
            "--json",
        ]
    )

    resumed = json.loads(resume_output)["run"]
    assert resume_code == 0
    assert resumed["run_id"] == run["run_id"]
    assert resumed["status"] == "completed"


def test_autonomy_resume_keeps_live_cycle_claim_non_terminal(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def interrupt_turn(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.run_project_turn",
        interrupt_turn,
    )
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "preserve the active worker",
            "--verification-waiver",
            "local claim fixture",
            "--json",
        ]
    )
    run = json.loads(output)["run"]
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "data/task/task.db")
    claim = manager.lifecycle_repository.acquire_project_cycle_claim(
        task_id=run["task_id"],
        owner_id="active-worker",
        expected_checkpoint_id=run["checkpoint_id"],
    )
    try:
        resume_code, resume_output = _run_cli(
            [
                *_root_args(tmp_path),
                "autonomy",
                "resume",
                run["run_id"],
                "--verification-waiver",
                "local claim fixture",
                "--json",
            ]
        )
    finally:
        manager.lifecycle_repository.release_project_cycle_claim(claim)
        manager.close()

    resumed = json.loads(resume_output)["run"]
    assert code == 130
    assert resume_code == 0
    assert resumed["status"] == "running"
    assert resumed["last_error"] is None


def test_autonomy_resume_uses_approved_iteration_extension(tmp_path: Path) -> None:
    counter = tmp_path / "verification-count"
    script = (
        "from pathlib import Path; "
        f"p=Path({str(counter)!r}); "
        "n=int(p.read_text())+1 if p.exists() else 1; "
        "p.write_text(str(n)); raise SystemExit(n < 3)"
    )
    verify = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "finish after an approved extension",
            "--max-iterations",
            "1",
            "--replay-response",
            "first attempt",
            "--verify-command",
            verify,
            "--json",
        ]
    )
    blocked = json.loads(output)["run"]
    assert blocked["status"] == "blocked"

    extend_code, _extend_output = _run_project_cli(
        tmp_path,
        tmp_path / "data/task/task.db",
        "extend-budget",
        "--extra-iterations",
        "2",
        task_id=blocked["task_id"],
    )
    resume_code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            blocked["run_id"],
            "--replay-response",
            "continued attempt",
            "--json",
        ]
    )

    resumed = json.loads(resume_output)["run"]
    assert extend_code == 0
    assert resume_code == 0
    assert resumed["status"] == "completed"
    assert counter.read_text(encoding="utf-8") == "3"


def test_autonomy_resume_interrupts_to_resumable_blocked_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "interrupt a resumed run",
            "--max-iterations",
            "0",
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    def interrupt_turn(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.run_project_turn",
        interrupt_turn,
    )
    code, resume_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            run_id,
            "--max-iterations",
            "1",
            "--verification-waiver",
            "local interruption fixture",
            "--json",
        ]
    )

    resumed = json.loads(resume_output)["run"]
    assert code == 130
    assert resumed["run_id"] == run_id
    assert resumed["status"] == "blocked"
    assert resumed["last_error"]["code"] == "OPERATOR_INTERRUPTED"


def test_autonomy_interrupt_after_completion_preserves_terminal_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def interrupt_proof(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.write_terminal_proof",
        interrupt_proof,
    )
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "preserve completed state",
            "--replay-response",
            "completed before interruption",
            "--verification-waiver",
            "local terminal fixture",
            "--json",
        ]
    )

    run = json.loads(output)["run"]
    assert code == 130
    assert run["status"] == "completed"
    assert run["operator_summary"] == "completed before interruption"
    assert run["last_error"] is None


def test_autonomy_cancel_writes_cancelled_proof(tmp_path: Path) -> None:
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "cancel me",
            "--max-iterations",
            "0",
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    code, cancel_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "cancel", run_id, "--json"]
    )

    run = json.loads(cancel_output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))
    assert code == 0
    assert run["status"] == "cancelled"
    assert proof["status"] == "cancelled"


def test_autonomy_cancel_preserves_cycle_summaries(tmp_path: Path) -> None:
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(1)'"
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "cancel after one cycle",
            "--replay-response",
            "first cycle",
            "--verify-command",
            verify_command,
            "--json",
        ]
    )
    run_id = json.loads(output)["run"]["run_id"]

    code, cancel_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "cancel", run_id, "--json"]
    )

    run = json.loads(cancel_output)["run"]
    proof = json.loads(Path(run["proof_packet_ref"]).read_text(encoding="utf-8"))
    assert code == 0
    assert run["status"] == "cancelled"
    assert proof["cycle_summaries"] == ["first cycle"]


def test_unattended_autonomy_schedules_one_cycle_and_cancel_removes_it(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class CronStore:
        def __init__(self) -> None:
            self.jobs: dict[str, dict[str, object]] = {}

        def add_cron_job(self, *, job_id, **kwargs):  # noqa: ANN001, ANN003
            self.jobs[job_id] = kwargs
            return job_id

        def delete_cron_job(self, job_id):  # noqa: ANN001
            self.jobs.pop(job_id, None)

        def close(self) -> None:
            return None

    cron_store = CronStore()
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.configured_cron_store",
        lambda _args, config_ref: cron_store,
    )
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.ensure_project_daemon_ready",
        lambda _args, config_ref: None,
    )
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(0)'"
    code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "run in the daemon",
            "--workspace",
            str(tmp_path),
            "--verify-command",
            verify_command,
            "--unattended",
            "--cycle-interval-seconds",
            "17",
            "--json",
        ]
    )
    run = json.loads(output)["run"]
    job_id = next(iter(cron_store.jobs))

    assert code == 0
    assert run["status"] == "running"
    assert cron_store.jobs[job_id]["payload"]["kind"] == "projectCycle"
    assert cron_store.jobs[job_id]["payload"]["cycle_interval_seconds"] == 17

    cancel_code, cancelled_output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "cancel",
            run["run_id"],
            "--json",
        ]
    )

    assert cancel_code == 0
    assert json.loads(cancelled_output)["run"]["status"] == "cancelled"
    assert cron_store.jobs == {}


def test_unattended_resume_after_run_projection_save_failure(tmp_path):
    save = AutonomyRunStore.save
    failed = []

    def fail_projection(store, run):
        if run.operator_summary == "first cycle":
            failed.append(run.checkpoint_id)
            raise OSError("run projection unavailable")
        save(store, run)

    args = [*_root_args(tmp_path), "autonomy"]
    with patch.object(AutonomyRunStore, "save", fail_projection):
        _run_cli(
            [
                *args,
                "start",
                "--goal",
                "resume interrupted work",
                "--workspace",
                str(tmp_path),
                "--replay-response",
                "first cycle",
                "--verify-command",
                "false",
                "--max-iterations",
                "3",
                "--json",
            ]
        )
    store = AutonomyRunStore(root=resolve_autonomy_state_root(tmp_path / "home"))
    (run,) = store.list_runs()
    db = tmp_path / "data" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    with closing(TaskManager.for_lifecycle_db(db_path=db)) as manager:
        checkpoint = load_latest_project_checkpoint(manager, task_id=run.task_id)
        with pytest.raises(StaleProjectCycleClaim, match="no longer current"):
            schedule_project_wake(
                cron_store=None, store=store, manager=manager, run=run
            )
    assert failed == [checkpoint.checkpoint_id]
    assert checkpoint.expected_checkpoint_id == run.checkpoint_id
    assert checkpoint.next_wake_job_id

    with (
        patch("openminion.cli.commands.autonomy.ensure_project_daemon_ready"),
        patch("openminion.cli.commands.autonomy_project.configured_cron_store") as cron,
    ):
        code, output = _run_cli([*args, "resume", run.run_id, "--unattended", "--json"])
    assert code == 0
    assert json.loads(output)["run"]["checkpoint_id"] == checkpoint.checkpoint_id
    assert store.require(run.run_id).checkpoint_id == checkpoint.checkpoint_id
    add_job = cron.return_value.add_cron_job
    add_job.assert_called_once()
    assert add_job.call_args.kwargs["job_id"] == checkpoint.next_wake_job_id


def test_unattended_start_daemon_failure_precedes_durable_launch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fail_daemon(*_args, **_kwargs) -> None:
        raise RuntimeError("daemon unavailable")

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.ensure_project_daemon_ready",
        fail_daemon,
    )
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.configured_cron_store",
        lambda *_args, **_kwargs: pytest.fail("wake scheduled before readiness"),
    )
    verify_command = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(0)'"

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                *_root_args(tmp_path),
                "autonomy",
                "start",
                "--goal",
                "wait for the daemon",
                "--verify-command",
                verify_command,
                "--unattended",
                "--json",
            ]
        )
    assert exc_info.value.code == 2

    assert (
        AutonomyRunStore(
            root=resolve_autonomy_state_root(tmp_path / "home")
        ).list_runs()
        == []
    )
    manager = TaskManager.for_lifecycle_db(
        db_path=tmp_path / "data" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    )
    try:
        assert manager.list_open_tasks_for_session("autonomy") == []
    finally:
        manager.close()


def test_unattended_resume_daemon_failure_preserves_prior_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "resume after daemon readiness",
            "--max-iterations",
            "0",
            "--json",
        ]
    )
    original = json.loads(output)["run"]

    def fail_daemon(*_args, **_kwargs) -> None:
        raise RuntimeError("daemon unavailable")

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.ensure_project_daemon_ready",
        fail_daemon,
    )
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.configured_cron_store",
        lambda *_args, **_kwargs: pytest.fail("wake scheduled before readiness"),
    )

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                *_root_args(tmp_path),
                "autonomy",
                "resume",
                original["run_id"],
                "--max-iterations",
                "1",
                "--verification-waiver",
                "deterministic readiness fixture",
                "--unattended",
                "--json",
            ]
        )
    assert exc_info.value.code == 2

    current = AutonomyRunStore(
        root=resolve_autonomy_state_root(tmp_path / "home")
    ).require(original["run_id"])
    assert current.status == AutonomyRunStatus.BLOCKED
    manager = TaskManager.for_lifecycle_db(
        db_path=tmp_path / "data" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    )
    try:
        task = manager.get_task(original["task_id"])
        assert task is not None and task.state == TaskLifecycleState.PAUSED
    finally:
        manager.close()


def test_unattended_cancel_retries_linked_wake_deletion(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class CronStore:
        def __init__(self) -> None:
            self.jobs: dict[str, dict[str, object]] = {}
            self.fail_delete = False

        def add_cron_job(self, *, job_id, **kwargs):  # noqa: ANN001, ANN003
            self.jobs[job_id] = kwargs
            return job_id

        def delete_cron_job(self, job_id):  # noqa: ANN001
            if self.fail_delete:
                self.fail_delete = False
                raise RuntimeError("delete unavailable")
            self.jobs.pop(job_id, None)

        def close(self) -> None:
            return None

    cron_store = CronStore()
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.configured_cron_store",
        lambda _args, config_ref: cron_store,
    )
    monkeypatch.setattr(
        "openminion.cli.commands.autonomy.ensure_project_daemon_ready",
        lambda _args, config_ref: None,
    )
    verify = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(0)'"
    _code, output = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "cancel reliably",
            "--verify-command",
            verify,
            "--unattended",
            "--json",
        ]
    )
    run = json.loads(output)["run"]
    cron_store.fail_delete = True

    first_code, _first_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "cancel", run["run_id"]]
    )
    assert first_code != 0

    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "data/task/task.db")
    task = manager.get_task(run["task_id"])
    assert task is not None and task.state == TaskLifecycleState.CANCELLED
    assert cron_store.jobs

    code, retry_output = _run_cli(
        [*_root_args(tmp_path), "autonomy", "cancel", run["run_id"], "--json"]
    )
    assert code == 0
    assert json.loads(retry_output)["run"]["status"] == "cancelled"
    assert cron_store.jobs == {}


def test_autonomy_start_requires_goal(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([*_root_args(tmp_path), "autonomy", "start"])

    assert exc_info.value.code == 2


def test_security_project_arguments_are_explicit_and_complete(tmp_path):
    from openminion.cli.commands.project_security import security_project_selection
    from openminion.cli.commands.project_launch import parse_focus_project_launch

    parser = build_parser()
    args = parser.parse_args(
        [
            "autonomy",
            "start",
            "--goal",
            "repair",
            "--security-source-task-id",
            "scan-task",
            "--security-review-ref",
            "artifact://sha256/" + "a" * 64,
            "--security-finding-id",
            "F-1",
            "--security-write-path",
            "app.py",
        ]
    )
    selected = security_project_selection(args)
    assert selected.source_task_id == "scan-task"
    assert selected.write_paths == ("app.py",)
    args.security_finding_id = ""
    with pytest.raises(ValueError, match="all four"):
        security_project_selection(args)
    with pytest.raises(ValueError, match="all four"):
        parse_focus_project_launch(
            "/project start --goal repair --security-source-task-id scan-task",
            session_id="session",
            agent_id="agent",
            workspace_boundary=tmp_path,
            config_ref=None,
        )


def test_unattended_resume_recovers_unprojected_interruption(tmp_path):
    from openminion.cli.commands.autonomy_project import resume_project_run
    from openminion.modules.task.project.progress import (
        record_project_cycle_interruption,
    )
    from tests.services.runtime.test_project_worker import _project

    store, manager, run = _project(tmp_path)
    with closing(manager):
        before = load_latest_project_checkpoint(manager, task_id=run.task_id)
        selectors = run.execution_selectors.model_copy(
            update={"verification_commands": ("false",)}
        )
        run = run.model_copy(
            update={
                "checkpoint_id": before.checkpoint_id,
                "execution_selectors": selectors,
            }
        )
        store.save(run)
        claim = manager.lifecycle_repository.acquire_project_cycle_claim(
            task_id=run.task_id,
            owner_id="worker",
            expected_checkpoint_id=before.checkpoint_id,
        )
        with (
            patch.object(store, "save", side_effect=OSError("interrupted")),
            pytest.raises(OSError, match="interrupted"),
        ):
            record_project_cycle_interruption(
                task_manager=manager,
                autonomy_store=store,
                run=run,
                checkpoint=before,
                claim=claim,
                error=RuntimeError("stopped"),
                triggering_cron_job_id=None,
            )
        manager.lifecycle_repository.release_project_cycle_claim(claim)
        latest = load_latest_project_checkpoint(manager, task_id=run.task_id)
        assert latest.expected_checkpoint_id == run.checkpoint_id
        recovered = resume_project_run(
            manager, store, run, workspace=tmp_path, waiver=None
        )
        assert recovered.checkpoint_id == latest.checkpoint_id
        assert recovered.status == AutonomyRunStatus.BLOCKED
        assert manager.get_task(run.task_id).state == TaskLifecycleState.PAUSED
        assert manager.get_linked_cron_job(run.task_id) is None


def test_autonomy_resume_keeps_missing_checkpoint_blocked(tmp_path):
    from openminion.cli.commands.autonomy_project import resume_project_run

    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.sqlite")
    store = AutonomyRunStore(root=tmp_path / "runs")
    run = build_autonomy_run(
        goal_text="repair",
        goal_id=None,
        max_iterations=2,
        session_id="session",
        workspace_ref=f"local:{tmp_path}",
        verification_commands=(f"{shlex.quote(sys.executable)} -c 'pass'",),
    ).model_copy(update={"task_id": "task-1", "checkpoint_id": "lost-checkpoint"})
    store.create(run)
    manager.create_task(
        session_id="session",
        agent_id="default",
        mode_name="project",
        goal="repair",
        task_id="task-1",
    )
    try:
        resumed = resume_project_run(
            manager, store, run, workspace=tmp_path, waiver=None
        )
        assert resumed.status == AutonomyRunStatus.BLOCKED
        assert resumed.run_id == run.run_id
        assert resumed.checkpoint_id == "lost-checkpoint"
        assert resumed.last_error.code == "PROJECT_CHECKPOINT_MISSING"
        assert manager.get_task("task-1") is not None
        assert load_latest_project_checkpoint(manager, task_id="task-1") is None
    finally:
        manager.close()


@pytest.fixture
def security_launch(repair_admission, tmp_path, monkeypatch):
    from openminion.cli.commands.project_security import prepare_security_project
    from openminion.cli.commands.project_launch import build_project_launch_request

    ctx, manager, candidate, selection, env = repair_admission
    config = SimpleNamespace(
        base_config=None, home_root=tmp_path, data_root=tmp_path, env=env
    )
    monkeypatch.setattr(
        "openminion.cli.config.load_cli_manager_from_args", lambda args: config
    )
    monkeypatch.setattr(
        "openminion.modules.artifact.config.from_base_config",
        lambda **kwargs: ctx.artifactctl.config,
    )
    from openminion.modules.session.storage.repository import (
        create_sqlite_cron_repository,
    )

    monkeypatch.setattr(
        "openminion.cli.commands.autonomy_project.configured_cron_store",
        lambda *args, **kwargs: create_sqlite_cron_repository(
            db_path=manager.lifecycle_repository.db_path
        ),
    )
    project_manager = TaskManager.for_lifecycle_db(
        db_path=manager.lifecycle_repository.db_path
    )
    args = argparse.Namespace(config=None, home_root=tmp_path, data_root=tmp_path)
    request = build_project_launch_request(
        goal="Repair selected finding",
        session_id="operator-session",
        agent_id="repairer",
        workspace_boundary=tmp_path,
        repository=candidate,
        require_git_repository=True,
        verification_commands=(
            f"{shlex.quote(sys.executable)} -c 'raise SystemExit(1)'",
        ),
        max_iterations=2,
        max_tool_calls=10,
        max_wall_clock_ms=60000,
    )
    request = prepare_security_project(
        request, selection, args=args, manager=project_manager
    )
    try:
        yield (
            request,
            args,
            project_manager,
            AutonomyRunStore(root=tmp_path / "security-runs"),
            ctx,
            env,
        )
    finally:
        project_manager.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_iterations", 0),
        ("max_tool_calls", None),
        ("max_tool_calls", 0),
        ("max_wall_clock_ms", None),
        ("max_wall_clock_ms", 0),
    ],
)
def test_security_launch_requires_finite_positive_budgets(
    security_launch, field, value
):
    from openminion.cli.commands.autonomy_project import launch_project

    request, args, manager, store, _, _ = security_launch
    setattr(request.run.continuation_policy, field, value)
    with pytest.raises(
        ValueError, match="positive iteration, tool-call and wall-clock budgets"
    ):
        launch_project(request, store=store, manager=manager, args=args)
    assert store.list_runs() == []


def test_security_launch_persists_baseline_backlink_and_rejects_replay(security_launch):
    from openminion.cli.commands.autonomy_project import launch_project

    request, args, manager, store, ctx, _ = security_launch
    running = launch_project(request, store=store, manager=manager, args=args)
    checkpoint = load_latest_project_checkpoint(manager, task_id=running.task_id)
    assert checkpoint.payload["security_repair"] == request.security_repair.model_dump(
        mode="json"
    )
    assert checkpoint.payload["security_repair_baseline"][0]["exit_code"] == 1
    backlink = manager.get_task(request.security_repair.source_task_id).metadata[
        "security_repair"
    ]
    assert backlink["task_id"] == running.task_id
    assert backlink["checkpoint_id"] == checkpoint.checkpoint_id
    assert (ctx.workspace / "app.py").read_text() == "print('hello')\n"
    with pytest.raises(ValueError, match="exists"):
        launch_project(request, store=store, manager=manager, args=args)
    assert len(store.list_runs()) == 1
    refs = request.security_repair.evidence_refs
    ctl = ctx.artifactctl
    assert {ref.rsplit("/", 1)[1] for ref in refs} <= ctl.index.active_reference_shas()
    ctl.gc(keep_days=0, delete_unreferenced_after_days=0)
    assert all(ctl.get(ref).deleted_at is None for ref in refs)
    ctl.ref_add("collection", "source-schedule", request.security_repair.report_ref)
    ctl.ref_remove_owner("collection", "security-project:" + running.run_id)
    assert (
        request.security_repair.report_ref.rsplit("/", 1)[1]
        in ctl.index.active_reference_shas()
    )
    assert (
        request.security_repair.review_ref.rsplit("/", 1)[1]
        not in ctl.index.active_reference_shas()
    )


def test_security_launch_rechecks_scope_after_preparation(security_launch):
    from openminion.cli.commands.autonomy_project import launch_project
    from openminion.modules.session.storage.repository import (
        create_sqlite_cron_repository,
    )
    from contextlib import closing

    request, args, manager, store, _, _ = security_launch
    with closing(
        create_sqlite_cron_repository(db_path=manager.lifecycle_repository.db_path)
    ) as cron:
        cron.set_cron_job_enabled(request.security_repair.source_job_id, True)
    with pytest.raises(ValueError, match="paused"):
        launch_project(request, store=store, manager=manager, args=args)
    assert store.list_runs() == []
    assert manager.get_task(request.run.task_id) is None


def test_security_launch_retains_invalid_baseline_without_starting_worker(
    security_launch,
):
    from dataclasses import replace
    from openminion.cli.commands.autonomy_project import launch_project

    request, args, manager, store, _, _ = security_launch
    selectors = request.run.execution_selectors.model_copy(
        update={
            "verification_commands": (f"{shlex.quote(sys.executable)} -c 'pass'",),
        }
    )
    request = replace(
        request, run=request.run.model_copy(update={"execution_selectors": selectors})
    )
    blocked = launch_project(request, store=store, manager=manager, args=args)
    assert blocked.status == AutonomyRunStatus.BLOCKED
    assert blocked.last_error.code == "SECURITY_BASELINE_INVALID"
    checkpoint = load_latest_project_checkpoint(manager, task_id=blocked.task_id)
    assert checkpoint.payload["security_repair_baseline"][0]["exit_code"] == 0
    assert manager.get_task(blocked.task_id).state == TaskLifecycleState.PAUSED


@pytest.mark.parametrize(
    "override",
    [
        ("--agent", "other"),
        ("--verify-command", "python -c pass"),
        ("--verification-waiver", "skip"),
    ],
)
def test_security_resume_cannot_replace_approved_inputs(
    security_launch, monkeypatch, override
):
    from openminion.cli.commands import autonomy
    from openminion.cli.commands.autonomy_project import launch_project

    request, args, manager, store, _, _ = security_launch
    run = launch_project(request, store=store, manager=manager, args=args)
    before = store.require(run.run_id).model_dump()
    monkeypatch.setattr(autonomy, "project_task_manager", lambda args: manager)
    resume_args = build_parser().parse_args(
        ["autonomy", "resume", run.run_id, *override]
    )
    with pytest.raises(ValueError, match="immutable"):
        autonomy._resume(resume_args, store)
    assert store.require(run.run_id).model_dump() == before
