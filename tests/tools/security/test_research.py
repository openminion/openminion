import asyncio
import json
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from openminion.base.config import OpenMinionConfig, save_config
from openminion.cli.commands.autonomy_project import launch_project
from openminion.cli.commands.project_launch import build_project_launch_request
from openminion.cli.parser.base import build_parser
from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.runtime.sync import turn_cancellation_scope
from openminion.modules.task import AutonomyRunStatus, AutonomyRunStore, TaskManager
from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH
from openminion.modules.task.project.checkpoints import load_latest_project_checkpoint
from openminion.modules.task.project.constants import REPOSITORY_LIFECYCLE_PAYLOAD_KEY
from openminion.modules.task.project.models import ProjectVerificationState
from openminion.modules.task.project.turn import (
    project_turn_inbound_metadata,
    project_turn_result_from_response,
)
from openminion.modules.task.project.verification import (
    run_project_verification_commands,
)
from openminion.modules.telemetry import cli
from openminion.modules.telemetry.invocation_inspection import (
    build_invocation_snapshot,
    read_safe_invocation_event_rows,
)
from openminion.modules.telemetry.schemas import TelemetryEvent
from openminion.modules.telemetry.service import TelemetryCtl, TelemetryService
from openminion.modules.tool import build_default_tool_registry
from openminion.modules.tool.diagnostics.events import structural_tool_result
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.services.runtime.project_worker import ProjectWorker
from openminion.tools.security.plugin import _h_review_report
from openminion.tools.security.review import render_security_review
from tests._csc_fixtures import _csc_install_default_agent
from tests.tools.security.test_audit_report import audit_context as audit_context
from tests.tools.security.test_review_report import (
    _initial,
    _reviewer,
    _rewrite,
    _source,
)


def test_review_failure_and_cancellation_keep_diagnostics_private(
    audit_context, tmp_path, capsys
):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    own = _source(ctx, revision, author="reviewer")
    foreign = ctx.artifactctl.ingest_bytes(b"private-source-canary").ref
    root = tmp_path / "cas"
    db = root / "telemetry" / "telemetry.db"
    service = TelemetryService(str(db), include_local_content=True)
    ctl = TelemetryCtl(service)
    ctl.bind_execution(
        "session",
        "turn",
        invocation_id="review",
        execution_id="execution",
        agent_id="reviewer",
    )
    adapter = ToolAdapter(
        workspace_root=ctx.workspace,
        artifactctl=ctx.artifactctl,
        agent_id="reviewer",
        runtime_registry=build_default_tool_registry(strict=False),
        telemetryctl=ctl,
    )
    adapter.set_telemetry_context(session_id="session", turn_id="turn")

    def review(ref, call):
        return adapter.execute(
            command={
                "command_id": call,
                "tool_name": "security.review_report",
                "args": dict(_initial(ref), summary="token=private-guidance-canary"),
                "inputs": {"permission_mode": "readonly"},
            },
            session_id="session",
            trace_id="trace",
        )

    try:
        service.record_event_sync(
            TelemetryEvent(
                session_id="session",
                turn_id="turn",
                invocation_id="review",
                execution_id="execution",
                agent_id="reviewer",
                event_type="llm.call.completed",
                data={
                    "llm_call_id": "model-call",
                    "structural_only": True,
                    "response": "private-model-canary",
                },
            )
        )
        assert review(own, "self")["error"]["code"] == "POLICY_DENIED"
        assert review(foreign, "foreign")["error"]["code"] == "INVALID_ARGUMENT"
        cancel = Event()
        cancel.set()
        with turn_cancellation_scope(cancel), pytest.raises(asyncio.CancelledError):
            review(source, "before-entry")
        with (
            patch(
                "openminion.tools.security.plugin.publish_security_review",
                side_effect=asyncio.CancelledError,
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            review(source, "cancel")
        rows = read_safe_invocation_event_rows(service, "review")
        snapshot, _ = build_invocation_snapshot(service, "review")
    finally:
        service.close_sync()

    assert not any(r.get("tool_call_id") == "before-entry" for r in rows)
    terminal = [r for r in rows if r["event_type"] == "tool.execution.failed"]
    assert [(r["tool_call_id"], r["status"], r["error_code"]) for r in terminal] == [
        ("self", "failed", "POLICY_DENIED"),
        ("foreign", "failed", "INVALID_ARGUMENT"),
        ("cancel", "cancelled", "CANCELLED"),
    ]
    assert not any(r["event_type"] == "tool.execution.completed" for r in rows)
    assert snapshot["segments"][0]["status"] == "cancelled"
    assert snapshot["summary"]["usage_complete"] is False
    assert all(
        snapshot["summary"][field] is None
        for field in ("input_tokens", "output_tokens", "cost_usd")
    )
    assert (
        cli.main(
            ["--data-root", str(root), "debug", "bundle", "review", "--db", str(db)]
        )
        == 0
    )
    bundle = (
        root / json.loads(capsys.readouterr().out)["bundle"]["destination_relative"]
    )
    usage = json.loads((bundle / "token-summary.json").read_text())
    assert not usage["complete"] and usage["calls_with_usage"] == 0
    assert usage["cost_usd"] is None and usage["total_tokens"] is None
    contents = "".join(path.read_text() for path in bundle.rglob("*") if path.is_file())
    assert "CANCELLED" in contents and "INVALID_ARGUMENT" in contents
    for canary in (
        "private-source-canary",
        "private-guidance-canary",
        "private-model-canary",
    ):
        assert canary not in contents and canary not in str(rows)


def test_summary_export_is_local_and_excludes_project_proof(
    audit_context, tmp_path, capsys
):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    ref = _h_review_report(_initial(source), _reviewer(ctx))["review_ref"]
    mismatch = _rewrite(ctx, ref, lambda p: p.update(assessment_id="private-marker"))
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    path = str(tmp_path / "config.json")
    save_config(config, path)
    parser = build_parser(selected_command="export")
    export = [
        "--config",
        path,
        "export",
        "security-review",
        "--summary",
        "--review-ref",
    ]
    with pytest.raises(SystemExit) as conflict:
        parser.parse_args([*export, ref, "--project-task-id", "project"])
    assert conflict.value.code == 2
    assert "--project-task-id" in capsys.readouterr().err

    service = TelemetryService(str(tmp_path / "cas" / "telemetry" / "telemetry.db"))
    try:
        before = asyncio.run(service.get_event_high_water())
        command = parser.parse_args([*export, ref])
        assert command.handler(command) == 0
        assert "Decisions: 1 accepted" in capsys.readouterr().out
        command.review_ref = mismatch
        assert command.handler(command) == 1
        captured = capsys.readouterr()
        assert not captured.out
        assert captured.err == "Security review unavailable or invalid.\n"
        assert asyncio.run(service.get_event_high_water()) == before
    finally:
        service.close_sync()


@pytest.fixture(params=[("autonomy", False), ("focus", False), ("focus", True)])
def review_cycle(audit_context, tmp_path, request):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    path = str(tmp_path / "config.json")
    save_config(config, path)
    parser = build_parser(selected_command="export")
    export = ["--config", path, "export", "security-review", "--review-ref"]
    store = AutonomyRunStore(root=tmp_path / "autonomy")
    commands = ("git diff --exit-code HEAD -- app.py",)
    target, interactive = request.param
    launch = build_project_launch_request(
        goal="Check the reviewed fixture at the approved revision",
        session_id="review-session",
        turn_target=target,
        agent_id="reviewer",
        workspace_boundary=tmp_path,
        repository=ctx.workspace,
        require_git_repository=True,
        verification_domain="research",
        verification_commands=commands,
        task_plan_required=False,
    )
    db = tmp_path / "cas" / DEFAULT_INTEGRATED_SQLITE_SUBPATH
    with closing(TaskManager.for_lifecycle_db(db_path=db)) as manager:
        run = launch_project(launch, store=store, manager=manager)
        adapter = ToolAdapter(
            workspace_root=ctx.workspace,
            artifactctl=ctx.artifactctl,
            task_manager=manager,
            agent_id="reviewer",
            runtime_registry=build_default_tool_registry(strict=False),
        )

        def turn(project):
            conversation = (
                f"focus-{project.session_id}"
                if interactive
                else project_turn_inbound_metadata(project)["conversation_id"]
            )
            tool = "security.review_report"
            result = adapter.execute(
                command={
                    "command_id": "review",
                    "tool_name": tool,
                    "args": _initial(source),
                    "inputs": {"permission_mode": "readonly"},
                    "meta": {"orchestration": {"project_task_id": project.task_id}},
                },
                session_id=f"{project.session_id}::conv:{conversation}",
                trace_id="review-trace",
            )
            assert result["status"] == "success", result
            receipt = structural_tool_result(
                {"tool_name": tool, "ok": True, "data": result["outputs"]}
            )
            return project_turn_result_from_response(
                response={"metadata": {"tool_results": [receipt]}}
            )

        finished = ProjectWorker(
            task_manager=manager,
            autonomy_store=store,
            turn=turn,
            verify=lambda: run_project_verification_commands(
                commands, workspace=ctx.workspace
            ),
        ).run_cycle(run.run_id)
        assert finished.run.status == AutonomyRunStatus.COMPLETED
        checkpoint = load_latest_project_checkpoint(manager, task_id=run.task_id)
    review, report = checkpoint.project_run.artifact_refs
    assert report == source
    proof = json.loads(Path(finished.run.proof_packet_ref).read_text())
    assert proof["artifact_refs"] == [review, source]
    assert checkpoint.payload["security_reviews"] == {review: source}
    assert {review, source} <= set(
        checkpoint.payload["verification_closure"]["evidence_refs"]
    )
    args = parser.parse_args([*export, review, "--project-task-id", run.task_id])
    return args, checkpoint


def test_project_review_export_uses_the_publishing_cycle(
    review_cycle, audit_context, capsys
):
    args, checkpoint = review_cycle
    ctx, revision = audit_context
    run = checkpoint.project_run
    assert args.handler(args) == 0
    output = capsys.readouterr().out
    assert len(run.verifier_refs) == 1
    for value in (
        *run.artifact_refs,
        revision,
        "source_only",
        run.project_run_id,
        run.operator_decision_log_ref,
        checkpoint.checkpoint_id,
        *run.verifier_refs,
    ):
        assert value in output
    assert "git diff" not in output and str(ctx.workspace) not in output
    args.project_task_id = "unknown"
    assert args.handler(args) == 1
    assert not capsys.readouterr().out


def test_project_review_rejects_mismatched_evidence(review_cycle, audit_context):
    args, checkpoint = review_cycle
    ctx, revision = audit_context
    run = checkpoint.project_run
    (check,) = checkpoint.payload["verification"]
    ledger = checkpoint.payload[REPOSITORY_LIFECYCLE_PAYLOAD_KEY]
    objective = ledger[run.objective_ledger_ref]
    for change in (
        {"security_reviews": {}},
        {"security_reviews": {args.review_ref: args.review_ref}},
        {"verification": []},
        {"verification": [dict(check, cwd_ref="/elsewhere")]},
        {"verification": [dict(check, exit_code=1)]},
        {"verification": [dict(check, command=["git", "status"])]},
        {
            REPOSITORY_LIFECYCLE_PAYLOAD_KEY: {
                **ledger,
                run.operator_decision_log_ref: {"decisions": []},
            }
        },
        {
            REPOSITORY_LIFECYCLE_PAYLOAD_KEY: {
                **ledger,
                run.objective_ledger_ref: dict(objective, verification=["git status"]),
            }
        },
    ):
        changed = checkpoint.model_copy(
            update={"payload": {**checkpoint.payload, **change}}
        )
        with pytest.raises(ToolRuntimeError):
            render_security_review(ctx.artifactctl, args.review_ref, project=changed)
    for change in (
        {"session_id": "other"},
        {
            "project_run_id": "prun_sibling",
            "execution_selectors": run.execution_selectors.model_copy(
                update={"turn_target": "autonomy"}
            ),
        },
        {
            "execution_selectors": run.execution_selectors.model_copy(
                update={"agent_id": "other"}
            )
        },
        {"verifier_refs": ()},
        {"status": AutonomyRunStatus.CANCELLED},
        {"verification_state": ProjectVerificationState.WAIVED},
        {"workspace_ref": run.workspace_ref.replace(revision, "0" * 40)},
    ):
        changed = checkpoint.model_copy(
            update={"project_run": run.model_copy(update=change)}
        )
        with pytest.raises(ToolRuntimeError):
            render_security_review(ctx.artifactctl, args.review_ref, project=changed)
