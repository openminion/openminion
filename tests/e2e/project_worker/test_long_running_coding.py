from __future__ import annotations

import io
import json
import re
import shlex
import subprocess
import sys
from contextlib import closing, redirect_stdout
from pathlib import Path

import pytest

from openminion.cli.main import main
from openminion.modules.brain.paths import resolve_brain_runtime_db_path
from openminion.modules.brain.storage.goals import SQLiteGoalStore
from tests.brain.runtime.test_goal_centered_autonomous_completion import _goal
from openminion.modules.storage.runtime.sqlite import resolve_database_path
from openminion.modules.task import TaskManager, load_latest_project_checkpoint
from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH


pytestmark = pytest.mark.e2e
_OACC_SOURCE = json.loads(
    (Path(__file__).parent / "fixtures" / "convergence_turn_sources.json").read_text(
        encoding="utf-8"
    )
)["scenarios"]


def _root_args(tmp_path: Path) -> list[str]:
    return [
        "--home-root",
        str(tmp_path / "home"),
        "--data-root",
        str(tmp_path / "data"),
        "--no-interactive",
    ]


def _run_cli(args: list[str]) -> dict[str, object]:
    output = io.StringIO()
    with redirect_stdout(output):
        assert main(args) == 0
    return json.loads(output.getvalue())


def _failed_verifier_ref(payload: dict[str, object]) -> str:
    match = re.search(r"bind verifier_refs to: ([^,.\s]+)", str(payload["message"]))
    assert match is not None
    return match.group(1)


def _task_plan_metadata(
    plan_id: str,
    turn: int,
    *,
    verifier_ref: str | None = None,
) -> dict[str, str]:
    if turn == 1:
        return {
            "task_plan": json.dumps(
                {
                    "plan_id": plan_id,
                    "objective": "Complete and verify the coding task",
                    "criterion_ids": ["verification:coding"],
                    "steps": [{"step_id": "repair", "description": "Repair the code"}],
                    "continue_plan_autonomously": True,
                }
            )
        }
    assert verifier_ref is not None
    return {
        "task_plan.revision": json.dumps(
            {
                "plan_id": plan_id,
                "revision_id": f"{plan_id}-1",
                "criterion_ids": ["verification:coding"],
                "verifier_refs": [verifier_ref],
                "revised_steps": [
                    {
                        "step_id": "repair",
                        "description": "Finish the verified repair",
                        "status": "completed",
                    }
                ],
                "continue_plan_autonomously": True,
            }
        ),
        "task_plan.completed": json.dumps({"plan_id": plan_id}),
    }


def test_coding_project_replans_repairs_and_resumes_from_committed_checkpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    workspace = tmp_path / "coding-project"
    workspace.mkdir()
    module = workspace / "totals.py"
    tests = workspace / "test_totals.py"
    module.write_text("def total(values):\n    return 0\n", encoding="utf-8")
    tests.write_text(
        "from totals import total\n\n"
        "def test_total():\n    assert total([2, 3]) == 5\n\n"
        "def test_empty():\n    assert total([]) == 0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "."], cwd=workspace, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=openminion@example.invalid",
            "-c",
            "user.name=OpenMinion Fixture",
            "commit",
            "-q",
            "-m",
            "seed fixture",
        ],
        cwd=workspace,
        check=True,
    )
    initial_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=workspace,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    turns = 0
    config = tmp_path / "agents.json"
    config.write_text(json.dumps({"storage": {"path": "custom/state.db"}}))
    db = resolve_brain_runtime_db_path(storage_path=tmp_path / "data/custom/state.db")
    with closing(SQLiteGoalStore(db)) as goals:
        goal = _goal("goal-total")
        goal.apd_plan_id = "repair-total"
        goals.create(goal)
        goals.bind_to_session(goal.goal_id, "autonomy")

    def run_turn(*, config_path, payload):  # noqa: ANN001, ARG001
        nonlocal turns
        turns += 1
        if turns == 1:
            module.write_text(
                "def total(values):\n    return values[0] if values else 0\n",
                encoding="utf-8",
            )
        else:
            module.write_text(
                "def total(values):\n    return sum(values)\n",
                encoding="utf-8",
            )
        plan_metadata = (
            {
                "task_plan": json.dumps(
                    {
                        "plan_id": "repair-total",
                        "objective": "Repair and verify totals",
                        "criterion_ids": ["verification:test-totals"],
                        "steps": [
                            {
                                "step_id": "repair",
                                "description": "Repair the total implementation",
                            }
                        ],
                    }
                )
            }
            if turns == 1
            else {
                "task_plan.revision": json.dumps(
                    {
                        "plan_id": "repair-total",
                        "revision_id": "repair-total-1",
                        "criterion_ids": ["verification:test-totals"],
                        "verifier_refs": [_failed_verifier_ref(payload)],
                        "revised_steps": [
                            {
                                "step_id": "repair",
                                "description": "Correct the remaining sum failure",
                                "status": "completed",
                            }
                        ],
                    }
                )
            }
        )
        if turns > 1:
            plan_metadata["task_plan.completed"] = json.dumps(
                {"plan_id": "repair-total"}
            )
        return {
            "final_text": f"coding cycle {turns}",
            "metadata": {
                "artifact_refs": [f"file:{module.name}"],
                "evidence_kinds": ["artifact"],
                "effect_refs": [f"write:{module.name}:{turns}"],
                **plan_metadata,
            },
        }

    monkeypatch.setattr("openminion.cli.commands.autonomy_project.run_turn", run_turn)
    verify = f"{shlex.quote(sys.executable)} -m pytest -q {tests.name}"
    first = _run_cli(
        [
            *_root_args(tmp_path),
            "--config",
            str(config),
            "autonomy",
            "start",
            "--goal-id",
            goal.goal_id,
            "--goal",
            "Repair the total implementation and prove both cases",
            "--workspace",
            str(workspace),
            "--verification-domain",
            "coding",
            "--max-iterations",
            "1",
            "--verify-command",
            verify,
            "--json",
        ]
    )["run"]
    assert first["status"] == "blocked"
    with closing(SQLiteGoalStore(db)) as goals:
        assert goals.get(goal.goal_id).status == "active"

    completed = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            str(first["run_id"]),
            "--max-iterations",
            "3",
            "--json",
        ]
    )["run"]

    env = {
        "OPENMINION_HOME": str(tmp_path / "home"),
        "OPENMINION_DATA_ROOT": str(tmp_path / "data"),
    }
    manager = TaskManager.for_lifecycle_db(
        db_path=resolve_database_path(DEFAULT_INTEGRATED_SQLITE_SUBPATH, env=env)
    )
    checkpoint = load_latest_project_checkpoint(
        manager,
        task_id=str(completed["task_id"]),
    )
    proof = json.loads(
        Path(str(completed["proof_packet_ref"])).read_text(encoding="utf-8")
    )

    assert completed["status"] == "completed"
    with closing(SQLiteGoalStore(db)) as goals:
        assert goals.get(goal.goal_id).status == "completed"
    assert (
        module.read_text(encoding="utf-8")
        == "def total(values):\n    return sum(values)\n"
    )
    assert checkpoint is not None
    assert checkpoint.project_run.committed_cycle_count == 2
    assert len(checkpoint.project_run.effect_refs) == 2
    assert checkpoint.payload["task_plan"]["plan_id"] == "repair-total"
    assert checkpoint.payload["task_plan_revision"]["revision_id"] == ("repair-total-1")
    assert checkpoint.payload["plan_revision_count"] == 1
    assert proof["tests_run"][0]["status"] == "passed"
    assert proof["artifact_refs"] == ["file:totals.py"]
    assert proof["workspace_ref"] == (
        f"local:{workspace.resolve()}#commit={initial_commit};dirty=dirty"
    )
    assert turns == 2


def test_replay_response_does_not_forge_plan_across_cli_processes(
    tmp_path: Path,
) -> None:
    root_args = _root_args(tmp_path)
    failed_verify = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(1)'"
    passed_verify = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(0)'"
    started = subprocess.run(
        [
            sys.executable,
            "-m",
            "openminion.cli.main",
            *root_args,
            "autonomy",
            "start",
            "--goal",
            "Prove restart recovery",
            "--workspace",
            str(tmp_path),
            "--max-iterations",
            "1",
            "--replay-response",
            "first process cycle",
            "--verify-command",
            failed_verify,
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    first = json.loads(started.stdout)["run"]
    assert first["status"] == "blocked"

    resumed = subprocess.run(
        [
            sys.executable,
            "-m",
            "openminion.cli.main",
            *root_args,
            "autonomy",
            "resume",
            first["run_id"],
            "--max-iterations",
            "2",
            "--replay-response",
            "second process cycle",
            "--verify-command",
            passed_verify,
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    blocked = json.loads(resumed.stdout)["run"]

    assert blocked["status"] == "blocked"
    assert blocked["checkpoint_id"].endswith(":cycle:2")
    assert blocked["last_error"]["code"] == "PROJECT_TASK_PLAN_INCOMPLETE"


def test_oacc_coding_repair_uses_frozen_typed_turns(
    tmp_path: Path,
    monkeypatch,
) -> None:
    scenario = _OACC_SOURCE["coding_repair"]
    workspace = tmp_path / "coding-repair"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    calculator = workspace / "src" / "calculator.py"
    test_file = workspace / "tests" / "test_calculator.py"
    calculator.write_text(scenario["seed_files"]["src/calculator.py"], encoding="utf-8")
    test_file.write_text(
        scenario["seed_files"]["tests/test_calculator.py"], encoding="utf-8"
    )
    verify = f"{shlex.quote(sys.executable)} -B -m pytest -q tests/test_calculator.py"
    before = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "tests/test_calculator.py"],
        cwd=workspace,
        check=False,
        capture_output=True,
        text=True,
    )
    assert before.returncode != 0
    turns = 0

    def run_turn(*, config_path, payload):  # noqa: ANN001, ARG001
        nonlocal turns
        turn = scenario["turns"][turns]
        turns += 1
        if turns == 2:
            effect = turn["fixture_turn_effects"][0]
            assert effect["operation"] == "write_exact"
            assert effect["path"] == "src/calculator.py"
            calculator.write_text(effect["content"], encoding="utf-8")
        return {
            "final_text": turn["summary"],
            "metadata": {
                "artifact_refs": turn["evidence_refs"],
                "evidence_kinds": turn["evidence_kinds"],
                "effect_refs": turn["effect_refs"],
                **_task_plan_metadata(
                    "oacc-coding-repair",
                    turns,
                    verifier_ref=(_failed_verifier_ref(payload) if turns > 1 else None),
                ),
            },
        }

    monkeypatch.setattr("openminion.cli.commands.autonomy_project.run_turn", run_turn)
    run = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "Repair the frozen calculator fixture",
            "--workspace",
            str(workspace),
            "--verification-domain",
            "coding",
            "--max-iterations",
            "2",
            "--verify-command",
            verify,
            "--json",
        ]
    )["run"]

    assert run["status"] == scenario["expected_terminal"]["run_status"], run
    assert turns == 2
    assert (
        calculator.read_text(encoding="utf-8")
        == scenario["turns"][1]["fixture_turn_effects"][0]["content"]
    )


def test_oacc_coding_resume_preserves_checkpoint_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    scenario = _OACC_SOURCE["coding_context_resume"]
    workspace = tmp_path / "coding-context-resume"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    for relative in ("src/parser.py", "src/renderer.py", "tests/test_pipeline.py"):
        (workspace / relative).write_text(
            scenario["seed_files"][relative], encoding="utf-8"
        )
    verify = f"{shlex.quote(sys.executable)} -m pytest -q tests/test_pipeline.py"
    turns = 0

    def run_turn(*, config_path, payload):  # noqa: ANN001, ARG001
        nonlocal turns
        turn = scenario["turns"][turns]
        turns += 1
        effect = turn["fixture_turn_effects"][0]
        assert effect["operation"] == "write_exact"
        (workspace / effect["path"]).write_text(effect["content"], encoding="utf-8")
        return {
            "final_text": turn["summary"],
            "metadata": {
                "artifact_refs": turn["evidence_refs"],
                "evidence_kinds": turn["evidence_kinds"],
                "effect_refs": turn["effect_refs"],
                **_task_plan_metadata(
                    "oacc-context-resume",
                    turns,
                    verifier_ref=(_failed_verifier_ref(payload) if turns > 1 else None),
                ),
            },
        }

    monkeypatch.setattr("openminion.cli.commands.autonomy_project.run_turn", run_turn)
    first = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "start",
            "--goal",
            "Complete the frozen parser and renderer project",
            "--workspace",
            str(workspace),
            "--verification-domain",
            "coding",
            "--max-iterations",
            "1",
            "--verify-command",
            verify,
            "--json",
        ]
    )["run"]
    assert first["status"] == "blocked"

    env = {
        "OPENMINION_HOME": str(tmp_path / "home"),
        "OPENMINION_DATA_ROOT": str(tmp_path / "data"),
    }
    manager = TaskManager.for_lifecycle_db(
        db_path=resolve_database_path(DEFAULT_INTEGRATED_SQLITE_SUBPATH, env=env)
    )
    checkpoint = load_latest_project_checkpoint(manager, task_id=str(first["task_id"]))
    assert checkpoint is not None
    assert "artifact:parser" in checkpoint.project_run.progress_refs
    assert len(checkpoint.project_run.effect_refs) == 1

    completed = _run_cli(
        [
            *_root_args(tmp_path),
            "autonomy",
            "resume",
            str(first["run_id"]),
            "--max-iterations",
            "2",
            "--json",
        ]
    )["run"]
    assert completed["status"] == scenario["expected_terminal"]["run_status"]
    assert turns == 2
