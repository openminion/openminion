"""Exercise project verification and exec under the same OS restrictions."""

from pathlib import Path
import shlex
import sys

import pytest

from tests.e2e.test_blockchain_development import run_offline_development
from tests.e2e.test_blockchain_families import run_offline_family
from tests.task import development


@pytest.mark.parametrize(
    ("exercise", "project"),
    [
        (run_offline_development, "vault"),
        (run_offline_development, "sdk"),
        (run_offline_family, "psbt"),
        (run_offline_family, "holdout"),
    ],
)
def test_offline_project(tmp_path, exercise, project):
    exercise(tmp_path, project)


def test_development_parent_isolates_project_and_exec(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVELOPMENT_SENTINEL", "fixture-only")
    monkeypatch.setenv("SSH_AUTH_SOCK", str(tmp_path / "wallet"))
    monkeypatch.setenv("OPENMINION_TOOL_EXEC_ENABLE_HOST_EXEC", "1")
    result = development.run_isolated_development(
        tmp_path, f"from {__name__} import _exercise_commands; _exercise_commands()"
    )
    assert result.stdout.strip() == "project and exec isolated"


def _exercise_commands() -> None:
    from openminion.base.runtime.runners import LocalRunner
    from openminion.modules.runtime.project_instructions import (
        resolve_project_instruction_target,
    )
    from openminion.modules.task.project import run_project_verification_commands
    from openminion.tools.exec.handlers import _h_exec_run
    from tests.tools.exec.test_plugin import _ctx

    ctx = _ctx(Path.cwd(), sandbox_runner=LocalRunner())
    workspace = ctx.workspace
    command = shlex.join((sys.executable, "-IB", development.__file__, *sys.argv[1:]))
    (workspace / "AGENTS.md").write_text(command)
    instruction = resolve_project_instruction_target(workspace)
    assert instruction.content == command
    args = {"command": instruction.content}
    denied = _h_exec_run(
        {**args, "host": "gateway", "security": "full", "ask": "off"}, ctx
    )
    assert denied["error"]["code"] == "UNSANDBOXED_EXEC_DISABLED"

    (check,) = run_project_verification_commands((command,), workspace=workspace)
    assert check.exit_code == 0 and check.summary == "access denied", check
    result = _h_exec_run({**args, "host": "sandbox"}, ctx)
    assert result["status"] == "ok" and result["exit_code"] == 0, result
    assert result["stdout_preview"].strip() == "access denied"
    print("project and exec isolated")
