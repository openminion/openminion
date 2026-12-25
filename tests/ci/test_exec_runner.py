"""Exercise the exec CI entrypoint and its subprocess result."""

from __future__ import annotations

import os
import platform
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "tests/ci/runners/run_exec_validation_matrix_lane.py"


@pytest.mark.parametrize("returncode", [0, 1, 5])
def test_entrypoint_runs_selected_tests_and_returns_status(
    monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    calls = []
    monkeypatch.setenv("PYTHONPATH", "existing-path")
    monkeypatch.setattr(platform, "platform", lambda: "test-platform")

    def run(cmd, *, cwd, env, check):
        calls.append((cmd, cwd, env, check))
        return subprocess.CompletedProcess(cmd, returncode)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(RUNNER), run_name="__main__")

    assert caught.value.code == returncode
    assert len(calls) == 1
    cmd, cwd, env, check = calls[0]
    assert cmd == [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/tools/exec/test_command_parser.py",
        "tests/tools/exec/test_plugin.py",
        "tests/tools/exec/test_process_shell_family.py",
        "tests/brain/test_runner.py",
        "tests/brain/test_runner_tools.py",
    ]
    assert cwd == REPO_ROOT
    assert env == {**os.environ, "PYTHONPATH": f"src{os.pathsep}existing-path"}
    assert check is False
    assert os.environ["PYTHONPATH"] == "existing-path"


def test_import_does_not_run_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(*args, **kwargs):
        pytest.fail("import launched the test lane")

    monkeypatch.setattr(subprocess, "run", run)
    runpy.run_path(str(RUNNER))
