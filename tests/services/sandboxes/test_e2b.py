"""E2B command argument forwarding without provider resources."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openminion.modules.runtime.sandboxes.contracts import SandboxExecResult
from openminion.modules.runtime.sandboxes.e2b import E2BSandboxAdapter


@pytest.mark.parametrize(
    ("argument", "quoted"),
    [
        ("plain", "plain"),
        ("", "''"),
        ("two words", "'two words'"),
        ("single'quote", "'single'\"'\"'quote'"),
        ('double"quote', "'double\"quote'"),
        ("$HOME; $(id) | cat > out", "'$HOME; $(id) | cat > out'"),
        ("line1\nline2", "'line1\nline2'"),
    ],
)
def test_exec_preserves_argv(
    monkeypatch: pytest.MonkeyPatch, argument: str, quoted: str
) -> None:
    run = Mock(
        return_value=SimpleNamespace(exit_code=7, stdout="output", stderr="error")
    )
    adapter = E2BSandboxAdapter(api_key="test", env={})
    monkeypatch.setattr(
        adapter,
        "_sandbox",
        SimpleNamespace(commands=SimpleNamespace(run=run), sandbox_id="sandbox-test"),
    )

    result = adapter.exec(
        ["printf", "%s", argument],
        cwd="/workspace/subdir",
        env={"LANG": "C"},
        timeout_seconds=17,
    )

    run.assert_called_once_with(
        f"printf %s {quoted}",
        cwd="/workspace/subdir",
        envs={"LANG": "C"},
        timeout=17,
    )
    assert result == SandboxExecResult(
        exit_code=7,
        stdout="output",
        stderr="error",
        meta={"sandbox_id": "sandbox-test"},
    )
