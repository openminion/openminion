"""Modal command timeout forwarding without provider resources."""

from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openminion.modules.runtime.sandboxes.contracts import SandboxExecResult
from openminion.modules.runtime.sandboxes.modal import ModalSandboxAdapter


@pytest.mark.parametrize("timeout_seconds", [None, 1, 17])
def test_exec_forwards_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_seconds: int | None
) -> None:
    process = SimpleNamespace(
        stdout=StringIO("output"), stderr=StringIO("error"), wait=Mock(return_value=7)
    )
    sandbox = SimpleNamespace(exec=Mock(return_value=process))
    adapter = ModalSandboxAdapter()
    monkeypatch.setattr(adapter, "_sandbox", sandbox)

    result = adapter.exec(
        ["printf", "%s", "two words"],
        cwd="/workspace/subdir",
        env={"LANG": "C"},
        timeout_seconds=timeout_seconds,
    )

    sandbox.exec.assert_called_once_with(
        "printf",
        "%s",
        "two words",
        workdir="/workspace/subdir",
        env={"LANG": "C"},
        timeout=timeout_seconds,
    )
    process.wait.assert_called_once_with()
    assert result == SandboxExecResult(
        exit_code=7,
        stdout="output",
        stderr="error",
        meta={"app_name": adapter.app_name},
    )
