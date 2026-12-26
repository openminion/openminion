from __future__ import annotations

import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openminion.base.runtime.sandbox import ExecSpec, ExecutionSandboxSpec
from openminion.modules.runtime.sandboxes.daytona import (
    DaytonaClient,
    DaytonaClientError,
    DaytonaConfig,
    DaytonaRunner,
    DaytonaSdkTransport,
    DaytonaTransportError,
)


class _DaytonaError(Exception):
    pass


class _DaytonaTimeoutError(_DaytonaError):
    pass


class _Process:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, dict[str, str], int]] = []

    def exec(self, command: str, *, cwd: str | None, env: dict[str, str], timeout: int):
        self.calls.append((command, cwd, env, timeout))
        return SimpleNamespace(exit_code=0, result="hello")


class _Sandbox:
    id = "sandbox-1"

    def __init__(self) -> None:
        self.process = _Process()
        self.deleted = False

    def get_user_root_dir(self) -> str:
        return "/home/daytona"

    def delete(self, *, wait: bool) -> None:
        assert wait is True
        self.deleted = True


class _Daytona:
    instances: list["_Daytona"] = []

    def __init__(self, config) -> None:
        self.config = config
        self.sandbox = _Sandbox()
        self.create_args = None
        self.create_timeout = None
        self.instances.append(self)

    def create(self, params, *, timeout: float):
        self.create_args = params
        self.create_timeout = timeout
        return self.sandbox


def _fake_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    class SdkConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class Image:
        @staticmethod
        def base(value: str) -> str:
            return value

    class CreateSandboxFromImageParams:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    monkeypatch.setitem(
        __import__("sys").modules,
        "daytona",
        SimpleNamespace(
            Daytona=_Daytona,
            DaytonaConfig=SdkConfig,
            DaytonaError=_DaytonaError,
            DaytonaTimeoutError=_DaytonaTimeoutError,
            Image=Image,
            CreateSandboxFromImageParams=CreateSandboxFromImageParams,
        ),
    )


def test_sdk_transport_create_execute_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_sdk(monkeypatch)
    transport = DaytonaSdkTransport()
    config = DaytonaConfig(
        endpoint="https://daytona.example/api",
        api_key="secret",
        connect_timeout_s=8,
    )

    transport.open(config, api_key="secret")
    workspace = transport.create_workspace(
        name="test",
        image="python:3.11",
        metadata={"net_mode": "allow", "allowed_domains": ["pypi.org"]},
    )
    result = transport.execute_command(
        workspace_id="sandbox-1",
        command=["python3", "-c", "print('hello world')"],
        cwd="/home/daytona",
        env={"PYTHONHASHSEED": "0"},
        timeout_s=2.2,
        max_output_bytes=100,
    )
    sdk = _Daytona.instances[-1]

    assert sdk.config.kwargs == {
        "api_key": "secret",
        "api_url": "https://daytona.example/api",
    }
    assert sdk.create_args.kwargs["domain_allow_list"] == "pypi.org"
    assert workspace["metadata"] == {"root_dir": "/home/daytona"}
    assert result["stdout"] == "hello"
    command, cwd, env, timeout = sdk.sandbox.process.calls[0]
    assert shlex.split(command) == ["python3", "-c", "print('hello world')"]
    assert cwd == "/home/daytona"
    assert env == {"PYTHONHASHSEED": "0"}
    assert timeout == 3

    transport.destroy_workspace("sandbox-1")
    assert sdk.sandbox.deleted is True


def test_sdk_transport_requires_api_key() -> None:
    transport = DaytonaSdkTransport()
    with pytest.raises(DaytonaTransportError, match="API key"):
        transport.open(
            DaytonaConfig(endpoint="https://daytona.example/api"), api_key=""
        )


def test_sdk_transport_retains_workspace_when_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_sdk(monkeypatch)
    transport = DaytonaSdkTransport()
    transport.open(
        DaytonaConfig(endpoint="https://daytona.example/api"), api_key="secret"
    )
    transport.create_workspace(name="test", image="python:3.11")
    sandbox = _Daytona.instances[-1].sandbox

    def fail_delete(*, wait: bool) -> None:
        raise RuntimeError(f"cleanup failed wait={wait}")

    monkeypatch.setattr(sandbox, "delete", fail_delete)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        transport.destroy_workspace("sandbox-1")

    assert transport._workspaces["sandbox-1"] is sandbox  # noqa: SLF001
    with pytest.raises(DaytonaTransportError, match="sandbox-1"):
        transport.close()
    assert transport._workspaces["sandbox-1"] is sandbox  # noqa: SLF001


@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("unsupported_session", [False, True])
def test_sdk_failed_session_start_preserves_error_and_cleanup_ownership(
    monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool, unsupported_session: bool
) -> None:
    _fake_sdk(monkeypatch)
    transport = DaytonaSdkTransport()
    client = DaytonaClient(
        config=DaytonaConfig(endpoint="https://daytona.example/api", api_key="secret"),
        transport=transport,
    )
    client.open()
    runner = DaytonaRunner(client=client)
    sandbox = _Daytona.instances[-1].sandbox
    destroy = Mock(
        wraps=sandbox.delete,
        side_effect=RuntimeError("delete denied") if cleanup_fails else None,
    )
    monkeypatch.setattr(sandbox, "delete", destroy)
    details = {"phase": "start"}
    start_error = DaytonaClientError(
        code="SANDBOX_RESOURCE_LIMIT",
        message="start timed out",
        retryable=True,
        details=details,
    )
    start = (
        Mock(wraps=transport.start_session)
        if unsupported_session
        else Mock(side_effect=start_error)
    )
    monkeypatch.setattr(transport, "start_session", start)

    with pytest.raises(DaytonaClientError) as caught:
        runner.session_manager.start(
            agent_id="owner",
            command="echo ok",
            cwd="/home/daytona",
            env={},
            use_pty=False,
            timeout_s=1,
            host="sandbox",
            shell_family="posix",
            exec_spec=ExecSpec(cmd=["echo", "ok"]),
            sandbox=ExecutionSandboxSpec(workspace_root="/home/daytona"),
        )

    if unsupported_session:
        assert caught.value.code == "SANDBOX_UNAVAILABLE"
        assert caught.value.retryable is False
        assert caught.value.details is None
        message = "Daytona session transport is not configured"
    else:
        assert caught.value is start_error
        assert start_error.code == "SANDBOX_RESOURCE_LIMIT"
        assert start_error.retryable is True
        assert start_error.details is details
        assert details == {"phase": "start"}
        message = "start timed out"
    assert runner.session_manager.list(agent_id="owner", include_exited=True) == []
    start.assert_called_once()
    destroy.assert_called_once_with(wait=True)
    if cleanup_fails:
        assert message in caught.value.message
        assert "sandbox-1" in caught.value.message
        assert "delete denied" in caught.value.message
        assert transport._workspaces["sandbox-1"] is sandbox  # noqa: SLF001
        with pytest.raises(DaytonaClientError, match="sandbox-1"):
            runner.close()
        assert client.connected is True
        assert transport._workspaces["sandbox-1"] is sandbox  # noqa: SLF001
    else:
        assert caught.value.message == message
        assert sandbox.deleted is True
        assert transport._workspaces == {}  # noqa: SLF001
        runner.close()
        assert client.connected is False
    destroy.assert_called_once_with(wait=True)


@pytest.mark.parametrize(
    ("error_type", "cleanup_fails", "session"),
    [
        (_DaytonaError, False, False),
        (_DaytonaTimeoutError, False, True),
        (_DaytonaError, True, True),
        (_DaytonaTimeoutError, True, False),
    ],
)
def test_sdk_root_lookup_failure_rolls_back_workspace(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    cleanup_fails: bool,
    session: bool,
) -> None:
    _fake_sdk(monkeypatch)
    transport = DaytonaSdkTransport()
    client = DaytonaClient(
        config=DaytonaConfig(endpoint="https://daytona.example/api", api_key="secret"),
        transport=transport,
    )
    client.open()
    runner = DaytonaRunner(client=client)
    sdk = _Daytona.instances[-1]
    root_error = error_type("root lookup failed")
    create = Mock(wraps=sdk.create)
    root = Mock(side_effect=root_error)
    delete = Mock(
        wraps=sdk.sandbox.delete,
        side_effect=_DaytonaError("delete failed") if cleanup_fails else None,
    )
    start = Mock(wraps=transport.start_session)
    monkeypatch.setattr(sdk, "create", create)
    monkeypatch.setattr(sdk.sandbox, "get_user_root_dir", root)
    monkeypatch.setattr(sdk.sandbox, "delete", delete)
    monkeypatch.setattr(transport, "start_session", start)
    exec_spec = ExecSpec(cmd=["echo", "ok"], cwd="/")
    sandbox_spec = ExecutionSandboxSpec(workspace_root="/", cmd_allowlist=["echo"])

    with pytest.raises(DaytonaClientError) as caught:
        if session:
            runner.session_manager.start(
                agent_id="owner",
                command="echo ok",
                cwd="/",
                env={},
                use_pty=False,
                timeout_s=1,
                host="sandbox",
                shell_family="posix",
                exec_spec=exec_spec,
                sandbox=sandbox_spec,
            )
        else:
            runner.run_exec(exec_spec, sandbox_spec)

    create.assert_called_once()
    root.assert_called_once_with()
    delete.assert_called_once_with(wait=True)
    start.assert_not_called()
    assert sdk.sandbox.process.calls == []
    assert runner.session_manager.list(agent_id="owner", include_exited=True) == []
    assert caught.value.code == "SANDBOX_UNAVAILABLE"
    assert caught.value.retryable is False
    assert caught.value.details is None
    assert "root lookup failed" in caught.value.message
    if cleanup_fails:
        failure = caught.value.__cause__
        assert isinstance(failure, DaytonaTransportError)
        assert failure.code == "UNAVAILABLE"
        assert failure.retryable is False
        assert failure.details is None
        assert failure.__cause__ is root_error
        assert "sandbox-1" in caught.value.message
        assert "delete failed" in caught.value.message
        assert transport._workspaces["sandbox-1"] is sdk.sandbox  # noqa: SLF001
        with pytest.raises(DaytonaClientError, match="sandbox-1"):
            runner.close()
        assert transport._workspaces["sandbox-1"] is sdk.sandbox  # noqa: SLF001
    else:
        assert caught.value.__cause__ is root_error
        assert (
            caught.value.message
            == "Daytona create_workspace failed: root lookup failed"
        )
        assert sdk.sandbox.deleted is True
        assert transport._workspaces == {}  # noqa: SLF001
        runner.close()
    delete.assert_called_once_with(wait=True)


def test_sdk_preallocation_failure_does_not_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_sdk(monkeypatch)
    transport = DaytonaSdkTransport()
    transport.open(
        DaytonaConfig(endpoint="https://daytona.example/api"), api_key="secret"
    )
    sdk = _Daytona.instances[-1]
    error = _DaytonaError("allocation failed")
    create = Mock(side_effect=error)
    root = Mock(wraps=sdk.sandbox.get_user_root_dir)
    delete = Mock(wraps=sdk.sandbox.delete)
    monkeypatch.setattr(sdk, "create", create)
    monkeypatch.setattr(sdk.sandbox, "get_user_root_dir", root)
    monkeypatch.setattr(sdk.sandbox, "delete", delete)

    with pytest.raises(_DaytonaError) as caught:
        transport.create_workspace(name="test", image="python:3.11")

    assert caught.value is error
    create.assert_called_once()
    root.assert_not_called()
    delete.assert_not_called()
    assert transport._workspaces == {}  # noqa: SLF001
    transport.close()
