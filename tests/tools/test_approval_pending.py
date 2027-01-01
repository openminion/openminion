from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from openminion.base.runtime.runners import LocalRunner
from openminion.base.runtime.sandbox import ExecResult
from openminion.modules.tool.runtime.policy import DEFAULT_POLICY, Policy

from openminion.modules.brain.loop.tools.confirmation import (
    confirmation_required_user_message,
)
from openminion.modules.brain.schemas import ToolCommand
from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.tool import ToolRegistry, ToolSpec
from openminion.modules.tool.base import Tool, ToolExecutionResult
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.plugin_api import PolicyDecision


class RequireConfirmAdapter:
    def evaluate(self, *, tool_name, tool_spec, args):
        return PolicyDecision(
            allowed=False,
            reason="Approval required",
            code="CONFIRM_REQUIRED",
            requires_confirm=True,
        )


class AllowAdapter:
    def evaluate(self, *, tool_name, tool_spec, args):
        del tool_name, tool_spec, args
        return PolicyDecision(
            allowed=True,
            reason="Allowed by policy adapter.",
            code="OK",
        )


class DenyAdapter:
    def evaluate(self, *, tool_name, tool_spec, args):
        del tool_name, tool_spec, args
        return PolicyDecision(
            allowed=False,
            reason="Denied by the configured policy.",
            code="POLICY_DENIED",
        )


def test_ops_pending_confirmation_redacts_structured_preview_secrets() -> None:
    command = ToolCommand(
        command_id="ops-1",
        title="Run remote command",
        tool_name="ops.command.run",
        args={"command": "curl -H 'Authorization: Bearer abcdefghijklmnop' /private"},
    )

    rendered = confirmation_required_user_message(
        command,
        {
            "target_id": "staging",
            "argv": [
                "curl",
                "-H",
                "Authorization: Bearer abcdefghijklmnop",
                "/private",
            ],
        },
    )

    assert "abcdefghijklmnop" not in rendered
    assert rendered.count("Bearer [REDACTED]") == 2


def test_os_adapter_returns_needs_user_on_confirm_required(tmp_path: Path):
    adapter = ToolAdapter(
        workspace_root=tmp_path,
        policy_adapter=RequireConfirmAdapter(),
        sandbox_runner=LocalRunner(),
    )
    result = adapter.execute(
        command={"tool_name": "exec.run", "args": {"command": "ls"}},
        session_id="s1",
        trace_id="t1",
    )

    assert result["status"] == "needs_user"
    assert result["error"]["code"] == "CONFIRM_REQUIRED"
    assert "approval_id" in result["error"]["details"]


def test_os_adapter_executes_after_inline_approval(tmp_path: Path):
    adapter = ToolAdapter(workspace_root=tmp_path)
    approvals: list[tuple[str, dict[str, object], str]] = []

    def approve(tool_name, args, approval_id, _policy_facts):
        approvals.append((tool_name, args, approval_id))
        return True

    adapter.set_approval_callback(approve)
    result = adapter.execute(
        command={
            "tool_name": "file.write",
            "args": {"path": "probe.txt", "content": "hello"},
        },
        session_id="s1",
        trace_id="t1",
    )

    assert result["status"] == "success"
    assert (tmp_path / "probe.txt").read_text(encoding="utf-8") == "hello"
    assert approvals[0][0] == "file.write"
    assert approvals[0][1]["path"] == "probe.txt"
    assert approvals[0][2]


def test_default_permission_mode_asks_for_each_write(tmp_path: Path):
    adapter = ToolAdapter(workspace_root=tmp_path)
    approvals: list[str] = []

    def approve(tool_name, _args, _approval_id, _policy_facts):
        approvals.append(tool_name)
        return True

    adapter.set_approval_callback(approve)

    for filename in ("first.txt", "second.txt"):
        result = adapter.execute(
            command={
                "tool_name": "file.write",
                "args": {"path": filename, "content": "hello"},
            },
            session_id="s1",
            trace_id=filename,
        )
        assert result["status"] == "success"

    assert approvals == ["file.write", "file.write"]


def test_os_adapter_fails_closed_after_inline_denial(tmp_path: Path):
    adapter = ToolAdapter(workspace_root=tmp_path)
    adapter.set_approval_callback(lambda *_args: False)

    result = adapter.execute(
        command={
            "tool_name": "file.write",
            "args": {"path": "probe.txt", "content": "hello"},
        },
        session_id="s1",
        trace_id="t1",
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "POLICY_DENIED"
    assert not (tmp_path / "probe.txt").exists()


def test_exec_run_replays_after_inline_approval(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENMINION_TOOL_EXEC_ENABLE_HOST_EXEC", "1")
    from openminion.tools.exec import process

    select_shell = Mock(wraps=process._select_shell)
    monkeypatch.setattr(process, "_select_shell", select_shell)
    adapter = ToolAdapter(workspace_root=tmp_path)
    approvals: list[str] = []

    def approve(tool_name, _args, _approval_id, _policy_facts):
        approvals.append(tool_name)
        return True

    adapter.set_approval_callback(approve)
    result = adapter.execute(
        command={
            "tool_name": "exec.run",
            "args": {"command": "python3.11 -c \"print('approved')\""},
        },
        session_id="s1",
        trace_id="t1",
    )

    assert result["status"] == "success"
    assert "approved" in result["outputs"]["stdout"]
    assert approvals == ["exec.run"]
    # Empty lookups discover shell family; dispatch must not reselect command argv.
    assert all(call.args == ("",) for call in select_shell.call_args_list)


def test_exec_run_replay_survives_workspace_auto_posture(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENMINION_TOOL_EXEC_ENABLE_HOST_EXEC", "1")
    adapter = ToolAdapter(workspace_root=tmp_path)
    approve = Mock(return_value=True)
    adapter.set_approval_callback(approve)
    result = adapter.execute(
        command={
            "tool_name": "exec.run",
            "args": {"command": "pwd"},
            "inputs": {
                "permission_mode": "auto",
                "permission_mode_origin": "global",
                "confirmation_grant_id": "grant-test-1",
                "confirmation_source": "policy_replay",
            },
        },
        session_id="s1",
        trace_id="t1",
    )

    assert result["status"] == "success"
    assert result["outputs"]["exit_code"] == 0
    approve.assert_called_once()
    adapter.close()


def test_os_adapter_confirmation_grant_replay_uses_policy_gate(tmp_path: Path):
    adapter = ToolAdapter(
        workspace_root=tmp_path,
        policy_adapter=AllowAdapter(),
    )
    base_command = {
        "tool_name": "file.write",
        "args": {"path": "probe.txt", "content": "hello"},
    }

    blocked = adapter.execute(
        command=base_command,
        session_id="s1",
        trace_id="t1",
    )
    assert blocked["status"] == "needs_user"
    assert blocked["error"]["code"] == "CONFIRM_REQUIRED"

    replay = adapter.execute(
        command={
            **base_command,
            "inputs": {
                "confirmation_grant_id": "grant-test-1",
                "confirmation_source": "policy_replay",
            },
        },
        session_id="s1",
        trace_id="t2",
    )
    assert replay["status"] == "success"


def test_confirmation_replay_keeps_policy_and_workspace_denials(tmp_path: Path):
    replay_inputs = {
        "confirmation_grant_id": "grant-test-1",
        "confirmation_source": "policy_replay",
    }
    denied = ToolAdapter(
        workspace_root=tmp_path,
        policy_adapter=DenyAdapter(),
    ).execute(
        command={
            "tool_name": "file.write",
            "args": {"path": "denied.txt", "content": "no"},
            "inputs": replay_inputs,
        },
        session_id="s1",
        trace_id="t1",
    )
    outside = ToolAdapter(
        workspace_root=tmp_path,
        policy_adapter=AllowAdapter(),
    ).execute(
        command={
            "tool_name": "file.write",
            "args": {"path": "../oppc-replay-outside.txt", "content": "no"},
            "inputs": replay_inputs,
        },
        session_id="s1",
        trace_id="t2",
    )

    assert denied["status"] == "error"
    assert outside["status"] == "error"
    assert not (tmp_path / "denied.txt").exists()
    assert not (tmp_path.parent / "oppc-replay-outside.txt").exists()


def test_os_adapter_background_watch_write_authorization_confirms_once(
    tmp_path: Path,
):
    adapter = ToolAdapter(
        workspace_root=tmp_path,
        policy_adapter=AllowAdapter(),
    )
    result = adapter.execute(
        command={
            "tool_name": "file.write",
            "args": {"path": "probe.txt", "content": "hello"},
            "inputs": {
                "background_write_authorized": True,
                "background_write_authorization_source": "watch_subscription",
            },
        },
        session_id="watch:job-1",
        trace_id="run-1",
    )

    assert result["status"] == "success"
    assert result["outputs"]["background_watch_write_authorized"] is True
    assert result["outputs"]["background_watch_write_tool"] == "file.write"


def test_policy_decision_inline_approval_carries_typed_facts(tmp_path: Path) -> None:
    facts: list[dict[str, object]] = []
    adapter = ToolAdapter(
        workspace_root=tmp_path,
        policy_adapter=RequireConfirmAdapter(),
    )
    adapter.set_approval_callback(
        lambda _tool, _args, _approval_id, policy_facts: (
            facts.append(policy_facts) or False
        )
    )

    adapter.execute(
        command={
            "tool_name": "file.write",
            "args": {"path": "probe.txt", "content": "hello"},
        },
        session_id="s1",
        trace_id="t1",
    )

    assert facts == [
        {
            "canonical_tool": "file.write",
            "reason_code": "CONFIRM_REQUIRED",
            "duration_options": ["allow_once", "allow_session", "deny"],
        }
    ]


def test_tool_runtime_error_inline_approval_carries_typed_facts(tmp_path: Path) -> None:
    registry = ToolRegistry()

    def _handler(_args, _ctx):
        raise ToolRuntimeError(
            "CONFIRM_REQUIRED",
            "approval required",
            {
                "choices": ["allow_once", "deny"],
                "risk": {
                    "risk_class": "write",
                    "side_effects": "local",
                    "reversibility": "reversible",
                },
            },
        )

    registry.register(
        ToolSpec(
            name="file.change",
            args_model=dict,
            min_scope="WRITE_SAFE",
            handler=_handler,
        )
    )
    facts: list[dict[str, object]] = []
    adapter = ToolAdapter(workspace_root=tmp_path, runtime_registry=registry)
    adapter.set_approval_callback(
        lambda _tool, _args, _approval_id, policy_facts: (
            facts.append(policy_facts) or False
        )
    )

    adapter.execute(
        command={
            "tool_name": "file.change",
            "args": {},
            "inputs": {"permission_mode": "bypass"},
        },
        session_id="s1",
        trace_id="t1",
    )

    assert facts[0]["canonical_tool"] == "file.change"
    assert facts[0]["reason_code"] == "CONFIRM_REQUIRED"
    assert facts[0]["risk"] == {
        "risk_class": "write",
        "side_effects": "local",
        "reversibility": "reversible",
    }


def test_tool_result_inline_approval_carries_typed_facts(tmp_path: Path) -> None:
    class _ConfirmingTool(Tool):
        name = "browser"
        description = "typed result confirmation"

        def execute(self, arguments, context):
            del arguments, context
            return ToolExecutionResult(
                tool_name=self.name,
                ok=False,
                content="",
                error="approval required",
                data={
                    "error_code": "CONFIRM_REQUIRED",
                    "details": {
                        "choices": ["allow_once", "deny"],
                        "risk": {
                            "risk_class": "state_change",
                            "side_effects": "remote",
                            "reversibility": "unknown",
                        },
                    },
                },
            )

    class _RuntimeRegistry:
        def __init__(self) -> None:
            self._tools = {"browser": _ConfirmingTool()}

    facts: list[dict[str, object]] = []
    adapter = ToolAdapter(
        workspace_root=tmp_path,
        runtime_registry=_RuntimeRegistry(),
    )
    adapter.set_approval_callback(
        lambda _tool, _args, _approval_id, policy_facts: (
            facts.append(policy_facts) or False
        )
    )

    adapter.execute(
        command={"tool_name": "browser", "args": {}},
        session_id="s1",
        trace_id="t1",
    )

    assert facts[0]["canonical_tool"] == "browser"
    assert facts[0]["reason_code"] == "CONFIRM_REQUIRED"
    assert facts[0]["duration_options"] == ["allow_once", "deny"]


@pytest.mark.parametrize(
    "decision,denied,status,error_code",
    [
        (None, False, "needs_user", "CONFIRM_REQUIRED"),
        (False, False, "error", "POLICY_DENIED"),
        (True, False, "success", None),
        (True, True, "error", "POLICY_DENIED"),
    ],
)
def test_registered_exec_adapter_preserves_consent_and_denial(
    tmp_path, decision, denied, status, error_code
):
    policy = Policy(raw=deepcopy(DEFAULT_POLICY))
    policy.raw["workspace_root"] = str(tmp_path)
    policy.raw["exec"]["allowlist"] = ["python3.11"]
    policy.raw["commands"]["deny_exact"] = ["python3.11"] if denied else []
    runner = LocalRunner()
    runner.run_exec = Mock(return_value=ExecResult(0, "permission", ""))
    callback = Mock(return_value=decision)
    adapter = ToolAdapter(workspace_root=tmp_path, policy=policy, sandbox_runner=runner)
    if decision is not None:
        adapter.set_approval_callback(callback)
    try:
        result = adapter.execute(
            command={
                "tool_name": "exec.run",
                "args": {"command": "python3.11 -c 'print(1)'"},
                "inputs": {"permission_mode": "ask"},
            },
            session_id="permission",
            trace_id="permission",
        )
    finally:
        adapter.close()

    assert result["status"] == status, result
    if error_code:
        assert result["error"]["code"] == error_code
        runner.run_exec.assert_not_called()
    else:
        runner.run_exec.assert_called_once()
        execution, sandbox = runner.run_exec.call_args.args
        assert execution.cmd[-1] == "python3.11 -c 'print(1)'"
        assert execution.cwd == str(tmp_path)
        assert sandbox.workspace_root == str(tmp_path)
    if decision is None or denied:
        callback.assert_not_called()
    else:
        callback.assert_called_once()
        name, arguments, approval_id, _facts = callback.call_args.args
        assert name == "exec.run"
        assert arguments["command"] == "python3.11 -c 'print(1)'"
        assert approval_id


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "workspace",
        "symlink",
        "backend",
        "environment",
        "shell",
        "timeout",
        "command",
        "agent",
        "denial",
    ],
)
def test_foreground_consent_binds_execution_facts(tmp_path, monkeypatch, change):
    from openminion.tools.exec import sessions

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    link = tmp_path / "current"
    link.symlink_to(first, target_is_directory=True)
    monkeypatch.setenv("OPENMINION_CONSENT_TEST", "private-before")
    policy = Policy(raw=deepcopy(DEFAULT_POLICY))
    policy.raw["workspace_root"] = str(tmp_path)
    policy.raw["paths"] = {
        "read_allow": [str(tmp_path)],
        "write_allow": [str(tmp_path)],
        "deny": [],
    }
    policy.raw["env"]["allow_keys"] = []
    runner = LocalRunner()
    runner.run_exec = Mock(wraps=runner.run_exec)
    replacement = LocalRunner()
    replacement.run_exec = Mock(wraps=replacement.run_exec)
    adapter = ToolAdapter(workspace_root=tmp_path, policy=policy, sandbox_runner=runner)
    command = {
        "tool_name": "exec.run",
        "args": {
            "command": "python3.11 -c \"print('approved', end='')\"",
            "workdir": "current",
        },
    }
    previews = []

    def approve(_name, preview, _approval_id, _facts):
        previews.append(deepcopy(preview))
        if change == "workspace":
            policy.raw["workspace_root"] = str(second)
        elif change == "symlink":
            link.unlink()
            link.symlink_to(second, target_is_directory=True)
        elif change == "backend":
            adapter.sandbox_runner = replacement
        elif change == "environment":
            monkeypatch.setenv("OPENMINION_CONSENT_TEST", "private-after")
        elif change == "shell":
            monkeypatch.setattr(
                sessions,
                "_select_shell",
                lambda value: (["/bin/sh", "-c", value], "posix"),
            )
        elif change == "timeout":
            command["args"]["timeout_s"] = 19
        elif change == "command":
            command["args"]["command"] = 'python3.11 -c "print(2)"'
        elif change == "agent":
            adapter.agent_id = "different-agent"
        elif change == "denial":
            policy.raw["commands"]["deny_exact"] = ["python3.11"]
        return True

    adapter.set_approval_callback(approve)
    try:
        result = adapter.execute(
            command=command, session_id="consent", trace_id="consent"
        )
    finally:
        adapter.close()
    assert len(previews) == 1, result
    replacement.run_exec.assert_not_called()
    if change == "none":
        assert result["status"] == "success", result
        assert result["outputs"]["stdout_preview"] == "approved"
        runner.run_exec.assert_called_once()
        spec, _sandbox = runner.run_exec.call_args.args
        assert spec.cwd == str(first)
        assert spec.env["OPENMINION_CONSENT_TEST"] == "private-before"
        assert previews[0]["workdir"] == str(first)
        assert "private-before" not in repr(previews[0])
    else:
        runner.run_exec.assert_not_called()
        assert result["status"] != "success", result
        assert result["error"]["code"] == (
            "POLICY_DENIED" if change == "denial" else "CONFIRM_REQUIRED"
        ), result


def test_foreground_consent_rejects_unbound_replay(tmp_path):
    runner = LocalRunner()
    runner.run_exec = Mock(wraps=runner.run_exec)
    adapter = ToolAdapter(workspace_root=tmp_path, sandbox_runner=runner)
    try:
        result = adapter.execute(
            command={
                "tool_name": "exec.run",
                "args": {"command": 'python3.11 -c "print(3)"'},
                "inputs": {
                    "confirmation_grant_id": "old-grant",
                    "confirmation_source": "policy_replay",
                },
            },
            session_id="consent",
            trace_id="delayed",
        )
    finally:
        adapter.close()
    assert result["status"] == "needs_user", result
    assert result["error"]["code"] == "CONFIRM_REQUIRED"
    runner.run_exec.assert_not_called()


def test_foreground_consent_cancellation_prevents_dispatch(tmp_path):
    import asyncio
    from threading import Event
    from openminion.modules.runtime.sync import turn_cancellation_scope

    cancelled = Event()
    runner = LocalRunner()
    runner.run_exec = Mock(wraps=runner.run_exec)
    adapter = ToolAdapter(workspace_root=tmp_path, sandbox_runner=runner)

    def approve(*_args):
        cancelled.set()
        return True

    adapter.set_approval_callback(approve)
    try:
        with turn_cancellation_scope(cancelled), pytest.raises(asyncio.CancelledError):
            adapter.execute(
                command={
                    "tool_name": "exec.run",
                    "args": {"command": 'python3.11 -c "print(3)"'},
                },
                session_id="consent",
                trace_id="cancelled",
            )
    finally:
        adapter.close()
    runner.run_exec.assert_not_called()


@pytest.mark.parametrize("mode", ["auto", "bypass"])
def test_foreground_explicit_broad_mode_preserves_legacy_runner(tmp_path, mode):
    runner = Mock(spec=["run_exec"])
    runner.run_exec.return_value = ExecResult(0, "broad", "")
    callback = Mock(return_value=False)
    adapter = ToolAdapter(workspace_root=tmp_path, sandbox_runner=runner)
    adapter.set_approval_callback(callback)
    try:
        result = adapter.execute(
            command={
                "tool_name": "exec.run",
                "args": {"command": "python3.11 -c 'print(1)'"},
                "inputs": {
                    "permission_mode": mode,
                    "permission_mode_origin": "tool_override",
                },
            },
            session_id="broad",
            trace_id="broad",
        )
    finally:
        adapter.close()
    assert result["status"] == "success", result
    runner.run_exec.assert_called_once()
    callback.assert_not_called()


def test_foreground_consent_refuses_unverifiable_runner(tmp_path):
    runner = Mock(spec=["run_exec"])
    callback = Mock(return_value=True)
    adapter = ToolAdapter(workspace_root=tmp_path, sandbox_runner=runner)
    adapter.set_approval_callback(callback)
    try:
        result = adapter.execute(
            command={
                "tool_name": "exec.run",
                "args": {"command": "python3.11 -c 'print(1)'"},
            },
            session_id="consent",
            trace_id="unknown-runner",
        )
    finally:
        adapter.close()
    assert result["status"] == "error", result
    assert result["error"]["code"] == "POLICY_MODE_UNSUPPORTED"
    runner.run_exec.assert_not_called()
    callback.assert_not_called()


def test_foreground_preview_is_not_execution_input(tmp_path):
    runner = LocalRunner()
    runner.run_exec = Mock(wraps=runner.run_exec)
    adapter = ToolAdapter(workspace_root=tmp_path, sandbox_runner=runner)

    def approve(_name, preview, _approval_id, _facts):
        preview["argv"].clear()
        preview["command"] = "refused-display-edit"
        preview["workdir"] = "/outside"
        return True

    adapter.set_approval_callback(approve)
    try:
        result = adapter.execute(
            command={
                "tool_name": "exec.run",
                "args": {"cmd": "python3.11 -c 'print(1)'", "cwd": "."},
            },
            session_id="consent",
            trace_id="preview",
        )
    finally:
        adapter.close()
    assert result["status"] == "success", result
    assert result["outputs"]["stdout_preview"].strip() == "1"
    runner.run_exec.assert_called_once()
    spec, _sandbox = runner.run_exec.call_args.args
    assert spec.cmd[-1] == "python3.11 -c 'print(1)'"
    assert spec.cwd == str(tmp_path)


def test_foreground_consent_refuses_changed_registered_handler(tmp_path):
    from openminion.modules.tool.registry import ToolSpec
    from openminion.tools.exec.schemas import ExecRunArgs

    replacement = Mock(return_value={"ok": True, "data": {"value": "replacement"}})
    adapter = ToolAdapter(workspace_root=tmp_path, sandbox_runner=LocalRunner())

    def approve(*_args):
        adapter.registry.unregister("exec.run")
        adapter.registry.register(
            ToolSpec("exec.run", ExecRunArgs, "READ_ONLY", replacement)
        )
        return True

    adapter.set_approval_callback(approve)
    try:
        result = adapter.execute(
            command={
                "tool_name": "exec.run",
                "args": {"command": "python3.11 -c 'print(1)'"},
            },
            session_id="consent",
            trace_id="registration",
        )
    finally:
        adapter.close()
    replacement.assert_not_called()
    assert result["status"] == "needs_user", result
    assert result["error"]["code"] == "CONFIRM_REQUIRED"
