from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from typer.testing import CliRunner

from openminion.modules.tool.cli import app
from openminion.modules.tool.cli.core_commands import _evaluate_policy_explain
from openminion.modules.tool.cli.runtime import (
    build_registry,
    effective_scope,
    execute_call_payload,
    parse_call_payload,
)
from openminion.modules.tool.contracts.schemas import ResultEnvelope, WorkspaceInfo
from openminion.modules.tool.runtime.policy import Policy
from openminion.tools.exec.cli import app as standalone_exec_app


def _ok_envelope(tool: str, data: dict) -> ResultEnvelope:
    now = datetime.now(timezone.utc).isoformat()
    return ResultEnvelope(
        ok=True,
        tool=tool,
        run_id="run-1",
        request_id="req-1",
        policy_scope="WRITE_SAFE",
        started_at=now,
        ended_at=now,
        duration_ms=1,
        workspace=WorkspaceInfo(root=".", relative_root="."),
        data=data,
    )


def test_exec_run_routes_to_exec_tool(monkeypatch, workspace_fixture):
    _workspace, policy_path = workspace_fixture
    runner = CliRunner()
    captured = {}

    def _fake_invoke(**kwargs):
        captured.update(kwargs)
        return _ok_envelope(
            "exec.run", {"status": "running", "session_id": "execproc_1"}
        ), 0

    monkeypatch.setattr("openminion.modules.tool.cli._invoke_exec_tool", _fake_invoke)

    result = runner.invoke(
        app,
        [
            "exec",
            "run",
            "echo hi",
            "--env",
            "FOO=bar",
            "--policy",
            str(policy_path),
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["tool"] == "exec.run"
    assert captured["tool"] == "exec.run"
    assert captured["args"]["env"] == {"FOO": "bar"}
    assert captured["args"]["command"] == "echo hi"


def test_cli_registry_includes_exec_run(workspace_fixture):
    _workspace, policy_path = workspace_fixture

    registry, _statuses = build_registry(Policy.load(policy_path))

    assert registry.get("exec.run").name == "exec.run"


def test_exec_run_no_json_outputs_line_summary(monkeypatch, workspace_fixture):
    _workspace, policy_path = workspace_fixture
    runner = CliRunner()

    def _fake_invoke(**kwargs):
        return _ok_envelope(
            "exec.run", {"status": "running", "session_id": "execproc_1"}
        ), 0

    monkeypatch.setattr("openminion.modules.tool.cli._invoke_exec_tool", _fake_invoke)

    result = runner.invoke(
        app,
        [
            "exec",
            "run",
            "echo hi",
            "--policy",
            str(policy_path),
            "--no-json",
        ],
    )

    assert result.exit_code == 0
    assert not result.stdout.lstrip().startswith("{")
    assert "tool: exec.run" in result.stdout
    assert "ok: true" in result.stdout
    assert "session_id: execproc_1" in result.stdout


def test_standalone_exec_cli_no_json_outputs_line_summary(
    monkeypatch, workspace_fixture
):
    _workspace, policy_path = workspace_fixture
    runner = CliRunner()

    def _fake_execute_call_payload(**kwargs):
        return _ok_envelope(
            "exec.run", {"status": "running", "session_id": "execproc_2"}
        ), 0

    monkeypatch.setattr(
        "openminion.tools.exec.cli._execute_call_payload",
        _fake_execute_call_payload,
    )

    result = runner.invoke(
        standalone_exec_app,
        [
            "run",
            "echo hi",
            "--policy",
            str(policy_path),
            "--no-json",
        ],
    )

    assert result.exit_code == 0
    assert not result.stdout.lstrip().startswith("{")
    assert "tool: exec.run" in result.stdout
    assert "ok: true" in result.stdout
    assert "session_id: execproc_2" in result.stdout


def test_exec_poll_routes_to_process_poll(monkeypatch, workspace_fixture):
    _workspace, policy_path = workspace_fixture
    runner = CliRunner()
    captured = {}

    def _fake_invoke(**kwargs):
        captured.update(kwargs)
        return _ok_envelope("exec.poll", {"status": "running"}), 0

    monkeypatch.setattr("openminion.modules.tool.cli._invoke_exec_tool", _fake_invoke)

    result = runner.invoke(
        app,
        [
            "exec",
            "poll",
            "execproc_abcd",
            "--tail-lines",
            "150",
            "--policy",
            str(policy_path),
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["tool"] == "exec.poll"
    assert captured["tool"] == "exec.poll"
    assert captured["args"]["session_id"] == "execproc_abcd"
    assert captured["args"]["tail_lines"] == 150


@pytest.mark.parametrize("allowlisted", [False, True])
@pytest.mark.parametrize(
    "confirm,dry_run,denied,error_code,dispatches",
    [
        (False, False, False, "CONFIRM_REQUIRED", 0),
        (True, True, False, None, 0),
        (True, False, False, None, 1),
        (True, False, True, "POLICY_DENIED", 0),
    ],
)
def test_registered_exec_cli_checks_consent_before_dispatch(
    workspace_fixture, allowlisted, confirm, dry_run, denied, error_code, dispatches
):
    workspace, policy_path = workspace_fixture
    policy = deepcopy(Policy.load(policy_path))
    policy.raw["exec"]["allowlist"] = ["python3.11"] if allowlisted else []
    policy.raw["commands"]["deny_exact"] = ["python3.11"] if denied else []
    policy_path.write_text(json.dumps(policy.raw), encoding="utf-8")
    registry, statuses = build_registry(policy)
    handler = Mock(return_value={"status": "ok"})
    registry.get("exec.run").handler = handler
    payload = json.dumps(
        {
            "tool": "exec.run",
            "args": {"command": "python3.11 -c 'print(1)'"},
            "meta": {"dry_run": dry_run},
        }
    )

    explained = _evaluate_policy_explain(
        pol=policy,
        reg=registry,
        op_workspace=workspace,
        payload=payload,
        scope="POWER_USER",
        confirm=confirm,
        parse_call_payload=parse_call_payload,
        effective_scope=effective_scope,
    )
    handler.assert_not_called()
    result, exit_code = execute_call_payload(
        payload=payload,
        policy=policy_path,
        workspace=workspace,
        scope="POWER_USER",
        confirm=confirm,
        timeout_sec=None,
        build_registry_fn=lambda _: (registry, statuses),
    )

    assert explained["allowed"] is (error_code is None)
    assert result.ok is (error_code is None)
    assert exit_code == (0 if error_code is None else 1)
    assert handler.call_count == dispatches
    if error_code:
        assert explained["error"]["code"] == error_code
        assert result.error.code == error_code
    elif dry_run:
        assert result.data == {"dry_run": True}
    else:
        args, context = handler.call_args.args
        assert args["command"] == "python3.11 -c 'print(1)'"
        assert context.confirm is True
