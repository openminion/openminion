"""The `openminion runs` live-only command surface."""

from __future__ import annotations

import argparse
from typing import Any

import pytest

from openminion.cli.commands import runs
from openminion.cli.parser.base import build_parser


def _run_command(command: str):
    parser = build_parser(selected_command=command)
    for action in parser._actions:
        if getattr(action, "dest", None) != "command":
            continue
        command_parser = getattr(action, "choices", {}).get(command)
        if command_parser is not None:
            return command_parser
    raise AssertionError(f"command parser not found: {command}")


def test_runs_commands_parse_live_controls() -> None:
    parser = build_parser()
    status = parser.parse_args(["runs", "status", "trace-1", "--json"])
    assert status.runs_command == "status"
    assert status.trace_id == "trace-1"
    assert status.json is True

    for action in ("pause", "resume", "cancel"):
        args = parser.parse_args(["runs", action, "trace-1"])
        assert args.runs_command == action
        assert callable(args.handler)

    redirect = parser.parse_args(["runs", "redirect", "trace-1", "Use EU only."])
    assert redirect.runs_command == "redirect"
    assert redirect.instruction == "Use EU only."


def test_runs_resume_has_no_budget_or_session_arguments() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["runs", "resume", "trace-1", "--budget", "5"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["runs", "resume", "trace-1", "--session", "s"])
    assert excinfo.value.code == 2


def test_runs_commands_dispatch_to_live_api_paths(monkeypatch, capsys) -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    responses: dict[str, tuple[int, dict[str, Any]]] = {
        "/v1/turns/t1/pause": (
            200,
            {
                "ok": True,
                "trace_id": "t1",
                "action": "pause",
                "control": {"state": "pause_requested"},
            },
        ),
        "/v1/turns/t1/resume": (
            200,
            {
                "ok": True,
                "trace_id": "t1",
                "action": "resume",
                "control": {"state": "running"},
            },
        ),
        "/v1/turns/t1/redirect": (
            202,
            {
                "ok": True,
                "entry": {
                    "queue_id": "q1",
                    "target_trace_id": "t1",
                },
            },
        ),
        "/v1/turn/t1/cancel": (
            200,
            {"ok": True, "trace_id": "t1", "cancelled": True},
        ),
        "/v1/turns/t1": (
            200,
            {
                "ok": True,
                "trace_id": "t1",
                "session_id": "s1",
                "admission": "running",
                "control": {"state": "paused"},
            },
        ),
    }

    def fake_request(*, endpoint, method, path, payload=None, **_kwargs):
        del endpoint
        calls.append((method, path, payload))
        return responses[path]

    monkeypatch.setattr(runs, "resolve_daemon_endpoint", lambda *_a, **_k: object())
    monkeypatch.setattr(runs, "daemon_request", fake_request)

    def args(action: str, **extra: Any) -> argparse.Namespace:
        return argparse.Namespace(
            runs_command=action,
            trace_id="t1",
            json=False,
            config=None,
            home_root=None,
            data_root=None,
            **extra,
        )

    assert runs.run_runs(args("status")) == 0
    assert "state=paused" in capsys.readouterr().out
    assert runs.run_runs(args("pause")) == 0
    assert "state=pause_requested" in capsys.readouterr().out
    assert runs.run_runs(args("resume")) == 0
    assert "state=running" in capsys.readouterr().out
    assert runs.run_runs(args("redirect", instruction="Use EU only.")) == 0
    assert "queue_id=q1" in capsys.readouterr().out
    assert runs.run_runs(args("cancel")) == 0

    assert calls == [
        ("GET", "/v1/turns/t1", None),
        ("POST", "/v1/turns/t1/pause", None),
        ("POST", "/v1/turns/t1/resume", None),
        ("POST", "/v1/turns/t1/redirect", {"instruction": "Use EU only."}),
        ("POST", "/v1/turn/t1/cancel", None),
    ]


def test_runs_reports_typed_errors(monkeypatch, capsys) -> None:
    def fake_request(**_kwargs):
        return 409, {
            "ok": False,
            "error": {
                "code": "turn_terminal",
                "message": "Turn is no longer live: t1",
            },
        }

    monkeypatch.setattr(runs, "resolve_daemon_endpoint", lambda *_a, **_k: object())
    monkeypatch.setattr(runs, "daemon_request", fake_request)
    args = argparse.Namespace(
        runs_command="resume",
        trace_id="t1",
        json=False,
        config=None,
        home_root=None,
        data_root=None,
    )
    assert runs.run_runs(args) == 1
    captured = capsys.readouterr()
    assert "turn_terminal" in captured.err
    assert "no longer live" in captured.err
