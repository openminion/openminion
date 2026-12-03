from __future__ import annotations

import json
from argparse import Namespace

from openminion.cli.commands import tools as tools_command


def test_tools_list_json_output(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {
            "ok": True,
            "tools": [{"name": "weather", "enabled": True, "policy_allowed": True}],
        },
    )

    code = tools_command.run_tools(
        Namespace(
            tools_command="list",
            verbose=False,
            available=False,
            blocked=False,
            disabled=False,
            config=None,
        )
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": True,
        "tools": [{"name": "weather", "enabled": True, "policy_allowed": True}],
    }


def test_tools_schema_json_output(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {"ok": True, "schema": {"type": "object"}},
    )

    code = tools_command.run_tools(
        Namespace(
            tools_command="schema",
            tool="weather",
            config=None,
        )
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "schema": {"type": "object"}}


def test_tools_run_json_output(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {"ok": True, "result": {"city": "Tokyo"}},
    )

    code = tools_command.run_tools(
        Namespace(
            tools_command="run",
            tool="weather",
            json_payload='{"city":"Tokyo"}',
            session="tools-session",
            config=None,
        )
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "result": {"city": "Tokyo"}}


def test_tools_run_validation_error_prints_schema_hint_to_stderr(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {
            "ok": False,
            "tool": {
                "name": "fetch.get",
                "ok": False,
                "error": "Invalid tool arguments",
                "data": {
                    "error_code": "invalid_arguments",
                    "reason_code": "tool_arg_validation_failed",
                },
            },
        },
    )

    code = tools_command.run_tools(
        Namespace(
            tools_command="run",
            tool="web.fetch",
            json_payload="{}",
            session="tools-session",
            config=None,
        )
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "openminion tools schema web.fetch" in captured.err
    assert "openminion tools schema" not in captured.out
    payload = json.loads(captured.out)
    assert payload["tool"]["data"]["reason_code"] == "tool_arg_validation_failed"
    assert "schema_hint" not in payload


def test_tools_run_policy_denial_prints_no_schema_hint(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {
            "ok": False,
            "tool": {
                "name": "file.read",
                "ok": False,
                "error": "policy denied",
                "data": {"reason_code": "policy_denied"},
            },
        },
    )

    assert (
        tools_command.run_tools(
            Namespace(
                tools_command="run",
                tool="file.read",
                json_payload="{}",
                session="tools-session",
                config=None,
            )
        )
        == 1
    )

    captured = capsys.readouterr()
    assert "openminion tools schema" not in captured.err
    assert "openminion tools schema" not in captured.out


def test_tools_run_success_prints_no_schema_hint(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {
            "ok": True,
            "tool": {
                "name": "file.read",
                "ok": True,
                "content": "ok",
                "data": {},
            },
        },
    )

    assert (
        tools_command.run_tools(
            Namespace(
                tools_command="run",
                tool="file.read",
                json_payload="{}",
                session="tools-session",
                config=None,
            )
        )
        == 0
    )

    captured = capsys.readouterr()
    assert "openminion tools schema" not in captured.err
    assert "openminion tools schema" not in captured.out


def test_tools_run_hint_prefers_model_name_from_tool_data(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        tools_command,
        "_from_daemon_or_inproc",
        lambda *_args, **_kwargs: {
            "ok": False,
            "tool": {
                "name": "fetch.get",
                "ok": False,
                "error": "Invalid tool arguments",
                "data": {
                    "reason_code": "tool_arg_validation_failed",
                    "model_tool_name": "web.fetch",
                },
            },
        },
    )

    assert (
        tools_command.run_tools(
            Namespace(
                tools_command="run",
                tool="fetch.get",
                json_payload="{}",
                session="tools-session",
                config=None,
            )
        )
        == 1
    )

    captured = capsys.readouterr()
    assert "openminion tools schema web.fetch" in captured.err
    assert "openminion tools schema fetch.get" not in captured.err
