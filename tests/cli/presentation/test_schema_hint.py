from __future__ import annotations

import json
import shlex
from types import SimpleNamespace

from openminion import tool
from openminion.api.queries.runtime_reports import build_tool_schema_report
from openminion.cli.commands.tools import _local_tool_runtime
from openminion.cli.presentation.tool.schema_hint import format_schema_hint
from openminion.modules.tool.framework import build_registrar

_LONG_NAME = "custom." + "a" * 60
_NEWLINE_NAME = "custom.a\nb"


def _local_runtime_args(tmp_path) -> SimpleNamespace:
    home = tmp_path / ".openminion"
    home.mkdir()
    (home / "agents.json").write_text(json.dumps({}), encoding="utf-8")
    return SimpleNamespace(
        config=None,
        home_root=str(tmp_path),
        data_root=str(tmp_path),
    )


def test_validation_failure_formats_the_exact_schema_command() -> None:
    assert (
        format_schema_hint("tool_arg_validation_failed", "file.read")
        == "openminion tools schema file.read"
    )
    assert (
        format_schema_hint("tool_arg_validation_failed", "custom.a b")
        == "openminion tools schema 'custom.a b'"
    )


def test_other_reason_codes_return_no_hint() -> None:
    for reason_code in ("policy_denied", "timeout", "auth_failed", "", None):
        assert format_schema_hint(reason_code, "file.read") is None


def test_blank_or_padded_name_returns_no_hint() -> None:
    for tool_name in ("", None, "  ", " file.read "):
        assert format_schema_hint("tool_arg_validation_failed", tool_name) is None


def test_non_printable_name_returns_no_hint() -> None:
    for tool_name in ("file.read\n", "file.read\n\t\x00", _NEWLINE_NAME):
        assert format_schema_hint("tool_arg_validation_failed", tool_name) is None


def test_printable_long_name_is_preserved_exactly() -> None:
    assert len(_LONG_NAME) == 67
    assert format_schema_hint("tool_arg_validation_failed", _LONG_NAME) == (
        f"openminion tools schema {_LONG_NAME}"
    )


def test_declared_long_tool_name_resolves_exactly_through_schema_lookup(
    tmp_path,
) -> None:
    @tool(name=_LONG_NAME, min_scope="READ_ONLY", idempotent=True)
    def long_tool() -> str:
        return "ok"

    with _local_tool_runtime(_local_runtime_args(tmp_path)) as (_config, tools):
        build_registrar(long_tool.tool_family_spec()).register(tools)
        runtime = SimpleNamespace(tools=tools)
        assert build_tool_schema_report(runtime, tool_name=_LONG_NAME) is None

        tools.get(_LONG_NAME).prompt_visible_runtime_name = True
        report = build_tool_schema_report(runtime, tool_name=_LONG_NAME)
        assert report is not None
        assert report["name"] == _LONG_NAME
        assert len(report["name"]) == 67

        hint = format_schema_hint("tool_arg_validation_failed", _LONG_NAME)
        assert hint is not None
        assert shlex.split(hint) == ["openminion", "tools", "schema", report["name"]]


def test_declared_non_printable_name_resolves_but_hint_is_withheld(tmp_path) -> None:
    @tool(name=_NEWLINE_NAME, min_scope="READ_ONLY", idempotent=True)
    def newline_tool() -> str:
        return "ok"

    with _local_tool_runtime(_local_runtime_args(tmp_path)) as (_config, tools):
        build_registrar(newline_tool.tool_family_spec()).register(tools)
        tools.get(_NEWLINE_NAME).prompt_visible_runtime_name = True
        report = build_tool_schema_report(
            SimpleNamespace(tools=tools), tool_name=_NEWLINE_NAME
        )
        assert report is not None
        assert report["name"] == _NEWLINE_NAME

    assert format_schema_hint("tool_arg_validation_failed", _NEWLINE_NAME) is None
