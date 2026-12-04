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


def test_validation_failure_formats_the_exact_schema_command() -> None:
    assert (
        format_schema_hint("tool_arg_validation_failed", "file.read")
        == "openminion tools schema file.read"
    )


def test_other_reason_codes_return_no_hint() -> None:
    for reason_code in ("policy_denied", "timeout", "auth_failed", "", None):
        assert format_schema_hint(reason_code, "file.read") is None


def test_blank_name_returns_no_hint() -> None:
    assert format_schema_hint("tool_arg_validation_failed", "") is None
    assert format_schema_hint("tool_arg_validation_failed", None) is None


def test_name_is_single_line_sanitized_and_exact() -> None:
    assert (
        format_schema_hint("tool_arg_validation_failed", "file.read\n\t\x00")
        == "openminion tools schema file.read"
    )
    assert format_schema_hint("tool_arg_validation_failed", _LONG_NAME) == (
        f"openminion tools schema {_LONG_NAME}"
    )
    assert len(_LONG_NAME) == 67


def test_declared_long_tool_name_resolves_exactly_through_schema_lookup(
    tmp_path,
) -> None:
    home = tmp_path / ".openminion"
    home.mkdir()
    (home / "agents.json").write_text(json.dumps({}), encoding="utf-8")
    args = SimpleNamespace(
        config=None,
        home_root=str(tmp_path),
        data_root=str(tmp_path),
    )

    @tool(name=_LONG_NAME, min_scope="READ_ONLY", idempotent=True)
    def long_tool() -> str:
        return "ok"

    with _local_tool_runtime(args) as (_config, tools):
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
