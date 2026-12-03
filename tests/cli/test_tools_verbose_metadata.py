from __future__ import annotations

from types import SimpleNamespace

from openminion.api.queries.runtime_reports import build_tool_inventory_report
from openminion.cli.commands.tools import _print_tools_verbose
from tests.helpers.tool_inventory_fixture import (
    MODEL_INSPECT,
    MODEL_WRITE,
    build_inventory_registry,
)


def test_tools_verbose_prints_facts_and_unknowns(capsys) -> None:
    registry = build_inventory_registry()
    report = {
        item["name"]: item
        for item in build_tool_inventory_report(SimpleNamespace(tools=registry))
    }

    _print_tools_verbose([report[MODEL_WRITE], report[MODEL_INSPECT]])

    output = capsys.readouterr().out
    metadata_lines = [
        line.strip() for line in output.splitlines() if line.strip().startswith("risk=")
    ]
    assert "risk=high idempotent=False dangerous=True sandbox_kind=process" in (
        metadata_lines
    )
    assert "risk=low idempotent=unknown dangerous=unknown" in metadata_lines
    assert "None" not in output
