from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from openminion.api.queries import runtime_reports
from tests.helpers.tool_inventory_fixture import (
    MODEL_INSPECT,
    MODEL_WRITE,
    RUNTIME_INSPECT,
    RUNTIME_WRITE,
    build_inventory_registry,
)


def _report(registry: Any) -> dict[str, dict[str, Any]]:
    runtime = SimpleNamespace(tools=registry)
    return {
        item["name"]: item
        for item in runtime_reports.build_tool_inventory_report(runtime)
    }


def test_inventory_uses_registered_facts_and_policy_owner() -> None:
    registry = build_inventory_registry()

    report = _report(registry)

    write = report[MODEL_WRITE]
    assert write["runtime_tool_name"] == RUNTIME_WRITE
    assert write["risk"] == registry.policy_for(RUNTIME_WRITE).risk == "high"
    assert write["dangerous"] is True
    assert write["idempotent"] is False
    assert write["sandbox_kind"] == "process"

    inspect = report[MODEL_INSPECT]
    assert inspect["runtime_tool_name"] == RUNTIME_INSPECT
    assert inspect["risk"] == registry.policy_for(RUNTIME_INSPECT).risk == "low"
    assert inspect["dangerous"] is None
    assert inspect["idempotent"] is None
    assert inspect["sandbox_kind"] == ""


def test_inventory_preserves_unknown_facts_for_unavailable_binding(
    monkeypatch,
) -> None:
    registry = build_inventory_registry()
    specs, dispatch_map = runtime_reports.get_visible_tool_specs_and_dispatch_map(
        registry
    )
    registry.unregister(RUNTIME_WRITE)
    # Keep the visible row while its mapped runtime binding is unavailable.
    monkeypatch.setattr(
        runtime_reports,
        "get_visible_tool_specs_and_dispatch_map",
        lambda _registry: (specs, dispatch_map),
    )

    report = _report(registry)

    write = report[MODEL_WRITE]
    assert write["runtime_tool_name"] == RUNTIME_WRITE
    assert write["risk"] == registry.policy_for(RUNTIME_WRITE).risk == "medium"
    assert write["dangerous"] is None
    assert write["idempotent"] is None
    assert write["sandbox_kind"] == ""
