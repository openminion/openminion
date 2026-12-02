from __future__ import annotations

from types import SimpleNamespace

from openminion.api.queries import runtime_reports


def test_tool_inventory_includes_risk_metadata(monkeypatch) -> None:
    spec = SimpleNamespace(name="tool.x", description="", parameters={})
    tool = SimpleNamespace(
        dangerous=True,
        idempotent=False,
        sandbox_kind="process",
        execution_policy=lambda: SimpleNamespace(risk="high"),
    )
    monkeypatch.setattr(
        runtime_reports, "_tool_registry_for_agent", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        runtime_reports,
        "get_visible_tool_specs_and_dispatch_map",
        lambda registry: ([spec], {"tool.x": {"runtime_tool_name": "tool.x"}}),
    )
    monkeypatch.setattr(
        runtime_reports,
        "_tool_runtime_lookup",
        lambda registry: {"tool.x": tool},
    )
    monkeypatch.setattr(
        runtime_reports, "_dependency_fields", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(runtime_reports, "_tool_source_label", lambda **kwargs: "core")
    monkeypatch.setattr(runtime_reports, "_tool_plugin_origin", lambda tool: "")

    report = runtime_reports.build_tool_inventory_report(SimpleNamespace())

    assert report == [
        {
            "name": "tool.x",
            "description": "",
            "parameters": {},
            "enabled": True,
            "policy_allowed": True,
            "runtime_binding_id": "",
            "runtime_tool_name": "tool.x",
            "risk": "high",
            "dangerous": True,
            "idempotent": False,
            "sandbox_kind": "process",
            "source": "core",
        }
    ]
