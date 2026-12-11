import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock


def _missing_agent_registry() -> MagicMock:
    from openminion.modules.storage.runtime.registry_store import AgentRegistryStore

    registry = MagicMock(spec=AgentRegistryStore)
    registry.get_agent.return_value = None
    registry.get_heartbeat.return_value = None
    registry.is_agent_stale.return_value = True
    return registry


def _inspect_agent(registry: MagicMock, *, as_json: bool) -> tuple[int, str]:
    from openminion.base.config import OpenMinionConfig
    from openminion.cli.commands.agent.control import agent_inspect
    from openminion.modules.tool.registry import ToolRegistry

    buf = io.StringIO()
    with redirect_stdout(buf):
        result = agent_inspect(
            registry,
            "test-agent",
            as_json=as_json,
            config=OpenMinionConfig(),
            tools=ToolRegistry(),
        )
    return result, buf.getvalue()


def test_agent_inspect_returns_json():
    result, json_output = _inspect_agent(_missing_agent_registry(), as_json=True)

    data = json.loads(json_output)
    assert data["agent_id"] == "test-agent"
    assert "runtime" in data
    assert "skills" in data
    assert "tools" in data
    assert "identity" in data
    assert "health" in data
    assert result == 0


def test_agent_inspect_returns_human_readable():
    result, output = _inspect_agent(_missing_agent_registry(), as_json=False)

    assert "Agent:" in output
    assert "test-agent" in output
    assert "Runtime:" in output
    assert "Skills:" in output
    assert result == 0


def test_agent_inspect_with_running_agent():
    mock_agent = MagicMock()
    mock_agent.display_name = "Test Agent"

    mock_hb = MagicMock()
    mock_hb.status = "running"
    mock_hb.pid = 12345
    mock_hb.host = "localhost"
    mock_hb.port = 8080
    mock_hb.active_run_id = "run-123"
    mock_hb.started_at = "2026-03-06T00:00:00"
    mock_hb.last_heartbeat_at = "2026-03-06T01:00:00"

    mock_registry = MagicMock()
    mock_registry.get_agent.return_value = mock_agent
    mock_registry.get_heartbeat.return_value = mock_hb
    mock_registry.is_agent_stale.return_value = False

    _, json_output = _inspect_agent(mock_registry, as_json=True)
    data = json.loads(json_output)
    assert data["status"] == "running"
    assert data["health"]["flags"] == ["healthy"]


def test_agent_inspect_reflects_runtime_tools():
    _, json_output = _inspect_agent(_missing_agent_registry(), as_json=True)
    data = json.loads(json_output)
    assert "tools" in data
    assert "catalog_summary" in data["tools"]
    # Runtime-backed counts may be nonzero; missing runtime still falls back to 0.
    assert "total" in data["tools"]["catalog_summary"]
    assert isinstance(data["tools"]["catalog_summary"]["total"], int)


def test_agent_inspect_tools_have_category_breakdown():
    _, json_output = _inspect_agent(_missing_agent_registry(), as_json=True)
    data = json.loads(json_output)
    assert "by_category" in data["tools"]["catalog_summary"]
    assert isinstance(data["tools"]["catalog_summary"]["by_category"], dict)


def _write_ollama_project_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "project" / "openminion.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "agents": {"worker": {"provider": "ollama"}},
                "default_agent": "worker",
                "providers": {
                    "ollama": {
                        "model": "qwen3:8b",
                        "base_url": "http://127.0.0.1:11434",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return config_path


def test_agent_inspect_reports_the_selected_config(monkeypatch, tmp_path: Path):
    from openminion.cli.commands.agent import control

    config_path = _write_ollama_project_config(tmp_path)
    monkeypatch.setattr(
        control, "AgentRegistryStore", lambda _path: _missing_agent_registry()
    )
    args = argparse.Namespace(
        config=str(config_path),
        agent_command="inspect",
        agent_id=None,
        json=True,
    )

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert control.run_agent_operator(args) == 0

    data = json.loads(buf.getvalue())
    assert data["agent_id"] == "worker"
    assert data["runtime"]["provider"] == "ollama"
    assert data["provider_diagnostics"]["model"] == "qwen3:8b"
    assert data["provider_diagnostics"]["last_error"] is None
    assert data["tools"]["catalog_summary"]["total"] > 0


def test_api_agent_inspect_reports_the_runtime_config(tmp_path: Path):
    from openminion.api.queries.agents import inspect_agent

    config_path = _write_ollama_project_config(tmp_path)

    data = inspect_agent(config_path=str(config_path), runtime=None, agent_id="worker")

    assert data["runtime"]["provider"] == "ollama"
    assert data["provider_diagnostics"]["model"] == "qwen3:8b"
    assert data["provider_diagnostics"]["last_error"] is None
    assert data["tools"]["catalog_summary"]["total"] > 0


def test_api_agent_inspect_reads_the_supplied_runtime(monkeypatch, tmp_path: Path):
    from openminion.api.queries.agents import inspect_agent
    from openminion.api.runtime import APIRuntime

    runtime = APIRuntime.from_config_path(str(_write_ollama_project_config(tmp_path)))
    try:
        tool_count = len(runtime.tools.provider_specs())
        from_config_path = MagicMock()
        monkeypatch.setattr(APIRuntime, "from_config_path", from_config_path)

        data = inspect_agent(config_path=None, runtime=runtime, agent_id="worker")

        from_config_path.assert_not_called()
        assert runtime._closed is False  # noqa: SLF001
    finally:
        runtime.close()

    assert tool_count > 0
    assert data["tools"]["catalog_summary"]["total"] == tool_count
    assert data["runtime"]["provider"] == "ollama"
    assert data["provider_diagnostics"]["model"] == "qwen3:8b"


def test_debug_module_probes_all_core_modules():
    from openminion.services.diagnostics.debug import get_debug_registry
    from openminion.cli.commands.debug import _register_core_providers

    registry = get_debug_registry()
    _register_core_providers(registry)

    core_modules = [
        "openminion-session",
        "openminion-context",
        "openminion-memory",
        "context.compress",
        "openminion-retrieve",
    ]

    for module_name in core_modules:
        provider = registry.get_module(module_name)
        assert provider is not None, f"Module {module_name} should be registered"


def test_debug_module_returns_structured_payload():
    from openminion.services.diagnostics.debug import get_debug_registry
    from openminion.cli.commands.debug import _register_core_providers

    registry = get_debug_registry()
    _register_core_providers(registry)

    provider = registry.get_module("openminion-session")
    assert provider is not None

    debug_output = provider.get_debug()
    assert hasattr(debug_output, "module")
    assert hasattr(debug_output, "status")
    assert hasattr(debug_output, "mode")
    assert hasattr(debug_output, "wiring_source")
