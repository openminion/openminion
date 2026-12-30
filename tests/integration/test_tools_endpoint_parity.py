from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from openminion.api.config import resolve_api_runtime
from openminion.api.routes.contracts import APIRouteContext
from openminion.api.routes.tools import handle_request as tools_handle_request
from openminion.api.runtime import APIRuntime
from openminion.api.server import dispatch_request
from openminion.base.config import OpenMinionConfig, save_config
from openminion.cli.config import resolve_cli_tool_provider_specs_and_dispatch_map
from openminion.modules.tool.exposure import get_visible_tool_specs_and_dispatch_map
from tests._csc_fixtures import _csc_install_default_agent


def _write_echo_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.json"
    config = OpenMinionConfig()
    _csc_install_default_agent(config)  # type: ignore[attr-defined]
    config.runtime.log_level = "ERROR"
    _csc_install_default_agent(config, provider="echo")
    config.storage.path = str(tmp_path / "state" / "api.db")
    save_config(config, str(config_path))
    return config_path


def _tools_route_names(runtime: APIRuntime, config_path: Path) -> list[str]:
    ctx = APIRouteContext(
        config_path=str(config_path),
        runtime=runtime,
        runtime_bootstrap_error=None,
        request_headers=None,
        request_id="mfrc-05-test",
    )
    result = tools_handle_request(
        ctx,
        method_name="GET",
        path="/v1/tools",
        body=None,
        query=None,
    )
    assert result is not None, "/v1/tools must produce a response"
    assert result.status == 200
    assert result.payload.get("ok")
    return sorted(item["name"] for item in result.payload.get("tools", []))


def test_v1_tools_route_and_runtime_report_agree(tmp_path: Path) -> None:
    config_path = _write_echo_config(tmp_path)
    runtime = APIRuntime.from_config_path(str(config_path))
    try:
        assert _tools_route_names(runtime, config_path) == sorted(
            item["name"] for item in runtime.tool_inventory_report()
        )
    finally:
        runtime.close()


def test_cli_inproc_fallback_matches_v1_tools(tmp_path: Path) -> None:
    config_path = _write_echo_config(tmp_path)
    runtime = APIRuntime.from_config_path(str(config_path))
    try:
        specs, _dispatch = resolve_cli_tool_provider_specs_and_dispatch_map(
            runtime.tools
        )
        cli_names = sorted(spec.name for spec in specs)
        assert cli_names == _tools_route_names(runtime, config_path)
    finally:
        runtime.close()


def test_canonical_function_is_shared_owner(tmp_path: Path) -> None:
    config_path = _write_echo_config(tmp_path)
    runtime = APIRuntime.from_config_path(str(config_path))
    try:
        canonical_specs, _ = get_visible_tool_specs_and_dispatch_map(runtime.tools)
        canonical_names = sorted(spec.name for spec in canonical_specs)
        cli_specs, _ = resolve_cli_tool_provider_specs_and_dispatch_map(runtime.tools)
        cli_names = sorted(spec.name for spec in cli_specs)
        report_names = sorted(item["name"] for item in runtime.tool_inventory_report())
        assert canonical_names == cli_names
        assert canonical_names == report_names
    finally:
        runtime.close()


def test_tool_catalog_is_non_empty_under_module_mode(tmp_path: Path) -> None:
    config_path = _write_echo_config(tmp_path)
    runtime = APIRuntime.from_config_path(str(config_path))
    try:
        assert len(runtime.tool_inventory_report()) > 0
    finally:
        runtime.close()


def test_resolve_api_runtime_helper_unused() -> None:
    assert callable(resolve_api_runtime)


@pytest.mark.parametrize("confirm", [False, True])
def test_registered_exec_api_requires_confirmation(tmp_path, confirm):
    config_path = _write_echo_config(tmp_path)
    runtime = APIRuntime.from_config_path(str(config_path))
    handler = Mock(return_value={"status": "ok"})
    try:
        assert "cmd.run" not in {row["name"] for row in runtime.tool_inventory_report()}
        spec = runtime.tools.get("exec.run")
        assert spec.dangerous is True
        spec.handler = handler
        status, payload = dispatch_request(
            "POST",
            "/v1/tools/exec.run/run",
            str(config_path),
            body={
                "arguments": {"command": "python3.11 -c 'print(1)'"},
                "confirm": confirm,
            },
            runtime=runtime,
        )
        assert int(status) == (200 if confirm else 400)
        assert payload["ok"] is confirm
        if confirm:
            handler.assert_called_once()
            arguments, context = handler.call_args.args
            assert arguments["command"] == "python3.11 -c 'print(1)'"
            assert context.confirm is True
        else:
            handler.assert_not_called()
            assert payload["tool"]["data"]["error_code"] == "CONFIRM_REQUIRED"
    finally:
        runtime.close()
