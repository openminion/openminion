from __future__ import annotations

from pathlib import Path

from openminion import APIRuntime
from openminion.base.config import AgentProfileConfig, OpenMinionConfig, save_config
from openminion.services.brain.service import BrainBridgeService
from tests._csc_fixtures import _csc_install_default_agent


def _runtime_with_two_agents(tmp_path: Path) -> APIRuntime:
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    config.agents["second"] = AgentProfileConfig(
        name="second",
        provider="echo",
        default_channel="console",
    )
    config.runtime.log_level = "ERROR"
    config.storage.path = str(tmp_path / "state" / "api.db")
    root = tmp_path / "root"
    root.mkdir()
    config_path = root / "agents.json"
    save_config(config, str(config_path))
    return APIRuntime.from_config_path(
        str(config_path),
        home_root=root,
        data_root=root / ".openminion",
    )


def test_alternate_agent_service_shares_runtime_durable_audit_log(
    tmp_path: Path, monkeypatch
) -> None:
    runtime = _runtime_with_two_agents(tmp_path)
    try:
        audit_log = runtime.durable_audit_log
        assert audit_log is not None
        default_service = runtime.agent
        alternate_service = runtime.resolve_agent_service("second")

        assert isinstance(default_service, BrainBridgeService)
        assert isinstance(alternate_service, BrainBridgeService)
        assert default_service._audit_log is audit_log
        assert alternate_service._audit_log is audit_log
        assert runtime.resolve_agent_service("second") is alternate_service

        close_calls: list[int] = []
        original_close = audit_log.close

        def close_once() -> None:
            close_calls.append(1)
            original_close()

        monkeypatch.setattr(audit_log, "close", close_once)
        runtime.close()
        assert close_calls == [1]
    finally:
        runtime.close()
