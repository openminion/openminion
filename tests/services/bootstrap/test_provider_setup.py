from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest

from openminion.base.config import (
    AgentProfileConfig,
    OpenMinionConfig,
    RunProfileOverrides,
    load_config,
)
from openminion.base.config.runtime.profile import build_runtime_config
from openminion.modules.llm.setup_catalog import get_setup_preset, list_setup_presets
from openminion.services.bootstrap.provider_setup import (
    ProviderSetupConnectionConflict,
    ProviderSetupError,
    ProviderSetupMissingCredential,
    ProviderSetupRequest,
    atomic_save_setup_config,
    build_provider_setup,
    redacted_config_payload,
    resolve_setup_credential,
    save_provider_setup,
)


def test_env_first_credentials_store_reference_not_secret(tmp_path: Path) -> None:
    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="openai",
            agent_id="ops",
            model="gpt-4.1-mini",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"OPENAI_API_KEY": "sk-live"},
        )
    )

    payload = result.config.to_dict()
    assert payload["providers"]["openai"]["api_key_env"] == "OPENAI_API_KEY"
    assert payload["providers"]["openai"]["api_key"] == ""
    assert result.preview.credential == "environment variable OPENAI_API_KEY"


def test_setup_reports_malformed_existing_json_without_changing_it(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    malformed = '{"agents": '
    config_path.write_text(malformed, encoding="utf-8")

    with pytest.raises(ProviderSetupError, match="not valid JSON") as error:
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="ollama",
                agent_id="local",
                config_path=str(config_path),
                data_root=tmp_path / "data",
                env={},
            )
        )

    assert str(config_path) in str(error.value)
    assert "Fix the file and rerun setup" in str(error.value)
    assert config_path.read_text(encoding="utf-8") == malformed


def test_cortensor_portal_setup_uses_openai_runtime_and_slow_timeout(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "openai-main": AgentProfileConfig(name="openai-main", provider="openai")
    }
    existing.default_agent = "openai-main"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="cortensor-portal",
            agent_id="portal",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"CORTENSOR_API_KEY": "fixture-key"},
        ),
        existing_config=existing,
    )

    portal = build_runtime_config(result.config, agent_id="portal")
    assert portal.agents["portal"].provider == "openai"
    assert portal.providers.openai.base_url == "https://api.cortensor.app/v1"
    assert portal.providers.openai.model == "oss-20b"
    assert portal.providers.openai.timeout_seconds == 480
    assert portal.providers.openai.provider_identity["service_vendor"] == "cortensor"
    assert result.config.providers.openai.base_url == "https://api.openai.com/v1"


def test_cortensor_portal_runtime_preserves_larger_configured_timeout() -> None:
    config = OpenMinionConfig()
    config.agents = {
        "portal": AgentProfileConfig(
            name="portal",
            provider="openai",
            provider_config_overrides={"timeout_seconds": 720},
        )
    }
    config.default_agent = "portal"

    runtime = build_runtime_config(config, agent_id="portal")

    assert runtime.providers.openai.timeout_seconds == 720


def test_env_first_setup_clears_stale_stored_provider_secret(tmp_path: Path) -> None:
    existing = OpenMinionConfig()
    existing.agents = {"ops": AgentProfileConfig(name="ops", provider="openai")}
    existing.default_agent = "ops"
    existing.providers.openai.api_key = "old-stored-secret"
    existing.providers.openai.api_key_env = "OLD_OPENAI_KEY"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="openai",
            agent_id="ops",
            model="gpt-4.1-mini",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"OPENAI_API_KEY": "sk-live"},
        ),
        existing_config=existing,
    )

    payload = result.config.to_dict()
    assert payload["providers"]["openai"]["api_key"] == ""
    assert payload["providers"]["openai"]["api_key_env"] == "OPENAI_API_KEY"


def test_setup_replaces_stale_selected_agent_provider_overrides(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "ops": AgentProfileConfig(
            name="ops",
            provider="openai",
            provider_config_overrides={
                "api_key": "old-agent-secret",
                "api_key_env": "OLD_AGENT_KEY",
                "base_url": "https://old.example.invalid/v1",
                "model": "old-model",
                "temperature": 0.4,
            },
        )
    }
    existing.default_agent = "ops"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="openai",
            agent_id="ops",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"OPENAI_API_KEY": "sk-live"},
        ),
        existing_config=existing,
    )

    agent_payload = result.config.to_dict()["agents"]["ops"]
    assert agent_payload["provider_config_overrides"] == {"temperature": 0.4}
    runtime_config = build_runtime_config(result.config, agent_id="ops")
    assert runtime_config.providers.openai.model == "gpt-4.1-mini"
    assert runtime_config.providers.openai.base_url == "https://api.openai.com/v1"
    assert runtime_config.providers.openai.api_key == ""
    assert runtime_config.providers.openai.api_key_env == "OPENAI_API_KEY"


def test_empty_model_uses_recommended_provenance(tmp_path: Path) -> None:
    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="openai",
            agent_id="ops",
            model="",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"OPENAI_API_KEY": "sk-live"},
        )
    )

    assert result.model_choice.selected_model == "gpt-4.1-mini"
    assert result.model_choice.source == "recommended"
    assert result.preview.model_source == "recommended"


def test_setup_makes_selected_agent_runnable_without_overwriting_channel(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "new": AgentProfileConfig(name="new", provider="echo"),
        "custom": AgentProfileConfig(
            name="custom",
            provider="echo",
            default_channel="webhook",
        ),
    }

    new_result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="ollama",
            agent_id="new",
            config_path=str(tmp_path / "agents.json"),
            data_root=tmp_path,
            env={},
        ),
        existing_config=existing,
    )
    custom_result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="ollama",
            agent_id="custom",
            config_path=str(tmp_path / "agents.json"),
            data_root=tmp_path,
            env={},
        ),
        existing_config=existing,
    )

    assert new_result.config.agents["new"].default_channel == "console"
    assert custom_result.config.agents["custom"].default_channel == "webhook"


def test_explicit_existing_config_preserves_configured_model_provenance(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig()
    existing.storage.path = str(tmp_path / "existing.db")
    existing.providers.openai.model = "configured-model"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="openai",
            agent_id="ops",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"OPENAI_API_KEY": "sk-live"},
        ),
        existing_config=existing,
    )

    assert result.model_choice.selected_model == "configured-model"
    assert result.model_choice.source == "configured"
    assert result.config.storage.path == str(tmp_path / "existing.db")


def test_different_openai_compatible_service_does_not_reuse_global_model(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig()
    existing.providers.openai.model = "gpt-4.1-mini"
    existing.providers.openai.base_url = "https://api.openai.com/v1"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="minimax-agent",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"MINIMAX_API_KEY": "sk-mini"},
        ),
        existing_config=existing,
    )

    assert result.model_choice.selected_model == "MiniMax-M3.1-Flash"
    assert result.model_choice.source == "recommended"


def test_existing_agent_reuses_model_for_same_service(tmp_path: Path) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "minimax-agent": AgentProfileConfig(
            name="minimax-agent",
            provider="openai",
            provider_config_overrides={
                "model": "MiniMax-M2.7",
                "base_url": "https://api.minimax.io/v1",
                "provider_identity": {
                    "transport_adapter": "openai_chat",
                    "wire_protocol_family": "openai_chat_completions",
                    "service_vendor": "minimax",
                    "model_family": "minimax",
                },
            },
        )
    }

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="minimax-agent",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"MINIMAX_API_KEY": "sk-mini"},
        ),
        existing_config=existing,
    )

    assert result.model_choice.selected_model == "MiniMax-M2.7"
    assert result.model_choice.source == "configured"


def test_dedicated_adapter_reuses_model_with_custom_endpoint(tmp_path: Path) -> None:
    existing = OpenMinionConfig()
    existing.providers.ollama.model = "local-custom-model"
    existing.providers.ollama.base_url = "http://model-host.internal:11434"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="ollama",
            agent_id="local-agent",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={},
        ),
        existing_config=existing,
    )

    assert result.model_choice.selected_model == "local-custom-model"
    assert result.model_choice.source == "configured"


def test_custom_endpoint_requires_explicit_model(tmp_path: Path) -> None:
    with pytest.raises(ProviderSetupError, match="requires an explicit model id"):
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="custom-openai-compatible",
                agent_id="custom-agent",
                base_url="https://models.example.invalid/v1",
                config_path=str(tmp_path / ".openminion" / "agents.json"),
                home_root=tmp_path,
                data_root=tmp_path / ".openminion",
                env={"OPENAI_COMPATIBLE_API_KEY": "sk-custom"},
            )
        )


def test_local_credential_requires_explicit_storage_consent() -> None:
    preset = get_setup_preset("openai")

    with pytest.raises(ProviderSetupError):
        resolve_setup_credential(
            preset=preset,
            env={},
            stored_api_key="sk-local",
            allow_local_api_key=False,
        )


def test_explicit_empty_env_does_not_read_process_environment() -> None:
    preset = get_setup_preset("openai")

    with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-process"}):
        with pytest.raises(ProviderSetupError, match="Missing credential"):
            resolve_setup_credential(preset=preset, env={})


def test_redacted_payload_hides_local_credentials(tmp_path: Path) -> None:
    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="anthropic",
            agent_id="ops",
            model="claude-sonnet-5",
            stored_api_key="anthropic-local",
            allow_local_api_key=True,
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={},
        )
    )

    redacted = redacted_config_payload(result.config)
    assert redacted["providers"]["anthropic"]["api_key"] == "<redacted>"
    assert "anthropic-local" not in json.dumps(redacted)


def test_shared_adapter_setup_uses_selected_agent_overrides(tmp_path: Path) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "openai-main": AgentProfileConfig(name="openai-main", provider="openai")
    }
    existing.default_agent = "openai-main"
    existing.providers.openai.model = "gpt-4.1-mini"
    existing.providers.openai.base_url = "https://api.openai.com/v1"
    existing.providers.openai.api_key_env = "OPENAI_API_KEY"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="minimax-m2-7",
            model="MiniMax-M2.7",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"MINIMAX_API_KEY": "sk-mini"},
        ),
        existing_config=existing,
    )

    payload = result.config.to_dict()
    assert payload["providers"]["openai"]["api_key_env"] == "OPENAI_API_KEY"
    assert payload["providers"]["openai"]["base_url"] == "https://api.openai.com/v1"
    overrides = payload["agents"]["minimax-m2-7"]["provider_config_overrides"]
    assert overrides["api_key_env"] == "MINIMAX_API_KEY"
    assert overrides["base_url"] == "https://api.minimax.io/v1"
    assert overrides["model"] == "MiniMax-M2.7"
    assert overrides["api_key"] == ""
    assert overrides["provider_identity"] == {
        "transport_adapter": "openai_chat",
        "wire_protocol_family": "openai_chat_completions",
        "service_vendor": "minimax",
        "model_family": "minimax",
    }


@pytest.mark.parametrize(
    ("preset_id", "model", "credential_env", "base_url"),
    [
        ("minimax", "MiniMax-M2.7", "MINIMAX_API_KEY", "https://api.minimax.io/v1"),
        ("kimi", "kimi-k2.6", "MOONSHOT_API_KEY", "https://api.moonshot.ai/v1"),
        ("zai", "glm-5.2", "ZAI_API_KEY", "https://api.z.ai/api/paas/v4/"),
        (
            "zai-coding",
            "glm-5.2",
            "ZAI_API_KEY",
            "https://api.z.ai/api/coding/paas/v4",
        ),
        (
            "deepseek",
            "deepseek-v4-flash",
            "DEEPSEEK_API_KEY",
            "https://api.deepseek.com",
        ),
        (
            "qwen-dashscope",
            "qwen3.7-plus",
            "DASHSCOPE_API_KEY",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        (
            "gemini",
            "gemini-3.6-flash",
            "GEMINI_API_KEY",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        ("xai", "grok-4.5", "XAI_API_KEY", "https://api.x.ai/v1"),
        (
            "mistral",
            "mistral-large-latest",
            "MISTRAL_API_KEY",
            "https://api.mistral.ai/v1",
        ),
        (
            "together",
            "MiniMaxAI/MiniMax-M2.7",
            "TOGETHER_API_KEY",
            "https://api.together.ai/v1",
        ),
    ],
)
def test_frontier_shared_adapter_presets_use_selected_agent_overrides(
    tmp_path: Path,
    preset_id: str,
    model: str,
    credential_env: str,
    base_url: str,
) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "openai-main": AgentProfileConfig(name="openai-main", provider="openai")
    }
    existing.default_agent = "openai-main"
    existing.providers.openai.model = "gpt-4.1-mini"
    existing.providers.openai.base_url = "https://api.openai.com/v1"
    existing.providers.openai.api_key_env = "OPENAI_API_KEY"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id=preset_id,
            agent_id=f"{preset_id}-agent",
            model=model,
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={credential_env: "sk-provider"},
        ),
        existing_config=existing,
    )

    payload = result.config.to_dict()
    assert payload["providers"]["openai"]["api_key_env"] == "OPENAI_API_KEY"
    assert payload["providers"]["openai"]["base_url"] == "https://api.openai.com/v1"
    overrides = payload["agents"][f"{preset_id}-agent"]["provider_config_overrides"]
    assert overrides["api_key_env"] == credential_env
    assert overrides["base_url"] == base_url
    assert overrides["model"] == model
    assert overrides["api_key"] == ""
    assert overrides["provider_identity"]["transport_adapter"] == "openai_chat"
    assert overrides["provider_identity"]["wire_protocol_family"] == (
        "openai_chat_completions"
    )
    assert overrides["provider_identity"]["service_vendor"] != "openai"


def test_all_setup_presets_coexist_and_round_trip_runtime_profiles(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / ".openminion" / "agents.json"
    config: OpenMinionConfig | None = None
    latest_result = None
    expected: dict[str, tuple[str, str, str, str]] = {}

    for preset in list_setup_presets():
        base_url = preset.default_base_url
        if preset.requires_base_url:
            base_url = f"https://{preset.preset_id}.example.invalid/v1"
        env = {preset.credential_env: "fixture-key"} if preset.credential_env else {}
        latest_result = build_provider_setup(
            ProviderSetupRequest(
                preset_id=preset.preset_id,
                agent_id=preset.preset_id,
                model=preset.recommended_models[0],
                base_url=base_url,
                config_path=str(config_path),
                home_root=tmp_path,
                data_root=tmp_path / ".openminion",
                env=env,
            ),
            existing_config=config,
        )
        config = latest_result.config
        expected[preset.preset_id] = (
            preset.runtime_adapter,
            preset.recommended_models[0],
            base_url,
            preset.credential_env,
        )

    assert latest_result is not None
    saved_path = save_provider_setup(latest_result)
    saved_text = saved_path.read_text(encoding="utf-8")
    assert "fixture-key" not in saved_text
    reloaded = OpenMinionConfig.from_dict(json.loads(saved_text))

    for agent_id, (adapter, model, base_url, credential_env) in expected.items():
        effective = build_runtime_config(reloaded, agent_id=agent_id)
        profile = effective.agents[agent_id]
        provider = getattr(effective.providers, profile.provider)
        assert profile.provider == adapter, agent_id
        assert provider.model == model, agent_id
        assert provider.base_url == base_url, agent_id
        if credential_env:
            assert provider.api_key_env == credential_env, agent_id


def test_provider_setup_preserves_existing_mcp_secrets_and_unrelated_config(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / ".openminion" / "agents.json"
    existing = OpenMinionConfig.from_dict(
        {
            "runtime": {
                "mcp_servers": [
                    {
                        "name": "private",
                        "transport": "streamable_http",
                        "url": "https://mcp.example/messages",
                        "authorization": {
                            "mode": "bearer",
                            "bearer_token": "mcp-bearer-secret",
                        },
                    }
                ]
            },
            "storage": {"path": str(tmp_path / "existing.db")},
            "custom_module": {"enabled": True},
            "agents": {"existing": {"provider": "echo"}},
            "default_agent": "existing",
        }
    )
    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="ollama",
            agent_id="local",
            config_path=str(config_path),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={},
        ),
        existing_config=existing,
    )

    saved_path = save_provider_setup(result)
    saved_text = saved_path.read_text(encoding="utf-8")
    reloaded = load_config(str(saved_path))

    assert "mcp-bearer-secret" in saved_text
    assert reloaded.runtime.mcp_servers[0].authorization.bearer_token == (
        "mcp-bearer-secret"
    )
    assert reloaded.storage.path == str(tmp_path / "existing.db")
    assert reloaded.module_configs["custom_module"] == {"enabled": True}


def test_shared_adapter_setup_replaces_stale_selected_agent_overrides(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "openai-main": AgentProfileConfig(name="openai-main", provider="openai"),
        "minimax-m2-7": AgentProfileConfig(
            name="minimax-m2-7",
            provider="openai",
            provider_config_overrides={
                "api_key": "old-minimax-secret",
                "api_key_env": "OLD_MINIMAX_KEY",
                "base_url": "https://old-minimax.example.invalid/v1",
                "model": "old-minimax-model",
                "temperature": 0.1,
            },
        ),
    }
    existing.default_agent = "openai-main"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="minimax-m2-7",
            model="MiniMax-M2.7",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"MINIMAX_API_KEY": "sk-mini"},
        ),
        existing_config=existing,
    )

    overrides = result.config.to_dict()["agents"]["minimax-m2-7"][
        "provider_config_overrides"
    ]
    assert overrides == {
        "api_key": "",
        "api_key_env": "MINIMAX_API_KEY",
        "base_url": "https://api.minimax.io/v1",
        "model": "MiniMax-M2.7",
        "provider_identity": {
            "transport_adapter": "openai_chat",
            "wire_protocol_family": "openai_chat_completions",
            "service_vendor": "minimax",
            "model_family": "minimax",
        },
        "temperature": 0.1,
    }


def test_minimax_and_openrouter_keep_separate_credential_references(
    tmp_path: Path,
) -> None:
    shared_fixture_value = "same-fixture-value-not-for-network-use"
    config_path = str(tmp_path / ".openminion" / "agents.json")
    openrouter = build_provider_setup(
        ProviderSetupRequest(
            preset_id="openrouter",
            agent_id="openrouter-agent",
            model="openai/gpt-4.1-mini",
            config_path=config_path,
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"OPENROUTER_API_KEY": shared_fixture_value},
        )
    )
    minimax = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="minimax-agent",
            model="MiniMax-M2.7",
            config_path=config_path,
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"MINIMAX_API_KEY": shared_fixture_value},
        ),
        existing_config=openrouter.config,
    )

    payload = minimax.config.to_dict()
    assert payload["providers"]["openrouter"]["api_key_env"] == ("OPENROUTER_API_KEY")
    assert payload["providers"]["openai"]["api_key_env"] == "MINIMAX_API_KEY"
    assert payload["providers"]["openai"]["base_url"] == ("https://api.minimax.io/v1")
    assert shared_fixture_value not in json.dumps(payload)


def test_add_model_preserves_legacy_default_and_adds_configured_choice(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig(
        agents={
            "minimax-agent": AgentProfileConfig(
                name="minimax-agent",
                provider="openai",
            )
        },
        default_agent="minimax-agent",
    )
    existing.providers.openai.model = "MiniMax-M2.7"
    existing.providers.openai.base_url = "https://api.minimax.io/v1"
    existing.providers.openai.api_key_env = "MINIMAX_API_KEY"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="minimax-agent",
            model="MiniMax-M2.7-highspeed",
            add_model=True,
            config_path=str(tmp_path / "config.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"MINIMAX_API_KEY": "fixture-key"},
        ),
        existing_config=existing,
    )
    profile = result.config.agents["minimax-agent"]

    assert profile.model_connections["minimax"]["default"] is True
    assert profile.model_connections["minimax"]["models"] == [
        "MiniMax-M2.7",
        "MiniMax-M2.7-highspeed",
    ]
    runtime_config = build_runtime_config(
        result.config,
        agent_id="minimax-agent",
        overrides=RunProfileOverrides(
            provider="minimax",
            model="MiniMax-M2.7-highspeed",
        ),
    )
    assert runtime_config.providers.openai.model == "MiniMax-M2.7-highspeed"


def test_add_model_accepts_equivalent_existing_connection(tmp_path: Path) -> None:
    existing = OpenMinionConfig(
        agents={
            "agent": AgentProfileConfig(
                name="agent",
                provider="anthropic",
                model_connections={
                    "minimax": {
                        "provider": "openai",
                        "display_name": "MiniMax",
                        "models": ["MiniMax-M2.7"],
                        "provider_config_overrides": {
                            "base_url": "https://api.minimax.io/v1",
                            "api_key_env": "MINIMAX_API_KEY",
                            "provider_identity": {
                                "service_vendor": "minimax",
                                "transport_adapter": "openai_chat",
                            },
                        },
                    }
                },
            )
        },
        default_agent="agent",
    )

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="minimax",
            agent_id="agent",
            model="MiniMax-M2.7-highspeed",
            add_model=True,
            connection_id="minimax",
            config_path=str(tmp_path / "config.json"),
            home_root=tmp_path,
            data_root=tmp_path / "data",
            env={"MINIMAX_API_KEY": "fixture-key"},
        ),
        existing_config=existing,
    )

    assert result.preview.connection_id == "minimax"
    assert result.config.agents["agent"].model_connections["minimax"]["models"] == [
        "MiniMax-M2.7",
        "MiniMax-M2.7-highspeed",
    ]


def test_add_model_rejects_non_equivalent_connection_collision(tmp_path: Path) -> None:
    existing = OpenMinionConfig(
        agents={
            "agent": AgentProfileConfig(
                name="agent",
                provider="anthropic",
                model_connections={
                    "minimax": {
                        "provider": "openai",
                        "display_name": "Other endpoint",
                        "models": ["other-model"],
                        "provider_config_overrides": {
                            "base_url": "https://other.example/v1",
                        },
                    }
                },
            )
        },
        default_agent="agent",
    )

    with pytest.raises(ProviderSetupConnectionConflict, match="different settings"):
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="minimax",
                agent_id="agent",
                model="MiniMax-M2.7",
                add_model=True,
                connection_id="minimax",
                config_path=str(tmp_path / "config.json"),
                home_root=tmp_path,
                data_root=tmp_path / "data",
                env={"MINIMAX_API_KEY": "fixture-key"},
            ),
            existing_config=existing,
        )

    assert existing.agents["agent"].model_connections["minimax"]["models"] == [
        "other-model"
    ]


def test_add_model_rejects_collision_with_materialized_legacy_route(
    tmp_path: Path,
) -> None:
    existing = OpenMinionConfig(
        agents={
            "agent": AgentProfileConfig(
                name="agent",
                provider="anthropic",
                provider_config_overrides={"model": "claude-sonnet-5"},
            )
        },
        default_agent="agent",
    )

    with pytest.raises(ProviderSetupConnectionConflict, match="different settings"):
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="ollama",
                agent_id="agent",
                model="llama3.1",
                add_model=True,
                connection_id="anthropic",
                config_path=str(tmp_path / "config.json"),
                home_root=tmp_path,
                data_root=tmp_path / "data",
            ),
            existing_config=existing,
        )

    assert existing.agents["agent"].model_connections == {}


def test_claude_alias_counts_as_shared_anthropic_adapter(tmp_path: Path) -> None:
    existing = OpenMinionConfig()
    existing.agents = {
        "legacy-claude": AgentProfileConfig(name="legacy-claude", provider="claude")
    }
    existing.default_agent = "legacy-claude"
    existing.providers.anthropic.model = "legacy-claude-model"

    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="anthropic",
            agent_id="anthropic-new",
            model="claude-sonnet-5",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"ANTHROPIC_API_KEY": "sk-anthropic"},
        ),
        existing_config=existing,
    )

    payload = result.config.to_dict()
    assert result.preview.shared_adapter_isolated is True
    assert payload["providers"]["anthropic"]["model"] == "legacy-claude-model"
    assert (
        payload["agents"]["anthropic-new"]["provider_config_overrides"]["model"]
        == "claude-sonnet-5"
    )


def test_setup_rejects_incomplete_base_url(tmp_path: Path) -> None:
    with pytest.raises(ProviderSetupError, match="hostname"):
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="custom-openai-compatible",
                agent_id="ops",
                model="model",
                base_url="https://",
                config_path=str(tmp_path / ".openminion" / "agents.json"),
                home_root=tmp_path,
                data_root=tmp_path / ".openminion",
                env={"OPENAI_COMPATIBLE_API_KEY": "sk-custom"},
            )
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode contract")
def test_atomic_setup_save_uses_owner_only_permissions(tmp_path: Path) -> None:
    config = OpenMinionConfig()
    config.agents = {"ops": AgentProfileConfig(name="ops", provider="echo")}
    config.default_agent = "ops"
    path = tmp_path / ".openminion" / "agents.json"

    saved = atomic_save_setup_config(config, path)

    assert saved == path.resolve(strict=False)
    assert (path.parent.stat().st_mode & 0o777) == 0o700
    assert (path.stat().st_mode & 0o777) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode contract")
def test_atomic_setup_save_preserves_existing_explicit_directory_mode(
    tmp_path: Path,
) -> None:
    config = OpenMinionConfig()
    config.agents = {"ops": AgentProfileConfig(name="ops", provider="echo")}
    config.default_agent = "ops"
    config_dir = tmp_path / "operator-selected-config-dir"
    config_dir.mkdir()
    os.chmod(config_dir, 0o755)
    path = config_dir / "agents.json"

    atomic_save_setup_config(config, path)

    assert (config_dir.stat().st_mode & 0o777) == 0o755
    assert (path.stat().st_mode & 0o777) == 0o600


def test_atomic_setup_save_preserves_original_on_validation_failure(
    tmp_path: Path,
) -> None:
    config = OpenMinionConfig()
    config.agents = {"ops": AgentProfileConfig(name="ops", provider="echo")}
    config.default_agent = "ops"
    path = tmp_path / ".openminion" / "agents.json"
    atomic_save_setup_config(config, path)
    before = path.read_text(encoding="utf-8")

    with mock.patch(
        "openminion.services.bootstrap.provider_setup._parse_config_file",
        side_effect=RuntimeError("parse failed"),
    ):
        with pytest.raises(RuntimeError):
            atomic_save_setup_config(config, path)

    assert path.read_text(encoding="utf-8") == before


def test_atomic_setup_save_preserves_original_on_final_mode_failure(
    tmp_path: Path,
) -> None:
    config = OpenMinionConfig()
    config.agents = {"ops": AgentProfileConfig(name="ops", provider="echo")}
    config.default_agent = "ops"
    path = tmp_path / ".openminion" / "agents.json"
    atomic_save_setup_config(config, path)
    before = path.read_text(encoding="utf-8")
    config.runtime.demo_mode = True

    with mock.patch(
        "openminion.services.bootstrap.provider_setup._apply_final_mode",
        side_effect=ProviderSetupError("mode failed"),
    ):
        with pytest.raises(ProviderSetupError):
            atomic_save_setup_config(config, path)

    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("mode", ["native", "separate"])
def test_setup_image_policy_preserves_route_and_serializes(tmp_path, mode):
    request = ProviderSetupRequest(
        preset_id="openai",
        agent_id="vision",
        model="vision-model",
        config_path=str(tmp_path / "agents.json"),
        home_root=tmp_path,
        data_root=tmp_path / "data",
        env={"OPENAI_API_KEY": "fixture-key"},
        supports_images=True,
        image_mode=mode,
        image_reader_connection="openai" if mode == "separate" else "",
        image_reader_model="vision-model" if mode == "separate" else "",
    )
    result = build_provider_setup(request)
    restored = OpenMinionConfig.from_dict(result.config.to_dict())
    profile = restored.agents["vision"]
    assert profile.image_input.mode == mode
    assert profile.model_connections["openai"]["image_input"] == {
        "vision-model": "supported"
    }
    runtime = build_runtime_config(restored, agent_id="vision")
    assert runtime.providers.openai.model == "vision-model"
    assert runtime.providers.openai.enable_vision_input
    assert runtime.providers.openai.api_key == ""
    assert runtime.providers.openai.api_key_env == "OPENAI_API_KEY"


def test_native_setup_rejects_ignored_reader_fields(tmp_path):
    with pytest.raises(ProviderSetupError, match="separate image mode"):
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="openai",
                agent_id="vision",
                model="vision-model",
                config_path=str(tmp_path / "agents.json"),
                image_mode="native",
                image_reader_model="other",
            )
        )


def test_cortensor_router_authless_setup_succeeds_without_writing_config(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / ".openminion" / "agents.json"
    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="cortensor-router",
            agent_id="router",
            config_path=str(config_path),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={},
        )
    )

    payload = result.config.to_dict()
    assert not config_path.exists()
    assert payload["providers"]["cortensor"]["api_key_env"] == "CORTENSOR_API_KEY"
    assert payload["providers"]["cortensor"]["api_key"] == ""
    assert payload["providers"]["cortensor"]["base_url"] == (
        "http://127.0.0.1:8080/api/v2/completions"
    )
    assert result.preview.credential == "not required"


def test_cortensor_router_authenticated_setup_uses_env_credential(
    tmp_path: Path,
) -> None:
    result = build_provider_setup(
        ProviderSetupRequest(
            preset_id="cortensor-router",
            agent_id="router",
            config_path=str(tmp_path / ".openminion" / "agents.json"),
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            env={"CORTENSOR_API_KEY": "router-key"},
        )
    )

    payload = result.config.to_dict()
    assert payload["providers"]["cortensor"]["api_key_env"] == "CORTENSOR_API_KEY"
    assert payload["providers"]["cortensor"]["api_key"] == ""
    assert result.preview.credential == "environment variable CORTENSOR_API_KEY"


def test_cortensor_portal_still_requires_credential_in_empty_env(
    tmp_path: Path,
) -> None:
    with pytest.raises(ProviderSetupMissingCredential):
        build_provider_setup(
            ProviderSetupRequest(
                preset_id="cortensor-portal",
                agent_id="portal",
                config_path=str(tmp_path / ".openminion" / "agents.json"),
                home_root=tmp_path,
                data_root=tmp_path / ".openminion",
                env={},
            )
        )
