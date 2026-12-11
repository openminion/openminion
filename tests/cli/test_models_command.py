# ruff: noqa: S101 - pytest assertions are the test contract
"""CLI models command: configured rows, list filters, show and compare."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openminion.base.config import AgentProfileConfig, OpenMinionConfig, save_config
from openminion.cli.main import main

pytestmark = pytest.mark.usefixtures("isolated_runtime_roots")


@pytest.fixture
def isolated_runtime_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))


def _write_config(tmp_path: Path, agents: dict[str, tuple[str, str]]) -> Path:
    config = OpenMinionConfig()
    config.agents = {
        agent_id: AgentProfileConfig(
            name=agent_id,
            provider=provider,
            provider_config_overrides={"model": model},
        )
        for agent_id, (provider, model) in agents.items()
    }
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    return config_path


@pytest.fixture
def model_config(tmp_path: Path) -> Path:
    return _write_config(
        tmp_path,
        {
            "hosted-fast": ("openai", "gpt-4.1-mini"),
            "local-llama": ("ollama", "llama3.1"),
        },
    )


def _run(config_path: Path, *args: str) -> int:
    return main(["--config", str(config_path), "models", *args])


def test_list_json_contains_configured_rows(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(model_config, "list", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openminion.models.v1"
    models = payload["models"]
    assert [model["profile_id"] for model in models] == [
        "local-llama",
        "hosted-fast",
    ]
    hosted = models[1]
    assert hosted == {
        "profile_id": "hosted-fast",
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "local": False,
        "context_window": 1_047_576,
        "max_output": 32_768,
        "tools": True,
        "vision": True,
        "json": True,
        "streaming": True,
        "prompt_caching": True,
        "input_cost": 0.0004,
        "output_cost": 0.0016,
        "cached_cost": 0.0001,
        "reasoning": False,
        "configured": True,
        "auth_ref": True,
    }
    local = models[0]
    assert local["local"] is True
    assert local["auth_ref"] is False
    assert local["vision"] is False
    assert local["context_window"] == 131_072


def test_list_filters_and_table(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(model_config, "list") == 0
    table = capsys.readouterr().out
    assert "hosted-fast" in table
    assert "local-llama" in table
    assert "PROFILE" in table

    assert _run(model_config, "list", "--local", "--json") == 0
    models = json.loads(capsys.readouterr().out)["models"]
    assert [model["profile_id"] for model in models] == ["local-llama"]


def test_local_filter_with_only_hosted_rows_returns_empty_results(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_config(tmp_path, {"hosted": ("openai", "gpt-4.1-mini")})

    assert _run(config_path, "list", "--local", "--json") == 0
    assert json.loads(capsys.readouterr().out)["models"] == []

    assert _run(config_path, "list", "--local") == 0
    table = capsys.readouterr().out
    assert "PROFILE" in table
    assert "AUTH_REF" in table


def test_provider_model_spelling_does_not_inherit_other_provider_metadata(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_config(tmp_path, {"local-copy": ("ollama", "gpt-4.1-mini")})

    assert _run(config_path, "list", "--json") == 0
    model = json.loads(capsys.readouterr().out)["models"][0]
    assert model["context_window"] is None
    assert model["input_cost"] is None
    assert model["vision"] is None
    assert model["tools"] is None


def test_unknown_model_vision_stays_unknown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_config(tmp_path, {"custom": ("openai", "mystery-model")})

    assert _run(config_path, "show", "custom", "--json") == 0
    assert json.loads(capsys.readouterr().out)["vision"] is None


def test_show_by_profile_pair_and_unique_model(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(model_config, "show", "hosted-fast", "--json") == 0
    assert json.loads(capsys.readouterr().out)["model"] == "gpt-4.1-mini"

    assert _run(model_config, "show", "openai:gpt-4.1-mini") == 0
    text = capsys.readouterr().out
    assert "profile_id: hosted-fast" in text
    assert "context_window: 1047576" in text

    assert _run(model_config, "show", "llama3.1", "--json") == 0
    assert json.loads(capsys.readouterr().out)["provider"] == "ollama"


def test_show_ambiguous_and_unknown_exit_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "first": ("openai", "gpt-4.1-mini"),
            "second": ("openrouter", "gpt-4.1-mini"),
        },
    )

    assert _run(config_path, "show", "gpt-4.1-mini") == 2
    err = capsys.readouterr().err
    assert "ambiguous" in err
    assert "first" in err
    assert "second" in err

    assert _run(config_path, "show", "missing-model") == 2
    assert "Unknown model" in capsys.readouterr().err


def test_compare_reports_context_tools_and_vision(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(model_config, "compare", "hosted-fast", "local-llama") == 0
    output = capsys.readouterr().out
    assert "b lacks vision" in output
    assert "a has 8x context" in output
    assert "local (Ollama)" in output


def test_compare_require_capabilities(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        _run(
            model_config, "compare", "hosted-fast", "local-llama", "--require", "tools"
        )
        == 0
    )
    capsys.readouterr()

    assert (
        _run(
            model_config,
            "compare",
            "hosted-fast",
            "local-llama",
            "--require",
            "tools,vision",
        )
        == 1
    )
    output = capsys.readouterr().out
    assert "b lacks vision" in output


def test_compare_json_shape(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        _run(
            model_config,
            "compare",
            "hosted-fast",
            "local-llama",
            "--require",
            "tools,vision",
            "--json",
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openminion.models.v1"
    assert payload["requirements_met"] is False
    assert payload["a"]["profile_id"] == "hosted-fast"
    assert payload["b"]["profile_id"] == "local-llama"


def test_unknown_metadata_renders_not_available(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_config(tmp_path, {"custom": ("openai", "mystery-model")})

    assert _run(config_path, "list") == 0
    table = capsys.readouterr().out
    assert "n/a" in table

    assert _run(config_path, "list", "--json") == 0
    model = json.loads(capsys.readouterr().out)["models"][0]
    assert model["context_window"] is None
    assert model["max_output"] is None
    assert model["input_cost"] is None
    assert model["vision"] is None


def test_unknown_requirement_rejected(
    model_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        _run(
            model_config, "compare", "hosted-fast", "local-llama", "--require", "audio"
        )
        == 2
    )
    assert "Unknown requirement" in capsys.readouterr().err


def test_named_connections_own_the_profile_route(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = OpenMinionConfig()
    config.agents = {
        "multi": AgentProfileConfig(
            name="multi",
            provider="openai",
            provider_config_overrides={"model": "gpt-4.1-mini"},
            model_connections={
                "hosted": {
                    "provider": "openai",
                    "models": ["gpt-4.1-mini"],
                    "provider_config_overrides": {},
                },
                "local": {
                    "provider": "ollama",
                    "models": ["llama3.1"],
                    "provider_config_overrides": {},
                },
            },
        )
    }
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))

    assert _run(config_path, "list", "--json") == 0
    models = json.loads(capsys.readouterr().out)["models"]
    assert [(model["provider"], model["model"]) for model in models] == [
        ("ollama", "llama3.1"),
        ("openai", "gpt-4.1-mini"),
    ]


def test_compare_unknown_capability_is_not_reported_as_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "known": ("openai", "gpt-4.1-mini"),
            "unknown": ("ollama", "mystery-model"),
        },
    )

    assert _run(config_path, "compare", "known", "unknown") == 0
    output = capsys.readouterr().out
    assert "unknown" in output
    assert "lacks" not in output
