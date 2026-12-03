from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from openminion.base.config import load_config as load_base_config
from openminion.base.config.manager import ConfigManager
from openminion.modules.llm.config import (
    from_base_config,
    load_config,
    resolve_provider_config,
)
from openminion.modules.llm.errors import LLMCtlError
from openminion.modules.llm.providers.adapters import OpenAIProvider
from openminion.modules.llm.schemas import LLMRequest
from openminion.services.bootstrap.config import bootstrap_config_manager


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _request() -> LLMRequest:
    return LLMRequest.model_validate(
        {
            "model": "gpt-4.1-mini",
            "messages": [{"role": "user", "content": "ping"}],
        }
    )


def _capture_request_headers(config: dict[str, Any]) -> list[tuple[str, str]]:
    captured: list[tuple[str, str]] = []

    def fake_urlopen(request, *args, **kwargs):
        captured.extend(request.header_items())
        return _FakeHTTPResponse(
            {
                "model": "gpt-4.1-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "pong"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )

    urllib_config = {**config, "http_connection_reuse_enabled": False}
    with patch(
        "openminion.modules.llm.providers.transport.http.urllib_request.urlopen",
        side_effect=fake_urlopen,
    ):
        OpenAIProvider().complete(_request(), urllib_config)

    return captured


def _header_map(items: list[tuple[str, str]]) -> dict[str, str]:
    return {name.lower(): value for name, value in items}


def _resolved_config(headers: dict[str, Any]) -> dict[str, Any]:
    config = load_config(
        {
            "version": 1,
            "llmctl": {"default_provider": "openai", "default_model": "gpt-4.1-mini"},
            "providers": {
                "openai": {
                    "api_key_env": "OPENAI_API_KEY",
                    "base_url": "https://api.openai.com/v1",
                    "headers": headers,
                }
            },
            "agents": {},
        }
    )
    return resolve_provider_config(config, "openai", env={"OPENAI_API_KEY": "test-key"})


def test_root_config_headers_reach_llmctl_provider_config(tmp_path: Path) -> None:
    root_config = tmp_path / "config.json"
    root_config.write_text(
        json.dumps(
            {
                "providers": {
                    "openai": {
                        "model": "gpt-4.1-mini",
                        "api_key_env": "OPENAI_API_KEY",
                        "headers": {"X-Custom-Marker": "root-marker"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    base_config = load_base_config(str(root_config))
    llmctl_config = from_base_config(
        base_config=base_config,
        home_root=tmp_path / "home",
        data_root=tmp_path / "data",
    )

    assert llmctl_config.providers["openai"].headers == {
        "X-Custom-Marker": "root-marker"
    }


def test_configured_header_reaches_transport() -> None:
    config = _resolved_config({"X-Custom-Marker": "abc123"})

    headers = _header_map(_capture_request_headers(config))

    assert headers["x-custom-marker"] == "abc123"
    assert headers["authorization"] == "Bearer test-key"


def test_adapter_owned_authorization_wins_over_configured_header() -> None:
    config = _resolved_config(
        {"authorization": "Bearer attacker", "X-Custom-Marker": "abc123"}
    )

    items = _capture_request_headers(config)
    headers = _header_map(items)

    assert headers["authorization"] == "Bearer test-key"
    assert [name.lower() for name, _ in items].count("authorization") == 1
    assert headers["x-custom-marker"] == "abc123"


def test_omitted_headers_leave_request_headers_unchanged() -> None:
    config = _resolved_config({})

    items = _capture_request_headers(config)
    headers = _header_map(items)

    assert headers["authorization"] == "Bearer test-key"
    assert headers["content-type"] == "application/json"
    assert "x-custom-marker" not in headers


def test_root_config_file_headers_reach_transport(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "providers": {
                    "openai": {
                        "model": "gpt-4.1-mini",
                        "api_key": "test-key",
                        "base_url": "https://api.openai.com/v1",
                        "headers": {"X-Custom-Marker": "root-marker"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    manager = ConfigManager.load(
        str(config_path),
        home_root=tmp_path / "home",
        data_root=tmp_path / "data",
    )
    bootstrap_config_manager(manager)
    llmctl_config = manager.get("llm")
    resolved = resolve_provider_config(
        llmctl_config,
        "openai",
        env={"OPENAI_API_KEY": "test-key"},
    )

    headers = _header_map(_capture_request_headers(resolved))

    assert headers["x-custom-marker"] == "root-marker"
    assert headers["authorization"] == "Bearer test-key"


def test_missing_provider_key_still_raises_auth_error() -> None:
    config = load_config(
        {
            "version": 1,
            "llmctl": {"default_provider": "openai", "default_model": "gpt-4.1-mini"},
            "providers": {
                "openai": {
                    "base_url": "https://api.openai.com/v1",
                    "headers": {"X-Custom-Marker": "abc123"},
                }
            },
            "agents": {},
        }
    )
    resolved = resolve_provider_config(config, "openai", env={})

    with pytest.raises(LLMCtlError) as excinfo:
        _capture_request_headers(resolved)

    assert excinfo.value.code == "AUTH_ERROR"


def test_invalid_header_name_is_rejected() -> None:
    with pytest.raises(LLMCtlError) as excinfo:
        _resolved_config({"bad header name": "value"})

    assert excinfo.value.code == "INVALID_ARGUMENT"
    assert "bad header name" in str(excinfo.value)


def test_invalid_header_value_type_is_rejected_without_echoing_value() -> None:
    with pytest.raises(LLMCtlError) as excinfo:
        _resolved_config({"X-Api-Key": 12345})

    assert excinfo.value.code == "INVALID_ARGUMENT"
    assert "12345" not in str(excinfo.value)
    assert "12345" not in json.dumps(excinfo.value.details)


def test_header_value_with_line_break_is_rejected_without_echoing_value() -> None:
    with pytest.raises(LLMCtlError) as excinfo:
        _resolved_config({"X-Trace": "super-secret-value\r\nX-Injected: 1"})

    assert excinfo.value.code == "INVALID_ARGUMENT"
    assert "super-secret-value" not in str(excinfo.value)
    assert "super-secret-value" not in json.dumps(excinfo.value.details)


def test_duplicate_header_names_are_rejected_case_insensitively() -> None:
    with pytest.raises(LLMCtlError) as excinfo:
        _resolved_config({"X-Custom-Marker": "one", "x-custom-marker": "two"})

    assert excinfo.value.code == "INVALID_ARGUMENT"


def test_non_mapping_headers_are_rejected() -> None:
    with pytest.raises(LLMCtlError) as excinfo:
        _resolved_config(["X-Custom-Marker"])

    assert excinfo.value.code == "INVALID_ARGUMENT"
