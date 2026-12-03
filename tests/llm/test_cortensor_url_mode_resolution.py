from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from openminion.modules.llm.providers.cortensor.adapter import CortensorProvider
from openminion.modules.llm.schemas import LLMRequest


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        del exc_type, exc, tb
        return False


@pytest.mark.parametrize(
    ("base_url", "api_mode", "expected_url", "expected_route"),
    [
        # Root endpoints default to openai_chat when mode is omitted or auto
        (
            "http://127.0.0.1:8080/v1",
            None,
            "http://127.0.0.1:8080/v1/chat/completions",
            "openai_chat",
        ),
        (
            "http://127.0.0.1:8080/api/v1",
            "auto",
            "http://127.0.0.1:8080/api/v2/chat/completions",
            "openai_chat",
        ),
        # Chat endpoints select openai_chat without /chat/chat/completions mangling
        (
            "http://127.0.0.1:8080/v1/chat/completions",
            None,
            "http://127.0.0.1:8080/v1/chat/completions",
            "openai_chat",
        ),
        (
            "http://127.0.0.1:8080/v1/chat/completions/",
            "auto",
            "http://127.0.0.1:8080/v1/chat/completions",
            "openai_chat",
        ),
        (
            "http://127.0.0.1:8080/api/v1/chat/completions",
            None,
            "http://127.0.0.1:8080/api/v2/chat/completions",
            "openai_chat",
        ),
        # Completion endpoints select cortensor_completion when mode is omitted or auto
        (
            "http://127.0.0.1:8080/api/v1/completions",
            None,
            "http://127.0.0.1:8080/api/v2/completions",
            "cortensor_completion",
        ),
        (
            "http://127.0.0.1:8080/api/v2/completions/",
            "auto",
            "http://127.0.0.1:8080/api/v2/completions",
            "cortensor_completion",
        ),
        # Explicit modes normalize sibling endpoint suffixes and preserve /api/v1 -> /api/v2
        (
            "http://127.0.0.1:8080/api/v1/completions",
            "openai_chat",
            "http://127.0.0.1:8080/api/v2/chat/completions",
            "openai_chat",
        ),
        (
            "http://127.0.0.1:8080/api/v1/chat/completions",
            "cortensor_completion",
            "http://127.0.0.1:8080/api/v2/completions",
            "cortensor_completion",
        ),
        (
            "http://127.0.0.1:8080/api/v1",
            "cortensor_completion",
            "http://127.0.0.1:8080/api/v2/completions",
            "cortensor_completion",
        ),
    ],
)
def test_cortensor_provider_captures_exact_url_and_route(
    base_url: str,
    api_mode: str | None,
    expected_url: str,
    expected_route: str,
) -> None:
    provider = CortensorProvider()
    request = LLMRequest.model_validate(
        {"messages": [{"role": "user", "content": "hello cortensor"}]}
    )
    captured: dict[str, object] = {}

    def fake_urlopen(http_request, timeout=None):
        captured["url"] = http_request.full_url
        captured["timeout"] = timeout
        captured["headers"] = {k.lower(): v for k, v in http_request.header_items()}
        captured["payload"] = json.loads(http_request.data.decode("utf-8"))
        if expected_route == "openai_chat":
            return _FakeHTTPResponse(
                {
                    "model": "test-model",
                    "choices": [{"message": {"content": "ok"}}],
                }
            )
        return _FakeHTTPResponse(
            {
                "model": "test-model",
                "choices": [{"text": "ok"}],
            }
        )

    config: dict[str, object] = {
        "base_url": base_url,
        "api_key": "secret-token",
        "model": "test-model",
        "session_id": 1,
        "empty_result_max_attempts": 1,
    }
    if api_mode is not None:
        config["api_mode"] = api_mode

    assert (
        provider._resolve_api_mode(configured_mode=api_mode or "", base_url=base_url)
        == expected_route
    )

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        response = provider.complete(request, config)

    assert response.ok is True
    assert response.output_text == "ok"
    assert captured["url"] == expected_url
    assert captured["headers"]["authorization"] == "Bearer secret-token"

    payload = captured["payload"]
    assert isinstance(payload, dict)
    if expected_route == "openai_chat":
        assert "messages" in payload
        assert "prompt" not in payload
    else:
        assert "prompt" in payload
        assert "messages" not in payload
