from __future__ import annotations

import pytest

from openminion.modules.llm.providers.cortensor.adapter import CortensorProvider


@pytest.mark.parametrize(
    ("configured_mode", "base_url", "expected"),
    [
        ("auto", "https://api.cortensor.app/v1/chat/completions", "openai_chat"),
        ("auto", "https://api.cortensor.app/v1/chat/completions/", "openai_chat"),
        ("auto", "https://api.cortensor.app/v1", "openai_chat"),
        ("auto", "http://127.0.0.1:8080/api/v2/completions", "cortensor_completion"),
        ("auto", "http://127.0.0.1:8080/api/v2/completions/", "cortensor_completion"),
        ("openai_chat", "http://127.0.0.1:8080/api/v2/completions", "openai_chat"),
        (
            "cortensor_completion",
            "https://api.cortensor.app/v1/chat/completions",
            "cortensor_completion",
        ),
    ],
)
def test_cortensor_resolve_api_mode_handles_chat_and_trailing_slash(
    configured_mode: str, base_url: str, expected: str
) -> None:
    provider = CortensorProvider()
    assert (
        provider._resolve_api_mode(configured_mode=configured_mode, base_url=base_url)
        == expected
    )


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "https://api.cortensor.app/v1/chat/completions",
            "https://api.cortensor.app/v1/chat/completions",
        ),
        (
            "https://api.cortensor.app/v1/chat/completions/",
            "https://api.cortensor.app/v1/chat/completions",
        ),
        (
            "https://api.cortensor.app/v1",
            "https://api.cortensor.app/v1/chat/completions",
        ),
        (
            "http://127.0.0.1:8080/api/v2/completions",
            "http://127.0.0.1:8080/api/v2/chat/completions",
        ),
        (
            "http://127.0.0.1:8080/api/v1/completions/",
            "http://127.0.0.1:8080/api/v2/chat/completions",
        ),
    ],
)
def test_cortensor_resolve_openai_chat_url_preserves_chat_completions(
    base_url: str, expected: str
) -> None:
    provider = CortensorProvider()
    assert provider._resolve_openai_chat_url(base_url) == expected


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "http://127.0.0.1:8080/api/v2/completions/",
            "http://127.0.0.1:8080/api/v2/completions",
        ),
        (
            "https://api.cortensor.app/v1/chat/completions",
            "https://api.cortensor.app/v1/completions",
        ),
        (
            "http://127.0.0.1:8080/api/v1",
            "http://127.0.0.1:8080/api/v2/completions",
        ),
    ],
)
def test_cortensor_resolve_completion_url_normalizes_chat_and_trailing_slash(
    base_url: str, expected: str
) -> None:
    provider = CortensorProvider()
    assert provider._resolve_completion_url(base_url) == expected
