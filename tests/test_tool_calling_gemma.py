from __future__ import annotations

import pytest

from openminion.modules.llm.providers.normalization import normalize_provider_response
from openminion.modules.llm.providers.tool_calling import (
    extract_fallback_tool_calls_from_text,
)
from openminion.modules.llm.providers.tool_calling.contracts import (
    detect_raw_tool_markup,
)


@pytest.mark.parametrize(
    "text",
    [
        '<|tool_call>call:respond{answer: "ok",freshness: "local_only"}<tool_call|>',
        'call:respond{answer: "ok",freshness: "local_only"}',
        "call:respond{answer: 'ok', freshness: 'local_only'}",
        '<|tool_call>call:respond{answer:<|"|>ok<|"|>,freshness:<|"|>local_only<|"|>}<tool_call|>',
    ],
)
def test_extracts_gemma_respond_call_forms(text: str) -> None:
    calls = extract_fallback_tool_calls_from_text(
        text,
        allowed_tool_names={"respond"},
    )

    assert len(calls) == 1
    assert calls[0].name == "respond"
    assert calls[0].arguments == {"answer": "ok", "freshness": "local_only"}


def test_extracts_gemma_call_with_typed_and_nested_arguments() -> None:
    text = (
        '<|tool_call>call:file.read{path: <|"|>a, b.md<|"|>, limit: 20, '
        "strict: true, ranges: [1, 2.5], opts: {mode: 'it\\'s'}}<tool_call|>"
    )

    calls = extract_fallback_tool_calls_from_text(
        text,
        allowed_tool_names={"file.read"},
    )

    assert len(calls) == 1
    assert calls[0].arguments == {
        "path": "a, b.md",
        "limit": 20,
        "strict": True,
        "ranges": [1, 2.5],
        "opts": {"mode": "it's"},
    }


def test_ignores_gemma_like_text_inside_prose() -> None:
    text = "To call the tool, write call:respond{answer: ...} in your reply."

    assert detect_raw_tool_markup(text) is False
    assert (
        extract_fallback_tool_calls_from_text(text, allowed_tool_names={"respond"})
        == []
    )


def test_normalize_provider_response_promotes_gemma_respond_markup() -> None:
    raw = {
        "text": '<|tool_call>call:respond{answer: "ok",freshness: "local_only"}<tool_call|>',
        "model": "google/gemma-4-31b-it",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "tool_calls": [],
        "finish_reason": "stop",
        "normalization": {},
    }

    normalized = normalize_provider_response(
        raw,
        provider_name="openrouter",
        model_name="google/gemma-4-31b-it",
        allowed_tool_names=["respond"],
    )

    assert normalized.text == ""
    assert normalized.finish_reason == "tool_calls"
    assert len(normalized.tool_calls) == 1
    assert normalized.tool_calls[0].name == "respond"
    assert normalized.tool_calls[0].arguments == {
        "answer": "ok",
        "freshness": "local_only",
    }


def test_normalize_provider_response_sanitizes_malformed_gemma_markup() -> None:
    raw = {
        "text": '<|tool_call>call:respond{answer: "ok"<tool_call|>',
        "model": "google/gemma-4-31b-it",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "tool_calls": [],
        "finish_reason": "stop",
        "normalization": {},
    }

    normalized = normalize_provider_response(
        raw,
        provider_name="openrouter",
        model_name="google/gemma-4-31b-it",
        allowed_tool_names=["respond"],
    )

    assert normalized.tool_calls == []
    assert "<|tool_call>" not in normalized.text
