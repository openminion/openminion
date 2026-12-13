from __future__ import annotations

import pytest

from openminion.modules.llm.providers.normalization import normalize_provider_response
from openminion.modules.llm.providers.tool_calling import (
    extract_fallback_tool_calls_from_text,
)

GEMMA = "google/gemma-4-31b-it"

# Raw replies captured from google/gemma-4-31b-it via OpenRouter in subagent runs
# (MinionBench runs 2026-12-11/12, after stripping the "gemma4: " display prefix).
CAPTURED = [
    (
        '<|tool_call>call:respond{answer: "Blue",freshness: "local_only"}<tool_call|>',
        {"answer": "Blue", "freshness": "local_only"},
    ),
    (
        "<|tool_call>call:respond{answer: 'ok',freshness: 'local_only'}<tool_call|>",
        {"answer": "ok", "freshness": "local_only"},
    ),
    (
        'call:respond{answer: "ok", freshness: "local_only"}',
        {"answer": "ok", "freshness": "local_only"},
    ),
    (
        "call:respond{answer: 'ok', freshness: 'local_only'}",
        {"answer": "ok", "freshness": "local_only"},
    ),
    (
        "<|tool_call>call:respond(answer='Blue',freshness='local_only')<tool_call|>",
        {"answer": "Blue", "freshness": "local_only"},
    ),
    (
        'call:respond(answer="ok",freshness="local_only")',
        {"answer": "ok", "freshness": "local_only"},
    ),
]


def _normalize(text: str, model: str = GEMMA):
    return normalize_provider_response(
        {
            "text": text,
            "model": model,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "tool_calls": [],
            "finish_reason": "stop",
            "normalization": {},
        },
        provider_name="openrouter",
        model_name=model,
        allowed_tool_names=["respond"],
    )


def _calls(text: str, model: str = GEMMA, allowed=("respond",)):
    return extract_fallback_tool_calls_from_text(
        text, model_name=model, allowed_tool_names=set(allowed)
    )


@pytest.mark.parametrize(("text", "arguments"), CAPTURED)
def test_captured_gemma_replies_are_promoted(text: str, arguments: dict) -> None:
    normalized = _normalize(text)

    assert normalized.text == ""
    assert normalized.finish_reason == "tool_calls"
    assert [call.name for call in normalized.tool_calls] == ["respond"]
    assert normalized.tool_calls[0].arguments == arguments


def test_quote_token_strings_are_taken_literally() -> None:
    calls = _calls(
        '<|tool_call>call:respond{answer:<|"|>a "quoted" \\n line<|"|>}<tool_call|>'
    )

    assert calls[0].arguments == {"answer": 'a "quoted" \\n line'}


def test_quoted_strings_decode_json_escapes() -> None:
    calls = _calls(
        'call:respond{answer: "line\\nnext \\u0041", note: \'it\\\'s \\"x\\"\'}'
    )

    assert calls[0].arguments == {"answer": "line\nnext A", "note": 'it\'s "x"'}


def test_typed_and_nested_values() -> None:
    calls = _calls(
        "call:file.read{path: 'a, b.md', limit: 20, strict: true, "
        "ranges: [1, 2.5], opts: {mode: null}}",
        allowed=("file.read",),
    )

    assert calls[0].arguments == {
        "path": "a, b.md",
        "limit": 20,
        "strict": True,
        "ranges": [1, 2.5],
        "opts": {"mode": None},
    }


def test_every_call_is_promoted_when_the_reply_is_only_calls() -> None:
    calls = _calls(
        "<|tool_call>call:respond{answer: 'a'}<tool_call|>\n"
        "<|tool_call>call:respond{answer: 'b'}<tool_call|>"
    )

    assert [call.arguments["answer"] for call in calls] == ["a", "b"]


@pytest.mark.parametrize(
    "text",
    [
        "call:respond{answer:}",
        "call:respond{answer: ok}",
        "call:respond{answer: 'bad \\q escape'}",
        "call:respond{answer: 'a', answer: 'b'}",
        "<|tool_call>call:respond{answer: 'ok'}",
        "call:respond{answer: 'ok'}<tool_call|>",
        "call:respond{answer: 'ok'",
        "call:respond{answer: 'ok'} and then some prose",
        "call:respond{answer: 'a'} call:respond{answer: ",
        "Sure. call:respond{answer: 'ok'}",
    ],
)
def test_malformed_partial_or_mixed_replies_are_not_promoted(text: str) -> None:
    assert _calls(text) == []
    normalized = _normalize(text)
    assert normalized.tool_calls == []
    assert normalized.finish_reason != "tool_calls"


def test_unparseable_wrapped_markup_is_blocked_not_shown() -> None:
    normalized = _normalize("<|tool_call>call:respond{answer: 'ok'}")

    assert normalized.text.startswith("[system: UNEXECUTABLE_TOOL_ENVELOPE]")


def test_bare_call_with_prose_is_left_unchanged() -> None:
    text = "call:respond{answer: 'ok'} and then some prose"

    assert _normalize(text).text == text


def test_disallowed_tool_is_not_promoted() -> None:
    assert _calls("call:shell.exec{cmd: 'ls'}") == []


@pytest.mark.parametrize("model", ["gpt-4", "openai/gpt-4.1-mini"])
def test_non_gemma_models_do_not_execute_gemma_syntax(model: str) -> None:
    bare = "call:respond{answer: 'ok'}"
    wrapped = "<|tool_call>call:respond{answer: 'ok'}<tool_call|>"

    assert _calls(bare, model=model) == []
    assert _calls(wrapped, model=model) == []
    assert _normalize(bare, model=model).text == bare
    assert _normalize(wrapped, model=model).tool_calls == []


def test_rejected_gemma_reply_is_not_rescued_by_a_later_parser() -> None:
    from openminion.modules.llm.providers.behavior.resolver import (
        resolve_behavior_profile,
    )
    from openminion.modules.llm.providers.tool_calling.registry import (
        parse_fallback_tool_calls,
    )

    text = 'call:respond{answer:}{"name":"respond","arguments":{"answer":"fallback"}}'
    selection = resolve_behavior_profile(
        provider="openrouter", model=GEMMA
    ).parser_plugin_selection
    result = parse_fallback_tool_calls(
        text,
        provider_name="openrouter",
        model_name=GEMMA,
        allowed_tool_names=["respond"],
        parser_plugin_selection=selection,
    )

    assert result.calls == []
    assert result.metadata["fallback_parse_mode"] == "gemma_call"
    assert _calls(text) == []
    assert _normalize(text).tool_calls == []


def test_deeply_nested_gemma_value_is_rejected_without_raising() -> None:
    text = "call:respond{answer: " + "[" * 600 + "]" * 600 + "}"

    assert _calls(text) == []
    normalized = _normalize(text)
    assert normalized.tool_calls == []
    assert normalized.finish_reason != "tool_calls"


def test_json_tool_call_reply_from_gemma_still_uses_json_fallback() -> None:
    calls = _calls('{"name": "respond", "arguments": {"answer": "ok"}}')

    assert [(call.name, call.arguments) for call in calls] == [
        ("respond", {"answer": "ok"})
    ]


def test_gemma_selection_follows_model_family() -> None:
    from openminion.modules.llm.config import resolve_model_family
    from openminion.modules.llm.providers.tool_calling.registry import (
        resolve_fallback_parser_plugins,
    )

    assert resolve_model_family(GEMMA) == "gemma"
    assert resolve_model_family("google/gemini-3.1-flash-lite") == "gemini"
    assert "gemma_call" in resolve_fallback_parser_plugins(
        model_name="my-local-model", model_family="gemma"
    )
    assert "gemma_call" not in resolve_fallback_parser_plugins(
        model_name="google/gemini-3.1-flash-lite"
    )
