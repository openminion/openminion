from __future__ import annotations

import pytest

from openminion.modules.llm.providers.behavior.resolver import resolve_behavior_profile
from openminion.modules.llm.runtime.client import _response_with_inline_tool_calls
from openminion.modules.llm.schemas import LLMResponse
from openminion.modules.llm.providers.normalization import normalize_provider_response
from openminion.modules.llm.providers.tool_calling.registry import (
    parse_fallback_tool_calls,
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


def _selection(model: str = GEMMA, identity: dict | None = None) -> list[str]:
    return list(
        resolve_behavior_profile(
            provider="openrouter", model=model, provider_identity=identity
        ).parser_plugin_selection
    )


def _normalize(text: str, model: str = GEMMA):
    return normalize_provider_response(
        {
            "text": text,
            "model": model,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "tool_calls": [],
            "finish_reason": "stop",
            "normalization": {"tool_call_parser_plugin_selection": _selection(model)},
        },
        provider_name="openrouter",
        model_name=model,
        allowed_tool_names=["respond"],
    )


def _calls(text: str, model: str = GEMMA, allowed=("respond",)):
    return parse_fallback_tool_calls(
        text,
        provider_name="openrouter",
        model_name=model,
        allowed_tool_names=list(allowed),
        parser_plugin_selection=_selection(model),
    ).calls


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
    text = 'call:respond{answer:}{"name":"respond","arguments":{"answer":"fallback"}}'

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


def test_out_of_range_number_is_rejected_without_raising() -> None:
    text = "call:respond{answer: " + "9" * 5000 + "}"

    assert _calls(text) == []
    assert _normalize(text).tool_calls == []
    assert _calls("call:respond{answer: 12345678901234567890}")[0].arguments == {
        "answer": 12345678901234567890
    }


EXPLICIT_GEMMA = {
    "transport_adapter": "openai",
    "wire_protocol_family": "openai_chat",
    "service_vendor": "local",
    "model_family": "gemma",
}
EXPLICIT_GEMINI = {
    **EXPLICIT_GEMMA,
    "service_vendor": "openrouter",
    "model_family": "gemini",
}


@pytest.mark.parametrize(
    ("model", "identity", "selected"),
    [
        (GEMMA, None, True),
        ("openai/gpt-4.1-mini", None, False),
        ("google/gemini-3.1-flash-lite", None, False),
        ("local-alias", EXPLICIT_GEMMA, True),
        (GEMMA, EXPLICIT_GEMINI, False),
    ],
)
def test_behavior_profile_is_the_only_gemma_selection(
    model: str, identity: dict | None, selected: bool
) -> None:
    selection = _selection(model, identity)
    response = LLMResponse(
        ok=True,
        provider="openrouter",
        model=model,
        output_text="call:respond{answer: 'ok'}",
        telemetry={"normalization": {"tool_call_parser_plugin_selection": selection}},
    )

    runtime = _response_with_inline_tool_calls(
        response, provider="openrouter", model=model, allowed_names=["respond"]
    )
    normalized = normalize_provider_response(
        {
            "text": response.output_text,
            "model": model,
            "tool_calls": [],
            "normalization": {"tool_call_parser_plugin_selection": selection},
        },
        provider_name="openrouter",
        model_name=model,
        allowed_tool_names=["respond"],
    )

    assert ("gemma_call" in selection) is selected
    assert bool(runtime.tool_calls) is selected
    assert bool(normalized.tool_calls) is selected


def test_model_name_alone_does_not_select_gemma() -> None:
    text = "call:respond{answer: 'ok'}"
    response = LLMResponse(
        ok=True, provider="openrouter", model=GEMMA, output_text=text
    )

    runtime = _response_with_inline_tool_calls(
        response, provider="openrouter", model=GEMMA, allowed_names=["respond"]
    )

    assert runtime.tool_calls == []
    assert runtime.output_text == text


def test_openrouter_adapter_records_selection_for_the_runtime_parser() -> None:
    from unittest.mock import patch

    from openminion.modules.llm.providers.adapters import OpenRouterProvider
    from openminion.modules.llm.schemas import LLMRequest

    from tests.llm.test_openrouter_full_chain import (
        _FakeHTTPResponse,
        _config,
        _openrouter_json_response,
    )

    request = LLMRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"name": "respond", "input_schema": {"type": "object"}}],
        }
    )
    payload = _openrouter_json_response(
        "<|tool_call>call:respond{answer: 'ok'}<tool_call|>", model=GEMMA
    )
    with patch(
        "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
        return_value=_FakeHTTPResponse(payload),
    ):
        adapted = OpenRouterProvider().complete(request, _config(model=GEMMA))

    runtime = _response_with_inline_tool_calls(
        adapted, provider="openrouter", model=GEMMA, allowed_names=["respond"]
    )

    assert [(call.name, call.arguments) for call in runtime.tool_calls] == [
        ("respond", {"answer": "ok"})
    ]
    assert runtime.output_text == ""
