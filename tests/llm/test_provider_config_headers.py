from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from openminion.base.config.parser.payload import (
    openminion_config_from_dict,
    openminion_config_to_dict,
)
from openminion.modules.llm.config import (
    ProviderConfig,
    load_config,
    resolve_provider_config,
    validate_provider_headers,
)
from openminion.modules.llm.errors import LLMCtlError
from openminion.modules.llm.providers.adapters import (
    AnthropicProvider,
    CerebrasProvider,
    CortensorProvider,
    GroqProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenRouterProvider,
)
from openminion.modules.llm.providers.factory import (
    _provider_settings_for_llmctl_bridge,
    _runtime_llmctl_config,
)
from openminion.modules.llm.providers.transport.client import ProviderHTTPClient
from openminion.modules.llm.schemas import LLMRequest

SECRET_VALUE = "s3cr3t-header-value"
MARKER = {"X-Client-Marker": "triage-lab"}

_OPENAI_JSON = {
    "id": "chatcmpl-1",
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_ANTHROPIC_JSON = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_OLLAMA_JSON = {
    "model": "m",
    "message": {"role": "assistant", "content": "ok"},
    "done": True,
}
_OPENAI_SSE = (
    b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)
_ANTHROPIC_SSE = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'


def _request(metadata: dict[str, Any] | None = None) -> LLMRequest:
    return LLMRequest.model_validate(
        {"messages": [{"role": "user", "content": "hi"}], "metadata": metadata or {}}
    )


def _capture(
    provider: Any,
    config: dict[str, Any],
    *,
    body: dict[str, Any] | bytes,
    stream: bool = False,
    request: LLMRequest | None = None,
) -> list[httpx.Request]:
    captured: list[httpx.Request] = []

    def handler(outgoing: httpx.Request) -> httpx.Response:
        captured.append(outgoing)
        if isinstance(body, bytes):
            return httpx.Response(
                200, content=body, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=body)

    client = ProviderHTTPClient()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    provider._http_client = client
    call_config = {
        "http_connection_reuse_enabled": True,
        "timeout_seconds": 5,
        **config,
    }
    try:
        if stream:
            list(provider.stream(request or _request(), call_config))
        else:
            provider.complete(request or _request(), call_config)
    except LLMCtlError:
        pass
    finally:
        client.close()
    return captured


_PATHS: list[
    tuple[str, Callable[[], Any], dict[str, Any], dict[str, Any] | bytes, bool, str]
] = [
    (
        "openai complete",
        OpenAIProvider,
        {"base_url": "https://api.example/v1"},
        _OPENAI_JSON,
        False,
        "authorization",
    ),
    (
        "openai stream",
        OpenAIProvider,
        {"base_url": "https://api.example/v1"},
        _OPENAI_SSE,
        True,
        "authorization",
    ),
    (
        "groq complete",
        GroqProvider,
        {"base_url": "https://api.example/v1"},
        _OPENAI_JSON,
        False,
        "authorization",
    ),
    (
        "cerebras complete",
        CerebrasProvider,
        {"base_url": "https://api.example/v1"},
        _OPENAI_JSON,
        False,
        "authorization",
    ),
    (
        "openrouter complete",
        OpenRouterProvider,
        {"base_url": "https://api.example/v1"},
        _OPENAI_JSON,
        False,
        "authorization",
    ),
    (
        "openrouter stream",
        OpenRouterProvider,
        {"base_url": "https://api.example/v1"},
        _OPENAI_SSE,
        True,
        "authorization",
    ),
    (
        "anthropic complete",
        AnthropicProvider,
        {"base_url": "https://api.example/v1"},
        _ANTHROPIC_JSON,
        False,
        "x-api-key",
    ),
    (
        "anthropic stream",
        AnthropicProvider,
        {"base_url": "https://api.example/v1"},
        _ANTHROPIC_SSE,
        True,
        "x-api-key",
    ),
    (
        "cortensor chat complete",
        CortensorProvider,
        {"base_url": "https://api.example/v1", "api_mode": "openai_chat"},
        _OPENAI_JSON,
        False,
        "authorization",
    ),
    (
        "cortensor completion complete",
        CortensorProvider,
        {
            "base_url": "https://api.example/api/v2/completions",
            "api_mode": "cortensor_completion",
            "session_id": 7,
            "result_wait_attempts": 1,
            "result_wait_interval_seconds": 0,
        },
        _OPENAI_JSON,
        False,
        "authorization",
    ),
    (
        "ollama complete",
        OllamaProvider,
        {"base_url": "https://api.example"},
        _OLLAMA_JSON,
        False,
        "authorization",
    ),
]
_PATH_IDS = [path[0] for path in _PATHS]


@pytest.mark.parametrize(
    ("name", "factory", "base", "body", "stream", "auth_header"), _PATHS, ids=_PATH_IDS
)
def test_configured_header_reaches_the_wire_and_adapter_auth_wins(
    name: str,
    factory: Callable[[], Any],
    base: dict[str, Any],
    body: dict[str, Any] | bytes,
    stream: bool,
    auth_header: str,
) -> None:
    configured = {
        **MARKER,
        auth_header.lower(): SECRET_VALUE,
        "content-type": "text/x-bad",
    }
    captured = _capture(
        factory(),
        {**base, "api_key": "adapter-key", "headers": configured},
        body=body,
        stream=stream,
    )
    assert captured, name
    for outgoing in captured:
        assert outgoing.headers.get_list("x-client-marker") == ["triage-lab"]
        auth_values = outgoing.headers.get_list(auth_header)
        assert len(auth_values) == 1
        assert SECRET_VALUE not in auth_values[0]
        assert "adapter-key" in auth_values[0]
        assert outgoing.headers.get_list("content-type") == ["application/json"]


@pytest.mark.parametrize(
    ("name", "factory", "base", "body", "stream", "auth_header"), _PATHS, ids=_PATH_IDS
)
def test_omitted_and_empty_headers_leave_the_request_unchanged(
    name: str,
    factory: Callable[[], Any],
    base: dict[str, Any],
    body: dict[str, Any] | bytes,
    stream: bool,
    auth_header: str,
) -> None:
    config = {**base, "api_key": "adapter-key"}
    omitted = _capture(factory(), config, body=body, stream=stream)
    empty = _capture(factory(), {**config, "headers": {}}, body=body, stream=stream)
    explicit_none = _capture(
        factory(), {**config, "headers": None}, body=body, stream=stream
    )
    assert omitted, name

    def wire(requests: list[httpx.Request]) -> list[list[tuple[str, str]]]:
        return [sorted(request.headers.multi_items()) for request in requests]

    assert wire(empty) == wire(omitted)
    assert wire(explicit_none) == wire(omitted)


def test_openrouter_app_headers_win_over_configured_duplicates_on_both_paths() -> None:
    config = {
        "base_url": "https://api.example/v1",
        "api_key": "adapter-key",
        "app_url": "https://app.example",
        "app_name": "triage-lab",
        "headers": {
            "http-referer": "https://configured.example",
            "x-title": "configured",
        },
    }
    for body, stream in ((_OPENAI_JSON, False), (_OPENAI_SSE, True)):
        captured = _capture(OpenRouterProvider(), config, body=body, stream=stream)
        assert captured
        for outgoing in captured:
            assert outgoing.headers.get_list("http-referer") == ["https://app.example"]
            assert outgoing.headers.get_list("x-title") == ["triage-lab"]


def test_openrouter_configured_app_header_is_sent_when_the_adapter_owns_none() -> None:
    config = {
        "base_url": "https://api.example/v1",
        "api_key": "adapter-key",
        "app_name": "",
        "headers": {"X-Title": "configured"},
    }
    captured = _capture(OpenRouterProvider(), config, body=_OPENAI_JSON)
    assert [request.headers.get_list("x-title") for request in captured] == [
        ["configured"]
    ]


_MALFORMED: list[tuple[str, Any]] = [
    ("list", [["X-A", SECRET_VALUE]]),
    ("integer", 7),
    ("string", f"X-A: {SECRET_VALUE}"),
    ("name with trailing CRLF", {"X-A\r\n": SECRET_VALUE}),
    ("name with space", {"X A": SECRET_VALUE}),
    ("empty name", {"": SECRET_VALUE}),
    ("non-string name", {7: SECRET_VALUE}),
    ("value with leading CRLF", {"X-A": f"\r\n{SECRET_VALUE}"}),
    ("value with trailing CRLF", {"X-A": f"{SECRET_VALUE}\r\n"}),
    ("value with NUL", {"X-A": f"{SECRET_VALUE}\x00"}),
    ("value with surrounding space", {"X-A": f" {SECRET_VALUE}"}),
    ("value with DEL", {"X-A": f"{SECRET_VALUE}\x7f"}),
    ("non-ASCII value", {"X-A": f"{SECRET_VALUE}\u00e9"}),
    ("integer value", {"X-A": 7}),
    ("duplicate names ignoring case", {"X-A": SECRET_VALUE, "x-a": SECRET_VALUE}),
]


def _assert_value_free(error: LLMCtlError) -> None:
    assert error.code == "INVALID_ARGUMENT"
    rendered = " ".join(
        [str(error), error.message, json.dumps(error.details, default=str)]
    )
    assert SECRET_VALUE not in rendered


@pytest.mark.parametrize(
    ("name", "raw"), _MALFORMED, ids=[item[0] for item in _MALFORMED]
)
def test_malformed_headers_are_rejected_before_coercion_without_echoing_values(
    name: str, raw: Any
) -> None:
    with pytest.raises(LLMCtlError) as direct:
        validate_provider_headers(raw)
    _assert_value_free(direct.value)
    with pytest.raises(LLMCtlError) as parsed:
        ProviderConfig.model_validate({"headers": raw})
    _assert_value_free(parsed.value)
    with pytest.raises(LLMCtlError) as llmctl:
        load_config({"providers": {"openai": {"headers": raw}}})
    _assert_value_free(llmctl.value)


@pytest.mark.parametrize(
    ("name", "raw"), _MALFORMED, ids=[item[0] for item in _MALFORMED]
)
def test_malformed_headers_in_adapter_config_fail_before_any_request(
    name: str, raw: Any
) -> None:
    captured: list[httpx.Request] = []
    client = ProviderHTTPClient()
    client._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: (
                captured.append(request) or httpx.Response(200, json=_OPENAI_JSON)
            )
        )
    )
    provider = OpenAIProvider()
    provider._http_client = client
    config = {
        "base_url": "https://api.example/v1",
        "api_key": "adapter-key",
        "http_connection_reuse_enabled": True,
        "headers": raw,
    }
    try:
        with pytest.raises(LLMCtlError) as error:
            provider.complete(_request(), config)
    finally:
        client.close()
    _assert_value_free(error.value)
    assert captured == []


def test_valid_header_values_are_preserved_exactly() -> None:
    raw = {
        "X-Inner-Space": "a b\tc",
        "X-Token": "abc==",
        "x-lower": "v",
        "X-Printable": '!~ "quoted" (ok)',
        "X-Empty": "",
    }
    assert validate_provider_headers(raw) == raw
    assert ProviderConfig.model_validate({"headers": raw}).headers == raw


def test_llmctl_config_headers_reach_the_transport() -> None:
    config = load_config(
        {
            "providers": {
                "openai": {
                    "base_url": "https://api.example/v1",
                    "api_key": "adapter-key",
                    "http_connection_reuse_enabled": True,
                    "headers": MARKER,
                }
            }
        }
    )
    resolved = resolve_provider_config(config, "openai", env={})
    captured = _capture(OpenAIProvider(), resolved, body=_OPENAI_JSON)
    assert [request.headers.get("x-client-marker") for request in captured] == [
        "triage-lab"
    ]


def test_request_trace_redacts_a_configured_credential_header(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENMINION_TRACE_REQUESTS", "1")
    monkeypatch.setenv("OPENMINION_TRACE_REQUESTS_DIR", str(tmp_path))
    request = _request(
        {
            "session_id": "sess",
            "turn_id": "turn",
            "inference_step": 1,
            "trace_label": "call01",
        }
    )
    captured = _capture(
        OpenAIProvider(),
        {
            "base_url": "https://api.example/v1",
            "api_key": "adapter-key",
            "headers": {**MARKER, "X-Vendor-Token": SECRET_VALUE},
        },
        body=_OPENAI_JSON,
        request=request,
    )
    assert captured[0].headers.get("x-vendor-token") == SECRET_VALUE
    traces = list(tmp_path.rglob("*-http.json"))
    assert traces
    for trace in traces:
        text = trace.read_text(encoding="utf-8")
        assert SECRET_VALUE not in text
        assert "adapter-key" not in text
        assert json.loads(text)["headers"]["X-Client-Marker"] == "triage-lab"


_ROOT_PROVIDERS = (
    "openai",
    "anthropic",
    "openrouter",
    "cerebras",
    "groq",
    "ollama",
    "cortensor",
)


def _root_config(provider: str, headers: Any) -> Any:
    return openminion_config_from_dict(
        {"providers": {provider: {"api_key": "adapter-key", "headers": headers}}}
    )


def _runtime_provider_config(config: Any, provider: str) -> dict[str, Any]:
    bridge_name, model, payload = _provider_settings_for_llmctl_bridge(
        config, provider, env={}
    )
    llmctl = load_config(
        _runtime_llmctl_config(
            bridge_provider_name=bridge_name,
            model=model,
            provider_payload=payload,
            max_retries=0,
        )
    )
    return resolve_provider_config(llmctl, bridge_name, env={})


@pytest.mark.parametrize("provider", _ROOT_PROVIDERS)
def test_root_provider_headers_parse_persist_and_reach_the_runtime_config(
    provider: str,
) -> None:
    config = _root_config(provider, MARKER)
    assert getattr(config.providers, provider).headers == MARKER
    persisted = openminion_config_to_dict(config)["providers"][provider]["headers"]
    assert persisted == MARKER
    assert persisted is not getattr(config.providers, provider).headers
    assert _runtime_provider_config(config, provider)["headers"] == MARKER


def test_root_openai_headers_reach_the_wire_through_the_runtime_chain() -> None:
    config = _root_config("openai", MARKER)
    resolved = _runtime_provider_config(config, "openai")
    resolved["base_url"] = "https://api.example/v1"
    captured = _capture(OpenAIProvider(), resolved, body=_OPENAI_JSON)
    assert [request.headers.get("x-client-marker") for request in captured] == [
        "triage-lab"
    ]


def test_root_providers_default_to_no_headers_and_keep_the_shared_field() -> None:
    config = openminion_config_from_dict(
        {"providers": {"groq": {"http_connection_reuse_enabled": False}}}
    )
    persisted = openminion_config_to_dict(config)["providers"]
    for provider in _ROOT_PROVIDERS:
        assert getattr(config.providers, provider).headers == {}
        assert persisted[provider]["headers"] == {}
    assert config.providers.groq.http_connection_reuse_enabled is False
    assert config.providers.openai.http_connection_reuse_enabled is True
    assert persisted["groq"]["http_connection_reuse_enabled"] is False


@pytest.mark.parametrize(
    ("name", "raw"), _MALFORMED, ids=[item[0] for item in _MALFORMED]
)
def test_malformed_root_headers_are_kept_uncoerced_and_rejected_by_the_runtime(
    name: str, raw: Any
) -> None:
    config = _root_config("openai", raw)
    assert config.providers.openai.headers == raw
    with pytest.raises(LLMCtlError) as error:
        _runtime_provider_config(config, "openai")
    _assert_value_free(error.value)
