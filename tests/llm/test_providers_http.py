import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from unittest.mock import patch

from openminion.modules.llm import LLMCTL
from openminion.modules.llm.errors import LLMCtlError
from openminion.modules.llm.providers.adapters import (
    AnthropicProvider,
    CortensorProvider,
    EchoProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenRouterProvider,
)
from openminion.modules.llm.schemas import (
    ImageContentPart,
    LLMRequest,
    Message,
    TextContentPart,
)

_FIXTURES_ROOT = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "provider_tool_call_source_precedence"
)


def _load_fixture_payload(filename: str) -> dict[str, Any]:
    return json.loads((_FIXTURES_ROOT / filename).read_text(encoding="utf-8"))


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None


class ProviderHTTPTests(unittest.TestCase):
    def test_registry_includes_all_openminion_provider_names(self) -> None:
        cfg = {
            "version": 1,
            "llmctl": {"default_provider": "stub", "default_model": "stub-v1"},
            "providers": {},
            "agents": {
                "default": {"default_provider": "stub", "default_model": "stub-v1"}
            },
        }
        runtime = LLMCTL.from_config(cfg)
        names = set(runtime.registry.list().keys())
        expected = {
            "stub",
            "local",
            "echo",
            "openai",
            "openrouter",
            "anthropic",
            "claude",
            "ollama",
            "groq",
            "cerebras",
            "cortensor",
        }
        self.assertTrue(expected.issubset(names))

    def test_echo_provider(self) -> None:
        provider = EchoProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"thinking": "minimal"},
            }
        )
        response = provider.complete(request, {})
        self.assertTrue(response.ok)
        self.assertIn("hi", response.output_text)

    def test_openai_max_tokens_precedence(self) -> None:
        def fake_post(**kwargs):
            captured.update(kwargs)
            return {"choices": [{"message": {"content": "ok"}}]}

        base_request = LLMRequest(messages=[Message(role="user", content="hello")])
        cases = (
            (base_request, {"api_key": "test-key", "max_tokens": 2000}, 2000),
            (
                base_request.model_copy(update={"max_output_tokens": 123}),
                {"api_key": "test-key", "max_tokens": 2000},
                123,
            ),
            (base_request, {"api_key": "test-key"}, None),
        )
        for request, config, expected in cases:
            captured: dict[str, Any] = {}
            with (
                self.subTest(expected=expected),
                patch(
                    "openminion.modules.llm.providers.openai.adapter._http_json_post",
                    side_effect=fake_post,
                ),
            ):
                OpenAIProvider().complete(request, config)

            payload = captured["payload"]
            self.assertEqual(payload.get("max_tokens"), expected)
            self.assertEqual("max_tokens" in payload, expected is not None)

    def test_openai_parses_native_tool_calls(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "gpt-4.1-mini",
                "messages": [{"role": "user", "content": "weather"}],
                "tools": [
                    {"name": "weather", "description": "Lookup", "input_schema": {}}
                ],
                "tool_choice": "required",
            }
        )
        payload = {
            "model": "gpt-4.1-mini",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "weather",
                                    "arguments": '{"location":"NYC"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.openai.com/v1",
                    "tool_call_strategy": "native",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.model, "gpt-4.1-mini")
        self.assertEqual(response.usage.total_tokens, 18)
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "weather")
        self.assertEqual(response.tool_calls[0].arguments.get("location"), "NYC")
        self.assertEqual(
            response.telemetry.get("normalization", {}).get("tool_call_source"),
            "native",
        )

    def test_openai_preserves_reasoning_as_thinking_blocks(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "o3",
                "messages": [{"role": "user", "content": "think, then call weather"}],
            }
        )
        payload = {
            "model": "o3",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Done",
                        "reasoning": {
                            "text": "I should inspect the weather tool first."
                        },
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {"api_key": "test-key", "base_url": "https://api.openai.com/v1"},
            )

        assert len(response.thinking) == 1
        assert (
            response.thinking[0]["content"]
            == "I should inspect the weather tool first."
        )

    def test_minimax_preserves_and_replays_reasoning_content(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M3.1-Flash",
                "messages": [{"role": "user", "content": "use the weather tool"}],
                "tools": [
                    {
                        "name": "weather",
                        "description": "Read the weather",
                        "input_schema": {"type": "object"},
                    }
                ],
            }
        )
        payload = {
            "model": "MiniMax-M3.1-Flash",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "reasoning_content": "I should inspect the weather.",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "weather",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                }
            ],
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {"api_key": "test-key", "base_url": "https://api.minimax.io/v1"},
            )

        assert response.thinking[0]["content"] == "I should inspect the weather."
        assistant = response.assistant_messages[0]
        assert assistant.meta["reasoning_content"] == "I should inspect the weather."

        replay_request = request.model_copy(
            update={
                "messages": [
                    *request.messages,
                    assistant,
                    Message(
                        role="tool",
                        content='{"temperature": 72}',
                        tool_call_id="call-1",
                        tool_status="success",
                    ),
                ]
            }
        )
        captured: dict[str, object] = {}

        def fake_post(**kwargs):
            captured.update(kwargs)
            return {
                "model": "MiniMax-M3.1-Flash",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Done"},
                    }
                ],
            }

        with patch(
            "openminion.modules.llm.providers.openai.adapter._http_json_post",
            side_effect=fake_post,
        ):
            provider.complete(
                replay_request,
                {"api_key": "test-key", "base_url": "https://api.minimax.io/v1"},
            )

        sent_assistant = captured["payload"]["messages"][-2]
        assert sent_assistant["reasoning_content"] == "I should inspect the weather."
        assert sent_assistant["tool_calls"][0]["id"] == "call-1"
        assert captured["payload"]["messages"][-1]["tool_call_id"] == "call-1"

    def test_openai_preserves_inline_think_blocks_from_openai_compatible_content(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [{"role": "user", "content": "research with tools"}],
                "tools": [
                    {
                        "name": "web.search",
                        "description": "Search the web",
                        "input_schema": {},
                    }
                ],
                "tool_choice": "auto",
            }
        )
        payload = _load_fixture_payload(
            "openai_compatible_minimax_m2_7_step01_call01.json"
        )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {"api_key": "test-key", "base_url": "https://api.openai.com/v1"},
            )

        assert len(response.thinking) == 1
        assert (
            response.thinking[0]["content"]
            == "The user wants me to research whether `uv` or `pipx` is better for "
            "installing Python CLI apps on macOS. Let me gather current information "
            "about both tools to make a fair comparison.\n\nI'll search for current "
            "information on both tools."
        )
        assert response.output_text == ""
        assert len(response.tool_calls) == 1

    def test_openrouter_preserves_reasoning_as_thinking_blocks(self) -> None:
        provider = OpenRouterProvider()
        request = LLMRequest.model_validate(
            {
                "model": "deepseek/deepseek-r1",
                "messages": [{"role": "user", "content": "reason before answering"}],
            }
        )
        payload = {
            "model": "deepseek/deepseek-r1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Done",
                        "reasoning": "Need to inspect the tool result before replying.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                },
            )

        assert len(response.thinking) == 1
        assert (
            response.thinking[0]["content"]
            == "Need to inspect the tool result before replying."
        )

    def test_openai_preserves_native_tool_calls_when_reasoning_text_present(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "gpt-4.1-mini",
                "messages": [{"role": "user", "content": "weather"}],
                "tools": [
                    {"name": "weather", "description": "Lookup", "input_schema": {}}
                ],
                "tool_choice": "auto",
            }
        )
        payload = {
            "model": "gpt-4.1-mini",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "reasoning": "I should call the tool rather than answer in prose.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "weather",
                                    "arguments": '{"location":"NYC"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.openai.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(len(response.tool_calls), 1)
        normalization = response.telemetry.get("normalization", {})
        self.assertEqual(normalization.get("tool_call_source"), "native")
        self.assertEqual(
            normalization.get("tool_call_skipped_fallback_sources"),
            ["message.reasoning"],
        )

    def test_openai_dashscope_minimax_preserves_submit_output_target_without_fallback_prompt(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "MiniMax-M2.5",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(
            body.get("tool_choice"),
            {"type": "function", "function": {"name": "submit_output"}},
        )
        messages = body.get("messages")
        self.assertIsInstance(messages, list)
        assert isinstance(messages, list)
        rendered = "\n".join(
            str(item.get("content", "") or "")
            for item in messages
            if isinstance(item, dict)
        )
        self.assertNotIn("Tool-calling contract:", rendered)
        self.assertIn("Native tool-calling contract:", rendered)

    def test_openai_official_minimax_preserves_submit_output_target_and_collapses_system_messages(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [
                    {"role": "system", "content": "Primary system context."},
                    {"role": "system", "content": "Structured tool contract."},
                    {"role": "user", "content": "hi"},
                ],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "MiniMax-M2.7",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(
            dict(response.telemetry or {})
            .get("normalization", {})
            .get("request_compat_profile"),
            "minimax_openai_compat",
        )
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(
            body.get("tool_choice"),
            {"type": "function", "function": {"name": "submit_output"}},
        )
        messages = body.get("messages")
        self.assertIsInstance(messages, list)
        assert isinstance(messages, list)
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        rendered = "\n".join(
            str(item.get("content", "") or "")
            for item in messages
            if isinstance(item, dict)
        )
        self.assertNotIn("Tool-calling contract:", rendered)
        self.assertIn("Native tool-calling contract:", rendered)

    def test_openai_official_minimax_collapses_system_text_content_parts_cleanly(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [
                    {
                        "role": "system",
                        "content": "Primary system context.",
                        "content_parts": [
                            {
                                "type": "text",
                                "text": "Primary system context.",
                                "block_kind": "static_prefix",
                                "cache_eligible": True,
                                "segment_ids": ["static_prefix"],
                            }
                        ],
                    },
                    {
                        "role": "system",
                        "content": "Structured tool contract.",
                        "content_parts": [
                            {
                                "type": "text",
                                "text": "Structured tool contract.",
                                "block_kind": "mission_snapshot",
                                "cache_eligible": False,
                                "segment_ids": ["mission_snapshot"],
                            }
                        ],
                    },
                    {"role": "user", "content": "hi"},
                ],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "MiniMax-M2.7",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        messages = body.get("messages")
        self.assertIsInstance(messages, list)
        assert isinstance(messages, list)
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        system_text = str(messages[0].get("content", "") or "")
        self.assertIn("Primary system context.", system_text)
        self.assertIn("Structured tool contract.", system_text)
        self.assertNotIn("block_kind", system_text)

    def test_openai_default_hybrid_keeps_fallback_instruction_enabled(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "gpt-4.1-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "gpt-4.1-mini",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.openai.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        messages = body.get("messages")
        self.assertIsInstance(messages, list)
        assert isinstance(messages, list)
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        rendered = "\n".join(
            str(item.get("content", "") or "")
            for item in messages
            if isinstance(item, dict)
        )
        self.assertIn("Tool-calling contract:", rendered)

    def test_anthropic_prompt_cache_enabled_marks_system_text_block(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "model": "claude-3-5-sonnet-latest",
                "messages": [
                    {
                        "role": "system",
                        "content": "Static prefix",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "hello"}],
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "stop_reason": "end_turn",
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "prompt_cache": {"enabled": True, "cache_system_prompt": True},
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        system_payload = body.get("system")
        self.assertIsInstance(system_payload, list)
        assert isinstance(system_payload, list)
        self.assertEqual(
            system_payload[0],
            {
                "type": "text",
                "text": "Static prefix",
                "cache_control": {"type": "ephemeral"},
            },
        )

    def test_anthropic_prompt_cache_enabled_accepts_system_text_content_parts(
        self,
    ) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "model": "claude-3-5-sonnet-latest",
                "messages": [
                    {
                        "role": "system",
                        "content": "Static prefix",
                        "cache_control": {"type": "ephemeral"},
                        "content_parts": [
                            {
                                "type": "text",
                                "text": "Static prefix",
                                "block_kind": "static_prefix",
                                "cache_eligible": True,
                                "segment_ids": ["static_prefix"],
                            }
                        ],
                    },
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "hello"}],
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "stop_reason": "end_turn",
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "prompt_cache": {"enabled": True, "cache_system_prompt": True},
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        system_payload = body.get("system")
        self.assertIsInstance(system_payload, list)
        assert isinstance(system_payload, list)
        self.assertEqual(
            system_payload[0],
            {
                "type": "text",
                "text": "Static prefix",
                "cache_control": {"type": "ephemeral"},
            },
        )

    def test_anthropic_prompt_cache_disabled_keeps_system_prompt_flat(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "model": "claude-3-5-sonnet-latest",
                "messages": [
                    {
                        "role": "system",
                        "content": "Static prefix",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "hello"}],
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "stop_reason": "end_turn",
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "prompt_cache": {"enabled": False},
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(body.get("system"), "Static prefix")

    def test_openai_provider_encodes_local_image_attachment_as_image_url_part(self):
        provider = OpenAIProvider()
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "shot.png"
            image_path.write_bytes(b"png-bytes")
            request = LLMRequest.model_validate(
                {
                    "model": "gpt-4.1-mini",
                    "messages": [
                        {
                            "role": "user",
                            "content": "",
                            "content_parts": [
                                {"type": "text", "text": "inspect this"},
                                {
                                    "type": "image",
                                    "source": "path",
                                    "path": str(image_path),
                                    "mime_type": "image/png",
                                },
                            ],
                        }
                    ],
                }
            )
            payload = {
                "model": "gpt-4.1-mini",
                "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            }
            captured: dict[str, object] = {}

            def _fake_urlopen(http_request, timeout=None):
                del timeout
                captured["body"] = json.loads(http_request.data.decode("utf-8"))
                return _FakeHTTPResponse(payload)

            with patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_urlopen,
            ):
                response = provider.complete(
                    request,
                    {
                        "api_key": "test-key",
                        "base_url": "https://api.openai.com/v1",
                        "enable_vision_input": True,
                    },
                )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        messages = body.get("messages")
        self.assertIsInstance(messages, list)
        assert isinstance(messages, list)
        content = messages[0]["content"]
        self.assertIsInstance(content, list)
        assert isinstance(content, list)
        self.assertEqual(content[0], {"type": "text", "text": "inspect this"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

    def test_anthropic_provider_encodes_local_image_attachment_as_image_block(self):
        provider = AnthropicProvider()
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "shot.png"
            image_path.write_bytes(b"png-bytes")
            request = LLMRequest.model_validate(
                {
                    "model": "claude-3-5-sonnet-latest",
                    "messages": [
                        {
                            "role": "user",
                            "content": "",
                            "content_parts": [
                                {"type": "text", "text": "inspect this"},
                                {
                                    "type": "image",
                                    "source": "path",
                                    "path": str(image_path),
                                    "mime_type": "image/png",
                                },
                            ],
                        }
                    ],
                }
            )
            payload = {
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": "hello"}],
                "usage": {"input_tokens": 3, "output_tokens": 2},
                "stop_reason": "end_turn",
            }
            captured: dict[str, object] = {}

            def _fake_urlopen(http_request, timeout=None):
                del timeout
                captured["body"] = json.loads(http_request.data.decode("utf-8"))
                return _FakeHTTPResponse(payload)

            with patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_urlopen,
            ):
                response = provider.complete(
                    request,
                    {
                        "api_key": "test-key",
                        "base_url": "https://api.anthropic.com/v1",
                        "enable_vision_input": True,
                    },
                )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        messages = body.get("messages")
        self.assertIsInstance(messages, list)
        assert isinstance(messages, list)
        content = messages[0]["content"]
        self.assertIsInstance(content, list)
        assert isinstance(content, list)
        self.assertEqual(content[0], {"type": "text", "text": "inspect this"})
        self.assertEqual(content[1]["type"], "image")
        self.assertEqual(content[1]["source"]["type"], "base64")
        self.assertEqual(content[1]["source"]["media_type"], "image/png")

    def test_ollama_provider_rejects_image_input_even_when_vision_toggle_enabled(self):
        provider = OllamaProvider()
        request = LLMRequest(
            model="llama3.1",
            messages=[
                {
                    "role": "user",
                    "content": "",
                    "content_parts": [
                        TextContentPart(text="inspect this"),
                        ImageContentPart(
                            source="base64",
                            mime_type="image/png",
                            data_base64="cG5n",
                        ),
                    ],
                }
            ],
        )
        with self.assertRaises(LLMCtlError) as exc:
            provider.complete(
                request,
                {
                    "base_url": "http://127.0.0.1:11434",
                    "enable_vision_input": True,
                },
            )

        self.assertEqual(exc.exception.code, "INVALID_ARGUMENT")

    def test_openai_official_minimax_recovers_structured_bracket_tool_envelope(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [{"role": "user", "content": "latest iran news"}],
                "tools": [
                    {
                        "name": "web.search",
                        "description": "Search current web/news information.",
                        "input_schema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    }
                ],
                "tool_choice": "auto",
            }
        )
        payload = {
            "model": "MiniMax-M2.7",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            "I'll research this.\n\n"
                            "[TOOL_CALL]\n"
                            '{tool => "web.search", args => { --query "latest Iran news May 2026" --top_n 10 }}\n'
                            "[/TOOL_CALL]"
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "")
        self.assertEqual(len(response.assistant_messages), 1)
        self.assertEqual(
            response.assistant_messages[0].tool_calls,
            response.tool_calls,
        )
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "web.search")
        self.assertEqual(
            response.tool_calls[0].arguments,
            {"query": "latest Iran news May 2026", "top_n": "10"},
        )
        normalization = dict(response.telemetry or {}).get("normalization", {})
        self.assertEqual(
            normalization.get("request_compat_profile"), "minimax_openai_compat"
        )
        self.assertEqual(normalization.get("tool_call_source"), "message.content")
        self.assertEqual(
            (normalization.get("tool_call_parse_metadata") or {}).get(
                "fallback_parse_mode"
            ),
            "minimax_bracket",
        )

    def test_openai_accepts_native_call_from_requestable_tool_directory(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [{"role": "user", "content": "remember this"}],
                "tools": [
                    {
                        "name": "tool.request",
                        "description": "Activate an inactive tool.",
                        "input_schema": {"type": "object"},
                    }
                ],
                "metadata": {"requestable_tool_names": '["memory.write"]'},
            }
        )
        payload = {
            "model": "MiniMax-M2.7",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-memory",
                                "type": "function",
                                "function": {
                                    "name": "memory.write",
                                    "arguments": '{"content":"remember this"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertEqual([call.name for call in response.tool_calls], ["memory.write"])

    def test_openai_official_minimax_hides_think_blocks_from_visible_output(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        payload = {
            "model": "MiniMax-M2.7",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            "<think>\n"
                            "The user said hi, respond warmly.\n"
                            "</think>\n\n"
                            "Hi there!"
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "Hi there!")
        self.assertNotIn("<think>", response.output_text)

    def test_openai_dashscope_minimax_preserves_required_string_for_submit_output(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": "required",
            }
        )
        payload = {
            "model": "MiniMax-M2.5",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(body.get("tool_choice"), "required")

    def test_openai_standard_provider_preserves_submit_output_dict_tool_choice(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "gpt-4.1-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "gpt-4.1-mini",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.openai.com/v1",
                    "tool_call_strategy": "native",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(
            body.get("tool_choice"),
            {"type": "function", "function": {"name": "submit_output"}},
        )

    def test_openai_dashscope_qwen_preserves_submit_output_target(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "qwen3.5-plus",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "qwen3.5-plus",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(
            body.get("tool_choice"),
            {"type": "function", "function": {"name": "submit_output"}},
        )

    def test_openai_dashscope_minimax_preserves_explicit_tool_choice_for_non_submit_output_on_success(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [{"role": "user", "content": "weather"}],
                "tools": [
                    {
                        "name": "weather",
                        "description": "lookup weather",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {"type": "function", "function": {"name": "weather"}},
            }
        )
        payload = {
            "model": "MiniMax-M2.5",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: dict[str, object] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "native",
                },
            )

        self.assertTrue(response.ok)
        body = captured.get("body")
        self.assertIsInstance(body, dict)
        assert isinstance(body, dict)
        self.assertEqual(
            body.get("tool_choice"),
            {"type": "function", "function": {"name": "weather"}},
        )

    def test_openai_dashscope_minimax_retries_submit_output_target_to_auto_after_provider_error(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "MiniMax-M2.5",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: list[dict[str, object]] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            body = json.loads(http_request.data.decode("utf-8"))
            captured.append(body)
            if len(captured) == 1:
                error_payload = {
                    "error": {
                        "code": "invalid_parameter_error",
                        "message": (
                            "<400> InternalError.Algo.InvalidParameter: "
                            "The tool_choice parameter does not support being set "
                            "to required or object in thinking mode"
                        ),
                        "type": "invalid_request_error",
                    }
                }
                raise HTTPError(
                    url=http_request.full_url,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(json.dumps(error_payload).encode("utf-8")),
                )
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(len(captured), 2)
        self.assertEqual(
            captured[0].get("tool_choice"),
            {"type": "function", "function": {"name": "submit_output"}},
        )
        self.assertEqual(captured[1].get("tool_choice"), "auto")
        self.assertEqual(
            dict(response.telemetry or {})
            .get("normalization", {})
            .get("provider_retry_override"),
            "tool_choice_retry_to_auto",
        )

    def test_openai_dashscope_qwen_coding_intl_retries_submit_output_target_to_auto_after_provider_error(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "qwen3.5-plus",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "qwen3.5-plus",
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        captured: list[dict[str, object]] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            body = json.loads(http_request.data.decode("utf-8"))
            captured.append(body)
            if len(captured) == 1:
                error_payload = {
                    "error": {
                        "code": "invalid_parameter_error",
                        "message": (
                            "<400> InternalError.Algo.InvalidParameter: "
                            "The tool_choice parameter does not support being set "
                            "to required or object in thinking mode"
                        ),
                        "type": "invalid_request_error",
                    }
                }
                raise HTTPError(
                    url=http_request.full_url,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(json.dumps(error_payload).encode("utf-8")),
                )
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(len(captured), 2)
        self.assertEqual(
            captured[0].get("tool_choice"),
            {"type": "function", "function": {"name": "submit_output"}},
        )
        self.assertEqual(captured[1].get("tool_choice"), "auto")
        self.assertEqual(
            dict(response.telemetry or {})
            .get("normalization", {})
            .get("provider_retry_override"),
            "tool_choice_retry_to_auto",
        )

    def test_openai_dashscope_minimax_recovers_submit_output_from_structured_xml_envelope(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "return structured output",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "submit_output"},
                },
            }
        )
        payload = {
            "model": "MiniMax-M2.5",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            "<minimax:tool_call>"
                            '<invoke name="submit_output">'
                            '<param name="mode">respond</param>'
                            '<param name="confidence">1.0</param>'
                            '<param name="reason_code">greeting</param>'
                            '<param name="sub_intents">[]</param>'
                            '<param name="rationale"></param>'
                            '<param name="answer">hello</param>'
                            "</invoke>"
                            "</minimax:tool_call>"
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "submit_output")
        self.assertEqual(response.output_text, "")
        self.assertEqual(
            response.telemetry.get("normalization", {}).get("tool_call_source"),
            "message.content",
        )
        self.assertEqual(
            (
                response.telemetry.get("normalization", {}).get(
                    "tool_call_parse_metadata"
                )
                or {}
            ).get("fallback_parse_mode"),
            "minimax_xml",
        )

    def test_openai_minimax_retries_empty_payload_once_with_visible_output_instruction(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "name": "web.search",
                        "description": "search",
                        "input_schema": {"type": "object"},
                    }
                ],
            }
        )
        captured: list[dict[str, object]] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            body = json.loads(http_request.data.decode("utf-8"))
            captured.append(body)
            if len(captured) == 1:
                return _FakeHTTPResponse(
                    {
                        "model": "MiniMax-M2.5",
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": "",
                                    "reasoning": "I found the answer.",
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                        },
                    }
                )
            return _FakeHTTPResponse(
                {
                    "model": "MiniMax-M2.5",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "visible answer"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 3,
                        "total_tokens": 7,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "visible answer")
        self.assertEqual(len(captured), 2)
        retry_messages = captured[1].get("messages") or []
        system_messages = [
            item
            for item in retry_messages
            if isinstance(item, dict) and str(item.get("role", "")).strip() == "system"
        ]
        self.assertEqual(len(system_messages), 1)
        self.assertEqual(retry_messages[0], system_messages[0])
        self.assertIn(
            "Native tool-calling contract",
            str(system_messages[0].get("content", "")),
        )
        self.assertIn(
            "Never leave the assistant message empty",
            str(system_messages[0].get("content", "")),
        )
        normalization = dict(response.telemetry or {}).get("normalization", {})
        self.assertEqual(
            normalization.get("request_compat_profile"), "minimax_openai_compat"
        )
        self.assertIs(normalization.get("empty_payload_retry_used"), True)

    def test_openai_minimax_empty_tool_retry_names_visible_activation_control(
        self,
    ) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [{"role": "user", "content": "write the file"}],
                "tools": [
                    {
                        "name": "file.read",
                        "description": "read",
                        "input_schema": {"type": "object"},
                    },
                    {
                        "name": "tool.request",
                        "description": "activate",
                        "input_schema": {"type": "object"},
                    },
                ],
            }
        )
        captured: list[dict[str, object]] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured.append(json.loads(http_request.data.decode("utf-8")))
            tool_name = "file_write" if len(captured) == 1 else "tool_request"
            arguments = (
                {"path": "result.txt", "content": "done"}
                if len(captured) == 1
                else {"tool_name": "file.write"}
            )
            return _FakeHTTPResponse(
                {
                    "model": "MiniMax-M2.7",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"call-{len(captured)}",
                                        "type": "function",
                                        "function": {
                                            "name": tool_name,
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                        "total_tokens": 5,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual([call.name for call in response.tool_calls], ["tool.request"])
        retry_system = str(captured[1]["messages"][0]["content"])
        self.assertIn("visible tools: file.read, tool.request", retry_system)
        self.assertIn("provider-safe tool_request", retry_system)

    def test_openrouter_does_not_parse_fallback_tool_calls(self) -> None:
        provider = OpenRouterProvider()
        request = LLMRequest.model_validate(
            {
                "model": "openai/gpt-4.1-mini",
                "messages": [{"role": "user", "content": "weather"}],
                "tools": [
                    {"name": "weather", "description": "Lookup", "input_schema": {}}
                ],
            }
        )
        payload = {
            "model": "openai/gpt-4.1-mini",
            "choices": [
                {
                    "message": {
                        "content": '{"tool_calls":[{"name":"weather","arguments":{"location":"SF"}}]}'
                    }
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "tool_call_strategy": "fallback",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.tool_calls, [])
        self.assertEqual(
            response.output_text,
            '{"tool_calls":[{"name":"weather","arguments":{"location":"SF"}}]}',
        )
        normalization = response.telemetry.get("normalization", {})
        self.assertEqual(normalization.get("tool_call_source"), "none")
        self.assertEqual(
            normalization.get("tool_call_skipped_fallback_sources"),
            ["message.content"],
        )

    def test_anthropic_parses_text_and_usage(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "Hello from Anthropic"}],
            "usage": {"input_tokens": 10, "output_tokens": 4},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {"api_key": "test-key", "base_url": "https://api.anthropic.com/v1"},
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "Hello from Anthropic")
        self.assertEqual(response.usage.total_tokens, 14)

    def test_anthropic_request_output_limits_override_config(self) -> None:
        provider = AnthropicProvider()
        response = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "Hello"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        for request_limit in (333, 2048):
            with self.subTest(request_limit=request_limit):
                request = LLMRequest(
                    messages=[Message(role="user", content="hello")],
                    max_output_tokens=request_limit,
                )
                with patch(
                    "openminion.modules.llm.providers.anthropic.adapter._http_json_post",
                    return_value=response,
                ) as post:
                    provider.complete(
                        request,
                        {
                            "api_key": "test-key",
                            "base_url": "https://api.anthropic.com/v1",
                            "max_tokens": 512,
                        },
                    )

                self.assertEqual(
                    post.call_args.kwargs["payload"]["max_tokens"], request_limit
                )

    def test_anthropic_config_output_limit_is_fallback(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest(messages=[Message(role="user", content="hello")])
        response = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "Hello"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        with patch(
            "openminion.modules.llm.providers.anthropic.adapter._http_json_post",
            return_value=response,
        ) as post:
            provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "max_tokens": 512,
                },
            )

        self.assertEqual(post.call_args.kwargs["payload"]["max_tokens"], 512)

    def test_anthropic_hybrid_parses_fallback_tool_markup(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.7",
                "messages": [{"role": "user", "content": "search"}],
                "tools": [
                    {
                        "name": "web.search",
                        "description": "Search the web",
                        "input_schema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    }
                ],
            }
        )
        payload = {
            "model": "MiniMax-M2.7",
            "content": [
                {
                    "type": "text",
                    "text": (
                        '<tool name="web_search">'
                        '<parameter name="query">current news</parameter>'
                        "</tool>"
                    ),
                }
            ],
            "usage": {"input_tokens": 5, "output_tokens": 7},
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.minimax.io/anthropic/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertEqual(response.output_text, "")
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "web.search")
        self.assertEqual(response.tool_calls[0].arguments, {"query": "current news"})

    def test_anthropic_two_turn_tools_round_trip_and_name_restore(self) -> None:
        provider = AnthropicProvider()
        tools = [
            {
                "name": "web.search",
                "description": "Search the web",
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
            {"name": "weather", "description": "Weather", "input_schema": {}},
        ]
        first_request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "lookup"}],
                "tools": tools,
                "tool_choice": "required",
            }
        )
        first_payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "web_search",
                    "input": {"query": "openminion"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_2",
                    "name": "weather",
                    "input": {"location": "SF"},
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 4},
            "stop_reason": "tool_use",
        }
        captured: list[dict[str, Any]] = []

        def _capture_first(http_request, timeout=None):
            del timeout
            captured.append(json.loads(http_request.data.decode("utf-8")))
            return _FakeHTTPResponse(first_payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_capture_first,
        ):
            first_response = provider.complete(
                first_request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "tool_call_strategy": "native",
                },
            )

        self.assertEqual(
            [tool["name"] for tool in captured[0]["tools"]], ["web_search", "weather"]
        )
        self.assertEqual(captured[0]["tool_choice"], {"type": "any"})
        self.assertEqual(
            [call.name for call in first_response.tool_calls],
            ["web.search", "weather"],
        )
        self.assertEqual(first_response.tool_calls[0].id, "toolu_1")
        self.assertEqual(first_response.tool_calls[0].arguments["query"], "openminion")

        assistant = first_response.assistant_messages[0]
        second_request = LLMRequest(
            messages=[
                assistant,
                Message(
                    role="tool",
                    content="search result",
                    meta={
                        "tool_call_id": "toolu_1",
                        "tool_name": "web.search",
                        "tool_arguments": {"query": "openminion"},
                    },
                ),
                Message(
                    role="tool",
                    content="weather failed",
                    meta={
                        "tool_call_id": "toolu_2",
                        "tool_name": "weather",
                        "tool_arguments": {"location": "SF"},
                        "is_error": True,
                    },
                ),
            ],
            tools=first_request.tools,
        )
        final_payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "Final answer"}],
            "usage": {"input_tokens": 14, "output_tokens": 3},
            "stop_reason": "end_turn",
        }

        def _capture_second(http_request, timeout=None):
            del timeout
            captured.append(json.loads(http_request.data.decode("utf-8")))
            return _FakeHTTPResponse(final_payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_capture_second,
        ):
            final_response = provider.complete(
                second_request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "tool_call_strategy": "native",
                },
            )

        self.assertEqual(final_response.output_text, "Final answer")
        messages = captured[1]["messages"]
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual(
            [block["name"] for block in messages[0]["content"]],
            ["web_search", "weather"],
        )
        self.assertEqual(messages[1]["role"], "user")
        tool_results = messages[1]["content"]
        self.assertEqual(
            [block["tool_use_id"] for block in tool_results], ["toolu_1", "toolu_2"]
        )
        self.assertTrue(tool_results[1]["is_error"])

    def test_anthropic_tool_choice_mappings(self) -> None:
        provider = AnthropicProvider()
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        cases = [
            ("auto", {"type": "auto"}),
            ("required", {"type": "any"}),
            ("none", {"type": "none"}),
            ({"name": "web.search"}, {"type": "tool", "name": "web_search"}),
        ]
        for tool_choice, expected in cases:
            with self.subTest(tool_choice=tool_choice):
                captured: dict[str, Any] = {}

                def _fake_urlopen(http_request, timeout=None):
                    del timeout
                    captured["body"] = json.loads(http_request.data.decode("utf-8"))
                    return _FakeHTTPResponse(payload)

                request = LLMRequest.model_validate(
                    {
                        "messages": [{"role": "user", "content": "lookup"}],
                        "tools": [
                            {
                                "name": "web.search",
                                "description": "Search",
                                "input_schema": {},
                            }
                        ],
                        "tool_choice": tool_choice,
                    }
                )
                with patch(
                    "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                    side_effect=_fake_urlopen,
                ):
                    provider.complete(
                        request,
                        {
                            "api_key": "test-key",
                            "base_url": "https://api.anthropic.com/v1",
                            "tool_call_strategy": "native",
                        },
                    )

                self.assertEqual(captured["body"]["tool_choice"], expected)

    def test_anthropic_rejects_dotted_tool_name_collision(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "lookup"}],
                "tools": [
                    {"name": "web.search", "description": "Search", "input_schema": {}},
                    {"name": "web/search", "description": "Search", "input_schema": {}},
                ],
                "tool_choice": "auto",
            }
        )
        with self.assertRaises(LLMCtlError) as error:
            provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "tool_call_strategy": "native",
                },
            )
        self.assertEqual(error.exception.code, "INVALID_ARGUMENT")
        self.assertEqual(error.exception.details["external_name"], "web_search")

    def test_anthropic_malformed_tool_input_is_typed_tool_error(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "lookup"}],
                "tools": [
                    {"name": "weather", "description": "Weather", "input_schema": {}}
                ],
            }
        )
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_bad",
                    "name": "weather",
                    "input": "not-an-object",
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "tool_use",
        }
        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "tool_call_strategy": "native",
                },
            )
        self.assertEqual(response.tool_calls[0].status, "error")
        self.assertIn("must be an object", response.tool_calls[0].error)

    def test_anthropic_stream_yields_text_deltas_and_ignores_unknown_events(
        self,
    ) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )
        lines = [
            "event: ping",
            'data: {"type":"ping"}',
            "event: content_block_delta",
            'data: {"delta":{"type":"text_delta","text":"Hi"}}',
            "event: content_block_delta",
            'data: {"delta":{"type":"text_delta","text":"!"}}',
            "event: message_stop",
            'data: {"type":"message_stop"}',
        ]
        with patch(
            "openminion.modules.llm.providers.anthropic.adapter.iter_sse_post_lines",
            return_value=iter(lines),
        ):
            events = list(
                provider.stream(
                    request,
                    {
                        "api_key": "test-key",
                        "base_url": "https://api.anthropic.com/v1",
                    },
                )
            )
        self.assertEqual(
            [event.delta_text for event in events if event.delta_text], ["Hi", "!"]
        )
        self.assertEqual(events[-1].type, "done")

    def test_anthropic_stream_uses_request_output_limit(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest(
            messages=[Message(role="user", content="hello")],
            max_output_tokens=2048,
        )
        with patch(
            "openminion.modules.llm.providers.anthropic.adapter.iter_sse_post_lines",
            return_value=iter(["event: message_stop", 'data: {"type":"message_stop"}']),
        ) as stream:
            events = list(
                provider.stream(
                    request,
                    {
                        "api_key": "test-key",
                        "base_url": "https://api.anthropic.com/v1",
                        "max_tokens": 512,
                    },
                )
            )

        self.assertEqual(stream.call_args.kwargs["payload"]["max_tokens"], 2048)
        self.assertEqual(events[-1].type, "done")

    def test_anthropic_stream_malformed_recognized_event_has_stable_detail(
        self,
    ) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )
        with patch(
            "openminion.modules.llm.providers.anthropic.adapter.iter_sse_post_lines",
            return_value=iter(["event: content_block_delta", "data: {bad-json"]),
        ):
            events = list(
                provider.stream(
                    request,
                    {
                        "api_key": "test-key",
                        "base_url": "https://api.anthropic.com/v1",
                    },
                )
            )
        self.assertEqual([event.type for event in events], ["error", "done"])
        assert events[0].error is not None
        self.assertEqual(
            events[0].error.details["stream_event_type"],
            "content_block_delta",
        )

    def test_anthropic_tool_stream_uses_complete_to_stream_fallback(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "lookup"}],
                "tools": [
                    {"name": "weather", "description": "Weather", "input_schema": {}}
                ],
            }
        )
        payload = {
            "model": "claude-3-5-sonnet-latest",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "weather",
                    "input": {"location": "SF"},
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "tool_use",
        }
        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            events = list(
                provider.stream(
                    request,
                    {
                        "api_key": "test-key",
                        "base_url": "https://api.anthropic.com/v1",
                        "tool_call_strategy": "native",
                    },
                )
            )
        self.assertEqual([event.type for event in events], ["delta", "done"])
        assert events[0].tool_call is not None
        self.assertEqual(events[0].tool_call.name, "weather")

    def test_anthropic_sonnet_5_rejects_sampling_overrides(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {
                "model": "claude-sonnet-5",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.2,
                "top_p": 0.8,
            }
        )

        with self.assertRaises(LLMCtlError) as error:
            provider.complete(
                request,
                {"api_key": "test-key", "base_url": "https://api.anthropic.com/v1"},
            )

        self.assertEqual(error.exception.code, "INVALID_ARGUMENT")
        self.assertEqual(
            error.exception.details["parameters"],
            ["temperature", "top_p"],
        )
        self.assertFalse(error.exception.details["retryable"])

    def test_ollama_does_not_parse_fallback_tool_call(self) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "weather"}],
                "tools": [
                    {"name": "weather", "description": "Lookup", "input_schema": {}}
                ],
            }
        )
        payload = {
            "model": "llama3.1",
            "message": {
                "role": "assistant",
                "content": '{"tool_calls":[{"name":"weather","arguments":{"city":"LA"}}]}',
            },
            "prompt_eval_count": 11,
            "eval_count": 7,
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "base_url": "http://127.0.0.1:11434",
                    "tool_call_strategy": "fallback",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.usage.total_tokens, 18)
        self.assertEqual(response.tool_calls, [])
        self.assertEqual(
            response.output_text,
            '{"tool_calls":[{"name":"weather","arguments":{"city":"LA"}}]}',
        )
        normalization = response.telemetry.get("normalization", {})
        self.assertEqual(normalization.get("tool_call_source"), "none")
        self.assertEqual(
            normalization.get("tool_call_skipped_fallback_sources"),
            ["message.content"],
        )

    def test_ollama_schema_only_submit_output_uses_format_and_parses_json(self) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "decide"}],
                "tools": [
                    {
                        "name": "submit_output",
                        "description": "Submit structured output",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string"},
                                "respond_kind": {"type": "string"},
                                "confidence": {"type": "number"},
                                "reason_code": {"type": "string"},
                            },
                            "required": [
                                "mode",
                                "respond_kind",
                                "confidence",
                                "reason_code",
                            ],
                            "additionalProperties": False,
                        },
                    }
                ],
                "tool_choice": {"name": "submit_output"},
            }
        )
        payload = {
            "model": "kimi-k2.5",
            "message": {
                "role": "assistant",
                "content": (
                    '{"mode":"respond","respond_kind":"answer",'
                    '"confidence":0.98,"reason_code":"greeting"}'
                ),
            },
            "prompt_eval_count": 20,
            "eval_count": 8,
        }
        captured: dict[str, Any] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "base_url": "https://ollama.com",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(captured["body"]["format"]["type"], "object")
        self.assertNotIn("tools", captured["body"])
        instruction_messages = [
            str(item.get("content", ""))
            for item in captured["body"]["messages"]
            if item.get("role") == "system"
        ]
        combined_instruction = "\n".join(instruction_messages)
        self.assertIn("Allowed keys: mode, respond_kind", combined_instruction)
        self.assertIn(
            "Required keys: mode, respond_kind, confidence, reason_code.",
            combined_instruction,
        )
        self.assertIn(
            "Type hints: mode=string; respond_kind=string; confidence=number; reason_code=string.",
            combined_instruction,
        )
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "submit_output")
        self.assertEqual(response.tool_calls[0].arguments["mode"], "respond")
        self.assertEqual(
            response.telemetry.get("normalization", {}).get(
                "schema_only_submit_output"
            ),
            True,
        )

    def test_ollama_hybrid_sends_native_tools_and_parses_native_tool_calls(
        self,
    ) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "weather"}],
                "tools": [
                    {"name": "weather", "description": "Lookup", "input_schema": {}}
                ],
                "tool_choice": "auto",
            }
        )
        payload = {
            "model": "qwen3.5:397b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "weather",
                            "arguments": {"city": "Tokyo"},
                        }
                    }
                ],
            },
            "prompt_eval_count": 15,
            "eval_count": 4,
        }
        captured: dict[str, Any] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "base_url": "https://ollama.com",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertIn("tools", captured["body"])
        self.assertEqual(captured["body"]["tools"][0]["function"]["name"], "weather")
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].arguments.get("city"), "Tokyo")
        self.assertEqual(
            response.telemetry.get("normalization", {}).get("tool_call_source"),
            "native",
        )

    def test_ollama_sends_tool_history_arguments_as_objects(self) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [
                    {"role": "user", "content": "List files"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "name": "file.list_dir",
                                "arguments": {"path": "/"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": "README.md",
                        "tool_call_id": "call-1",
                    },
                    {"role": "user", "content": "Continue"},
                ]
            }
        )
        captured: dict[str, Any] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "gpt-oss:20b",
                    "message": {"role": "assistant", "content": "Done"},
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {"base_url": "http://127.0.0.1:11434"},
            )

        self.assertTrue(response.ok)
        assistant = captured["body"]["messages"][1]
        self.assertEqual(
            assistant["tool_calls"][0]["function"]["arguments"],
            {"path": "/"},
        )
        self.assertEqual(
            captured["body"]["messages"][2]["tool_call_id"],
            "call-1",
        )

    def test_ollama_preserves_native_tool_calls_from_minimax_trace_fixtures(
        self,
    ) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "what time is it in UTC?"}],
                "tools": [
                    {"name": "time", "description": "Lookup time", "input_schema": {}}
                ],
                "tool_choice": "auto",
            }
        )

        for fixture_name, expected_model in (
            ("ollamacloud_minimax_m2_5_step01_call01.json", "minimax-m2.5"),
            ("ollamacloud_minimax_m2_7_step01_call01.json", "minimax-m2.7"),
        ):
            with self.subTest(fixture=fixture_name):
                payload = _load_fixture_payload(fixture_name)
                with patch(
                    "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                    return_value=_FakeHTTPResponse(payload),
                ):
                    response = provider.complete(
                        request,
                        {
                            "base_url": "https://ollama.com",
                            "tool_call_strategy": "hybrid",
                        },
                    )

                self.assertTrue(response.ok)
                self.assertEqual(response.model, expected_model)
                self.assertEqual(len(response.tool_calls), 1)
                self.assertEqual(len(response.thinking), 1)
                self.assertTrue(response.thinking[0]["content"])
                self.assertEqual(response.tool_calls[0].name, "time")
                self.assertIsNone(response.tool_calls[0].arguments.get("timezone"))
                normalization = response.telemetry.get("normalization", {})
                self.assertEqual(normalization.get("tool_call_source"), "native")
                self.assertEqual(normalization.get("tool_call_native_call_count"), 1)
                self.assertEqual(
                    normalization.get("tool_call_skipped_fallback_sources"),
                    ["message.thinking"],
                )

    def test_anthropic_preserves_thinking_content_blocks(self) -> None:
        provider = AnthropicProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "think before answering"}]}
        )
        payload = {
            "model": "claude-4.6",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I should inspect the request carefully.",
                },
                {"type": "text", "text": "Done"},
            ],
            "usage": {"input_tokens": 4, "output_tokens": 6},
            "stop_reason": "end_turn",
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {"api_key": "test-key", "base_url": "https://api.anthropic.com/v1"},
            )

        assert len(response.thinking) == 1
        assert (
            response.thinking[0]["content"] == "I should inspect the request carefully."
        )

    def test_ollama_maps_minimal_thinking_profile_to_think_false(self) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {
                    "thinking": "minimal",
                    "thinking_reasoning_profile": "minimal",
                },
            }
        )
        payload = {
            "model": "kimi-k2.5",
            "message": {"role": "assistant", "content": "hello"},
            "prompt_eval_count": 5,
            "eval_count": 2,
        }
        captured: dict[str, Any] = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(payload)

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "base_url": "https://ollama.com",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(captured["body"]["think"], False)

    def test_ollama_hides_think_blocks_from_visible_output(self) -> None:
        provider = OllamaProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        payload = {
            "model": "kimi-k2.5",
            "message": {
                "role": "assistant",
                "content": (
                    "<think>\nThe user is greeting us.\n</think>\n\nhello from ollama"
                ),
            },
            "prompt_eval_count": 5,
            "eval_count": 2,
        }

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            return_value=_FakeHTTPResponse(payload),
        ):
            response = provider.complete(
                request,
                {
                    "base_url": "https://ollama.com",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "hello from ollama")
        self.assertNotIn("<think>", response.output_text)

    def test_cortensor_provider_completion_mode_maps_response(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        captured = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["url"] = str(getattr(http_request, "full_url", ""))
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"text": "hello from cortensor"}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v1/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "max_tokens": 1024,
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.model, "gpt-4.1-mini")
        self.assertEqual(response.output_text, "hello from cortensor")
        self.assertEqual(response.usage.total_tokens, 9)
        self.assertEqual(captured["url"], "https://router.example/api/v2/completions")
        self.assertEqual(captured["body"]["session_id"], 35)
        self.assertGreaterEqual(int(captured["body"]["max_tokens"]), 4096)

    def test_openrouter_provider_collapses_qwen_system_messages(self) -> None:
        provider = OpenRouterProvider()
        request = LLMRequest.model_validate(
            {
                "model": "qwen/qwen3.5-35b-a3b",
                "messages": [
                    {"role": "system", "content": "Primary system context."},
                    {"role": "system", "content": "Structured tool contract."},
                    {"role": "user", "content": "what time is it in UTC?"},
                ],
            }
        )
        captured = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "qwen/qwen3.5-35b-a3b",
                    "choices": [
                        {
                            "message": {"content": "hello from qwen"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        messages = captured["body"]["messages"]
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertIn("Primary system context.", messages[0]["content"])
        self.assertIn("Structured tool contract.", messages[0]["content"])

    def test_openai_provider_collapses_dashscope_minimax_system_messages(self) -> None:
        provider = OpenAIProvider()
        request = LLMRequest.model_validate(
            {
                "model": "MiniMax-M2.5",
                "messages": [
                    {"role": "system", "content": "Primary system context."},
                    {"role": "system", "content": "Structured tool contract."},
                    {"role": "user", "content": "what time is it in UTC?"},
                ],
            }
        )
        captured = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "MiniMax-M2.5",
                    "choices": [
                        {
                            "message": {"content": "hello from minimax"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "api_key": "test-key",
                    "base_url": "https://coding-intl.dashscope.aliyuncs.com/v1",
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        messages = captured["body"]["messages"]
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertIn("Primary system context.", messages[0]["content"])
        self.assertIn("Structured tool contract.", messages[0]["content"])

    def test_cortensor_completion_prompt_merges_system_sections(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are OpenMinion, a pragmatic assistant.",
                    },
                    {
                        "role": "system",
                        "content": "Agent canonical memory (cross-session): ...",
                    },
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "what's weather in hong kong?"},
                ],
                "tools": [
                    {
                        "name": "weather",
                        "description": "Lookup weather",
                        "input_schema": {},
                    }
                ],
                "metadata": {"tool_call_strategy": "hybrid"},
            }
        )

        prompt = provider._build_completion_prompt(  # noqa: SLF001 - intentional unit coverage
            request,
            tool_call_strategy="hybrid",
        )

        self.assertIn(
            "System instruction:\nYou are OpenMinion, a pragmatic assistant.", prompt
        )
        self.assertIn("Agent canonical memory (cross-session): ...", prompt)
        self.assertIn("Tool-calling contract:", prompt)
        self.assertNotIn("Conversation history:\nsystem:", prompt)
        self.assertIn("user: what's weather in hong kong?", prompt)
        self.assertTrue(prompt.rstrip().endswith("assistant:"))

    def test_cortensor_provider_auto_mode_falls_back_to_openai_chat_on_empty_completion_text(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        captured_urls: list[str] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            url = str(getattr(http_request, "full_url", ""))
            captured_urls.append(url)
            if url.endswith("/api/v2/completions"):
                return _FakeHTTPResponse({"choices": [{"text": ""}]})
            if url.endswith("/api/v2/chat/completions"):
                return _FakeHTTPResponse(
                    {
                        "model": "gpt-4.1-mini",
                        "choices": [{"message": {"content": "fallback chat text"}}],
                        "usage": {
                            "prompt_tokens": 5,
                            "completion_tokens": 4,
                            "total_tokens": 9,
                        },
                    }
                )
            raise AssertionError(f"Unexpected URL in test: {url}")

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "auto",
                    "session_id": 35,
                    "result_wait_attempts": 1,
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "fallback chat text")
        self.assertEqual(
            captured_urls,
            [
                "https://router.example/api/v2/completions",
                "https://router.example/api/v2/chat/completions",
            ],
        )

    def test_cortensor_provider_explicit_completion_mode_does_not_fallback_to_openai_chat(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        captured_urls: list[str] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            url = str(getattr(http_request, "full_url", ""))
            captured_urls.append(url)
            return _FakeHTTPResponse({"choices": [{"text": ""}]})

        with (
            patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_urlopen,
            ),
            self.assertRaisesRegex(LLMCtlError, "did not include text or tool calls"),
        ):
            provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "result_wait_attempts": 1,
                },
            )

        self.assertEqual(captured_urls, ["https://router.example/api/v2/completions"])

    def test_cortensor_provider_retries_empty_completion_payload_before_failing(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        attempts = {"count": 0}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            attempts["count"] += 1
            if attempts["count"] == 1:
                return _FakeHTTPResponse({"choices": [{"text": ""}]})
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"text": "hello after retry"}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "result_wait_attempts": 2,
                    "result_wait_interval_seconds": 0,
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "hello after retry")
        self.assertEqual(attempts["count"], 2)

    def test_cortensor_provider_extends_retries_for_offchain_result_pending(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        attempts = {"count": 0}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            attempts["count"] += 1
            if attempts["count"] < 4:
                return _FakeHTTPResponse(
                    {
                        "status": "ended",
                        "message": "No content",
                        "result_data": "urn:blob:v2:s3:akamai:test0:abc_result",
                    }
                )
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"text": "available after offchain delay"}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "result_wait_attempts": 2,
                    "result_wait_interval_seconds": 0,
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "available after offchain delay")
        # Confirms retry budget extended beyond configured result_wait_attempts=2.
        self.assertEqual(attempts["count"], 4)

    def test_cortensor_provider_extends_retries_when_offchain_urn_has_no_text(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        attempts = {"count": 0}

        def _fake_urlopen(http_request, timeout=None):
            del http_request, timeout
            attempts["count"] += 1
            if attempts["count"] < 4:
                return _FakeHTTPResponse(
                    {
                        "status": "ended",
                        "result_data": "urn:blob:v2:s3:akamai:test0:abc_result",
                    }
                )
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"text": "available after urn polling"}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "result_wait_attempts": 2,
                    "result_wait_interval_seconds": 0,
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.output_text, "available after urn polling")
        # Confirms retry budget extended beyond configured result_wait_attempts=2.
        self.assertEqual(attempts["count"], 4)

    def test_cortensor_provider_respects_request_max_output_tokens(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_output_tokens": 6000,
            }
        )
        captured = {}

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"text": "hello from cortensor"}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "max_tokens": 4096,
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(captured["body"]["max_tokens"], 6000)

    def test_cortensor_empty_payload_error_code(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )

        def _fake_urlopen(http_request, timeout=None):
            del timeout, http_request
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"message": {"role": "assistant", "content": ""}}],
                }
            )

        with (
            patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_urlopen,
            ),
            self.assertRaises(LLMCtlError) as ctx,
        ):
            provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "http://localhost:8080/api/v2/completions",
                    "api_mode": "openai_chat",
                },
            )

        self.assertEqual(ctx.exception.code, "EMPTY_PAYLOAD")
        self.assertTrue(ctx.exception.details.get("retryable"))

    def test_cortensor_malformed_payload_error_code(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )

        def _fake_urlopen(http_request, timeout=None):
            del timeout, http_request
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [{"message": None}],
                }
            )

        with (
            patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_urlopen,
            ),
            self.assertRaises(LLMCtlError) as ctx,
        ):
            provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "http://localhost:8080/api/v2/completions",
                    "api_mode": "openai_chat",
                },
            )

        self.assertEqual(ctx.exception.code, "MALFORMED_PAYLOAD")
        self.assertFalse(ctx.exception.details.get("retryable"))

    def test_cortensor_tool_call_only_valid(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"name": "weather", "description": "test tool"}],
            }
        )

        def _fake_urlopen(http_request, timeout=None):
            del timeout, http_request
            return _FakeHTTPResponse(
                {
                    "model": "gpt-4.1-mini",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_123",
                                        "type": "function",
                                        "function": {
                                            "name": "weather",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "http://localhost:8080/api/v2/completions",
                    "api_mode": "openai_chat",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "weather")
        self.assertEqual(
            response.telemetry.get("normalization", {}).get("tool_call_source"),
            "native",
        )

    def test_cortensor_completion_mode_fallback_tool_calls_by_strategy(
        self,
    ) -> None:
        provider = CortensorProvider()
        payload = {
            "model": "gpt-oss-20b",
            "choices": [
                {
                    "text": json.dumps(
                        {
                            "tool_calls": [
                                {
                                    "name": "weather",
                                    "arguments": {"location": "Tokyo"},
                                }
                            ]
                        }
                    ),
                    "finish_reason": "stop",
                }
            ],
        }

        def _fake_urlopen(http_request, timeout=None):
            del timeout, http_request
            return _FakeHTTPResponse(payload)

        cases = (
            (
                "hybrid",
                "hybrid",
                [{"name": "weather", "description": "test tool"}],
                "check Tokyo weather",
            ),
            (
                "native",
                "native",
                [{"name": "weather", "description": "test tool"}],
                "check Tokyo weather",
            ),
            ("no_tools", "hybrid", None, "show json example"),
        )
        for case_name, strategy, tools, prompt in cases:
            with self.subTest(case=case_name):
                request_data: dict[str, Any] = {
                    "messages": [{"role": "user", "content": prompt}],
                }
                if tools is not None:
                    request_data["tools"] = tools
                request = LLMRequest.model_validate(request_data)
                with patch(
                    "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                    side_effect=_fake_urlopen,
                ):
                    response = provider.complete(
                        request,
                        {
                            "model": "gpt-oss-20b",
                            "base_url": "https://router.example/api/v2/completions",
                            "api_mode": "cortensor_completion",
                            "session_id": 35,
                            "tool_call_strategy": strategy,
                        },
                    )
                self.assertTrue(response.ok)
                normalization = response.telemetry.get("normalization", {})
                if case_name == "hybrid":
                    self.assertEqual(len(response.tool_calls), 1)
                    self.assertEqual(response.tool_calls[0].name, "weather")
                    self.assertEqual(
                        response.tool_calls[0].arguments, {"location": "Tokyo"}
                    )
                    self.assertEqual(
                        normalization.get("tool_call_source"), "choice.text"
                    )
                elif case_name == "native":
                    self.assertEqual(response.tool_calls, [])
                    self.assertIn(
                        "choice.text",
                        normalization.get("tool_call_skipped_fallback_sources", []),
                    )
                else:
                    self.assertEqual(response.tool_calls, [])

    def test_cortensor_openai_chat_mode_passes_http_client_when_reuse_enabled(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        captured_clients: list[Any] = []

        def _fake_http_json_post(**kwargs: Any) -> dict[str, Any]:
            captured_clients.append(kwargs.get("http_client"))
            return {
                "model": "gpt-oss-20b",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            }

        with patch(
            "openminion.modules.llm.providers.cortensor.adapter._http_json_post",
            side_effect=_fake_http_json_post,
        ):
            enabled_response = provider.complete(
                request,
                {
                    "model": "gpt-oss-20b",
                    "base_url": "http://localhost:8080/api/v2/chat/completions",
                    "api_mode": "openai_chat",
                    "http_connection_reuse_enabled": True,
                },
            )
            disabled_response = provider.complete(
                request,
                {
                    "model": "gpt-oss-20b",
                    "base_url": "http://localhost:8080/api/v2/chat/completions",
                    "api_mode": "openai_chat",
                    "http_connection_reuse_enabled": False,
                },
            )

        self.assertTrue(enabled_response.ok)
        self.assertTrue(disabled_response.ok)
        self.assertIs(captured_clients[0], provider._http_client)
        self.assertIsNone(captured_clients[1])

    def test_cortensor_completion_strategy_propagation_and_metadata_precedence(
        self,
    ) -> None:
        provider = CortensorProvider()
        fallback_payload = {
            "model": "gpt-oss-20b",
            "choices": [
                {
                    "text": json.dumps(
                        {
                            "tool_calls": [
                                {
                                    "name": "weather",
                                    "arguments": {"location": "Tokyo"},
                                }
                            ]
                        }
                    ),
                    "finish_reason": "stop",
                }
            ],
        }
        healthy_payload = {
            "model": "gpt-oss-20b",
            "choices": [{"text": "healthy reply", "finish_reason": "stop"}],
        }
        weather_tools = [{"name": "weather", "description": "Lookup weather"}]
        cases = (
            (
                "default_omitted_strategy",
                {},
                None,
                weather_tools,
                True,
                fallback_payload,
            ),
            ("config_native", {}, "native", weather_tools, False, fallback_payload),
            ("config_hybrid", {}, "hybrid", weather_tools, True, fallback_payload),
            ("config_fallback", {}, "fallback", weather_tools, True, fallback_payload),
            (
                "metadata_native_overrides_config_hybrid",
                {"tool_call_strategy": "native"},
                "hybrid",
                weather_tools,
                False,
                fallback_payload,
            ),
            (
                "metadata_hybrid_overrides_config_native",
                {"tool_call_strategy": "hybrid"},
                "native",
                weather_tools,
                True,
                fallback_payload,
            ),
            (
                "healthy_no_tools_neighbor",
                {},
                "hybrid",
                None,
                False,
                healthy_payload,
            ),
        )
        for (
            case_name,
            metadata,
            config_strategy,
            tools,
            expect_fallback,
            response_body,
        ) in cases:
            with self.subTest(case=case_name):
                captured_prompts: list[str] = []

                def _fake_urlopen(http_request, timeout=None):
                    del timeout
                    body = json.loads(http_request.data.decode("utf-8"))
                    captured_prompts.append(str(body["prompt"]))
                    return _FakeHTTPResponse(response_body)

                request_data: dict[str, Any] = {
                    "messages": [{"role": "user", "content": "check Tokyo weather"}],
                    "metadata": metadata,
                }
                if tools is not None:
                    request_data["tools"] = tools
                request = LLMRequest.model_validate(request_data)
                config: dict[str, Any] = {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "cortensor_completion",
                    "session_id": 35,
                    "result_wait_attempts": 1,
                }
                if config_strategy is not None:
                    config["tool_call_strategy"] = config_strategy

                with patch(
                    "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                    side_effect=_fake_urlopen,
                ):
                    response = provider.complete(request, config)

                self.assertTrue(response.ok)
                self.assertEqual(len(captured_prompts), 1)
                prompt = captured_prompts[0]
                normalization = response.telemetry.get("normalization", {})
                if expect_fallback:
                    self.assertIn("Tool-calling contract:", prompt)
                    self.assertEqual(len(response.tool_calls), 1)
                    self.assertEqual(response.tool_calls[0].name, "weather")
                    self.assertEqual(
                        response.tool_calls[0].arguments, {"location": "Tokyo"}
                    )
                    self.assertEqual(
                        normalization.get("tool_call_source"), "choice.text"
                    )
                else:
                    self.assertNotIn("Tool-calling contract:", prompt)
                    self.assertEqual(response.tool_calls, [])
                    if tools is not None:
                        self.assertIn(
                            "choice.text",
                            normalization.get("tool_call_skipped_fallback_sources", []),
                        )
                    else:
                        self.assertEqual(response.output_text, "healthy reply")

    def test_cortensor_rejects_nonpositive_empty_result_max_attempts_without_http(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )

        for raw_limit in (0, -1, "0", "-2", False):
            with self.subTest(empty_result_max_attempts=raw_limit):
                calls = {"count": 0}

                def _fake_urlopen(http_request, timeout=None):
                    del http_request, timeout
                    calls["count"] += 1
                    raise AssertionError("HTTP transport should not be called")

                with (
                    patch(
                        "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                        side_effect=_fake_urlopen,
                    ),
                    self.assertRaises(LLMCtlError) as ctx,
                ):
                    provider.complete(
                        request,
                        {
                            "model": "gpt-oss-20b",
                            "base_url": "https://router.example/api/v2/completions",
                            "api_mode": "openai_chat",
                            "empty_result_max_attempts": raw_limit,
                        },
                    )

                self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
                self.assertIn("empty_result_max_attempts", ctx.exception.message)
                self.assertEqual(calls["count"], 0)

    def test_cortensor_empty_exhaustion_reports_truthful_attempts_and_transport_counts(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )
        cases = (
            (
                "chat_explicit_one_wait_one",
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "openai_chat",
                    "empty_result_max_attempts": 1,
                    "result_wait_attempts": 1,
                    "result_wait_interval_seconds": 0,
                },
                {"model": "gpt-oss-20b", "choices": [{"message": {"content": ""}}]},
                1,
                1,
                ["https://router.example/api/v2/chat/completions"],
            ),
            (
                "chat_explicit_one_default_lower_wait_three",
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "openai_chat",
                    "empty_result_max_attempts": 1,
                    "result_wait_interval_seconds": 0,
                },
                {"model": "gpt-oss-20b", "choices": [{"message": {"content": ""}}]},
                3,
                1,
                ["https://router.example/api/v2/chat/completions"] * 3,
            ),
            (
                "chat_explicit_two_wait_one",
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "openai_chat",
                    "empty_result_max_attempts": 2,
                    "result_wait_attempts": 1,
                    "result_wait_interval_seconds": 0,
                },
                {"model": "gpt-oss-20b", "choices": [{"message": {"content": ""}}]},
                2,
                2,
                ["https://router.example/api/v2/chat/completions"] * 2,
            ),
            (
                "chat_omitted_default_three_wait_one",
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "openai_chat",
                    "result_wait_attempts": 1,
                    "result_wait_interval_seconds": 0,
                },
                {"model": "gpt-oss-20b", "choices": [{"message": {"content": ""}}]},
                3,
                3,
                ["https://router.example/api/v2/chat/completions"] * 3,
            ),
            (
                "auto_mode_attempt_budget_one_skips_extra_chat_fallback",
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "auto",
                    "session_id": 35,
                    "empty_result_max_attempts": 1,
                    "result_wait_attempts": 1,
                    "result_wait_interval_seconds": 0,
                },
                {"model": "gpt-oss-20b", "choices": [{"text": ""}]},
                1,
                1,
                ["https://router.example/api/v2/completions"],
            ),
        )
        for (
            case_name,
            config,
            empty_body,
            expected_posts,
            expected_outer_attempts,
            expected_urls,
        ) in cases:
            with self.subTest(case=case_name):
                captured_urls: list[str] = []

                def _fake_urlopen(http_request, timeout=None):
                    del timeout
                    captured_urls.append(str(getattr(http_request, "full_url", "")))
                    return _FakeHTTPResponse(empty_body)

                with (
                    patch(
                        "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                        side_effect=_fake_urlopen,
                    ),
                    patch(
                        "openminion.modules.llm.providers.cortensor.adapter.time.sleep"
                    ),
                    self.assertRaises(LLMCtlError) as ctx,
                ):
                    provider.complete(request, config)

                self.assertEqual(len(captured_urls), expected_posts)
                self.assertEqual(captured_urls, expected_urls)
                self.assertEqual(ctx.exception.code, "EMPTY_PAYLOAD")
                self.assertIs(ctx.exception.details.get("retryable"), True)
                self.assertEqual(
                    ctx.exception.details.get("attempts"), expected_outer_attempts
                )
                trace_id = ctx.exception.details.get("trace_id")
                self.assertIsInstance(trace_id, str)
                self.assertEqual(len(trace_id), 8)
                self.assertIn(
                    f"after {expected_outer_attempts} attempts", ctx.exception.message
                )
                self.assertIn(f"trace_id={trace_id}", ctx.exception.message)

    def test_cortensor_preserves_malformed_error_and_cancellation_intact(self) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )

        malformed_posts = {"count": 0}

        def _fake_malformed(http_request, timeout=None):
            del http_request, timeout
            malformed_posts["count"] += 1
            return _FakeHTTPResponse(
                {"model": "gpt-oss-20b", "choices": [{"message": None}]}
            )

        with (
            patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_malformed,
            ),
            self.assertRaises(LLMCtlError) as malformed_ctx,
        ):
            provider.complete(
                request,
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/chat/completions",
                    "api_mode": "openai_chat",
                    "empty_result_max_attempts": 2,
                    "result_wait_attempts": 1,
                },
            )

        self.assertEqual(malformed_posts["count"], 1)
        self.assertEqual(malformed_ctx.exception.code, "MALFORMED_PAYLOAD")
        self.assertEqual(malformed_ctx.exception.details, {"retryable": False})

        cancelled_posts = {"count": 0}

        def _fake_cancelled(http_request, timeout=None):
            del http_request, timeout
            cancelled_posts["count"] += 1
            raise asyncio.CancelledError("Turn cancelled.")

        with (
            patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_cancelled,
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            provider.complete(
                request,
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/chat/completions",
                    "api_mode": "openai_chat",
                    "empty_result_max_attempts": 3,
                    "result_wait_attempts": 3,
                },
            )

        self.assertEqual(cancelled_posts["count"], 1)

    def test_cortensor_openai_chat_metadata_tool_call_strategy_precedence(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "check Tokyo weather"}],
                "tools": [{"name": "weather", "description": "Lookup weather"}],
                "metadata": {"tool_call_strategy": "native"},
            }
        )
        captured_bodies: list[dict[str, Any]] = []

        def _fake_urlopen(http_request, timeout=None):
            del timeout
            captured_bodies.append(json.loads(http_request.data.decode("utf-8")))
            return _FakeHTTPResponse(
                {
                    "model": "gpt-oss-20b",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "tool_calls": [
                                            {
                                                "name": "weather",
                                                "arguments": {"location": "Tokyo"},
                                            }
                                        ]
                                    }
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        with patch(
            "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
            side_effect=_fake_urlopen,
        ):
            response = provider.complete(
                request,
                {
                    "model": "gpt-oss-20b",
                    "base_url": "https://router.example/api/v2/completions",
                    "api_mode": "openai_chat",
                    "result_wait_attempts": 1,
                    "tool_call_strategy": "hybrid",
                },
            )

        self.assertTrue(response.ok)
        self.assertEqual(len(captured_bodies), 1)
        body = captured_bodies[0]
        self.assertIn("tools", body)
        serialized_messages = json.dumps(body["messages"])
        self.assertNotIn("Tool-calling contract:", serialized_messages)
        self.assertEqual(response.tool_calls, [])
        self.assertIn(
            "message.content",
            response.telemetry.get("normalization", {}).get(
                "tool_call_skipped_fallback_sources", []
            ),
        )

    def test_cortensor_auto_mode_fallback_exhaustion_and_success_neighbor(
        self,
    ) -> None:
        provider = CortensorProvider()
        request = LLMRequest.model_validate(
            {"messages": [{"role": "user", "content": "hello"}]}
        )
        completion_url = "https://router.example/api/v2/completions"
        chat_url = "https://router.example/api/v2/chat/completions"

        exhaustion_cases = (
            ("limit_2_wait_1", 2, 1, [completion_url, chat_url]),
            ("limit_3_wait_1", 3, 1, [completion_url, chat_url]),
            (
                "limit_2_default_wait_3",
                2,
                None,
                [completion_url] * 3 + [chat_url] * 3,
            ),
        )
        for case_name, max_attempts, wait_attempts, expected_urls in exhaustion_cases:
            with self.subTest(case=case_name):
                captured_urls: list[str] = []

                def _fake_empty_fallback(http_request, timeout=None):
                    del timeout
                    url = str(getattr(http_request, "full_url", ""))
                    captured_urls.append(url)
                    if url == completion_url:
                        return _FakeHTTPResponse({"choices": [{"text": ""}]})
                    if url == chat_url:
                        return _FakeHTTPResponse(
                            {"choices": [{"message": {"content": ""}}]}
                        )
                    raise AssertionError(f"Unexpected URL in test: {url}")

                config: dict[str, Any] = {
                    "model": "gpt-oss-20b",
                    "base_url": completion_url,
                    "api_mode": "auto",
                    "session_id": 35,
                    "empty_result_max_attempts": max_attempts,
                    "result_wait_interval_seconds": 0,
                }
                if wait_attempts is not None:
                    config["result_wait_attempts"] = wait_attempts

                with (
                    patch(
                        "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                        side_effect=_fake_empty_fallback,
                    ),
                    patch(
                        "openminion.modules.llm.providers.cortensor.adapter.time.sleep"
                    ),
                    self.assertRaises(LLMCtlError) as ctx,
                ):
                    provider.complete(request, config)

                self.assertEqual(captured_urls, expected_urls)
                self.assertEqual(ctx.exception.code, "EMPTY_PAYLOAD")
                self.assertIs(ctx.exception.details.get("retryable"), True)
                self.assertEqual(ctx.exception.details.get("attempts"), 2)
                trace_id = ctx.exception.details.get("trace_id")
                self.assertIsInstance(trace_id, str)
                self.assertEqual(len(trace_id), 8)
                self.assertIn("after 2 attempts", ctx.exception.message)
                self.assertIn(f"trace_id={trace_id}", ctx.exception.message)

        with self.subTest(case="successful_chat_fallback_neighbor"):
            captured_urls = []

            def _fake_success_fallback(http_request, timeout=None):
                del timeout
                url = str(getattr(http_request, "full_url", ""))
                captured_urls.append(url)
                if url == completion_url:
                    return _FakeHTTPResponse({"choices": [{"text": ""}]})
                if url == chat_url:
                    return _FakeHTTPResponse(
                        {
                            "model": "gpt-oss-20b",
                            "choices": [{"message": {"content": "fallback chat text"}}],
                            "usage": {
                                "prompt_tokens": 5,
                                "completion_tokens": 4,
                                "total_tokens": 9,
                            },
                        }
                    )
                raise AssertionError(f"Unexpected URL in test: {url}")

            with patch(
                "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                side_effect=_fake_success_fallback,
            ):
                response = provider.complete(
                    request,
                    {
                        "model": "gpt-oss-20b",
                        "base_url": completion_url,
                        "api_mode": "auto",
                        "session_id": 35,
                        "empty_result_max_attempts": 2,
                        "result_wait_attempts": 1,
                        "result_wait_interval_seconds": 0,
                    },
                )

            self.assertTrue(response.ok)
            self.assertEqual(response.output_text, "fallback chat text")
            self.assertEqual(captured_urls, [completion_url, chat_url])
            self.assertEqual(response.telemetry.get("attempt"), 2)
            self.assertEqual(response.telemetry.get("empty_reason"), "EMPTY_PAYLOAD")
            self.assertEqual(response.telemetry.get("final_outcome"), "success")

        with self.subTest(case="fallback_cancellation_intact"):
            captured_urls = []

            def _fake_cancel_fallback(http_request, timeout=None):
                del timeout
                url = str(getattr(http_request, "full_url", ""))
                captured_urls.append(url)
                if url == completion_url:
                    return _FakeHTTPResponse({"choices": [{"text": ""}]})
                if url == chat_url:
                    raise asyncio.CancelledError("Turn cancelled.")
                raise AssertionError(f"Unexpected URL in test: {url}")

            with (
                patch(
                    "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
                    side_effect=_fake_cancel_fallback,
                ),
                self.assertRaises(asyncio.CancelledError),
            ):
                provider.complete(
                    request,
                    {
                        "model": "gpt-oss-20b",
                        "base_url": completion_url,
                        "api_mode": "auto",
                        "session_id": 35,
                        "empty_result_max_attempts": 2,
                        "result_wait_attempts": 1,
                        "result_wait_interval_seconds": 0,
                    },
                )

            self.assertEqual(captured_urls, [completion_url, chat_url])
