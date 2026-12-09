"""Offline component-only documentation example for issue #1042 (v2).

Binding: openminion/openminion dev @ 278d7978
(278d7978240163da68a870a926342bf3e71979c9). The earlier v1 note bound
a9a798c2 to dev; a9a798c2 is main, not dev. Corrected here.

Scope, stated exactly: this file checks three separate components offline.
It does NOT drive a runtime turn and makes no claim about a turn
outcome. The scripted closure-judge payload is only
validated against the public ClosureJudgment schema. For the real-runtime
version, see tests/runtime/test_example_1042_runtime.py.

1. Registration  - a fresh runtime config builds the local compatible-HTTP
                   provider; the runtime factory still rejects `stub`.
2. Permission    - a destructive tool invocation requires confirmation under
                   enforce mode; a hash-bound single-use grant allows it once.
3. Judge payload - the scripted closure-judge payload validates against the
                   public ClosureJudgment schema fields.

Non-goals (per maintainer triage): no public `stub` registration, no new
fixture framework, judge/defaults unchanged, no production fallback.
Brain/core hold is not cleared by this documentation example.
Run: python -m pytest tests/test_example_1042_component.py -q
(offline; HTTP is faked in-process)
"""

import json
import logging
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.base.config.core import AgentProfileConfig
from openminion.modules.brain.schemas.closure import ClosureJudgment
from openminion.modules.llm.providers.adapters import OpenAIProvider
from openminion.modules.llm.providers.base import ProviderError
from openminion.modules.llm.providers.factory import build_provider
from openminion.modules.llm.schemas import LLMRequest
from openminion.modules.policy.models import (
    PolicyConfig,
    PolicyGrantInput,
    stable_invocation_hash,
)
from openminion.modules.policy.runtime.service import PolicyCtl


class _FakeHTTPResponse:
    """Same fake-HTTP fixture pattern as tests/llm/test_providers_http.py."""

    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None


def _fresh_config(provider="openai"):
    # Explicit fresh runtime config: no inherited defaults beyond a new
    # OpenMinionConfig, one named agent, local compatible endpoint.
    config = OpenMinionConfig()
    agent = AgentProfileConfig(name="openminion")
    agent.provider = provider
    agent.default_channel = "console"
    config.agents = {"openminion": agent}
    config.default_agent = "openminion"
    config.providers.openai.api_key = "test-key"
    config.providers.openai.base_url = "http://127.0.0.1:8080/v1"
    return config


# --- 1. Registration -------------------------------------------------------

def test_registration_local_compatible_provider_builds():
    provider = build_provider(
        _fresh_config(), logger=logging.getLogger("example-1042")
    )
    try:
        assert provider.name == "openai"
        assert provider._provider_config["base_url"] == "http://127.0.0.1:8080/v1"
    finally:
        provider.close()


def test_registration_stub_still_rejected_at_runtime_level():
    # Current documented behavior, asserted not changed: `stub` is registered
    # only in the lower-level LLM module, not the runtime factory.
    with pytest.raises(ProviderError):
        build_provider(
            _fresh_config(provider="stub"),
            logger=logging.getLogger("example-1042"),
        )


def test_scripted_tool_call_response_parses_offline():
    payload = {
        "model": "local-model",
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
                                "name": "fs.write",
                                "arguments": '{"path": "/tmp/example.txt"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    request = LLMRequest.model_validate(
        {
            "model": "local-model",
            "messages": [{"role": "user", "content": "write the example file"}],
            "tools": [
                {"name": "fs.write", "description": "Write a file", "input_schema": {}}
            ],
            "tool_choice": "required",
        }
    )
    with patch(
        "openminion.modules.llm.providers.adapters.urllib_request.urlopen",
        return_value=_FakeHTTPResponse(payload),
    ):
        response = OpenAIProvider().complete(
            request,
            {
                "api_key": "test-key",
                "base_url": "http://127.0.0.1:8080/v1",
                "tool_call_strategy": "native",
            },
        )
    assert response.ok
    assert [call.name for call in response.tool_calls] == ["fs.write"]


# --- 2. Permission / approval ----------------------------------------------

def _destructive_invocation():
    # Mirrors tests/policy/test_policy_service.py::_invocation.
    return {"tool": "fs", "method": "rm", "args": {"path": "/tmp/example.txt"}}


def _ctx():
    # Mirrors tests/policy/test_policy_service.py::_ctx exactly.
    return {
        "trace_id": "trace-1",
        "session_id": "sess-1",
        "agent_id": "agent-1",
        "subject_id": "local",
    }


def test_permission_destructive_requires_confirmation_then_single_use_grant():
    with tempfile.TemporaryDirectory() as tmp:
        ctl = PolicyCtl.with_sqlite(
            Path(tmp) / "policy.db", config=PolicyConfig(mode="enforce")
        )
        try:
            # No grant -> confirmation required; this component check does not
            # execute any tool, so no effect is claimed here.
            denied = ctl.check(_destructive_invocation(), _ctx())
            assert denied.decision == "REQUIRE_CONFIRM"

            # Hash-bound single-use grant allows exactly once at policy level.
            ctl.create_grant(
                PolicyGrantInput(
                    effect="allow",
                    tool="fs",
                    method="rm",
                    duration_type="once",
                    invocation_hash=stable_invocation_hash(
                        tool="fs",
                        method="rm",
                        args=_destructive_invocation()["args"],
                    ),
                )
            )
            assert ctl.check(_destructive_invocation(), _ctx()).decision == "ALLOW"
            assert (
                ctl.check(_destructive_invocation(), _ctx()).decision
                == "REQUIRE_CONFIRM"
            )
        finally:
            ctl.close()


# --- 3. Scripted judge payload (schema validation only) ---------------------

def test_scripted_judge_payload_validates_against_closure_schema():
    # Schema validation only: this asserts the scripted payload matches the
    # public ClosureJudgment field contract (modules/brain/schemas/closure.py).
    # It does not run the runtime closure gate and makes no claim about a
    # turn outcome. The runtime version covers the gate in a real turn.
    scripted_judge_output = {
        "satisfied": True,
        "reason": "Tool executed after approval; goal met.",
        "next_action": "close",
        "final_answer": "Done as requested.",
        "memory_use_refs": [],
        "mutation_claimed": True,
    }
    judgment = ClosureJudgment.model_validate(scripted_judge_output)
    assert judgment.satisfied is True
    assert judgment.next_action == "close"
    assert judgment.final_answer == "Done as requested."
