from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from unittest.mock import Mock

import pytest

from openminion.modules.tool.registry import ToolRegistry, ToolSpec
from openminion.services.runtime.routine_context import (
    ToolRegistryPreTurnContext,
)
from openminion.tools.exec.plugin import register as register_exec
from openminion.tools.github.interfaces import TOOL_GITHUB_LIST_PRS
from openminion.tools.github.plugin import register as register_github_tools
from openminion.tools.github.providers import (
    provider_registry,
    register_provider,
)


class _RecordingProvider:
    provider_id = "openminion-builtin-github"

    def __init__(self) -> None:
        self.received_ctx: Any = "<not-called>"
        self.received_args: dict[str, Any] | None = None

    def list_prs(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        self.received_ctx = ctx
        self.received_args = dict(args)
        return {"ok": True, "data": {"open_prs": []}}

    def fetch_pr(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        return {"ok": True, "data": {}}

    def fetch_diff(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        return {"ok": True, "data": {}}

    def fetch_comments(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        return {"ok": True, "data": {}}

    def fetch_checks(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        return {"ok": True, "data": {}}

    def healthcheck(self) -> bool:
        return True


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    register_github_tools(reg)
    return reg


@pytest.fixture
def recording_provider() -> _RecordingProvider:
    provider_registry().reset()
    provider = _RecordingProvider()
    register_provider(provider)
    yield provider
    provider_registry().reset()


def test_canonical_path_constructs_real_runtime_context(
    registry: ToolRegistry, recording_provider: _RecordingProvider
) -> None:
    ctx = ToolRegistryPreTurnContext(
        registry=registry,
        routine_id="job-routine-1",
        session_id="sess-routine-1",
        agent_id="agent-1",
    )
    result = ctx.invoke_tool(
        name=TOOL_GITHUB_LIST_PRS,
        args={"owner": "octocat", "repo": "hello-world"},
    )
    assert result["ok"] is True
    # The recording provider's `received_ctx` MUST be a real RuntimeContext
    # object — proves the canonical path constructed and passed it.
    received = recording_provider.received_ctx
    assert received != "<not-called>"
    assert received is not None
    assert hasattr(received, "policy")
    assert hasattr(received, "scope")
    assert hasattr(received, "tool_name")
    # The audit identifiers we plumbed into ToolExecutionContext.metadata
    # propagate into RuntimeContext.agent_id / session_id.
    assert getattr(received, "agent_id", "") == "agent-1"
    assert getattr(received, "session_id", "") == "sess-routine-1"
    assert getattr(received, "tool_name", "") == "github.list_prs"


def test_canonical_path_validates_arguments(
    registry: ToolRegistry, recording_provider: _RecordingProvider
) -> None:
    ctx = ToolRegistryPreTurnContext(
        registry=registry,
        routine_id="job-routine-1",
    )
    # `owner` containing a path separator violates the schema validator.
    result = ctx.invoke_tool(
        name=TOOL_GITHUB_LIST_PRS,
        args={"owner": "evil/path", "repo": "hello-world"},
    )
    assert result["ok"] is False
    # Provider was NOT called — argument validation rejected the call.
    assert recording_provider.received_ctx == "<not-called>"


def test_canonical_path_exposes_tool_error_details_without_extra_nesting() -> None:
    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="test.rate_limited",
            args_model=dict,
            min_scope="READ_ONLY",
            handler=lambda _args, _ctx: {
                "ok": False,
                "error": {
                    "code": "RATE_LIMITED",
                    "message": "try later",
                    "details": {"next_eligible_at": "2099-01-01T00:00:00Z"},
                },
            },
        )
    )

    result = ToolRegistryPreTurnContext(registry=registry).invoke_tool(
        name="test.rate_limited", args={}
    )

    assert result["error"] == {
        "code": "RATE_LIMITED",
        "message": "try later",
        "details": {"next_eligible_at": "2099-01-01T00:00:00Z"},
    }


def test_canonical_path_handles_unregistered_tool_deterministically(
    registry: ToolRegistry,
) -> None:
    ctx = ToolRegistryPreTurnContext(registry=registry)
    result = ctx.invoke_tool(name="github.totally_made_up", args={})
    assert result["ok"] is False
    assert result["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
    assert result["error"]["details"]["reason_code"] == "tool_not_registered"


def test_routine_pre_turn_enforces_its_exact_tool_allowlist(
    registry: ToolRegistry,
) -> None:
    ctx = ToolRegistryPreTurnContext(
        registry=registry,
        allowed_tools=("fetch.get",),
    )

    result = ctx.invoke_tool(
        name=TOOL_GITHUB_LIST_PRS,
        args={"owner": "octocat", "repo": "hello-world"},
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "POLICY_DENIED"
    assert result["error"]["details"]["reason_code"] == "routine_tool_not_allowed"


def test_routine_provider_check_requires_exact_no_fallback_configuration(
    registry: ToolRegistry,
) -> None:
    metadata = {
        "runtime_tools": {
            "search": {
                "enabled_providers": ["brave"],
                "default_provider": "brave",
                "allow_fallback": False,
            }
        }
    }
    exact = ToolRegistryPreTurnContext(registry=registry, metadata=metadata)
    fallback = ToolRegistryPreTurnContext(
        registry=registry,
        metadata={
            "runtime_tools": {
                "search": {
                    **metadata["runtime_tools"]["search"],
                    "allow_fallback": True,
                }
            }
        },
    )

    assert exact.exact_provider_enabled(family="search", provider_id="brave") is True
    assert exact.exact_provider_enabled(family="search", provider_id="tavily") is False
    assert (
        fallback.exact_provider_enabled(family="search", provider_id="brave") is False
    )


@pytest.mark.parametrize("allowed", [False, True])
def test_routine_handler_failure_does_not_repeat_effect(
    tmp_path, allowed: bool
) -> None:
    effect = tmp_path / "effect.txt"

    def handler(arguments, runtime):
        with effect.open("a", encoding="utf-8") as stream:
            stream.write("effect\n")
        raise ValueError("routine handler failed")

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="test.effect", args_model=dict, min_scope="READ_ONLY", handler=handler
        )
    )
    ctx = ToolRegistryPreTurnContext(
        registry=registry, allowed_tools=("test.effect",) if allowed else ()
    )
    result = ctx.invoke_tool(name="test.effect", args={})

    assert not result["ok"]
    if allowed:
        assert effect.read_text(encoding="utf-8") == "effect\n"
        assert result["error"]["code"] == "TOOL_EXEC_FAILED"
        assert result["error"]["message"] == "ValueError: routine handler failed"
    else:
        assert result["error"]["code"] == "POLICY_DENIED"
        assert not effect.exists()


def test_routine_exec_allowlist_does_not_supply_confirmation(tmp_path):
    registry = ToolRegistry()
    register_exec(registry)
    handler = Mock(return_value={"status": "ok"})
    registry.get("exec.run").handler = handler
    context = ToolRegistryPreTurnContext(
        registry=registry,
        routine_id="permission",
        session_id="permission",
        allowed_tools=("exec.run",),
        metadata={"workspace_root": str(tmp_path)},
    )

    result = context.invoke_tool(
        name="exec.run", args={"command": "python3.11 -c 'print(1)'"}
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "CONFIRM_REQUIRED"
    handler.assert_not_called()
