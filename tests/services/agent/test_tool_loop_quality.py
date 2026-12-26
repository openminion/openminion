from __future__ import annotations

import asyncio
from types import SimpleNamespace

from pydantic import BaseModel

from openminion.base.config import OpenMinionConfig
from openminion.base.types import Message
from openminion.modules.llm.providers.base import ProviderToolCall
from openminion.modules.policy import SecurityPolicyEngine
from openminion.modules.tool.base import ToolExecutionResult
from openminion.modules.tool.registry import ToolExecutionBatch, ToolRegistry, ToolSpec
from openminion.services.agent.execution.composition import build_service_port
from openminion.services.agent.execution.runtime import ExecutorRuntime
from openminion.services.agent.execution.loop_quality import (
    GUARD_ACTION_FINALIZE_FROM_PRIOR_RESULT,
    GUARD_ACTION_OBSERVE_ONLY,
    GUARD_ACTION_ROUTE_DUPLICATE_BATCH,
    GUARD_OWNER_DUPLICATE_BATCH,
    GUARD_OWNER_LOOP_QUALITY,
    GUARD_OWNER_NONE,
    observe_tool_calls,
)
from tests._csc_fixtures import _csc_install_default_agent


def _call(command: str, *, call_id: str = "") -> ProviderToolCall:
    return ProviderToolCall(
        name="exec.run",
        arguments={"command": command},
        id=call_id,
        source="test",
    )


class _NoArgs(BaseModel):
    pass


def test_loop_quality_observes_exact_duplicate_call_shapes() -> None:
    observations = observe_tool_calls(
        [
            _call("command -v nasm", call_id="one"),
            _call("command -v nasm", call_id="two"),
        ],
        seen_signatures={},
    )

    assert len(observations) == 1
    assert observations[0]["event_kind"] == "duplicate_tool_call_observed"
    assert observations[0]["action_class"] == "discovery"
    assert observations[0]["guard_action"] == GUARD_ACTION_ROUTE_DUPLICATE_BATCH
    assert observations[0]["guard_owner"] == GUARD_OWNER_DUPLICATE_BATCH
    assert observations[0]["suppression_candidate"] == "false"
    assert observations[0]["batch_count"] == "2"


def test_loop_quality_does_not_flag_changed_arguments() -> None:
    observations = observe_tool_calls(
        [
            _call("command -v nasm", call_id="one"),
            _call("command -v clang", call_id="two"),
        ],
        seen_signatures={},
    )

    assert observations == []


def test_loop_quality_observes_redundant_discovery_version_across_batches() -> None:
    seen: dict[str, int] = {}

    assert observe_tool_calls([_call("nasm --version")], seen_signatures=seen) == []
    observations = observe_tool_calls([_call("nasm --version")], seen_signatures=seen)

    assert len(observations) == 1
    assert observations[0]["event_kind"] == "redundant_discovery_version_observed"
    assert observations[0]["action_class"] == "version"
    assert observations[0]["guard_action"] == GUARD_ACTION_FINALIZE_FROM_PRIOR_RESULT
    assert observations[0]["guard_owner"] == GUARD_OWNER_LOOP_QUALITY
    assert observations[0]["suppression_candidate"] == "true"
    assert observations[0]["turn_count"] == "2"


def test_loop_quality_changed_denial_retry_shape_is_not_duplicate() -> None:
    seen: dict[str, int] = {}

    first = observe_tool_calls(
        [_call("which nasm && nasm --version")],
        seen_signatures=seen,
    )
    retry = observe_tool_calls([_call("command -v nasm")], seen_signatures=seen)

    assert first == []
    assert retry == []


def test_loop_quality_repeated_non_discovery_shape_is_observe_only() -> None:
    seen: dict[str, int] = {}

    assert observe_tool_calls([_call("pwd")], seen_signatures=seen) == []
    observations = observe_tool_calls([_call("pwd")], seen_signatures=seen)

    assert len(observations) == 1
    assert observations[0]["event_kind"] == "repeated_tool_call_shape_observed"
    assert observations[0]["guard_action"] == GUARD_ACTION_OBSERVE_ONLY
    assert observations[0]["guard_owner"] == GUARD_OWNER_NONE
    assert observations[0]["suppression_candidate"] == "false"


def test_executor_observes_without_suppressing_legitimate_calls() -> None:
    config = OpenMinionConfig()
    _csc_install_default_agent(config)  # type: ignore[attr-defined]
    events: list[dict[str, object]] = []
    executed: list[ProviderToolCall] = []

    class _Tools:
        def execute_calls(self, calls, context):
            del context
            executed.extend(list(calls))
            return ToolExecutionBatch(
                results=[
                    ToolExecutionResult(
                        tool_name=str(getattr(call, "name", "") or ""),
                        ok=True,
                        verified=True,
                        content="ok",
                    )
                    for call in calls
                ]
            )

    inbound = Message(channel="console", target="user", body="hello", metadata={})
    runtime = SimpleNamespace(
        inbound=inbound,
        progress_callback=events.append,
        tool_call_signature_counts={},
        tool_loop_observations=[],
    )
    service = SimpleNamespace(
        _config=config,
        _identity_agent_id="agent-1",
        _tool_selection=None,
        _tools=_Tools(),
        _security_policy=None,
        _self_improvement=None,
        _logger=None,
        _home_root=None,
    )
    runtime_ops = ExecutorRuntime(
        service_port=build_service_port(service), runtime=runtime
    )

    batch, security_events, denied = asyncio.run(
        runtime_ops.execute_tool_calls(
            [
                _call("command -v nasm", call_id="one"),
                _call("command -v nasm", call_id="two"),
            ],
            tool_budget_state=None,
        )
    )

    loop_events = [
        event for event in events if event.get("kind") == "tool_loop_observation"
    ]
    assert len(loop_events) == 1
    assert loop_events[0]["event_kind"] == "duplicate_tool_call_observed"
    assert loop_events[0]["guard_owner"] == GUARD_OWNER_DUPLICATE_BATCH
    assert len(executed) == 2
    assert len(batch.results) == 2
    assert security_events == []
    assert denied is False


def test_executor_runtime_routes_sidecar_autostart_through_approval_callback() -> None:
    captured_env: dict[str, str] = {}
    approvals: list[tuple[str, dict[str, object], str, dict[str, object]]] = []
    config = OpenMinionConfig()
    config.runtime.env["OPENMINION_PINCHTAB_ALLOW_EXTERNAL"] = "1"

    def _handler(_args, runtime_context):
        policy_raw = getattr(getattr(runtime_context, "policy", None), "raw", {})
        context_metadata = dict(policy_raw.get("context_metadata") or {})
        captured_env.update(dict(context_metadata.get("runtime_env") or {}))
        return {"ok": True, "content": "browser ready"}

    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="browser",
            args_model=_NoArgs,
            min_scope="READ_ONLY",
            handler=_handler,
            sidecar="pinchtab",
            prompt_visible_runtime_name=True,
        )
    )
    registry.bind_sidecar_autostart(
        lambda **kwargs: {
            "enabled": dict(kwargs.get("runtime_env") or {}).get("PINCHTAB_AUTOSTART")
            == "1",
            "source": "test",
        }
    )
    inbound = Message(channel="console", target="user", body="browser", metadata={})

    async def _approve(tool_name, args, call_id, policy_facts):
        approvals.append(
            (tool_name, dict(args), str(call_id), dict(policy_facts or {}))
        )
        return True

    runtime = SimpleNamespace(
        inbound=inbound,
        progress_callback=None,
        approval_callback=_approve,
        tool_call_signature_counts={},
        tool_loop_observations=[],
        inference_steps=0,
    )
    service = SimpleNamespace(
        _config=config,
        _identity_agent_id="agent-1",
        _tool_selection=None,
        _tools=registry,
        _security_policy=SecurityPolicyEngine(),
        _self_improvement=None,
        _logger=None,
        _home_root=None,
    )
    runtime_ops = ExecutorRuntime(
        service_port=build_service_port(service), runtime=runtime
    )

    batch, security_events, denied = asyncio.run(
        runtime_ops.execute_tool_calls(
            [ProviderToolCall(name="browser", arguments={}, id="call-1")],
            tool_budget_state=None,
        )
    )

    assert denied is False
    assert security_events == []
    assert batch.has_success
    assert captured_env["PINCHTAB_AUTOSTART"] == "1"
    assert captured_env["OPENMINION_PINCHTAB_ALLOW_EXTERNAL"] == "1"
    assert approvals == [
        (
            "sidecar.pinchtab.autostart",
            {"sidecar": "pinchtab"},
            "call-1:sidecar:pinchtab",
            {
                "canonical_tool": "sidecar.pinchtab.autostart",
                "reason_code": "sidecar_autostart_required",
            },
        )
    ]


def test_sidecar_approval_runs_when_security_policy_adapter_is_absent() -> None:
    captured_env: dict[str, str] = {}
    approvals: list[str] = []

    def _handler(_args, runtime_context):
        policy_raw = getattr(getattr(runtime_context, "policy", None), "raw", {})
        context_metadata = dict(policy_raw.get("context_metadata") or {})
        captured_env.update(dict(context_metadata.get("runtime_env") or {}))
        return {"ok": True, "content": "browser ready"}

    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="browser",
            args_model=_NoArgs,
            min_scope="READ_ONLY",
            handler=_handler,
            sidecar="pinchtab",
            prompt_visible_runtime_name=True,
        )
    )
    registry.bind_sidecar_autostart(
        lambda **kwargs: {
            "enabled": dict(kwargs.get("runtime_env") or {}).get("PINCHTAB_AUTOSTART")
            == "1",
            "source": "test",
        }
    )
    inbound = Message(channel="console", target="user", body="browser", metadata={})

    async def _approve(tool_name, _args, _call_id, _policy_facts):
        approvals.append(str(tool_name))
        return True

    runtime = SimpleNamespace(
        inbound=inbound,
        progress_callback=None,
        approval_callback=_approve,
        tool_call_signature_counts={},
        tool_loop_observations=[],
        inference_steps=0,
    )
    service = SimpleNamespace(
        _config=OpenMinionConfig(),
        _identity_agent_id="agent-1",
        _tool_selection=None,
        _tools=registry,
        _security_policy=None,
        _self_improvement=None,
        _logger=None,
        _home_root=None,
    )
    runtime_ops = ExecutorRuntime(
        service_port=build_service_port(service), runtime=runtime
    )

    batch, security_events, denied = asyncio.run(
        runtime_ops.execute_tool_calls(
            [ProviderToolCall(name="browser", arguments={}, id="call-1")],
            tool_budget_state=None,
        )
    )

    assert denied is False
    assert security_events == []
    assert batch.has_success
    assert captured_env["PINCHTAB_AUTOSTART"] == "1"
    assert approvals == ["sidecar.pinchtab.autostart"]


def test_sidecar_approval_follows_tool_execution_approval() -> None:
    approvals: list[str] = []

    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="browser",
            args_model=_NoArgs,
            min_scope="READ_ONLY",
            handler=lambda _args, _context: {"ok": True, "content": "ready"},
            dangerous=True,
            sidecar="pinchtab",
            prompt_visible_runtime_name=True,
        )
    )
    registry.bind_sidecar_autostart(
        lambda **kwargs: {
            "enabled": dict(kwargs.get("runtime_env") or {}).get("PINCHTAB_AUTOSTART")
            == "1"
        }
    )
    inbound = Message(channel="console", target="user", body="browser", metadata={})

    async def _approve(tool_name, _args, _call_id, _policy_facts):
        approvals.append(str(tool_name))
        return True

    runtime = SimpleNamespace(
        inbound=inbound,
        progress_callback=None,
        approval_callback=_approve,
        tool_call_signature_counts={},
        tool_loop_observations=[],
        inference_steps=0,
    )
    service = SimpleNamespace(
        _config=OpenMinionConfig(),
        _identity_agent_id="agent-1",
        _tool_selection=None,
        _tools=registry,
        _security_policy=SecurityPolicyEngine(),
        _self_improvement=None,
        _logger=None,
        _home_root=None,
    )

    batch, security_events, denied = asyncio.run(
        ExecutorRuntime(
            service_port=build_service_port(service), runtime=runtime
        ).execute_tool_calls(
            [ProviderToolCall(name="browser", arguments={}, id="call-1")],
            tool_budget_state=None,
        )
    )

    assert denied is False
    assert security_events == []
    assert batch.has_success
    assert approvals == ["browser", "sidecar.pinchtab.autostart"]
