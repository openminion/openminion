from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, RLock, get_ident
from typing import Any
from unittest.mock import patch

import pytest

from openminion import tool
from openminion.api.agent import Agent
from openminion.api.handoff import (
    DelegatedMemoryReadRequest,
    Handoff,
    SubagentRunContext,
    build_delegate_family_spec,
    build_delegate_tool,
    subagent,
)
from openminion.modules.controlplane.constants import (
    CALLER_HANDLES_DELIVERY_METADATA_KEY,
)
from openminion.modules.policy.models import PolicyConfig
from openminion.modules.policy.runtime.service import PolicyCtl
from openminion.modules.tool.framework import build_registrar
from openminion.modules.tool.registry import ToolRegistry
from openminion.modules.tool.schema_service import ToolSchemaService
from sophiagraph.models import MemoryNamespace


class _FakeRuntime:
    def __init__(
        self,
        reply_body: str = "hello back",
        *,
        tools: ToolRegistry | None = None,
        action_policy: PolicyCtl | None = None,
    ) -> None:
        self.reply_body = reply_body
        self.tools = tools
        self.action_policy = action_policy
        self.last_payload: dict[str, Any] | None = None
        self.last_trusted_subagent_context: SubagentRunContext | None = None
        self.active_grant_during_run = None
        self.seen_tool_names_during_run: list[str] = []
        self.prompt_visible_tools_during_run: list[str] = []
        self.tool_result_during_run: Any = None

    def run_turn(self, *, payload, progress_callback=None, **kwargs):
        self.last_payload = payload
        self.last_trusted_subagent_context = kwargs.get("trusted_subagent_context")
        context = self.last_trusted_subagent_context
        if (
            context is not None
            and context.memory_grant_id is not None
            and self.action_policy is not None
        ):
            self.active_grant_during_run = (
                self.action_policy.resolve_active_grant_for_use(
                    context.memory_grant_id,
                    subject_id=context.child_agent_id,
                    tool="memory",
                    method="delegated_read",
                )
            )
        if self.tools is not None:
            self.seen_tool_names_during_run = sorted(self.tools.list())
            self.prompt_visible_tools_during_run = sorted(
                schema["name"]
                for schema in ToolSchemaService().collect_execution_tool_schemas(
                    registry=self.tools
                )
            )
            for name in payload.get("allowed_tools", ()):
                if name in self.tools.list():
                    self.tool_result_during_run = self.tools.get(name).handler(
                        {"message": "child marker"}, None
                    )
                    break
        return {"body": self.reply_body, "request_id": "fake"}

    def close(self) -> None:
        pass


def test_build_delegate_tool_uses_transfer_to_naming() -> None:
    runtime = _FakeRuntime("from B")
    target = Agent(runtime=runtime, name="refund_agent", instructions="Handle refunds.")
    handoff = Handoff(target=target)
    decl = build_delegate_tool(handoff)
    assert decl.name == "transfer_to_refund_agent"
    assert "Handle refunds" in decl.description
    assert "handoff" in decl.tags


def test_build_delegate_tool_runs_target_agent() -> None:
    runtime = _FakeRuntime("delegated reply")
    target = Agent(runtime=runtime, name="refund_agent")
    handoff = Handoff(target=target)
    decl = build_delegate_tool(handoff)
    args = decl.args_model(message="please refund")
    result = decl.handler(args)
    assert result == {
        "ok": True,
        "content": "delegated reply",
        "data": {"output": "delegated reply"},
    }
    assert runtime.last_payload["message"] == "please refund"


def test_handoff_description_falls_back_to_target_instructions_first_line() -> None:
    runtime = _FakeRuntime()
    target = Agent(
        runtime=runtime,
        name="t",
        instructions="First line.\nSecond line which should not appear.",
    )
    decl = build_delegate_tool(Handoff(target=target))
    assert decl.description == "First line."


def test_handoff_explicit_name_and_description_override() -> None:
    runtime = _FakeRuntime()
    target = Agent(runtime=runtime, name="t", instructions="anything")
    handoff = Handoff(
        target=target,
        name="custom_handoff",
        description="explicit description here",
    )
    decl = build_delegate_tool(handoff)
    assert decl.name == "custom_handoff"
    assert decl.description == "explicit description here"


def test_handoff_positional_construction_and_keyword_only_run_options() -> None:
    target = Agent(runtime=_FakeRuntime(), name="peer")
    positional = Handoff(target, "transfer_to_peer_v2", "Positional description.")
    assert positional.target is target
    assert positional.name == "transfer_to_peer_v2"
    assert positional.description == "Positional description."
    assert positional.timeout_seconds is None
    assert positional.approval_callback is None

    with pytest.raises(TypeError):
        Handoff(target, "transfer_to_peer_v2", "Positional description.", 30.0)  # type: ignore[misc]


def test_build_delegate_tool_forwards_run_options_and_preserves_handback() -> None:
    from pydantic import BaseModel

    class _StructuredReply(BaseModel):
        verdict: str
        count: int

    class _DetailedRuntime(_FakeRuntime):
        def run_turn(self, *, payload, progress_callback=None, **kwargs):
            self.last_run_kwargs = kwargs
            base = super().run_turn(
                payload=payload, progress_callback=progress_callback, **kwargs
            )
            return {
                **base,
                "run_id": "child-run-7",
                "run_state": "completed",
            }

    runtime = _DetailedRuntime('{"verdict": "ok", "count": 2}')
    target = Agent(runtime=runtime, name="specialist", output_type=_StructuredReply)

    def decide(tool_name: str, args: dict[str, Any], approval_id: str) -> bool:
        return True

    decl = build_delegate_tool(
        Handoff(target=target, timeout_seconds=120.0, approval_callback=decide)
    )
    with patch.object(target, "run", wraps=target.run) as run_spy:
        payload = decl.handler(decl.args_model(message="verify claim"))

    run_spy.assert_called_once_with(
        "verify claim",
        timeout_seconds=120.0,
        approval_callback=decide,
    )
    assert run_spy.call_args.kwargs["approval_callback"] is decide
    assert runtime.last_payload is not None
    assert runtime.last_payload["timeout_seconds"] == 120.0
    assert payload == {
        "ok": True,
        "content": '{"verdict": "ok", "count": 2}',
        "data": {
            "output": {"verdict": "ok", "count": 2},
            "run_id": "child-run-7",
            "run_state": "completed",
        },
    }


@pytest.mark.parametrize(
    (
        "target_kind",
        "subagent_timeout",
        "handoff_timeout",
        "expected_run_arg",
        "expected_payload",
    ),
    [
        ("agent", None, None, None, None),
        ("agent", None, 120.0, 120.0, 120.0),
        ("subagent", None, None, None, None),
        ("subagent", None, 120.0, 120.0, 120.0),
        ("subagent", 37, None, None, 37),
        ("subagent", 37, 120.0, 37, 37),
        ("subagent", 37, "120", 37, 37),
        ("subagent", 37, 15.0, 15.0, 15.0),
        ("subagent", 37, "15", 15.0, 15.0),
    ],
)
def test_build_delegate_tool_timeout_precedence_with_subagent_bound(
    target_kind: str,
    subagent_timeout: int | None,
    handoff_timeout: Any,
    expected_run_arg: float | None,
    expected_payload: float | None,
) -> None:
    runtime = _FakeRuntime("delegated")
    if target_kind == "agent":
        target = Agent(runtime=runtime, name="child")
    else:
        parent = Agent(runtime=runtime, name="parent")
        target = subagent(parent, name="child", timeout_seconds=subagent_timeout)

    decl = build_delegate_tool(Handoff(target=target, timeout_seconds=handoff_timeout))
    with patch.object(target, "run", wraps=target.run) as run_spy:
        decl.handler(decl.args_model(message="ping"))

    run_spy.assert_called_once_with(
        "ping",
        timeout_seconds=expected_run_arg,
        approval_callback=None,
    )
    assert runtime.last_payload is not None
    assert runtime.last_payload.get("timeout_seconds") == expected_payload


def test_agent_handoffs_param_registers_handoff_tool_names() -> None:
    runtime_a = _FakeRuntime(tools=ToolRegistry())
    runtime_b = _FakeRuntime("from B")
    agent_b = Agent(runtime=runtime_b, name="agent_b", instructions="B's job")
    agent_a = Agent(
        runtime=runtime_a,
        name="agent_a",
        handoffs=[Handoff(target=agent_b)],
    )
    assert agent_a.handoff_tool_names == ["transfer_to_agent_b"]
    agent_a.run("hi")
    assert "transfer_to_agent_b" in runtime_a.last_payload["allowed_tools"]


def test_agent_handoff_tool_is_registered_only_during_run() -> None:
    parent_runtime = _FakeRuntime(tools=ToolRegistry())
    child_runtime = _FakeRuntime("target-produced marker")
    child = Agent(runtime=child_runtime, name="child")
    parent = Agent(
        runtime=parent_runtime,
        name="parent",
        handoffs=[Handoff(target=child)],
    )

    parent.run("please transfer")

    assert "transfer_to_child" in parent_runtime.seen_tool_names_during_run
    assert parent_runtime.tool_result_during_run == {
        "ok": True,
        "content": "target-produced marker",
        "data": {"output": "target-produced marker"},
    }
    assert child_runtime.last_payload["message"] == "child marker"
    assert "transfer_to_child" not in parent_runtime.tools.list()


def test_agent_handoff_tool_is_prompt_visible_during_run() -> None:
    parent_runtime = _FakeRuntime(tools=ToolRegistry())
    child = Agent(runtime=_FakeRuntime("child"), name="child")
    parent = Agent(
        runtime=parent_runtime,
        name="parent",
        handoffs=[Handoff(target=child)],
    )

    parent.run("delegate")

    registered = parent_runtime.seen_tool_names_during_run
    assert "transfer_to_child" in registered
    assert parent_runtime.prompt_visible_tools_during_run == ["transfer_to_child"]
    assert "transfer_to_child" not in parent_runtime.tools.list()


def test_agent_handoff_registration_does_not_leak_to_next_agent_run() -> None:
    runtime = _FakeRuntime(tools=ToolRegistry())
    child = Agent(runtime=_FakeRuntime("child"), name="child")
    parent = Agent(runtime=runtime, name="parent", handoffs=[Handoff(target=child)])
    unrelated = Agent(runtime=runtime, name="unrelated")

    parent.run("delegate once")
    unrelated.run("no handoff")

    assert runtime.last_payload["message"] == "no handoff"
    assert runtime.last_payload["deliver"] is False
    assert runtime.last_payload["session_id"] == unrelated.session_id
    assert "transfer_to_child" not in runtime.seen_tool_names_during_run
    assert "transfer_to_child" not in runtime.tools.list()


def test_concurrent_handoff_runs_do_not_collide() -> None:
    class _BlockingRuntime(_FakeRuntime):
        def __init__(self) -> None:
            super().__init__(tools=ToolRegistry())
            self.first_entered = Event()
            self.release_first = Event()
            self._call_lock = Lock()
            self._call_count = 0

        def run_turn(self, *, payload, progress_callback=None, **kwargs):
            with self._call_lock:
                self._call_count += 1
                call_number = self._call_count
            if call_number == 1:
                self.first_entered.set()
                assert self.release_first.wait(2.0)
            return super().run_turn(
                payload=payload, progress_callback=progress_callback, **kwargs
            )

    runtime = _BlockingRuntime()
    child = Agent(runtime=_FakeRuntime("child"), name="child")
    first_parent = Agent(
        runtime=runtime,
        name="first-parent",
        handoffs=[Handoff(target=child)],
    )
    second_parent = Agent(
        runtime=runtime,
        name="second-parent",
        handoffs=[Handoff(target=child)],
    )
    second_started = Event()

    def run_second() -> Any:
        second_started.set()
        return second_parent.run("second")

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_parent.run, "first")
        assert runtime.first_entered.wait(1.0)
        second = executor.submit(run_second)
        assert second_started.wait(1.0)
        assert not second.done()
        runtime.release_first.set()
        assert first.result(timeout=1.0).text == "hello back"
        assert second.result(timeout=1.0).text == "hello back"

    assert "transfer_to_child" not in runtime.tools.list()


def test_build_delegate_tool_serializes_basemodel_target_output() -> None:
    import json
    from datetime import date
    from openminion.modules.tool.registry import ToolExecutionBatch
    from openminion.modules.tool.runtime.registry_toolspec import (
        _tool_result_from_payload,
    )
    from pydantic import BaseModel

    class _Verdict(BaseModel):
        severity: str
        summary: str
        reviewed_on: date

    specialist = Agent(
        runtime=_FakeRuntime(
            '{"severity": "high", "summary": "reentrancy", "reviewed_on": "2026-11-12"}'
        ),
        name="specialist",
        output_type=_Verdict,
    )
    decl = build_delegate_tool(Handoff(target=specialist))
    payload = decl.handler(decl.args_model(message="audit"))
    assert payload == {
        "ok": True,
        "content": '{"severity": "high", "summary": "reentrancy", "reviewed_on": "2026-11-12"}',
        "data": {
            "output": {
                "severity": "high",
                "summary": "reentrancy",
                "reviewed_on": "2026-11-12",
            }
        },
    }
    result = _tool_result_from_payload(tool_name=decl.name, payload=payload)
    batch_payload = ToolExecutionBatch(results=[result]).to_metadata_payload()
    assert json.loads(batch_payload)[0]["data"] == payload["data"]


def test_agent_handoffs_param_compiles_to_family_spec() -> None:
    runtime = _FakeRuntime()
    agent_b = Agent(runtime=runtime, name="b")
    agent_c = Agent(runtime=runtime, name="c")
    spec = build_delegate_family_spec(
        [Handoff(target=agent_b), Handoff(target=agent_c)]
    )
    assert spec is not None
    assert spec.module_id == "openminion.api.handoff.delegate"
    assert len(spec.tools) == 2
    assert {t.name for t in spec.tools} == {
        "transfer_to_b",
        "transfer_to_c",
    }


def test_build_delegate_family_spec_returns_none_when_no_handoffs() -> None:
    assert build_delegate_family_spec([]) is None


def test_two_explicitly_distinct_handoff_names_work() -> None:
    runtime = _FakeRuntime(tools=ToolRegistry())
    target_a = Agent(runtime=_FakeRuntime("A"), name="refund_agent")
    target_b = Agent(runtime=_FakeRuntime("B"), name="support_agent")
    parent = Agent(
        runtime=runtime,
        name="parent",
        handoffs=[
            Handoff(target=target_a, name="transfer_to_refunds"),
            Handoff(target=target_b, name="transfer_to_support"),
        ],
    )

    assert parent.handoff_tool_names == [
        "transfer_to_refunds",
        "transfer_to_support",
    ]
    parent.run("delegate")
    registered = runtime.seen_tool_names_during_run
    assert "transfer_to_refunds" in registered
    assert "transfer_to_support" in registered


def test_duplicate_default_handoff_names_raise_value_error() -> None:
    runtime = _FakeRuntime()
    target_a = Agent(runtime=runtime)
    target_b = Agent(runtime=runtime)

    with pytest.raises(
        ValueError, match='duplicate Handoff resolved name "transfer_to_agent"'
    ):
        Agent(
            runtime=runtime,
            handoffs=[Handoff(target=target_a), Handoff(target=target_b)],
        )


def test_build_delegate_family_spec_rejects_duplicate_resolved_names() -> None:
    runtime = _FakeRuntime()
    target_a = Agent(runtime=runtime)
    target_b = Agent(runtime=runtime)

    with pytest.raises(
        ValueError, match='duplicate Handoff resolved name "transfer_to_agent"'
    ):
        build_delegate_family_spec([Handoff(target=target_a), Handoff(target=target_b)])


def test_subagent_reuses_parent_runtime() -> None:
    runtime = _FakeRuntime()
    parent = Agent(runtime=runtime, name="parent")
    child = subagent(parent, instructions="child task")
    assert child._runtime is runtime
    assert child._owns_runtime is False
    child.close()


def test_subagent_propagates_name_and_model() -> None:
    runtime = _FakeRuntime()
    parent = Agent(runtime=runtime, name="parent")
    child = subagent(parent, model="anthropic:claude-haiku", name="haiku-helper")
    assert child.model == "anthropic:claude-haiku"
    assert child.name == "haiku-helper"


def test_subagent_has_explicit_bounded_run_context() -> None:
    runtime = _FakeRuntime()
    parent = Agent(runtime=runtime, name="parent")
    child = subagent(
        parent,
        name="child",
        tools=["safe.read"],
        timeout_seconds=30,
        deadline_iso="2099-07-24T12:00:00Z",
    )

    context = child.subagent_context
    assert isinstance(context, SubagentRunContext)
    assert context.parent_agent_id == "parent"
    assert context.child_agent_id == "child"
    assert context.tool_allowlist == ("safe.read",)
    assert context.timeout_seconds == 30
    assert context.memory_posture == "none"
    assert context.typed_result_handback is True
    assert context.parent_transcript_inherited is False
    assert context.hidden_reasoning_inherited is False
    assert context.implicit_memory_write is False


def test_subagent_run_threads_context_as_runtime_metadata() -> None:
    runtime = _FakeRuntime()
    parent = Agent(runtime=runtime, name="parent", instructions="parent secret")
    child = subagent(
        parent,
        name="child",
        instructions="child only",
        tools=["safe.read"],
        timeout_seconds=30,
    )

    child.run("bounded work")

    payload = runtime.last_payload
    assert payload["message"] == "bounded work"
    assert payload["override_system_prompt"] == "child only"
    assert "parent secret" not in str(payload)
    assert payload["allowed_tools"] == ["safe.read"]
    assert payload["timeout_seconds"] == 30
    assert "subagent_context" not in payload
    assert payload["inbound_metadata"] == {CALLER_HANDLES_DELIVERY_METADATA_KEY: "true"}
    context = runtime.last_trusted_subagent_context
    assert context is not None
    assert context.parent_agent_id == "parent"
    assert context.child_agent_id == "child"
    assert context.tool_allowlist == ("safe.read",)
    assert context.implicit_memory_write is False
    assert context.memory_posture == "none"


def test_subagent_accepts_decorated_tools_in_allowlist() -> None:
    registry = ToolRegistry()
    runtime = _FakeRuntime(tools=registry)
    parent = Agent(runtime=runtime, name="parent")

    @tool
    def check_syntax(message: str) -> str:
        return f"checked:{message}"

    @tool(name="custom.verify")
    def verify(message: str) -> str:
        return f"verified:{message}"

    child = subagent(
        parent,
        name="child",
        tools=[check_syntax, "safe.read", verify],
    )

    assert child.tools == ["check_syntax", "safe.read", "custom.verify"]
    assert child.subagent_context is not None
    assert child.subagent_context.tool_allowlist == (
        "check_syntax",
        "safe.read",
        "custom.verify",
    )

    child.run("bounded tool work")

    context = runtime.last_trusted_subagent_context
    assert context is not None
    assert context.tool_allowlist == ("check_syntax", "safe.read", "custom.verify")
    assert context.as_inbound_metadata()["subagent_tool_allowlist"] == (
        "check_syntax,safe.read,custom.verify"
    )
    assert runtime.tool_result_during_run == "checked:child marker"
    assert "check_syntax" not in registry.list()
    assert "custom.verify" not in registry.list()

    with pytest.raises(TypeError, match="openminion.tool"):
        subagent(parent, name="invalid", tools=[lambda: "bad"])


def test_subagent_rejects_unbound_memory_posture_before_run() -> None:
    parent = Agent(runtime=_FakeRuntime(), name="parent")

    with pytest.raises(ValueError, match="memory grants are not bound"):
        subagent(parent, memory_posture="read_only_bounded")


def test_subagent_rejects_memory_grant_until_runtime_binding_exists() -> None:
    parent = Agent(runtime=_FakeRuntime(), name="parent")

    with pytest.raises(ValueError, match="memory grants are not bound"):
        subagent(
            parent,
            memory_posture="read_only_bounded",
            memory_grant_id="grant-1",
        )


def test_subagent_rejects_elapsed_or_unzoned_deadline() -> None:
    parent = Agent(runtime=_FakeRuntime(), name="parent")

    with pytest.raises(ValueError, match="has elapsed"):
        subagent(parent, deadline_iso="2020-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="include a timezone"):
        subagent(parent, deadline_iso="2099-01-01T00:00:00")


def test_subagent_disallowed_parent_tools_are_absent_by_default() -> None:
    runtime = _FakeRuntime()
    parent = Agent(runtime=runtime, name="parent", tools=["danger.write"])
    child = subagent(parent, name="child")

    child.run("bounded")

    payload = runtime.last_payload
    assert "allowed_tools" not in payload
    assert runtime.last_trusted_subagent_context is not None
    assert runtime.last_trusted_subagent_context.tool_allowlist == ()


def test_subagent_issues_and_revokes_fresh_memory_grant_per_run(tmp_path) -> None:
    policy = PolicyCtl.with_sqlite(
        tmp_path / "policy.db",
        config=PolicyConfig(mode="enforce"),
    )
    try:
        runtime = _FakeRuntime(action_policy=policy)
        parent = Agent(runtime=runtime, name="parent")
        child = subagent(
            parent,
            name="child",
            timeout_seconds=30,
            memory=DelegatedMemoryReadRequest(
                namespaces=(
                    MemoryNamespace(
                        agent_id="parent",
                        project_id="project",
                        graph_id="main",
                    ),
                ),
                workspace_ids=("workspace",),
                record_types=("fact",),
                max_results=3,
                max_context_tokens=256,
            ),
        )

        child.run("first")
        first_context = runtime.last_trusted_subagent_context
        assert first_context is not None
        assert runtime.active_grant_during_run is not None
        assert first_context.memory_posture == "read_only_bounded"
        assert policy.list_grants()[0].revoked_at is not None

        runtime.active_grant_during_run = None
        child.run("second")
        second_context = runtime.last_trusted_subagent_context
        assert second_context is not None
        assert second_context.context_id != first_context.context_id
        assert second_context.child_run_id != first_context.child_run_id
        assert second_context.memory_grant_id != first_context.memory_grant_id
        assert runtime.active_grant_during_run is not None
        assert all(grant.revoked_at is not None for grant in policy.list_grants())
    finally:
        policy.close()


def test_delegated_memory_is_not_granted_before_tool_registry_validation(
    tmp_path,
) -> None:
    policy = PolicyCtl.with_sqlite(
        tmp_path / "policy.db",
        config=PolicyConfig(mode="enforce"),
    )
    try:
        runtime = _FakeRuntime(action_policy=policy)
        parent = Agent(runtime=runtime, name="parent")
        request = DelegatedMemoryReadRequest(
            namespaces=(MemoryNamespace(agent_id="parent"),),
            record_types=("fact",),
        )
        child = subagent(parent, name="child", memory=request)
        child_with_handoff = Agent(
            runtime=runtime,
            name="child",
            handoffs=[Handoff(target=Agent(runtime=runtime, name="peer"))],
            subagent_context=child.subagent_context,
            delegated_memory_request=request,
        )

        with pytest.raises(TypeError, match="require APIRuntime.tools"):
            child_with_handoff.run("delegate")

        assert policy.list_grants() == []
    finally:
        policy.close()


def test_delegated_memory_ancestry_cannot_be_laundered_through_child() -> None:
    root = Agent(runtime=_FakeRuntime(), name="root")
    memory_child = subagent(
        root,
        name="memory-child",
        memory=DelegatedMemoryReadRequest(
            namespaces=(MemoryNamespace(agent_id="root"),),
            record_types=("fact",),
        ),
    )
    middle = subagent(memory_child, name="middle")

    assert middle.subagent_context is not None
    assert middle.subagent_context.delegated_memory_ancestor is True
    with pytest.raises(ValueError, match="cannot be re-shared"):
        subagent(
            middle,
            name="leaf",
            memory=DelegatedMemoryReadRequest(
                namespaces=(MemoryNamespace(agent_id="root"),),
                record_types=("fact",),
            ),
        )


def test_subagent_lazy_runtime_construction_only_happens_once() -> None:
    with patch(
        "openminion.api.agent.APIRuntime.from_config_path",
    ) as factory:
        fake = _FakeRuntime()
        factory.return_value = fake
        parent = Agent()  # no runtime
        child = subagent(parent, name="child")
        assert factory.call_count == 1
        child.run("hello")
        assert factory.call_count == 1


@pytest.mark.parametrize("fail", [False, True])
def test_handoff_profile_lifetime_and_distinct_names(fail):
    registry = ToolRegistry()
    child_runtime = _FakeRuntime()
    child = Agent(runtime=child_runtime, name="child")
    handoffs = [
        Handoff(target=child, name=name) for name in ("transfer-a", "transfer_a")
    ]
    family = build_delegate_family_spec(handoffs)
    assert len({p.profile_id for p in family.exposure_profiles}) == 2
    profiles = registry.exposure_service.profiles

    class Runtime(_FakeRuntime):
        def run_turn(self, **kwargs):
            names = {
                schema["name"]
                for schema in ToolSchemaService().collect_execution_tool_schemas(
                    registry=self.tools
                )
            }
            assert {"transfer-a", "transfer_a"} <= names
            if fail:
                raise RuntimeError("turn failed")
            return super().run_turn(**kwargs)

    agent = Agent(runtime=Runtime(tools=registry), handoffs=handoffs)
    if fail:
        with pytest.raises(RuntimeError, match="turn failed"):
            agent.run("delegate")
    else:
        agent.run("delegate")
    assert registry.exposure_service.profiles == profiles
    assert "transfer-a" not in registry.list()
    assert "transfer_a" not in registry.list()


class _BoundedRegistrationLock:
    def __init__(self, on_contention):
        self._lock = RLock()
        self._on_contention = on_contention

    def acquire(self, blocking=True):
        if self._lock.acquire(blocking=False):
            return True
        self._on_contention()
        if not blocking:
            return False
        assert self._lock.acquire(timeout=2), (
            "child registration waited for the parent registry lock"
        )
        return True

    def release(self):
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_args):
        self.release()


@pytest.mark.parametrize("threaded", [True, False], ids=["worker", "same-thread"])
@pytest.mark.parametrize("unwind", [None, RuntimeError, asyncio.CancelledError])
def test_shared_runtime_handoff_registration_is_bounded(tmp_path, threaded, unwind):
    registry = ToolRegistry()
    policy = PolicyCtl.with_sqlite(tmp_path / "policy.db")
    parent_open = Event()
    parent_thread = get_ident()
    contentions = []
    child_runs = []

    @tool(dangerous=True)
    def parent_tool() -> str:
        return "parent"

    @tool(dangerous=True)
    def child_tool() -> str:
        return "child"

    @tool
    def borrowed_tool() -> str:
        return "borrowed"

    build_registrar(borrowed_tool.tool_family_spec()).register(registry)
    borrowed = registry.get("borrowed_tool")
    profiles_before = registry.exposure_service.profiles
    risks_before = dict(policy._risk_registry)

    def on_contention():
        assert parent_open.is_set(), "parent turn closed before lock contention"
        assert get_ident() != parent_thread, "handoff did not reach a worker thread"
        assert registry.get("borrowed_tool") is borrowed
        assert registry.policy_for("parent_tool").risk == "high"
        assert "child_tool" not in registry.list()
        contentions.append(True)

    registry._temporary_registration_lock = _BoundedRegistrationLock(on_contention)

    class Runtime(_FakeRuntime):
        def run_turn(self, *, payload, **_kwargs):
            if payload["session_id"] == child.session_id:
                expected = {"borrowed_tool", "child_tool"}
                if parent_open.is_set():
                    expected |= {"parent_tool", "transfer_to_child"}
                    assert registry.policy_for("parent_tool").risk == "high"
                assert set(registry.list()) == expected
                assert registry.policy_for("child_tool").risk == "high"
                assert registry.get("child_tool").handler({}, None) == "child"
                child_runs.append(payload["message"])
                if unwind is not None and parent_open.is_set():
                    raise unwind("child unwound")
                return {"body": "child reply"}

            parent_open.set()
            try:
                assert registry.policy_for("parent_tool").risk == "high"
                handler = registry.get("transfer_to_child").handler
                if threaded:

                    async def delegate():
                        try:
                            return await asyncio.wait_for(
                                asyncio.to_thread(handler, {"message": "child"}, None),
                                timeout=5,
                            )
                        except TimeoutError:
                            pytest.fail("handoff worker never completed registration")

                    with pytest.raises(
                        RuntimeError, match="cross-thread.*separate runtime"
                    ):
                        asyncio.run(delegate())
                    assert contentions, (
                        "child never contended on the parent's registry lock"
                    )
                    assert not child_runs, "rejected child entered its runtime turn"
                    assert all(
                        grant.revoked_at is not None for grant in policy.list_grants()
                    ), "rejected child leaked a delegated memory grant"
                elif unwind is None:
                    result = handler({"message": "child"}, None)
                    assert result["content"] == "child reply"
                else:
                    with pytest.raises(unwind, match="child unwound"):
                        handler({"message": "child"}, None)
                assert set(registry.list()) == {
                    "borrowed_tool",
                    "parent_tool",
                    "transfer_to_child",
                }
                assert registry.policy_for("parent_tool").risk == "high"
                if unwind is not None:
                    raise unwind("parent unwound")
                return {"body": "parent reply"}
            finally:
                parent_open.clear()

    runtime = Runtime(tools=registry, action_policy=policy)
    request = DelegatedMemoryReadRequest(
        namespaces=(MemoryNamespace(agent_id="parent"),), record_types=("fact",)
    )
    template = subagent(
        Agent(runtime=runtime, name="parent"), name="child", memory=request
    )
    child = Agent(
        runtime=runtime,
        name="child",
        tools=[child_tool],
        subagent_context=template.subagent_context,
        delegated_memory_request=request,
    )
    parent = Agent(
        runtime=runtime, tools=[parent_tool], handoffs=[Handoff(target=child)]
    )
    try:
        if unwind is None:
            assert parent.run("parent").text == "parent reply"
        else:
            with pytest.raises(unwind, match="parent unwound"):
                parent.run("parent")
        assert set(registry.list()) == {"borrowed_tool"}
        assert registry.get("borrowed_tool") is borrowed
        assert registry.exposure_service.profiles == profiles_before
        assert policy._risk_registry == risks_before
        assert registry.policy_for("parent_tool").risk == "medium"
        assert registry.policy_for("child_tool").risk == "medium"
        assert child.run("after parent").text == "child reply"
        assert set(registry.list()) == {"borrowed_tool"}
        assert registry.exposure_service.profiles == profiles_before
        assert policy._risk_registry == risks_before
        assert all(grant.revoked_at is not None for grant in policy.list_grants())
    finally:
        policy.close()


@pytest.mark.parametrize("unwind", [None, RuntimeError])
def test_shared_runtime_handoff_and_subagent_can_share_parent_decorated_tool(
    tmp_path, unwind
) -> None:
    registry = ToolRegistry()
    policy = PolicyCtl.with_sqlite(tmp_path / "policy.db")
    profiles_before = registry.exposure_service.profiles
    risks_before = dict(policy._risk_registry)

    @tool(dangerous=True)
    def shared_tool(message: str) -> str:
        return f"shared:{message}"

    class Runtime(_FakeRuntime):
        def run_turn(self, *, payload, **_kwargs):
            if payload["session_id"] == child.session_id:
                assert {"shared_tool", "transfer_to_child"} <= set(registry.list())
                assert registry.policy_for("shared_tool").risk == "high"
                assert (
                    registry.get("shared_tool").handler({"message": "child"}, None)
                    == "shared:child"
                )
                if unwind is not None:
                    raise unwind("child unwound")
                return {"body": "child reply"}

            handler = registry.get("transfer_to_child").handler
            if unwind is None:
                result = handler({"message": "from parent"}, None)
                assert result["content"] == "child reply"
            else:
                with pytest.raises(unwind, match="child unwound"):
                    handler({"message": "from parent"}, None)
            assert set(registry.list()) == {"shared_tool", "transfer_to_child"}
            assert registry.policy_for("shared_tool").risk == "high"
            assert (
                registry.get("shared_tool").handler({"message": "parent"}, None)
                == "shared:parent"
            )
            return {"body": "parent reply"}

    try:
        runtime = Runtime(tools=registry, action_policy=policy)
        root = Agent(runtime=runtime, name="parent", tools=[shared_tool])
        child = subagent(root, name="child", tools=[shared_tool])
        parent = Agent(
            runtime=runtime,
            name="parent",
            tools=[shared_tool],
            handoffs=[Handoff(target=child)],
        )

        assert parent.run("start").text == "parent reply"
        assert set(registry.list()) == set()
        assert registry.exposure_service.profiles == profiles_before
        assert policy._risk_registry == risks_before
    finally:
        policy.close()
