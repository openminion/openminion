import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from openminion.base.config import OpenMinionConfig, build_runtime_config
from openminion.base.types import AgentResponse
from openminion.base.types import Message
from openminion.modules.memory.models import MemoryCandidate
from openminion.modules.memory.storage.memory import InMemoryMemoryStore
from openminion.modules.brain.loop.context.pending_turn import (
    PENDING_TURN_CONTEXT_MAX_STALE_TURNS,
)
from openminion.modules.brain.schemas import BudgetCounters, ToolCommand, WorkingState
from openminion.modules.brain.adapters.tool.runtime import (
    ToolAdapter,
    current_repository_root,
)
from openminion.modules.tool import ToolRegistry, ToolSpec
from openminion.modules.tool.diagnostics.events import structural_tool_result
from openminion.modules.storage.runtime.migrations import migrate_database
from openminion.modules.storage.runtime.session_store import SessionStore
from openminion.modules.storage.runtime.sqlite import connect_database
from openminion.modules.llm.providers.base import ProviderError, ProviderResponse
from openminion.modules.llm.schemas import UsageInfo
from openminion.services.agent.constants import PRIOR_TURN_CONTEXT_CHAR_LIMIT
from openminion.services.brain.post_execution import BrainBridgeTurnMixin
from openminion.services.brain.post_execution import (
    postprocess_response as postprocess_response_module,
)
from openminion.services.security.policy import SecurityPolicyEngine
from openminion.services.brain.post_execution.context import (
    _attach_watch_resume_context,
    _recalled_memory_count_from_runner,
)
from openminion.modules.brain.loop.services import turn_tool_allowlist
from openminion.services.brain.post_execution.postprocess import (
    _tool_result_response_text,
)
from tests._csc_fixtures import _csc_install_default_agent


class DummyBridge(BrainBridgeTurnMixin):
    _runtime_handle = None


class _NoArgs(BaseModel):
    pass


def test_watch_resume_context_attaches_atomic_previous_observation() -> None:
    state_inline: dict[str, object] = {}

    _attach_watch_resume_context(
        state_inline=state_inline,
        inbound_metadata={
            "watch_job": "true",
            "watch_alert_condition": "status changes",
            "watch_previous_summary": "status was ready",
            "watch_previous_condition_met": "false",
        },
        cron_job_id="job-watch",
    )

    subscription = state_inline["module_state"]["watch_subscription"]
    assert subscription["previous_observation"] == {
        "summary": "status was ready",
        "condition_met": False,
    }


def test_tool_policy_adapter_includes_configured_internal_actor_scopes() -> None:
    tools = ToolRegistry()
    spec = ToolSpec(
        name="test.power",
        args_model=_NoArgs,
        min_scope="POWER_USER",
        handler=lambda _args, _ctx: {},
    )
    tools.register(spec)
    bridge = DummyBridge()
    bridge._security_policy = SecurityPolicyEngine(
        internal_actor_scopes=frozenset({"tool.execute.elevated"})
    )
    bridge._identity_agent_id = "agent-a"
    bridge._identity_security_lab_facts = lambda: {"lab_required": False}
    bridge._tools = tools
    runner = SimpleNamespace(tool_api=SimpleNamespace(policy_adapter=None))

    bridge._bind_tool_policy_adapter(
        runner=runner,
        message=Message(channel="console", target="focus", body="run"),
        session_id="session-a",
        request_id="request-a",
    )

    decision = runner.tool_api.policy_adapter.evaluate(
        tool_name=spec.name,
        tool_spec=spec,
        args={},
    )
    assert decision.allowed is True


def test_runtime_grounding_propagates_working_state_read_failure() -> None:
    def fail(_session_id: str, *, agent_id: str | None = None) -> None:
        del agent_id
        raise RuntimeError("state unavailable")

    with pytest.raises(RuntimeError, match="state unavailable"):
        _recalled_memory_count_from_runner(
            runner=SimpleNamespace(
                session_api=SimpleNamespace(get_latest_working_state=fail),
                profile=SimpleNamespace(agent_id="test-agent"),
            ),
            session_id="session-1",
        )


def test_turn_tool_allowlist_uses_restrictive_identity_posture() -> None:
    identity_filter = {
        "tool_use": "read_only",
        "allowed_tools": ["file.read", "git.status"],
    }

    assert turn_tool_allowlist({}, identity_filter) == ("file.read", "git.status")
    assert turn_tool_allowlist({}, {"tool_use": "allowed"}) is None
    assert turn_tool_allowlist(
        {
            "turn_tool_allowlist_supplied": "true",
            "turn_tool_allowlist": "time,file.read",
        },
        identity_filter,
    ) == ("file.read",)
    assert turn_tool_allowlist(
        {
            "subagent_context_id": "child-1",
            "subagent_tool_allowlist": "git.status,web.fetch",
        },
        identity_filter,
    ) == ("git.status",)


class _DummySessionAPI:
    def __init__(self, state: dict) -> None:
        self._state = dict(state)
        self.written: dict | None = None
        self.events: list[dict] = []
        self.turns: list[dict[str, object]] = []

    def get_latest_working_state(
        self,
        session_id: str,
        *,
        agent_id: str | None = None,
    ) -> dict:
        del agent_id
        return dict(self._state)

    def get_active_task_plan(self, session_id: str) -> dict | None:
        del session_id
        plan = self._state.get("active_task_plan")
        return dict(plan) if isinstance(plan, dict) else None

    def put_working_state(self, session_id: str, *, state_inline: dict) -> None:
        self.written = dict(state_inline)

    def append_event(
        self,
        session_id: str,
        type: str,
        payload: dict,
        *,
        trace_id=None,
        **_kwargs,
    ) -> str:
        self.events.append(
            {
                "session_id": session_id,
                "type": type,
                "payload": dict(payload),
                "trace_id": trace_id,
            }
        )
        return f"{session_id}-event-{len(self.events)}"

    def list_events(
        self,
        session_id: str,
        *,
        event_type: str | None = None,
        trace_id: str | None = None,
        limit: int | None = 100,
    ) -> list[dict]:
        events = [item for item in self.events if item.get("session_id") == session_id]
        if event_type is not None:
            events = [item for item in events if item.get("type") == event_type]
        if trace_id is not None:
            events = [item for item in events if item.get("trace_id") == trace_id]
        return events if limit is None else events[-limit:]

    def append_turn(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        attachments=None,
        meta=None,
    ) -> str:
        del attachments
        entry: dict[str, object] = {
            "session_id": session_id,
            "role": role,
            "content": content,
        }
        if meta:
            entry["meta"] = dict(meta)
        self.turns.append(entry)
        return f"{session_id}-turn-{len(self.turns)}"

    def list_turns(self, session_id: str) -> list[dict[str, object]]:
        return [
            dict(item) for item in self.turns if item.get("session_id") == session_id
        ]


class _DummyRunner:
    def __init__(self, state: dict) -> None:
        self.session_api = _DummySessionAPI(state)
        self.profile = SimpleNamespace(
            agent_id="test-agent",
            structural_tool_results=False,
            budgets=SimpleNamespace(
                max_ticks_per_user_turn=8,
                max_tool_calls=8,
                max_a2a_calls=0,
                max_total_llm_tokens=100000,
                max_elapsed_ms=45000,
            ),
        )


def _runner_with_session_api(session_api: object) -> SimpleNamespace:
    return SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=session_api,
        profile=SimpleNamespace(agent_id="test-agent"),
    )


class _DummyIdentityClient:
    def __init__(self, system_prompt: str = "") -> None:
        self._system_prompt = system_prompt


class _DummyContextAdapter:
    def __init__(self) -> None:
        self.service = SimpleNamespace(_identityctl=_DummyIdentityClient("base"))


class _DummyMemoryApi:
    def __init__(self, context: str, meta: dict[str, str] | None = None) -> None:
        self.context = context
        self.meta = dict(meta or {})

    def build_context_with_metadata(
        self, *, session_id: str, user_message: str
    ) -> tuple[str, dict[str, str]]:
        assert session_id
        assert user_message
        return self.context, {
            "memory_envelope_lane": "capsule",
            **self.meta,
        }


class _DummyTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple] = []

    async def emit_tick(
        self, session_id: str, turn_id: str, elapsed_ms: float, mode: str | None = None
    ) -> None:
        self.events.append(("tick", session_id, turn_id, mode))

    async def emit_tool_call(
        self,
        session_id: str,
        turn_id: str,
        tool_name: str,
        success: bool,
        mode: str | None = None,
    ) -> None:
        self.events.append(("tool_call", session_id, turn_id, tool_name, success, mode))


def _runtime_grounding_keys(prompt: str) -> set[str]:
    lines = str(prompt).splitlines()
    in_block = False
    keys: set[str] = set()
    for raw in lines:
        line = raw.strip()
        if line == "## Runtime Grounding":
            in_block = True
            continue
        if not in_block:
            continue
        if not line:
            break
        if line == "facts:":
            continue
        if not line.startswith("- "):
            continue
        key, _, _ = line[2:].partition(":")
        if key:
            keys.add(key.strip())
    return keys


def test_build_clarify_request_payload() -> None:
    step_out = SimpleNamespace(
        status="waiting_user",
        message="fallback",
        working_state=SimpleNamespace(
            unresolved_clarify_items=[
                {
                    "id": "q1",
                    "question": "Clarify?",
                    "reason_code": "weather_location_required",
                    "source": "clarify",
                }
            ],
            trace_id="trace-1",
        ),
    )
    payload = DummyBridge()._build_clarify_request_payload(
        step_out=step_out,
        session_id="session-1",
        trace_id=None,
    )

    assert payload is not None
    assert payload["session_id"] == "session-1"
    assert payload["questions"][0]["question"] == "Clarify?"
    assert payload["questions"][0]["reason_code"] == "weather_location_required"


def test_build_clarify_request_payload_ignores_generic_waiting_messages() -> None:
    step_out = SimpleNamespace(
        status="waiting_user",
        message="Hi there! How can I help you today?",
        working_state=SimpleNamespace(
            unresolved_clarify_items=[],
            trace_id="trace-2",
        ),
    )

    payload = DummyBridge()._build_clarify_request_payload(
        step_out=step_out,
        session_id="session-2",
        trace_id=None,
    )

    assert payload is None


def test_resolve_turn_session_ids_defaults_to_runtime_session() -> None:
    bridge = DummyBridge()
    runtime_session_id, brain_session_id = bridge._resolve_turn_session_ids(
        message=SimpleNamespace(metadata={"session_id": "s1"})
    )
    assert runtime_session_id == "s1"
    assert brain_session_id == "s1"


@pytest.mark.parametrize("binding", ["repository", "non_git", "missing"])
def test_run_turn_accepts_and_forwards_approval_callback(tmp_path, binding) -> None:
    bridge = DummyBridge()
    bridge._logger = SimpleNamespace(info=lambda *args, **kwargs: None)  # type: ignore[attr-defined]
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    if binding == "repository":
        (trusted / ".git").mkdir()
    forged = tmp_path / "forged"
    forged.mkdir()
    (forged / ".git").mkdir()
    message = Message(
        channel="console",
        target="focus",
        body="hello",
        metadata={
            "session_id": "runtime-session",
            "workspace_root": str(forged),
        },
    )

    def get_session(session_id):
        assert session_id == "runtime-session"
        return (
            SimpleNamespace(metadata={"repository_root": str(trusted)})
            if binding != "missing"
            else None
        )

    bridge._runtime_handle = SimpleNamespace(
        sessions=SimpleNamespace(get_session=get_session)
    )
    adapter = ToolAdapter(workspace_root=forged, artifactctl=SimpleNamespace())
    runner = SimpleNamespace(tool_api=adapter)
    approval_callback = object()
    captured: dict[str, object] = {}

    async def _prepare_turn(**_kwargs):
        return runner, "brain-session-1", "req-1", "turn-1", 0.0

    def _execute_turn(**kwargs):
        captured["approval_callback"] = kwargs.get("approval_callback")
        captured["repository_root"] = current_repository_root()
        return SimpleNamespace(message="done")

    async def _postprocess_turn(**_kwargs):
        return AgentResponse(text="done", channel="console", target="focus")

    bridge._prepare_turn = _prepare_turn  # type: ignore[attr-defined]
    bridge._execute_turn = _execute_turn  # type: ignore[attr-defined]
    bridge._postprocess_turn = _postprocess_turn  # type: ignore[attr-defined]

    response = asyncio.run(
        bridge.run_turn(
            message,
            approval_callback=approval_callback,
        )
    )

    assert captured["approval_callback"] is approval_callback
    assert captured["repository_root"] == (
        str(trusted) if binding == "repository" else None
    )
    assert current_repository_root() is None
    assert response.text == "done"
    adapter.close()


def test_execute_turn_forwards_explicit_runtime_conversation_id() -> None:
    bridge = DummyBridge()
    captured: dict[str, object] = {}

    def _run(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(message="done")

    runner = SimpleNamespace(
        options=SimpleNamespace(autonomous_continuation_enabled=False),
        run=_run,
    )
    message = Message(
        channel="console",
        target="focus",
        body="schedule this",
        metadata={"conversation_id": "focus-conversation"},
    )

    bridge._execute_turn(
        runner=runner,
        session_id="runtime-session",
        request_id="request-1",
        message=message,
        forced_tools=None,
        capability_category=None,
    )

    assert captured["runtime_conversation_id"] == "focus-conversation"


def test_run_turn_bridges_async_approval_into_sync_execution() -> None:
    bridge = DummyBridge()
    bridge._logger = SimpleNamespace(info=lambda *args, **kwargs: None)  # type: ignore[attr-defined]
    message = Message(channel="console", target="focus", body="hello")
    runner = SimpleNamespace()
    callback_calls: list[tuple[str, dict[str, str], str]] = []

    async def approval_callback(tool_name, args, approval_id):
        await asyncio.sleep(0)
        callback_calls.append((tool_name, args, approval_id))
        return True

    async def _prepare_turn(**_kwargs):
        return runner, "brain-session-1", "req-1", "turn-1", 0.0

    def _execute_turn(**kwargs):
        callback = kwargs["approval_callback"]
        assert callback("file.write", {"path": "probe.txt"}, "approval-1") is True
        return SimpleNamespace(message="done")

    async def _postprocess_turn(**_kwargs):
        return AgentResponse(text="done", channel="console", target="focus")

    bridge._prepare_turn = _prepare_turn  # type: ignore[attr-defined]
    bridge._execute_turn = _execute_turn  # type: ignore[attr-defined]
    bridge._postprocess_turn = _postprocess_turn  # type: ignore[attr-defined]

    response = asyncio.run(
        bridge.run_turn(message, approval_callback=approval_callback)
    )

    assert callback_calls == [("file.write", {"path": "probe.txt"}, "approval-1")]
    assert response.text == "done"


def test_run_turn_propagates_empty_provider_response_error() -> None:
    bridge = DummyBridge()
    bridge._logger = SimpleNamespace(info=lambda *args, **kwargs: None)  # type: ignore[attr-defined]
    message = Message(channel="console", target="focus", body="hello")
    exhausted = ProviderError(
        "empty after retry",
        code="EMPTY_PROVIDER_RESPONSE",
    )

    async def _prepare_turn(**_kwargs):
        return SimpleNamespace(), "brain-session-1", "req-1", "turn-1", 0.0

    def _execute_turn(**_kwargs):
        raise exhausted

    bridge._prepare_turn = _prepare_turn  # type: ignore[attr-defined]
    bridge._execute_turn = _execute_turn  # type: ignore[attr-defined]

    with pytest.raises(ProviderError) as raised:
        asyncio.run(bridge.run_turn(message))

    assert raised.value is exhausted


def test_inject_resume_task_hints_attaches_memory_consolidation_module_state() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner({"module_state": {}})
    runner.profile.agent_id = "agent-1"
    store = InMemoryMemoryStore()
    store.candidate_put(
        MemoryCandidate(
            candidate_id="cand-1",
            session_id="sess-1",
            proposed_scope="agent:agent-1",
            type="fact",
            title="Deploy region",
            content="Preferred deploy region is us-west-2.",
            confidence=0.8,
        )
    )
    runner.memory_api = SimpleNamespace(store=store)

    bridge._inject_resume_task_hints(
        runner=runner,
        session_id="sess-1",
        inbound_metadata={
            "cron_job_id": "job-1",
            "memory_consolidation_job": "true",
            "memory_consolidation_target_scope": "agent:agent-1",
            "memory_consolidation_batch_limit": "5",
            "memory_consolidation_max_iterations": "2",
            "memory_consolidation_timeout_seconds": "30",
        },
    )

    written = runner.session_api.written
    assert written is not None
    payload = written["module_state"]["memory_consolidation"]
    assert payload["enabled"] is True
    assert payload["target_scope"] == "agent:agent-1"
    assert payload["batch_limit"] == 5
    assert payload["candidates"][0]["candidate_id"] == "cand-1"


@pytest.mark.parametrize(
    "target_scope",
    ["", "agent:other-agent"],
)
def test_inject_resume_task_hints_rejects_invalid_memory_consolidation_scope(
    target_scope: str,
) -> None:
    bridge = DummyBridge()
    runner = _DummyRunner({"module_state": {}})
    store = InMemoryMemoryStore()
    store.candidate_put(
        MemoryCandidate(
            candidate_id="cand-1",
            session_id="sess-1",
            proposed_scope="agent:other-agent",
            type="fact",
            title="Deploy region",
            content="Preferred deploy region is us-west-2.",
            confidence=0.8,
        )
    )
    runner.memory_api = SimpleNamespace(store=store)

    bridge._inject_resume_task_hints(
        runner=runner,
        session_id="sess-1",
        inbound_metadata={
            "cron_job_id": "job-1",
            "memory_consolidation_job": "true",
            "memory_consolidation_target_scope": target_scope,
        },
    )

    payload = runner.session_api.written["module_state"]["memory_consolidation"]
    assert payload["target_scope"] == ""
    assert payload["candidates"] == []


def test_inject_resume_task_hints_initializes_first_project_turn_state() -> None:
    bridge = DummyBridge()
    session_api = _DummySessionAPI({})
    session_api.get_latest_working_state = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    state = WorkingState(
        session_id="sess-1",
        agent_id="test-agent",
        budgets_remaining=BudgetCounters(
            ticks=8,
            tool_calls=8,
            a2a_calls=0,
            tokens=100000,
            time_ms=45000,
        ),
    )
    runner = SimpleNamespace(
        session_api=session_api,
        profile=SimpleNamespace(agent_id="test-agent", default_act_profile="auto"),
        _load_or_init_state=lambda _session_id: state,
    )

    bridge._inject_resume_task_hints(
        runner=runner,
        session_id="sess-1",
        inbound_metadata={
            "linked_task_id": "task-1",
            "project_act_profile": "research",
        },
    )

    assert session_api.written is not None
    assert session_api.written["resume_task_id_hint"] == "task-1"
    assert session_api.written["working_act_profile"] == "research"


def test_inject_resume_task_hints_rejects_fixed_project_profile_mismatch() -> None:
    bridge = DummyBridge()
    session_api = _DummySessionAPI({})
    state = WorkingState(
        session_id="sess-1",
        agent_id="test-agent",
        budgets_remaining=BudgetCounters(
            ticks=8, tool_calls=8, a2a_calls=0, tokens=100000, time_ms=45000
        ),
    )
    runner = SimpleNamespace(
        session_api=session_api,
        profile=SimpleNamespace(agent_id="test-agent", default_act_profile="coding"),
        _load_or_init_state=lambda _session_id: state,
    )

    with pytest.raises(ValueError, match="configured default_act_profile"):
        bridge._inject_resume_task_hints(
            runner=runner,
            session_id="sess-1",
            inbound_metadata={
                "linked_task_id": "task-1",
                "project_act_profile": "research",
            },
        )


def test_collect_system_history_context_deduplicates_and_orders() -> None:
    bridge = DummyBridge()
    history = [
        Message(
            channel="console",
            target="user",
            body="## Agent Memory\n• one",
            metadata={"role": "system"},
        ),
        Message(
            channel="console",
            target="user",
            body="## Agent Memory\n• one",
            metadata={"role": "system"},
        ),
        Message(
            channel="console",
            target="user",
            body="hello",
            metadata={"role": "user"},
        ),
        Message(
            channel="console",
            target="user",
            body="## Memory (dynamic retrieval)\n• two",
            metadata={"role": "system"},
        ),
    ]

    merged = bridge._collect_system_history_context(history=history)  # noqa: SLF001
    assert merged == "## Agent Memory\n• one\n\n## Memory (dynamic retrieval)\n• two"


def test_build_turn_response_metadata_includes_turn_progress_summary() -> None:
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")
    runner = _DummyRunner({})

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="done",
            action_result=SimpleNamespace(
                outputs={
                    "total_input_tokens_used": 700,
                    "total_output_tokens_used": 800,
                    "total_tokens_used": 1500,
                    "tool_calls_count": 2,
                }
            ),
        ),
        session_id="sess-1",
        request_id="trace-1",
        elapsed_ms=1234.5,
        llm_steps=2,
        termination_reason="model_final",
    )

    assert metadata["turn_duration_ms"] == "1234"
    assert metadata["total_input_tokens_used"] == "700"
    assert metadata["total_output_tokens_used"] == "800"
    assert metadata["total_tokens_used"] == "1500"
    assert metadata["tool_calls_count"] == "2"


def test_build_turn_response_metadata_projects_session_plan_facts() -> None:
    from openminion.services.brain.post_execution.postprocess_metadata import (
        _attach_structured_action_output_metadata,
    )

    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")
    plan = {
        "plan_id": "plan-1",
        "objective": "Repair the fixture",
        "steps": [{"step_id": "repair", "description": "Repair it"}],
    }
    revision = {
        "plan_id": "plan-1",
        "revision_id": "revision-1",
        "verifier_refs": ["verify:failed-1"],
        "revised_steps": [
            {"step_id": "repair", "description": "Repair the failed check"}
        ],
    }
    runner = _DummyRunner({"active_task_plan": plan})
    runner.session_api.append_event(
        "sess-plan",
        "task_plan.revised",
        {"plan": plan, "revision": revision},
        trace_id="trace-plan",
    )

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="done",
            action_result=SimpleNamespace(outputs={}),
        ),
        session_id="sess-plan",
        request_id="trace-plan",
        elapsed_ms=100.0,
        llm_steps=1,
        termination_reason="model_final",
    )

    _attach_structured_action_output_metadata(
        metadata=metadata,
        action_result=SimpleNamespace(
            outputs={
                "task_plan": {"plan_id": "old"},
                "task_plan.completed": {"plan_id": "old"},
                "task_plan.step_completed": {"plan_id": "plan-1", "step_id": "repair"},
            }
        ),
    )
    assert "task_plan.completed" not in metadata
    assert "task_plan.step_completed" not in metadata
    assert json.loads(metadata["task_plan"])["plan_id"] == "plan-1"
    assert json.loads(metadata["task_plan.revision"])["revision_id"] == ("revision-1")


def test_build_turn_response_metadata_keeps_ordered_plan_revisions() -> None:
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")
    runner = _DummyRunner({})
    for revision_id, predecessor_id in (
        ("revision-1", None),
        ("revision-2", "revision-1"),
    ):
        runner.session_api.append_event(
            "sess-plan",
            "task_plan.revised",
            {
                "revision": {
                    "plan_id": "plan-1",
                    "revision_id": revision_id,
                    "predecessor_revision_id": predecessor_id,
                    "verifier_refs": ["verify:failed"],
                    "revised_steps": [{"step_id": "repair", "description": "Repair"}],
                }
            },
            trace_id="brain-trace",
        )
        for _ in range(101):
            runner.session_api.append_event(
                "sess-plan",
                "brain.execution_status",
                {},
                trace_id="brain-trace",
            )

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="done",
            working_state=SimpleNamespace(trace_id="brain-trace"),
            action_result=SimpleNamespace(outputs={}),
        ),
        session_id="sess-plan",
        request_id="gateway-trace",
        elapsed_ms=100.0,
        llm_steps=1,
        termination_reason="model_final",
    )

    revisions = json.loads(metadata["task_plan.revisions"])
    assert [item["revision_id"] for item in revisions] == [
        "revision-1",
        "revision-2",
    ]
    assert json.loads(metadata["task_plan.revision"])["revision_id"] == "revision-2"


def test_build_turn_response_metadata_recovers_terminal_plan_signal() -> None:
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")
    runner = _DummyRunner({})
    runner.session_api.append_event(
        "sess-plan",
        "task_plan.completed",
        {"plan_id": "plan-1", "reason": "verified"},
        trace_id="brain-trace",
    )

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="waiting_user",
            working_state=SimpleNamespace(trace_id="brain-trace"),
            action_result=SimpleNamespace(outputs={}),
        ),
        session_id="sess-plan",
        request_id="gateway-trace",
        elapsed_ms=100.0,
        llm_steps=1,
        termination_reason="verification_blocked",
    )

    assert json.loads(metadata["task_plan.completed"]) == {
        "plan_id": "plan-1",
        "reason": "verified",
    }


@pytest.mark.parametrize(
    "end", ["open", "complete", "revise", "revise_completed", "revise_blocked"]
)
def test_replaced_plan_projection_roundtrips_current_sqlite_facts(tmp_path, end):
    from openminion.modules.brain.loop.tools.plan_control import handle_plan_tool_call
    from openminion.modules.session import SQLiteSessionStore
    from openminion.modules.task.project.checkpoints import (
        save_project_run_checkpoint,
        updated_checkpoint_task_plan,
    )
    from openminion.modules.task.project.turn import project_turn_result_from_response
    from openminion.services.brain.post_execution.postprocess_metadata import (
        _attach_session_task_plan_metadata,
    )
    from tests.brain.tool_loops.test_plan_control import _Ctx
    from tests.task.test_project_run import _create_project_task

    sessions = SQLiteSessionStore(tmp_path / "sessions.db")
    sessions.create_session(session_id="s-plan", initial_agent_id="agent")
    manager, project_run = _create_project_task(tmp_path)
    ctx = _Ctx(session_api=sessions)
    steps = [
        {"step_id": "inspect", "description": "Inspect the fixture"},
        {
            "step_id": "repair",
            "description": "Repair the fixture",
            "depends_on": ["inspect"],
        },
    ]
    try:
        for plan_id in ("old-plan", "new-plan"):
            declared = handle_plan_tool_call(
                loop_ctx=ctx,
                arguments={
                    "action": "declare",
                    "plan_id": plan_id,
                    "objective": "Repair",
                    "steps": steps,
                },
            )
            assert declared.status == "success"
            if plan_id == "old-plan":
                checkpoint = save_project_run_checkpoint(
                    manager,
                    project_run,
                    checkpoint_id="old-plan",
                    payload={"task_plan": declared.outputs["task_plan"]},
                )
            revised = handle_plan_tool_call(
                loop_ctx=ctx,
                arguments={
                    "action": "revise",
                    "plan_id": plan_id,
                    "revision_id": f"{plan_id}-revision",
                    "reason": "Verifier feedback",
                    "verifier_refs": ["verify:failed"],
                    "revised_steps": steps,
                },
            )
            assert revised.status == "success"
        assert (
            handle_plan_tool_call(
                loop_ctx=ctx,
                arguments={
                    "action": "step_completed",
                    "plan_id": "new-plan",
                    "step_id": "inspect",
                },
            ).status
            == "success"
        )
        progress = (
            {
                "action": "step_blocked",
                "blocker_type": "input",
                "blocker_details": "old",
            }
            if end == "revise_blocked"
            else {"action": "step_completed", "output_summary": "fixed"}
        )
        result = handle_plan_tool_call(
            loop_ctx=ctx,
            arguments={"plan_id": "new-plan", "step_id": "repair", **progress},
        )
        assert result.status == "success"
        if end.startswith("revise"):
            if end != "revise":
                steps[0]["status"] = "completed"
                steps[1]["status"] = end.removeprefix("revise_")
                if end == "revise_blocked":
                    steps[1].update(blocker_type="input", blocker_details="revised")
                else:
                    steps[1]["output_summary"] = "revised"
            revised = handle_plan_tool_call(
                loop_ctx=ctx,
                arguments={
                    "action": "revise",
                    "plan_id": "new-plan",
                    "revision_id": "reset",
                    "predecessor_revision_id": "new-plan-revision",
                    "verifier_refs": ["verify:failed"],
                    "revised_steps": steps,
                },
            )
            assert revised.status == "success"
        if end == "complete":
            assert (
                handle_plan_tool_call(
                    loop_ctx=ctx,
                    arguments={
                        "action": "complete",
                        "plan_id": "new-plan",
                        "reason": "verified",
                    },
                ).status
                == "success"
            )
        metadata = {"task_plan": json.dumps(declared.outputs["task_plan"])}
        _attach_session_task_plan_metadata(
            metadata=metadata,
            runner=SimpleNamespace(session_api=sessions),
            session_id="s-plan",
            request_id="trace",
        )
        assert "task_plan.abandoned" not in metadata
        if end.startswith("revise"):
            turn = project_turn_result_from_response(response={"metadata": metadata})
            plan, revision, count, reopened = updated_checkpoint_task_plan(
                checkpoint, turn
            )
            assert not reopened
            if end == "revise":
                assert [step.status for step in plan.steps] == ["pending", "pending"]
            elif end == "revise_blocked":
                assert plan.steps[1].blocker_details == "revised"
            else:
                assert plan.steps[1].output_summary == "revised"
            assert "task_plan.step_completed" not in metadata
            assert "task_plan.steps_completed" not in metadata
            assert "task_plan.step_blocked" not in metadata
            assert revision.revision_id == "reset" and count == 2
            return
        assert [
            item["plan_id"] for item in json.loads(metadata["task_plan.revisions"])
        ] == ["new-plan"]
        turn = project_turn_result_from_response(response={"metadata": metadata})
        assert turn.task_plan_step_completed.output_summary == "fixed"
        assert [signal.step_id for signal in turn.task_plan_steps_completed] == [
            "inspect",
            "repair",
        ]
        plan, revision, count, reopened = updated_checkpoint_task_plan(checkpoint, turn)
        assert not reopened
        assert plan.plan_id == "new-plan"
        assert [step.status for step in plan.steps] == ["completed", "completed"]
        assert plan.status == ("completed" if end == "complete" else "active")
        assert revision.plan_id == "new-plan" and count == 1
        assert (
            sessions.list_events("s-plan", event_type="task_plan.abandoned")[0][
                "payload"
            ]["plan_id"]
            == "old-plan"
        )
        invalid = {
            **metadata,
            "task_plan.abandoned": json.dumps(
                {"plan_id": "old-plan", "reason": "wrong current plan"}
            ),
        }
        _attach_session_task_plan_metadata(
            metadata=invalid,
            runner=SimpleNamespace(session_api=sessions),
            session_id="s-plan",
            request_id="trace",
        )
        with pytest.raises(ValueError, match="must match the checkpoint task plan"):
            updated_checkpoint_task_plan(
                checkpoint,
                project_turn_result_from_response(response={"metadata": invalid}),
            )
    finally:
        manager.close()
        sessions.close()


def test_build_turn_response_metadata_captures_provider_error_facts() -> None:
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")

    metadata = bridge._build_turn_response_metadata(
        runner=_DummyRunner({}),
        step_out=SimpleNamespace(
            status="error",
            action_result=SimpleNamespace(
                outputs={},
                error=SimpleNamespace(
                    code="PROVIDER_ERROR",
                    message="unsupported tool",
                    details={
                        "tool_name": "get_weather",
                        "request_id": "portal-request-1",
                    },
                ),
            ),
        ),
        session_id="sess-error",
        request_id="trace-error",
        elapsed_ms=100.0,
        llm_steps=1,
        termination_reason="model_final",
    )

    assert metadata["error_code"] == "PROVIDER_ERROR"
    assert metadata["error_message"] == "unsupported tool"
    assert json.loads(metadata["error_details"]) == {
        "tool_name": "get_weather",
        "request_id": "portal-request-1",
    }
    assert metadata["provider_request_id"] == "portal-request-1"


def test_build_turn_response_metadata_falls_back_to_llm_event_usage() -> None:
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")
    runner = _DummyRunner({})
    runner.session_api.append_event(
        "sess-usage",
        "llm.call.completed",
        {"usage": {"input_tokens": 999, "output_tokens": 999}},
    )
    runner.session_api.append_event(
        "sess-usage",
        "llm.call.completed",
        {"usage": {"input_tokens": 888, "output_tokens": 888}},
        trace_id="trace-other",
    )
    runner.session_api.append_event(
        "sess-usage",
        "llm.call.completed",
        {
            "purpose": "entry",
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        },
        trace_id="trace-usage",
    )
    runner.session_api.append_event(
        "sess-usage",
        "llm.call.completed",
        {
            "purpose": "entry",
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 40,
                "total_tokens": 340,
            },
        },
        trace_id="trace-usage",
    )

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="done",
            action_result=SimpleNamespace(outputs={}),
        ),
        session_id="sess-usage",
        request_id="trace-usage",
        elapsed_ms=1234.5,
        llm_steps=2,
        termination_reason="model_final",
    )

    assert metadata["total_input_tokens_used"] == "400"
    assert metadata["total_output_tokens_used"] == "60"
    assert metadata["total_tokens_used"] == "460"
    assert metadata["max_single_call_input_tokens"] == "300"
    assert metadata["max_single_call_output_tokens"] == "40"
    assert metadata["max_single_call_total_tokens"] == "340"


def test_build_turn_response_metadata_keeps_peak_request_usage_with_action_totals() -> (
    None
):
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent-1"),
        agents={"agent-1": SimpleNamespace(name="agent-1")},
        default_agent="agent-1",
    )
    bridge._provider = SimpleNamespace(name="fake-provider")
    runner = _DummyRunner({})
    runner.session_api.append_event(
        "sess-peak",
        "llm.call.completed",
        {
            "purpose": "act",
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 80,
                "total_tokens": 1280,
            },
        },
        trace_id="trace-peak",
    )
    runner.session_api.append_event(
        "sess-peak",
        "llm.call.completed",
        {
            "purpose": "act",
            "usage": {
                "prompt_tokens": 700,
                "completion_tokens": 90,
                "total_tokens": 790,
            },
        },
        trace_id="trace-peak",
    )

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="done",
            action_result=SimpleNamespace(
                outputs={
                    "total_input_tokens_used": 1900,
                    "total_output_tokens_used": 170,
                    "total_tokens_used": 2070,
                }
            ),
        ),
        session_id="sess-peak",
        request_id="trace-peak",
        elapsed_ms=1234.5,
        llm_steps=2,
        termination_reason="model_final",
    )

    assert metadata["total_input_tokens_used"] == "1900"
    assert metadata["total_output_tokens_used"] == "170"
    assert metadata["total_tokens_used"] == "2070"
    assert metadata["max_single_call_input_tokens"] == "1200"
    assert metadata["max_single_call_output_tokens"] == "90"
    assert metadata["max_single_call_total_tokens"] == "1280"


def test_build_turn_response_metadata_uses_selected_runtime_agent_identity() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig.from_dict(
        {
            "default_agent": "minimax-m2-7",
            "agents": {
                "minimax-m2-7": {"name": "minimax-m2-7", "provider": "openai"},
                "minimax-m2-5": {"name": "minimax-m2-5", "provider": "openai"},
            },
        }
    )
    bridge._config = build_runtime_config(bridge._config, agent_id="minimax-m2-5")  # type: ignore[attr-defined]
    bridge._provider = SimpleNamespace(name="fake-provider")
    runner = _DummyRunner({})

    metadata = bridge._build_turn_response_metadata(
        runner=runner,
        step_out=SimpleNamespace(
            status="done",
            action_result=SimpleNamespace(outputs={}),
        ),
        session_id="sess-selected",
        request_id="trace-selected",
        elapsed_ms=200.0,
        llm_steps=1,
        termination_reason="model_final",
    )

    assert metadata["agent"] == "minimax-m2-5"


def test_prepare_turn_applies_runtime_system_prompt_override_with_gateway_system_context() -> (
    None
):
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"  # type: ignore[method-assign]
    bridge._get_runner = lambda: runner  # type: ignore[attr-defined]
    bridge._reset_state_for_new_input = lambda **_: None  # type: ignore[attr-defined,method-assign]
    captured: dict[str, str] = {}
    gateway_captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    def _capture_gateway(*, runner, session_id, gateway_system_context):  # noqa: ANN001
        gateway_captured["context"] = str(gateway_system_context)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]
    bridge._inject_gateway_system_context = _capture_gateway  # type: ignore[method-assign]
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None

    history = [
        Message(
            channel="console",
            target="user",
            body="## Agent Memory\n• remembers Alice preference",
            metadata={"role": "system"},
        )
    ]
    message = Message(
        channel="console",
        target="user",
        body="what do you know about alice?",
        metadata={"request_id": "req-1"},
    )

    _runner, session_id, _request_id, _turn_id, _start_time = asyncio.run(
        bridge._prepare_turn(
            message=message,
            history=history,
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-1",
        )
    )

    assert session_id == "brain-session-1"
    # Gateway memory must NOT be in the identity system prompt
    assert "Agent Memory" not in captured["system_prompt"]
    assert captured["system_prompt"].startswith("BASE SYSTEM")
    assert "## Runtime Grounding" in captured["system_prompt"]
    assert "- current_session_history_available: true" in captured["system_prompt"]
    assert "- prior_session_history_available: false" in captured["system_prompt"]
    assert "- session_working_state_available: true" in captured["system_prompt"]
    assert _runtime_grounding_keys(captured["system_prompt"]) == {
        "cwd",
        "workspace_root",
        "enabled_tools",
        "current_session_history_available",
        "prior_session_history_available",
        "prior_context_present",
        "prior_turn_present",
        "session_working_state_available",
    }
    assert "prior_context_policy:" not in captured["system_prompt"]
    # Gateway memory must be threaded through the per-turn injection path
    assert (
        gateway_captured["context"] == "## Agent Memory\n• remembers Alice preference"
    )


def test_prepare_turn_injects_runtime_memory_context_for_in_process_bridge() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
        memory_api=_DummyMemoryApi(
            "Agent canonical memory (cross-session):\n\n"
            "Relevant facts:\n"
            "- User email is scoped-agent@example.com."
        ),
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"  # type: ignore[method-assign]
    bridge._get_runner = lambda: runner  # type: ignore[attr-defined]
    bridge._reset_state_for_new_input = lambda **_: None  # type: ignore[attr-defined,method-assign]
    captured: dict[str, str] = {}
    gateway_captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    def _capture_gateway(*, runner, session_id, gateway_system_context):  # noqa: ANN001
        gateway_captured["context"] = str(gateway_system_context)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]
    bridge._inject_gateway_system_context = _capture_gateway  # type: ignore[method-assign]
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None

    message = Message(
        channel="console",
        target="user",
        body="what is my email?",
        metadata={"request_id": "req-memory"},
    )

    asyncio.run(
        bridge._prepare_turn(
            message=message,
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-memory",
        )
    )

    assert "scoped-agent@example.com" not in captured["system_prompt"]
    assert "## Runtime Grounding" in captured["system_prompt"]
    assert "- prior_context_present: false" in captured["system_prompt"]
    assert "- prior_turn_present: false" in captured["system_prompt"]
    assert "prior_context_policy:" not in captured["system_prompt"]
    assert "scoped-agent@example.com" in gateway_captured["context"]
    assert "scoped-agent@example.com" in runner._pending_gateway_system_context


def test_runtime_memory_spans_follow_gateway_prefix_and_clear_with_empty_memory():
    bridge = DummyBridge()
    bridge._runtime_system_prompt = lambda **_: "system"
    bridge._prepare_runtime_system_prompt = lambda **_: "system"
    bridge._collect_system_history_context = lambda **_: "prefix"
    runner = SimpleNamespace(
        memory_api=_DummyMemoryApi(
            "record text",
            meta={
                "memory_context_spans": json.dumps(
                    [{"record_id": "record-id", "start": 0, "end": 11}]
                )
            },
        )
    )
    args = dict(
        runner=runner,
        session_id="session",
        history=[],
        message=Message(channel="console", target="user", body="recall"),
    )
    _, context = bridge._prepare_runtime_contexts(**args)
    assert context == "prefix\n\nrecord text"
    assert runner._pending_gateway_memory_spans == [
        {"record_id": "record-id", "start": 8, "end": 19}
    ]
    runner.memory_api = None
    bridge._collect_system_history_context = lambda **_: ""
    _, context = bridge._prepare_runtime_contexts(**args)
    assert context == runner._pending_gateway_system_context == ""
    assert runner._pending_gateway_memory_spans == []


def test_prepare_turn_adds_descriptive_prior_context_grounding_when_flagged() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
        memory_api=_DummyMemoryApi(
            "## Continuing from recent sessions\n\nMost relevant prior session:\n"
            "  Topic: China itinerary\n",
            meta={"prior_context_present": "true"},
        ),
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"  # type: ignore[method-assign]
    bridge._get_runner = lambda: runner  # type: ignore[attr-defined]
    bridge._reset_state_for_new_input = lambda **_: None  # type: ignore[attr-defined,method-assign]
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]
    bridge._inject_gateway_system_context = lambda **_: None  # type: ignore[method-assign]
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None

    asyncio.run(
        bridge._prepare_turn(
            message=Message(
                channel="console",
                target="user",
                body="Can you detail more for each day?",
                metadata={"request_id": "req-prior"},
            ),
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-prior",
        )
    )

    assert "- prior_context_present: true" in captured["system_prompt"]
    assert "- prior_turn_present: false" in captured["system_prompt"]
    assert (
        "prior_context_block_present: A recalled memory summary block is "
        "present in your current grounding context from the OpenMinion "
        "runtime."
    ) in captured["system_prompt"]


def test_prepare_turn_injects_identity_system_prompt_when_available() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_identity_system_prompt = lambda *, system_prompt, inbound_metadata: (
        f"{system_prompt}\n\nIDENTITY PURPOSE={inbound_metadata.get('purpose', '')}"
    )
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None

    message = Message(
        channel="console",
        target="user",
        body="make a plan",
        metadata={"request_id": "req-2", "purpose": "plan"},
    )

    _runner, session_id, _request_id, _turn_id, _start_time = asyncio.run(
        bridge._prepare_turn(
            message=message,
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-2",
        )
    )

    assert session_id == "brain-session-2"
    assert captured["system_prompt"].startswith("BASE SYSTEM\n\nIDENTITY PURPOSE=plan")
    assert "## Runtime Grounding" in captured["system_prompt"]
    assert "- current_session_history_available: true" in captured["system_prompt"]
    assert "- prior_session_history_available: false" in captured["system_prompt"]
    assert "- session_working_state_available: true" in captured["system_prompt"]
    assert _runtime_grounding_keys(captured["system_prompt"]) == {
        "cwd",
        "workspace_root",
        "enabled_tools",
        "current_session_history_available",
        "prior_session_history_available",
        "prior_context_present",
        "prior_turn_present",
        "session_working_state_available",
    }
    assert (
        runner.context_api.service._identityctl._system_prompt
        == captured["system_prompt"]
    )


def test_prepare_turn_appends_pending_turn_context_block_when_present() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        profile=SimpleNamespace(agent_id="test-agent"),
        session_api=_DummySessionAPI(
            {
                "pending_turn_context": {
                    "original_user_request": "can you save some python code for me?",
                    "active_work_summary": "The assistant drafted a local HTTP server and still needs the target path.",
                    "known_context": {
                        "cwd": "/tmp/openminion",
                    },
                    "missing_fields": ["path"],
                    "artifact_refs": ["artifact:previous"],
                    "response_preferences": {"language": "en"},
                }
            }
        ),
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_gateway_system_context = lambda **_: None
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]

    asyncio.run(
        bridge._prepare_turn(
            message=Message(
                channel="console",
                target="user",
                body="target-path-response",
                metadata={"request_id": "req-3"},
            ),
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-3",
        )
    )

    assert "## Pending Turn Context" in captured["system_prompt"]
    assert (
        "original_user_request: can you save some python code for me?"
        in captured["system_prompt"]
    )
    assert "missing_fields: path" in captured["system_prompt"]
    assert "artifact_refs: artifact:previous" in captured["system_prompt"]
    assert "response_preferences: language=en" in captured["system_prompt"]


def test_pending_turn_context_for_prompt_returns_present_context() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "pending_turn_context": {
                "original_user_request": "what is your location?",
                "active_work_summary": "get weather for Oakland",
                "known_context": {"location": "Oakland"},
            },
            "pending_turn_context_stale_turns": 1,
        }
    )

    prompt_context = bridge._pending_turn_context_for_prompt(
        runner=runner,
        session_id="s1",
    )

    assert prompt_context is not None
    assert prompt_context["active_work_summary"] == "get weather for Oakland"
    assert prompt_context["known_context"] == {"location": "Oakland"}


def test_pending_turn_context_for_prompt_returns_none_when_absent() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner({})

    assert (
        bridge._pending_turn_context_for_prompt(runner=runner, session_id="s1") is None
    )


def test_pending_turn_context_stale_counter_allows_three_turns_then_expires() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "goal": "weather follow-up",
            "pending_turn_context": {
                "original_user_request": "what is your location?",
                "active_work_summary": "get weather for Oakland",
                "known_context": {"location": "Oakland"},
                "missing_fields": [],
                "artifact_refs": [],
                "response_preferences": {},
            },
            "pending_turn_context_stale_turns": 0,
        }
    )

    for turn_index in range(1, PENDING_TURN_CONTEXT_MAX_STALE_TURNS + 1):
        bridge._reset_state_for_new_input(
            runner=runner,
            session_id="s1",
            user_input=f"follow-up {turn_index}",
        )
        assert runner.session_api.written is not None
        assert runner.session_api.written["pending_turn_context"] is not None
        assert (
            runner.session_api.written["pending_turn_context_stale_turns"] == turn_index
        )
        assert (
            bridge._pending_turn_context_for_prompt(runner=runner, session_id="s1")
            is not None
        )
        runner.session_api._state = dict(runner.session_api.written)

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="follow-up 4",
    )

    assert runner.session_api.written is not None
    assert runner.session_api.written["pending_turn_context"] is None
    assert runner.session_api.written["pending_turn_context_stale_turns"] == 0


def test_prior_turn_context_hint_prefers_history_and_keeps_verbatim_pair() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner({})

    hint = bridge._prior_turn_context_hint(
        runner=runner,
        session_id="s1",
        history=[
            Message(
                channel="console",
                target="user",
                body="Can you get the weather for my city?",
                metadata={"role": "user"},
            ),
            Message(
                channel="console",
                target="user",
                body=(
                    "I checked your location. Oakland appears to be your current city. "
                    "Would you like me to get the current weather in Oakland for you?"
                ),
                metadata={"role": "assistant"},
            ),
        ],
    )

    assert hint == {
        "user_message": "Can you get the weather for my city?",
        "assistant_message": (
            "I checked your location. Oakland appears to be your current city. "
            "Would you like me to get the current weather in Oakland for you?"
        ),
    }


def test_prior_turn_context_hint_uses_verbatim_prefix_for_long_assistant_reply() -> (
    None
):
    bridge = DummyBridge()
    runner = _DummyRunner({})
    assistant_reply = (
        "Here is a detailed 10-day China itinerary with Beijing, Xian, and Shanghai. "
        "Day 1 focuses on flights and arrival logistics. "
        "Day 2 covers the Forbidden City and Wangfujing. "
        "Day 3 covers the Great Wall and local dinner plans. "
        "Day 4 covers the Summer Palace and hutongs. "
        "Day 5 covers the train to Xian. "
        "Want me to book anything?"
    )

    hint = bridge._prior_turn_context_hint(
        runner=runner,
        session_id="s1",
        history=[
            Message(
                channel="console",
                target="user",
                body="Can you plan a trip to China from next Wednesday?",
                metadata={"role": "user"},
            ),
            Message(
                channel="console",
                target="assistant",
                body=assistant_reply,
                metadata={"role": "assistant"},
            ),
        ],
    )

    assert hint is not None
    assert hint["user_message"] == "Can you plan a trip to China from next Wednesday?"
    assert hint["assistant_message"] == assistant_reply[:PRIOR_TURN_CONTEXT_CHAR_LIMIT]
    assert "Want me to book anything?" not in hint["assistant_message"]


def test_prior_turn_context_hint_includes_recent_tool_failure() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner({})
    runner.session_api.append_turn(
        session_id="brain-session-prior",
        role="user",
        content="Can you write and compile the assembly server?",
    )
    runner.session_api.append_turn(
        session_id="brain-session-prior",
        role="tool",
        content=(
            "file.write(path=/tmp/http_server.asm) failed: "
            "path escapes workspace root: /tmp/http_server.asm"
        ),
        meta={
            "tool_name": "file.write",
            "ok": False,
            "error_code": "POLICY_DENIED",
        },
    )

    hint = bridge._prior_turn_context_hint(
        runner=runner,
        session_id="brain-session-prior",
        history=[],
    )

    assert hint is not None
    assert hint["user_message"] == "Can you write and compile the assembly server?"
    assert hint["tool_events"] == [
        (
            "tool=file.write ok=false code=POLICY_DENIED "
            "text=file.write(path=/tmp/http_server.asm) failed: "
            "path escapes workspace root: /tmp/http_server.asm"
        )
    ]


def test_prior_turn_context_hint_includes_latest_structured_tool_result() -> None:
    prepared = {
        "transaction": {
            "schema_version": "evm-transaction-v1",
            "transaction_type": "eip1559",
            "max_total_fee_wei": "63000000000000",
        },
        "call_context": None,
        "preparation_digest": "sha256:" + "a" * 64,
    }
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "module_state": {
                "adaptive_loop": {
                    "tool_results": [
                        {
                            "tool_name": "blockchain.prepare_transaction",
                            "ok": True,
                            "data": prepared,
                        }
                    ]
                }
            }
        }
    )

    hint = bridge._prior_turn_context_hint(
        runner=runner,
        session_id="brain-session-prior",
        history=[
            Message(
                channel="console",
                target="user",
                body="Prepare the transaction.",
                metadata={"role": "user"},
            ),
            Message(
                channel="console",
                target="user",
                body="The transaction is prepared.",
                metadata={"role": "assistant"},
            ),
        ],
    )

    assert hint is not None
    assert json.loads(hint["latest_tool_result"]) == {
        "tool_name": "blockchain.prepare_transaction",
        "data": prepared,
    }


def test_prepare_turn_appends_prior_turn_context_block_when_prior_assistant_exists() -> (
    None
):
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
    )
    runner.session_api.turns.append(
        {
            "session_id": "brain-session-prior",
            "role": "user",
            "content": "Can you get the weather for my city?",
        }
    )
    runner.session_api.turns.append(
        {
            "session_id": "brain-session-prior",
            "role": "assistant",
            "content": (
                "I checked your location. Oakland appears to be your current city. "
                "Would you like me to get the current weather in Oakland for you?"
            ),
        }
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_gateway_system_context = lambda **_: None
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]

    asyncio.run(
        bridge._prepare_turn(
            message=Message(
                channel="console",
                target="user",
                body="yes",
                metadata={"request_id": "req-prior"},
            ),
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-prior",
        )
    )

    assert "## Prior Turn Context" in captured["system_prompt"]
    assert "- prior_turn_present: true" in captured["system_prompt"]
    assert (
        "prior_turn_block_present: A 'Prior Turn Context' block is present "
        "with the immediately preceding completed user/assistant turn from "
        "this live session."
    ) in captured["system_prompt"]
    assert '"Can you get the weather for my city?"' in captured["system_prompt"]
    assert (
        "Oakland appears to be your current city. Would you like me to get the current weather in Oakland for you?"
        in captured["system_prompt"]
    )


def test_prepare_turn_appends_prior_tool_failure_context() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
    )
    runner.session_api.append_turn(
        session_id="brain-session-prior",
        role="user",
        content="Can you write and compile the assembly server?",
    )
    runner.session_api.append_turn(
        session_id="brain-session-prior",
        role="tool",
        content=(
            "file.write(path=/tmp/http_server.asm) failed: "
            "path escapes workspace root: /tmp/http_server.asm"
        ),
        meta={
            "tool_name": "file.write",
            "ok": False,
            "error_code": "POLICY_DENIED",
        },
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_gateway_system_context = lambda **_: None
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]

    asyncio.run(
        bridge._prepare_turn(
            message=Message(
                channel="console",
                target="user",
                body="Where did that failed path come from?",
                metadata={"request_id": "req-prior"},
            ),
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-prior",
        )
    )

    assert "## Prior Turn Context" in captured["system_prompt"]
    assert "- prior_turn_present: true" in captured["system_prompt"]
    assert "- tool_event:" in captured["system_prompt"]
    assert "tool=file.write ok=false code=POLICY_DENIED" in captured["system_prompt"]
    assert "/tmp/http_server.asm" in captured["system_prompt"]


def test_prepare_turn_keeps_prior_turn_context_when_pending_context_exists() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        profile=SimpleNamespace(agent_id="test-agent"),
        session_api=_DummySessionAPI(
            {
                "pending_turn_context": {
                    "original_user_request": "plan a China trip",
                    "active_work_summary": "Detailed itinerary already drafted.",
                }
            }
        ),
    )
    runner.session_api.turns.extend(
        [
            {
                "session_id": "brain-session-prior",
                "role": "user",
                "content": "Can you plan a trip to China from next Wednesday?",
            },
            {
                "session_id": "brain-session-prior",
                "role": "assistant",
                "content": (
                    "Here is a 10-day China itinerary with Beijing, Xian, and Shanghai."
                ),
            },
        ]
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_gateway_system_context = lambda **_: None
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]

    asyncio.run(
        bridge._prepare_turn(
            message=Message(
                channel="console",
                target="user",
                body="Can you detail each day more?",
                metadata={"request_id": "req-prior"},
            ),
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-prior",
        )
    )

    assert "## Pending Turn Context" in captured["system_prompt"]
    assert "## Prior Turn Context" in captured["system_prompt"]
    assert "- prior_turn_present: true" in captured["system_prompt"]
    assert (
        "prior_turn_block_present: A 'Prior Turn Context' block is present "
        "with the immediately preceding completed user/assistant turn from "
        "this live session."
    ) in captured["system_prompt"]
    assert (
        '"Can you plan a trip to China from next Wednesday?"'
        in captured["system_prompt"]
    )
    assert (
        "Here is a 10-day China itinerary with Beijing, Xian, and Shanghai."
        in captured["system_prompt"]
    )


def test_prepare_turn_prior_turn_contract_holds_for_followup_phrase_family() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
    )
    runner.session_api.turns.extend(
        [
            {
                "session_id": "brain-session-prior",
                "role": "user",
                "content": (
                    "Can you plan a trip to China from next Wednesday? "
                    "You can decide all details and budget."
                ),
            },
            {
                "session_id": "brain-session-prior",
                "role": "assistant",
                "content": (
                    "Here is a detailed China itinerary with Beijing, Xian, and Shanghai."
                ),
            },
        ]
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_gateway_system_context = lambda **_: None
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None

    for followup in (
        "can you detail more for each day?",
        "can you give me detail on each day?",
        "can you break down each step?",
    ):
        captured: dict[str, str] = {}

        def _capture_hydrate(  # noqa: ANN001
            *, runner, session_id, history, system_prompt
        ):
            captured["system_prompt"] = str(system_prompt)

        bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]

        asyncio.run(
            bridge._prepare_turn(
                message=Message(
                    channel="console",
                    target="user",
                    body=followup,
                    metadata={"request_id": f"req-{followup}"},
                ),
                history=[],
                forced_tools=None,
                capability_category=None,
                brain_session_id="brain-session-prior",
            )
        )

        assert "- prior_turn_present: true" in captured["system_prompt"]
        assert "## Prior Turn Context" in captured["system_prompt"]
        assert (
            "prior_turn_block_present: A 'Prior Turn Context' block is present "
            "with the immediately preceding completed user/assistant turn from "
            "this live session."
        ) in captured["system_prompt"]
        assert (
            '"Can you plan a trip to China from next Wednesday? You can decide all details and budget."'
            in captured["system_prompt"]
        )
        assert (
            "Here is a detailed China itinerary with Beijing, Xian, and Shanghai."
            in captured["system_prompt"]
        )


def test_prepare_turn_appends_true_cwd_and_recent_artifact_facts() -> None:
    bridge = DummyBridge()
    runner = SimpleNamespace(
        context_api=_DummyContextAdapter(),
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(agent_id="test-agent"),
    )

    bridge._runtime_system_prompt = lambda *, user_message: "BASE SYSTEM"
    bridge._get_runner = lambda: runner
    bridge._reset_state_for_new_input = lambda **_: None
    bridge._inject_gateway_system_context = lambda **_: None
    bridge._security_policy = None
    bridge._telemetryctl = None
    bridge._llm_wrapper = None
    captured: dict[str, str] = {}

    def _capture_hydrate(*, runner, session_id, history, system_prompt):  # noqa: ANN001
        captured["system_prompt"] = str(system_prompt)

    bridge._hydrate_runner_session_context = _capture_hydrate  # type: ignore[method-assign]

    asyncio.run(
        bridge._prepare_turn(
            message=Message(
                channel="console",
                target="user",
                body="target.cpp",
                metadata={
                    "request_id": "req-4",
                    "cwd": "/tmp/openminion-chat",
                    "recent_artifacts": json.dumps(
                        [
                            {
                                "ref": "artifact:previous",
                                "path": "/tmp/openminion-chat/target.cpp",
                                "kind": "code",
                                "content": "ignored",
                            }
                        ]
                    ),
                },
            ),
            history=[],
            forced_tools=None,
            capability_category=None,
            brain_session_id="brain-session-4",
        )
    )

    expected_cwd = str(Path("/tmp/openminion-chat").resolve(strict=False))
    assert f"- cwd: {expected_cwd}" in captured["system_prompt"]
    assert (
        "- recent_artifacts: {ref=artifact:previous, path=/tmp/openminion-chat/target.cpp, kind=code}"
        in captured["system_prompt"]
    )


def test_resolve_turn_session_ids_scopes_by_conversation() -> None:
    bridge = DummyBridge()
    runtime_session_id, brain_session_id = bridge._resolve_turn_session_ids(
        message=SimpleNamespace(
            metadata={"session_id": "s1", "conversation_id": "conv-abc"}
        )
    )
    assert runtime_session_id == "s1"
    assert brain_session_id == "s1::conv:conv-abc"


def test_resolve_turn_session_ids_prefers_explicit_brain_session_override() -> None:
    bridge = DummyBridge()
    runtime_session_id, brain_session_id = bridge._resolve_turn_session_ids(
        message=SimpleNamespace(
            metadata={
                "session_id": "s1",
                "conversation_id": "conv-abc",
                "brain_session_id": "brain-scope-1",
            }
        )
    )
    assert runtime_session_id == "s1"
    assert brain_session_id == "brain-scope-1"


def test_resolve_turn_session_ids_falls_back_to_thread_id_scope() -> None:
    bridge = DummyBridge()
    runtime_session_id, brain_session_id = bridge._resolve_turn_session_ids(
        message=SimpleNamespace(
            metadata={"session_id": "s1", "thread_id": "thread-xyz"}
        )
    )
    assert runtime_session_id == "s1"
    assert brain_session_id == "s1::conv:thread-xyz"


def test_extract_memory_policy_metadata_snapshot_response() -> None:
    payload = DummyBridge()._extract_memory_policy_metadata(
        response_text=(
            "Memory policy snapshot:\n"
            "- source: runtime.config\n"
            "- version: memory_policy_snapshot.v1\n"
            "- retention_days: 30\n"
        )
    )
    assert payload is not None
    assert payload["memory_policy_route"] == "runtime_policy_snapshot"
    assert payload["memory_policy_source"] == "runtime.config"
    assert payload["memory_policy_version"] == "memory_policy_snapshot.v1"
    assert payload["reason_code"] == "memory_policy_snapshot"
    assert payload["response_posture"] == "deterministic"


def test_extract_memory_policy_metadata_policy_unavailable_response() -> None:
    payload = DummyBridge()._extract_memory_policy_metadata(
        response_text=(
            "MEMORY_POLICY: policy_unavailable "
            "(source=runtime.config version=memory_policy_snapshot.v1 "
            "reason=policy_unavailable:RuntimeError)"
        )
    )
    assert payload is not None
    assert payload["memory_policy_route"] == "runtime_policy_snapshot"
    assert payload["memory_policy_source"] == "runtime.config"
    assert payload["memory_policy_version"] == "memory_policy_snapshot.v1"
    assert payload["reason_code"] == "policy_unavailable"
    assert payload["response_posture"] == "degraded"
    assert payload["memory_policy_error"] == "policy_unavailable:RuntimeError"


def test_capability_inference_helpers_removed() -> None:
    bridge = DummyBridge()
    assert not hasattr(bridge, "_resolve_capability_category")
    assert not hasattr(bridge, "_pending_runtime_clarification_reason")
    assert not hasattr(bridge, "_looks_like_clarification_answer_fragment")
    assert not hasattr(bridge, "_looks_like_weather_location_fragment")


def test_reset_state_for_new_input_clears_stale_clarify_state() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "plan": {"steps": [{"id": "s1"}]},
            "cursor": 1,
            "retries_for_step": {"s1": 2},
            "pending_jobs": [{"id": "j1"}],
            "open_questions": ["old?"],
            "unresolved_clarify_items": [{"id": "q1"}],
            "pending_clarify_items": [{"id": "q1"}],
            "clarify_responses": {"q1": "n/a"},
            "clarify_resume_cursor": "q1",
            "pending_llm_clarify_context": {
                "original_user_input": "what's rather at china?",
                "inferred_goal": "weather",
                "known_context": {"place": "China"},
                "clarify_question": "Did you mean the weather in China?",
                "unresolved_question": "",
            },
            "constraints": [
                "Guardrail: Avoid repeating failed command: Tool call: browser"
            ],
            "last_result": {
                "status": "failed",
                "summary": "'no browser provider specified and no default configured'",
            },
            "last_command_id": "cmd-1",
            "step_outputs": [{"step_id": "s1", "status": "success"}],
            "recent_artifacts": [{"path": "/tmp/report.txt"}],
            "pending_confirmation_command": {"type": "tool", "tool_name": "weather"},
            "pending_confirmation_sub_intents": ["check_weather"],
            "pending_confirmation_sub_intent_refs": [
                {"id": "intent_01_check_weather", "description": "check_weather"}
            ],
            "pending_confirmation_rationale": "old rationale",
            "pending_confirmation_success_criteria": {"status": "success"},
            "pending_confirmation_feasibility_state": {"reviewed": True},
            "decision_sub_intents": ["check_weather"],
            "decision_sub_intent_refs": [
                {"id": "intent_01_check_weather", "description": "check_weather"}
            ],
            "decision_rationale": "weather rationale",
            "decision_success_criteria": {"status": "success"},
            "decision_feasibility_state": {"reviewed": True},
            "adaptive_satisfied_intent_ids": ["intent_01_check_weather"],
            "last_adaptive_revision_checkpoint": {
                "action": "continue",
                "completed_intent_ids": ["intent_01_check_weather"],
            },
            "last_progress_checkpoint": {"outcome": "continue"},
            "last_step_risk_assessment": {"outcome": "execute"},
            "intent_execution_states": [
                {
                    "intent_id": "intent_01_check_weather",
                    "description": "check_weather",
                    "status": "succeeded",
                }
            ],
            "goal": "old goal",
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="show me file on this dir",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "show me file on this dir"
    assert written["unresolved_clarify_items"] == []
    assert written["pending_clarify_items"] == []
    assert written["clarify_responses"] == {}
    assert written["clarify_resume_cursor"] is None
    assert written["pending_llm_clarify_context"] is None
    assert written["constraints"] == []
    assert written["last_result"] is None
    assert written["last_command_id"] is None
    assert written["step_outputs"] == []
    assert written["recent_artifacts"] == []
    assert written["pending_confirmation_command"] is None
    assert written["pending_confirmation_sub_intents"] == []
    assert written["pending_confirmation_sub_intent_refs"] == []
    assert written["pending_confirmation_rationale"] == ""
    assert written["pending_confirmation_success_criteria"] == {}
    assert written["pending_confirmation_feasibility_state"] == {}
    assert written["pending_confirmation_feasibility_report"] is None
    assert written["decision_sub_intents"] == []
    assert written["decision_sub_intent_refs"] == []
    assert written["decision_rationale"] == ""
    assert written["decision_success_criteria"] == {}
    assert written["decision_feasibility_state"] == {}
    assert written["decision_feasibility_report"] is None
    assert written["adaptive_satisfied_intent_ids"] == []
    assert written["last_adaptive_revision_checkpoint"] is None
    assert written["last_progress_checkpoint"] is None
    assert written["last_step_risk_assessment"] is None
    assert written["intent_execution_states"] == []


def test_reset_state_for_new_input_preserves_pending_llm_clarify_context_for_waiting_user_followup() -> (
    None
):
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "goal": "what's rather at china?",
            "unresolved_clarify_items": [],
            "pending_clarify_items": [],
            "clarify_responses": {},
            "pending_llm_clarify_context": {
                "original_user_input": "what's rather at china?",
                "inferred_goal": "weather",
                "known_context": {"place": "China"},
                "clarify_question": "Did you mean the weather in China?",
                "unresolved_question": "",
            },
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="yes, weather",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "yes, weather"
    assert written["status"] == "waiting_user"
    assert written["pending_llm_clarify_context"] == {
        "original_user_input": "what's rather at china?",
        "inferred_goal": "weather",
        "known_context": {"place": "China"},
        "clarify_question": "Did you mean the weather in China?",
        "unresolved_question": "",
    }


def test_reset_state_for_new_input_clears_pending_llm_clarify_context_when_not_waiting_user() -> (
    None
):
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "active",
            "goal": "old goal",
            "pending_llm_clarify_context": {
                "original_user_input": "what's rather at china?",
                "inferred_goal": "weather",
                "known_context": {"place": "China"},
                "clarify_question": "Did you mean the weather in China?",
                "unresolved_question": "",
            },
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="new task",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "new task"
    assert written["status"] == "active"
    assert written["pending_llm_clarify_context"] is None


def test_reset_state_for_new_input_preserves_pending_turn_context() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "goal": "save the server code",
            "pending_turn_context": {
                "original_user_request": "save the server code",
                "active_work_summary": "Waiting for a target path.",
                "known_context": {"cwd": "/tmp/openminion"},
                "missing_fields": ["path"],
                "artifact_refs": ["artifact:previous"],
                "response_preferences": {"language": "en"},
            },
            "pending_turn_context_stale_turns": 0,
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="target-path-response",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "target-path-response"
    assert written["pending_turn_context"] is not None
    assert written["pending_turn_context_stale_turns"] == 1


def test_reset_state_for_new_input_preserves_session_work_summary() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "active",
            "goal": "continue the auth work",
            "session_work_summary": (
                "Built authentication flow in auth.py and still need to wire token refresh."
            ),
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="what next?",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert (
        written["session_work_summary"]
        == "Built authentication flow in auth.py and still need to wire token refresh."
    )


def test_reset_state_for_new_input_clears_task_backed_resume_state_for_new_goal() -> (
    None
):
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "goal": "can you do deeper research?",
            "task_backed_task_id": "task-research-1",
            "task_backed_checkpoint_id": "research-task-research-1-cursor-2",
            "task_backed_resume_state": {
                "query": "can you do deeper research?",
                "iteration": 2,
            },
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="what time is now?",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "what time is now?"
    assert written["task_backed_task_id"] is None
    assert written["task_backed_checkpoint_id"] is None
    assert written["task_backed_resume_state"] == {}


def test_reset_state_for_new_input_ages_out_pending_turn_context_at_ttl() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "goal": "save the server code",
            "pending_turn_context": {
                "original_user_request": "save the server code",
                "active_work_summary": "Waiting for a target path.",
                "known_context": {"cwd": "/tmp/openminion"},
                "missing_fields": ["path"],
                "artifact_refs": ["artifact:previous"],
                "response_preferences": {"language": "en"},
            },
            "pending_turn_context_stale_turns": PENDING_TURN_CONTEXT_MAX_STALE_TURNS,
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="another follow-up",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["pending_turn_context"] is None
    assert written["pending_turn_context_stale_turns"] == 0


def test_pending_turn_context_for_prompt_skips_aged_out_context() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "pending_turn_context": {
                "original_user_request": "save the server code",
                "active_work_summary": "Waiting for a target path.",
            },
            "pending_turn_context_stale_turns": (
                PENDING_TURN_CONTEXT_MAX_STALE_TURNS + 1
            ),
        }
    )

    assert (
        bridge._pending_turn_context_for_prompt(runner=runner, session_id="s1") is None
    )


def test_reset_state_for_new_input_previews_continue_mission_budget() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "session_id": "s1",
            "agent_id": "mission-agent",
            "status": "waiting_user",
            "goal": "mission objective",
            "mission": {
                "mission_id": "mission-1",
                "objective": "mission objective",
                "status": "active",
                "budget": {
                    "total_remaining": {
                        "ticks": 6,
                        "tool_calls": 4,
                        "a2a_calls": 0,
                        "tokens": 3000,
                        "time_ms": 12000,
                    },
                    "per_turn_max": {
                        "ticks": 3,
                        "tool_calls": 2,
                        "a2a_calls": 0,
                        "tokens": 1500,
                        "time_ms": 6000,
                    },
                    "remaining_llm_calls_total": 9,
                    "llm_calls_per_turn_max": 5,
                },
                "latest_route_action": "start",
            },
            "budgets_remaining": {
                "ticks": 6,
                "tool_calls": 4,
                "a2a_calls": 0,
                "tokens": 3000,
                "time_ms": 12000,
            },
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="continue mission",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "mission objective"
    assert written["budgets_remaining"] == {
        "ticks": 3,
        "tool_calls": 2,
        "a2a_calls": 0,
        "tokens": 1500,
        "time_ms": 6000,
    }
    assert written["llm_calls_max"] == 5


def test_reset_state_for_new_input_allows_ordinary_turn_after_paused_mission() -> None:
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "session_id": "s1",
            "agent_id": "mission-agent",
            "status": "waiting_user",
            "goal": "mission objective",
            "mission": {
                "mission_id": "mission-2",
                "objective": "mission objective",
                "status": "paused",
                "budget": {
                    "total_remaining": {
                        "ticks": 6,
                        "tool_calls": 4,
                        "a2a_calls": 0,
                        "tokens": 3000,
                        "time_ms": 12000,
                    },
                    "per_turn_max": {
                        "ticks": 3,
                        "tool_calls": 2,
                        "a2a_calls": 0,
                        "tokens": 1500,
                        "time_ms": 6000,
                    },
                    "remaining_llm_calls_total": 9,
                    "llm_calls_per_turn_max": 5,
                },
                "latest_route_action": "pause",
            },
            "budgets_remaining": {
                "ticks": 6,
                "tool_calls": 4,
                "a2a_calls": 0,
                "tokens": 3000,
                "time_ms": 12000,
            },
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="ordinary follow-up",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert written["goal"] == "ordinary follow-up"


def test_reset_state_for_continue_preserves_goal_but_drops_stale_nonresumable_plan() -> (
    None
):
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "phase": None,
            "goal": "plan trip plan for me for japan from next week for 2 weeks.",
            "plan": {
                "objective": "stale blocked work",
                "steps": [
                    {
                        "kind": "ask_user",
                        "title": "blocked",
                        "question": "I don't have access to the tools needed.",
                    }
                ],
            },
            "cursor": 0,
            "decision_sub_intents": ["research_japan_destinations"],
            "decision_feasibility_state": {},
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="continue",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert (
        written["goal"] == "plan trip plan for me for japan from next week for 2 weeks."
    )
    assert written["plan"] is None
    assert written["cursor"] == 0
    assert written["decision_sub_intents"] == []
    assert written["decision_feasibility_state"] == {}


def test_reset_state_for_followup_control_inputs_preserves_resumable_plan_state() -> (
    None
):
    bridge = DummyBridge()
    base_state = {
        "status": "waiting_user",
        "phase": "ACT",
        "goal": "check weather and book me a flight",
        "plan": {
            "objective": "travel",
            "steps": [
                {"kind": "tool", "title": "weather"},
                {"kind": "tool", "title": "book"},
            ],
        },
        "cursor": 1,
        "decision_sub_intents": ["check_weather", "book_flight"],
        "decision_sub_intent_refs": [
            {"id": "intent_01_check_weather", "description": "check_weather"},
            {"id": "intent_02_book_flight", "description": "book_flight"},
        ],
        "decision_success_criteria": {"status": "success"},
        "decision_feasibility_state": {
            "awaiting_user_choice": True,
            "reviewed": True,
        },
        "decision_feasibility_report": {"plan_viable": False},
        "adaptive_satisfied_intent_ids": ["intent_01_check_weather"],
        "last_adaptive_revision_checkpoint": {
            "action": "continue",
            "completed_intent_ids": ["intent_01_check_weather"],
        },
        "last_progress_checkpoint": {"outcome": "continue"},
        "last_step_risk_assessment": {"outcome": "execute"},
        "intent_execution_states": [
            {
                "intent_id": "intent_01_check_weather",
                "description": "check_weather",
                "status": "succeeded",
            }
        ],
    }

    for control_input in ("continue", "retry", "skip", "cancel"):
        runner = _DummyRunner(base_state)
        bridge._reset_state_for_new_input(
            runner=runner,
            session_id="s1",
            user_input=control_input,
        )
        assert runner.session_api.written is not None
        written = runner.session_api.written
        assert written["goal"] == "check weather and book me a flight"
        assert written["plan"] == base_state["plan"]
        assert written["cursor"] == 1
        assert written["decision_sub_intents"] == ["check_weather", "book_flight"]
        assert written["decision_feasibility_state"]["awaiting_user_choice"] is True
        assert written["adaptive_satisfied_intent_ids"] == ["intent_01_check_weather"]
        assert written["last_adaptive_revision_checkpoint"] == {
            "action": "continue",
            "completed_intent_ids": ["intent_01_check_weather"],
        }


def test_reset_state_for_continue_preserves_waiting_plan_with_executable_current_step() -> (
    None
):
    bridge = DummyBridge()
    runner = _DummyRunner(
        {
            "status": "waiting_user",
            "phase": "PLAN",
            "goal": "plan trip plan for me for japan from next week for 2 weeks.",
            "plan": {
                "objective": "japan trip",
                "steps": [
                    {"kind": "tool", "title": "research destinations"},
                    {"kind": "think", "title": "synthesize itinerary"},
                ],
            },
            "cursor": 0,
        }
    )

    bridge._reset_state_for_new_input(
        runner=runner,
        session_id="s1",
        user_input="continue",
    )

    assert runner.session_api.written is not None
    written = runner.session_api.written
    assert (
        written["goal"] == "plan trip plan for me for japan from next week for 2 weeks."
    )
    assert written["plan"] == runner.session_api._state["plan"]
    assert written["cursor"] == 0


def test_is_state_machine_error_text_detects_only_explicit_system_sentinel() -> None:
    bridge = DummyBridge()
    assert bridge._is_state_machine_error_text(
        "[system: UNEXECUTABLE_TOOL_ENVELOPE] blocked"
    )
    assert not bridge._is_state_machine_error_text(
        "'no browser provider specified and no default configured'"
    )
    assert not bridge._is_state_machine_error_text(
        "The prior state machine error was resolved by retrying the browser."
    )


def test_hydrate_runner_session_context_skips_duplicates_and_error_turns() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()  # type: ignore[attr-defined]
    _csc_install_default_agent(bridge._config)  # type: ignore[attr-defined]
    runner = SimpleNamespace(session_api=_DummySessionAPI({}))
    runner.session_api.turns = [
        {
            "session_id": "s1",
            "role": "assistant",
            "content": "hello there",
        }
    ]
    history = [
        Message(
            channel="console",
            target="user",
            body="openminion: hello there",
            metadata={"role": "assistant"},
        ),
        Message(
            channel="console",
            target="user",
            body="[system: UNEXECUTABLE_TOOL_ENVELOPE] blocked",
            metadata={"role": "assistant"},
        ),
        Message(
            channel="console",
            target="user",
            body="new question",
            metadata={"role": "user"},
        ),
        Message(
            channel="console",
            target="user",
            body="",
            metadata={"role": "assistant"},
        ),
    ]

    bridge._hydrate_runner_session_context(
        runner=runner,
        session_id="s1",
        history=history,
        system_prompt="BASE SYSTEM",
    )

    assert runner.session_api.turns == [
        {
            "session_id": "s1",
            "role": "assistant",
            "content": "hello there",
        },
        {
            "session_id": "s1",
            "role": "user",
            "content": "new question",
            "meta": {
                "message_id": history[2].id,
                "source": "gateway_history_bridge",
            },
        },
    ]


def test_hydrate_runner_session_context_dedupes_older_persisted_turns() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()  # type: ignore[attr-defined]
    _csc_install_default_agent(bridge._config)  # type: ignore[attr-defined]
    runner = SimpleNamespace(session_api=_DummySessionAPI({}))
    runner.session_api.turns = [
        {
            "session_id": "s1",
            "role": "user",
            "content": f"persisted question {index}",
        }
        for index in range(20)
    ]
    history = [
        Message(
            channel="console",
            target="user",
            body="persisted question 0",
            metadata={"role": "user"},
        )
    ]

    bridge._hydrate_runner_session_context(
        runner=runner,
        session_id="s1",
        history=history,
        system_prompt="BASE SYSTEM",
    )

    assert len(runner.session_api.turns) == 20


def test_follow_up_after_tool_uses_fallback_for_embedded_tool_call_text() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._llm_runtime = None
    bridge._tools = None
    bridge._runner = SimpleNamespace(session_api=_DummySessionAPI({}))

    async def _invoke_provider_request(_request):
        return ProviderResponse(
            text="[tool_call] weather",
            model="follow-model",
            tool_calls=[],
            finish_reason="stop",
            usage={"total_tokens": 3},
        )

    bridge._invoke_provider_request = _invoke_provider_request  # type: ignore[attr-defined]

    final_text, final_model = asyncio.run(
        bridge._follow_up_after_tool(
            message=Message(channel="console", target="user", body="weather"),
            history=[],
            prior_assistant_text="",
            tool_results=[
                {
                    "tool_name": "weather",
                    "ok": True,
                    "verified": True,
                    "content": "Kyoto is 10C.",
                    "error": "",
                    "data": {},
                    "call_id": "call-1",
                    "source": "native",
                }
            ],
            session_id="s-follow",
            trace_id="trace-follow",
        )
    )

    assert final_text == "Kyoto is 10C."
    assert final_model == "follow-model"
    event_types = [item["type"] for item in bridge._runner.session_api.events]
    assert event_types == ["llm.call.started", "llm.call.completed"]
    call_ids = {
        item["payload"]["llm_call_id"] for item in bridge._runner.session_api.events
    }
    assert len(call_ids) == 1
    call_id = call_ids.pop()
    assert len(call_id) == 32
    assert all(character in "0123456789abcdef" for character in call_id)


def test_follow_up_after_tool_preserves_typed_cache_usage_in_completed_event() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._llm_runtime = None
    bridge._tools = None
    bridge._runner = SimpleNamespace(session_api=_DummySessionAPI({}))

    async def _invoke_provider_request(_request):
        return SimpleNamespace(
            text="done",
            model="follow-model",
            tool_calls=[],
            finish_reason="stop",
            usage=UsageInfo(
                input_tokens=12,
                output_tokens=4,
                total_tokens=16,
                cached_tokens=5,
                cache_creation_tokens=3,
            ),
        )

    bridge._invoke_provider_request = _invoke_provider_request  # type: ignore[attr-defined]

    final_text, final_model = asyncio.run(
        bridge._follow_up_after_tool(
            message=Message(
                channel="console",
                target="user",
                body="continue",
                metadata={"run_id": "run-cache"},
            ),
            history=[],
            prior_assistant_text="",
            tool_results=[
                {
                    "tool_name": "weather",
                    "ok": True,
                    "verified": True,
                    "content": "Kyoto is 10C.",
                    "error": "",
                    "data": {},
                    "call_id": "call-1",
                    "source": "native",
                }
            ],
            session_id="s-follow-cache",
            trace_id="trace-follow-cache",
        )
    )

    assert final_text == "done"
    assert final_model == "follow-model"
    completed = bridge._runner.session_api.events[1]
    assert completed["payload"]["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
        "total_source": "provider",
        "cached_tokens": 5,
        "cache_creation_tokens": 3,
    }
    assert completed["payload"]["provider"] == "fake-provider"


@pytest.mark.parametrize("pending", [False, True])
def test_postprocess_turn_exposes_only_pending_confirmation_identity(
    pending: bool,
) -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    state = WorkingState(
        session_id="s-confirmation",
        agent_id="test-agent",
        budgets_remaining=BudgetCounters(
            ticks=8, tool_calls=8, a2a_calls=0, tokens=1000, time_ms=1000
        ),
        pending_confirmation_command=(
            ToolCommand(
                command_id="pending-delegation-1",
                title="Delegate repair",
                tool_name="task.delegate",
                args={"task": "PRIVATE_PENDING_ARGUMENT_CANARY"},
                requires_confirmation=True,
            )
            if pending
            else None
        ),
    )
    response = asyncio.run(
        bridge._postprocess_turn(
            runner=_DummyRunner({}),
            step_out=SimpleNamespace(
                message="Confirmation required." if pending else "Done.",
                status="waiting_user" if pending else "done",
                action_result=None,
                working_state=state,
            ),
            message=Message(channel="console", target="user", body="Repair"),
            history=[],
            session_id="s-confirmation",
            request_id="trace-confirmation",
            turn_id="turn-confirmation",
            turn_start_time=0.0,
        )
    )
    if pending:
        assert (
            response.metadata["pending_confirmation_command_id"]
            == "pending-delegation-1"
        )
    else:
        assert "pending_confirmation_command_id" not in response.metadata
    serialized = json.dumps(response.metadata)
    assert "PRIVATE_PENDING_ARGUMENT_CANARY" not in serialized
    assert '"pending_confirmation_command"' not in serialized


def test_postprocess_turn_attaches_clarify_request_metadata() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message="Please clarify.",
        status="waiting_user",
        action_result=None,
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="plan",
            unresolved_clarify_items=[
                {
                    "question": "Which city?",
                    "reason_code": "weather_location_required",
                    "source": "clarify",
                }
            ],
            trace_id="trace-clarify",
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather?"),
            history=[],
            session_id="s-clarify",
            request_id="trace-clarify",
            turn_id="turn-1",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["finish_reason"] == "stop"
    assert len(response.metadata["clarify_id"]) == 32
    assert all(
        character in "0123456789abcdef" for character in response.metadata["clarify_id"]
    )
    assert response.metadata["clarify_question_count"] == "1"
    assert "Which city?" in response.metadata["clarify_request"]
    clarify_request = json.loads(response.metadata["clarify_request"])
    question_id = clarify_request["questions"][0]["id"]
    assert len(question_id) == 32
    assert all(character in "0123456789abcdef" for character in question_id)


def test_postprocess_turn_attaches_tool_and_security_metadata() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    action_error = SimpleNamespace(
        code="tool_budget_cost_exceeded",
        message="tool budget exceeded",
        details={"policy_version": "v2", "budget_cost_total": 4},
    )
    action_result = SimpleNamespace(
        status="error",
        outputs={
            "error": "tool_budget_cost_exceeded",
            "error_code": "tool_budget_cost_exceeded",
            "denial_source": "budget",
            "blocked_kind": "policy_denied",
        },
        summary="budget denied",
        error=action_error,
        command_id="cmd-1",
    )

    class _Step:
        command_id = "cmd-1"

        @staticmethod
        def model_dump(mode: str = "json") -> dict[str, str]:
            del mode
            return {
                "command_id": "cmd-1",
                "kind": "tool",
                "tool_name": "search",
            }

    step_out = SimpleNamespace(
        message="",
        status="running",
        action_result=action_result,
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[_Step()]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="search now"),
            history=[],
            session_id="s-tool",
            request_id="trace-tool",
            turn_id="turn-2",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["tool_execution_count"] == "1"
    assert response.metadata["tool_loop_termination_reason"] == "tool_no_success"
    assert "tool_budget_cost_exceeded" in response.metadata["security_events"]
    assert response.metadata["tool_budget"] == (
        '{"budget_cost_total": 4, "policy_version": "v2"}'
    )


def test_postprocess_turn_prefixes_response_with_selected_runtime_agent() -> None:
    bridge = DummyBridge()
    config = OpenMinionConfig.from_dict(
        {
            "default_agent": "minimax-m2-7",
            "agents": {
                "minimax-m2-7": {"name": "minimax-m2-7", "provider": "openai"},
                "minimax-m2-5": {"name": "minimax-m2-5", "provider": "openai"},
            },
        }
    )
    bridge._config = build_runtime_config(config, agent_id="minimax-m2-5")
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message="Here is the answer.",
        status="done",
        action_result=SimpleNamespace(outputs={}),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="hello"),
            history=[],
            session_id="s-selected-agent",
            request_id="trace-selected-agent",
            turn_id="turn-selected-agent",
            turn_start_time=0.0,
        )
    )

    assert response.text.startswith("Here is the answer.")
    assert response.metadata["reply_sender"] == "minimax-m2-5"
    assert response.metadata["agent"] == "minimax-m2-5"


def test_postprocess_turn_idle_tick_noop_skips_reply_sender_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DummyBridge()
    config = OpenMinionConfig.from_dict(
        {
            "default_agent": "minimax-m2-5",
            "agents": {"minimax-m2-5": {"name": "minimax-m2-5", "provider": "openai"}},
        }
    )
    bridge._config = build_runtime_config(config, agent_id="minimax-m2-5")
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict

    def _no_lookup(_config: object) -> str:
        raise AssertionError("idle tick must not resolve the reply sender")

    monkeypatch.setattr(
        postprocess_response_module, "resolve_default_agent_id", _no_lookup
    )
    step_out = SimpleNamespace(
        message="",
        status="done",
        pae_idle_tick_noop=True,
        action_result=SimpleNamespace(outputs={}),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=0,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=_DummyRunner({}),
            step_out=step_out,
            message=Message(channel="console", target="user", body="tick"),
            history=[],
            session_id="s-idle-tick",
            request_id="trace-idle-tick",
            turn_id="turn-idle-tick",
            turn_start_time=0.0,
        )
    )

    assert response.text == ""
    assert "body_form" not in response.metadata
    assert "reply_sender" not in response.metadata


def test_postprocess_turn_preserves_explicit_duplicate_termination_reason() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    action_error = SimpleNamespace(
        code="act_adaptive_duplicate_tool_calls",
        message="repeated identical tool calls detected without reaching a final answer",
        details={"reason_code": "act_adaptive_duplicate_tool_calls"},
    )
    action_result = SimpleNamespace(
        status="blocked",
        outputs={
            "adaptive.termination_reason": "duplicate_tool_calls",
            "tool_results": [
                {
                    "tool_name": "weather",
                    "ok": False,
                    "verified": False,
                    "content": "Tool execution failed",
                    "error": "One of location/city/query/place or latitude+longitude is required",
                    "error_code": "EXEC_ERROR",
                }
            ],
        },
        summary="[act] repeated identical tool calls detected without reaching a final answer.",
        error=action_error,
        command_id="cmd-dup",
    )
    step_out = SimpleNamespace(
        message="[act] repeated identical tool calls detected without reaching a final answer.",
        status="running",
        action_result=action_result,
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=None,
            llm_calls_used=4,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather?"),
            history=[],
            session_id="s-dup",
            request_id="trace-dup",
            turn_id="turn-dup",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["tool_execution_count"] == "1"
    assert response.metadata["tool_loop_termination_reason"] == "duplicate_tool_calls"


def test_postprocess_turn_uses_aggregated_tool_results_from_action_outputs() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message="Done.",
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="final answer",
            command_id="cmd-final",
            outputs={
                "tool_results": [
                    {
                        "tool_name": "time",
                        "ok": True,
                        "verified": True,
                        "content": "2026-04-09T00:00:00Z",
                        "error": "",
                        "data": {"timezone": "UTC"},
                        "call_id": "cmd-time",
                        "source": "native",
                    },
                    {
                        "tool_name": "file.read",
                        "ok": True,
                        "verified": True,
                        "content": "# README",
                        "error": "",
                        "data": {"path": "/tmp/README.md"},
                        "call_id": "cmd-readme",
                        "source": "native",
                    },
                ]
            },
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="what time is it?"),
            history=[],
            session_id="s-tool-batch",
            request_id="trace-tool-batch",
            turn_id="turn-3",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["finish_reason"] == "stop"
    assert response.text.endswith("Done.")
    assert "2026-04-09T00:00:00Z" not in response.text
    assert response.metadata["tool_execution_count"] == "2"
    assert response.metadata["tool_loop_termination_reason"] == "model_final"
    assert '"tool_name": "time"' in response.metadata["tool_results"]
    assert '"tool_name": "file.read"' in response.metadata["tool_results"]


def test_postprocess_turn_rejects_empty_aggregated_model_continuation() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message="",
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="final answer",
            command_id="cmd-final",
            outputs={
                "tool_results": [
                    {
                        "tool_name": "time",
                        "ok": True,
                        "content": "2026-09-30T12:00:00Z",
                        "call_id": "cmd-time",
                        "source": "native",
                    }
                ]
            },
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            bridge._postprocess_turn(
                runner=runner,
                step_out=step_out,
                message=Message(channel="console", target="user", body="time?"),
                history=[],
                session_id="s-empty-tool-batch",
                request_id="trace-empty-tool-batch",
                turn_id="turn-empty-tool-batch",
                turn_start_time=0.0,
            )
        )

    assert exc_info.value.code == "EMPTY_PROVIDER_RESPONSE"
    assert exc_info.value.message == "empty aggregated model continuation"


def test_postprocess_turn_preserves_no_tool_termination_reason() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message="The requested tool was not executed.",
        status="error",
        action_result=SimpleNamespace(
            status="failed",
            summary="tool not executed",
            command_id="cmd-final",
            outputs={"adaptive.termination_reason": "requested_tool_not_executed"},
            error=SimpleNamespace(
                code="act_requested_tool_not_executed",
                details={},
            ),
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather?"),
            history=[],
            session_id="s-no-tool",
            request_id="trace-no-tool",
            turn_id="turn-no-tool",
            turn_start_time=0.0,
        )
    )

    assert (
        response.metadata["tool_loop_termination_reason"]
        == "requested_tool_not_executed"
    )


@pytest.mark.parametrize("structural_only", [False, True])
def test_postprocess_turn_exposes_cumulative_tool_results_from_last_result(
    structural_only: bool,
) -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = SimpleNamespace(
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(structural_tool_results=structural_only),
    )
    prior_result = SimpleNamespace(
        outputs={
            "tool_results": [
                {
                    "tool_name": "file.write",
                    "ok": True,
                    "verified": True,
                    "call_id": "write-1",
                    "turn_scope_id": "trace-cumulative",
                    "content": "wrote pyproject",
                },
                {
                    "tool_name": "file.write",
                    "ok": True,
                    "verified": True,
                    "call_id": "write-2",
                    "turn_scope_id": "trace-cumulative",
                    "content": "wrote tests",
                },
            ]
        }
    )
    step_out = SimpleNamespace(
        message="Project files are present.",
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="listed files",
            command_id="cmd-list",
            outputs={
                "tool_results": [
                    {
                        "tool_name": "file.list_dir",
                        "ok": True,
                        "verified": True,
                        "call_id": "list-1",
                        "turn_scope_id": "trace-cumulative",
                        "content": "pyproject.toml, tests/",
                    }
                ]
            },
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
            last_result=prior_result,
            trace_id="trace-cumulative",
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="continue"),
            history=[],
            session_id="s-cumulative",
            request_id="trace-cumulative",
            turn_id="turn-cumulative",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["tool_execution_count"] == "1"
    assert response.metadata["tool_execution_count_cumulative"] == "3"
    cumulative = json.loads(response.metadata["tool_calls_cumulative"])
    assert [item["tool_name"] for item in cumulative] == [
        "file.write",
        "file.write",
        "file.list_dir",
    ]

    for key in ("tool_results", "tool_calls_cumulative"):
        results = json.loads(response.metadata[key])
        assert all(
            bool(item.get("structural_only")) == structural_only for item in results
        )
        assert all(("content" not in item) == structural_only for item in results)
    assert prior_result.outputs["tool_results"][0]["content"] == "wrote pyproject"


def test_postprocess_turn_ignores_last_result_from_prior_turn() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    prior_result = SimpleNamespace(
        outputs={
            "tool_results": [
                {
                    "tool_name": "file.write",
                    "ok": True,
                    "verified": True,
                    "call_id": "write-old",
                    "turn_scope_id": "trace-old",
                    "content": "wrote old file",
                }
            ]
        }
    )
    step_out = SimpleNamespace(
        message="No tools were needed.",
        status="done",
        action_result=None,
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="respond",
            unresolved_clarify_items=[],
            last_result=prior_result,
            trace_id="trace-new",
            module_state={},
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="answer directly"),
            history=[],
            session_id="s-no-stale-tool",
            request_id="trace-new",
            turn_id="turn-no-stale-tool",
            turn_start_time=0.0,
        )
    )

    assert "tool_execution_count" not in response.metadata
    assert "tool_execution_count_cumulative" not in response.metadata
    assert "tool_results" not in response.metadata
    assert "tool_calls_cumulative" not in response.metadata


@pytest.mark.parametrize(
    "structural_only, example_profile",
    [(False, None), (True, None), (True, "security-researcher-local-lab")],
)
@pytest.mark.parametrize("tool_name", ["time", "exec.run", "security.publish_report"])
def test_postprocess_turn_uses_current_adaptive_snapshot_tool_results(
    structural_only: bool, example_profile: str | None, tool_name: str, tmp_path: Path
) -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = SimpleNamespace(
        session_api=_DummySessionAPI({}),
        profile=SimpleNamespace(structural_tool_results=structural_only),
    )
    if example_profile:
        example = Path(__file__).resolve().parents[3] / "examples" / example_profile
        runner.profile = OpenMinionConfig.from_dict(
            json.loads((example / "profile.json").read_text())
        ).agents[example_profile]
    tool_result = {
        "tool_name": tool_name,
        "ok": True,
        "verified": True,
        "call_id": "time-1",
        "turn_scope_id": "trace-current",
        "content": "private-output-canary",
        "data": {
            "stdout": "private-output-canary",
            "artifact_refs": ["artifact://sha256/" + "a" * 64],
        },
        "args": {"command": "private-argument-canary"},
    }
    step_out = SimpleNamespace(
        message="It is 12:00 UTC.",
        status="done",
        action_result=None,
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=2,
            active_mode_name="respond",
            unresolved_clarify_items=[],
            last_result=None,
            trace_id="trace-current",
            module_state={
                "adaptive_loop": {
                    "tool_results": [
                        tool_result,
                        {
                            **tool_result,
                            "call_id": "stale-1",
                            "turn_scope_id": "trace-stale",
                        },
                    ]
                }
            },
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="time now"),
            history=[],
            session_id="s-adaptive-snapshot",
            request_id="trace-current",
            turn_id="turn-adaptive-snapshot",
            turn_start_time=0.0,
        )
    )

    database_path = tmp_path / "messages.db"
    migrate_database(database_path)
    connection = connect_database(database_path)
    try:
        sessions = SessionStore(connection)
        persisted_session = sessions.resolve_session(
            agent_id="test-agent", channel="console", target="user"
        )
        sessions.append_message(
            session_id=persisted_session.id,
            role="outbound",
            body=response.text,
            metadata=response.metadata,
        )
        persisted_metadata = sessions.list_messages(session_id=persisted_session.id)[
            0
        ].metadata
        assert persisted_metadata == response.metadata
    finally:
        connection.close()

    assert response.metadata["tool_execution_count"] == "1"
    assert response.metadata["tool_execution_count_cumulative"] == "1"
    projected = structural_only or tool_name == "security.publish_report"
    for key in ("tool_results", "tool_calls_cumulative"):
        results = json.loads(persisted_metadata[key])
        if projected:
            assert results == [
                {
                    "structural_only": True,
                    "tool_name": tool_name,
                    "ok": True,
                    "verified": True,
                    "call_id": "time-1",
                    "error_code": "",
                    "source": "",
                    "data": {
                        "artifact_refs": ["artifact://sha256/" + "a" * 64],
                        "artifact_count": 1,
                    },
                }
            ]
            assert "private-output-canary" not in persisted_metadata[key]
            assert "private-argument-canary" not in persisted_metadata[key]
        else:
            assert results == [tool_result]
    assert tool_result["data"]["stdout"] == "private-output-canary"


def test_postprocess_turn_attaches_watch_outcome_metadata() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message="Deployment is unhealthy.",
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="Deployment is unhealthy.",
            command_id="cmd-watch",
            outputs={
                "watch.condition_met": True,
                "watch.summary": "Deployment is unhealthy.",
            },
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="check it"),
            history=[],
            session_id="s-watch",
            request_id="trace-watch",
            turn_id="turn-watch",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["watch_condition_met"] == "true"
    assert '"condition_met": true' in response.metadata["watch_outcome"]
    assert response.metadata["watch_summary"] == "Deployment is unhealthy."


@pytest.mark.parametrize("rejected", [False, True])
def test_postprocess_turn_attaches_structured_action_output_metadata(rejected) -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    if rejected:
        runner.session_api.append_event(
            "s-finalization",
            "task_plan.invalid_trailer",
            {},
            trace_id="trace-finalization",
        )
    step_out = SimpleNamespace(
        message="## PLAN\n1. Compare tools.\n## TABLE\n...\n## UNCERTAINTIES\n...",
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="Comparison complete.",
            command_id="cmd-finalization",
            outputs={
                "adaptive.finalization_status": {
                    "status": "final_answer",
                    "reasoning": "done",
                    "remaining_work": "",
                    "blocking_reason": "",
                },
                "pending_turn_context": {
                    "original_user_request": "finish later",
                    "active_work_summary": "compared tools",
                    "known_context": {"topic": "uv vs pipx"},
                    "missing_fields": [],
                    "artifact_refs": [],
                    "response_preferences": {},
                },
                "session_work_summary": "Compared uv and pipx using official docs.",
                "task_plan": {
                    "plan_id": "plan-1",
                    "objective": "Compare tools",
                    "criterion_ids": ["criterion-table"],
                    "steps": [{"step_id": "compare", "description": "Compare"}],
                },
                "task_plan.revision": {
                    "plan_id": "plan-1",
                    "revision_id": "revision-1",
                    "criterion_ids": ["criterion-table"],
                    "verifier_refs": ["verify:failed-1"],
                    "revised_steps": [
                        {"step_id": "compare", "description": "Recompare"}
                    ],
                },
                "memory_consolidation.target_scope": "agent:agent-a",
                "memory_consolidation.candidate_ids": ["cand-1"],
                "memory_consolidation.state_hash": "hash-123",
            },
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(
                channel="console", target="user", body="compare uv and pipx"
            ),
            history=[],
            session_id="s-finalization",
            request_id="trace-finalization",
            turn_id="turn-finalization",
            turn_start_time=0.0,
        )
    )

    assert response.metadata["adaptive.finalization_status"] == (
        '{"blocking_reason": "", "reasoning": "done", "remaining_work": "", "status": "final_answer"}'
    )
    assert (
        '"active_work_summary": "compared tools"'
        in response.metadata["pending_turn_context"]
    )
    assert (
        response.metadata["session_work_summary"]
        == "Compared uv and pipx using official docs."
    )
    assert response.metadata["memory_consolidation.target_scope"] == "agent:agent-a"
    assert response.metadata["memory_consolidation.candidate_ids"] == '["cand-1"]'
    assert response.metadata["memory_consolidation.state_hash"] == "hash-123"
    if rejected:
        assert "task_plan" not in response.metadata
        assert "task_plan.revision" not in response.metadata
    else:
        assert '"criterion_ids": ["criterion-table"]' in response.metadata["task_plan"]
        assert '"revision_id": "revision-1"' in response.metadata["task_plan.revision"]


def test_postprocess_turn_salvages_finalization_status_trailer_from_message() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message=(
            "## PLAN\n1. Done.\n"
            '<finalization_status>{"status":"final_answer","reasoning":"done","remaining_work":"","blocking_reason":""}</finalization_status>'
        ),
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="Done.",
            command_id="cmd-finalization-trailer",
            outputs={},
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="do work"),
            history=[],
            session_id="s-finalization-trailer",
            request_id="trace-finalization-trailer",
            turn_id="turn-finalization-trailer",
            turn_start_time=0.0,
        )
    )

    assert "<finalization_status>" not in response.text
    assert response.metadata["adaptive.finalization_status"] == (
        '{"blocking_reason": "", "reasoning": "done", "remaining_work": "", "status": "final_answer"}'
    )


def test_postprocess_turn_salvages_attribute_style_finalization_status_trailer() -> (
    None
):
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message=(
            "## PLAN\n1. Done.\n"
            '<finalization_status status="final_answer"</finalization_status>'
        ),
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="Done.",
            command_id="cmd-finalization-attr-trailer",
            outputs={},
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="do work"),
            history=[],
            session_id="s-finalization-attr-trailer",
            request_id="trace-finalization-attr-trailer",
            turn_id="turn-finalization-attr-trailer",
            turn_start_time=0.0,
        )
    )

    assert "<finalization_status" not in response.text
    assert response.metadata["adaptive.finalization_status"] == (
        '{"blocking_reason": "", "reasoning": "", "remaining_work": "", "status": "final_answer"}'
    )


def test_postprocess_turn_salvages_summary_alias_finalization_status_trailer() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    step_out = SimpleNamespace(
        message=(
            "## SOURCES\n- official docs checked.\n"
            '<finalization_status>{"status":"final_answer","summary":"official sources reviewed"}</finalization_status>'
        ),
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="Done.",
            command_id="cmd-finalization-summary-alias",
            outputs={},
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="do work"),
            history=[],
            session_id="s-finalization-summary-alias",
            request_id="trace-finalization-summary-alias",
            turn_id="turn-finalization-summary-alias",
            turn_start_time=0.0,
        )
    )

    assert "<finalization_status>" not in response.text
    assert response.metadata["adaptive.finalization_status"] == (
        '{"blocking_reason": "", "reasoning": "official sources reviewed", "remaining_work": "", "status": "final_answer"}'
    )


def test_tool_result_response_text_appends_search_source_from_structured_results() -> (
    None
):
    response_text = _tool_result_response_text(
        response_text="Here are the latest headlines about Iran.",
        tool_results_payload=[
            {
                "tool_name": "web.search",
                "ok": True,
                "verified": True,
                "content": 'Web search for "iran" returned 3 result(s).',
                "data": {"query": "iran", "results": [], "source": "tavily"},
                "source": "native",
            }
        ],
    )

    assert response_text.endswith("source=tavily")


def test_tool_result_response_text_preserves_existing_search_source_marker() -> None:
    response_text = _tool_result_response_text(
        response_text="Here are the latest headlines.\n\nsource=tavily",
        tool_results_payload=[
            {
                "tool_name": "web.search",
                "ok": True,
                "verified": True,
                "content": "search body",
                "data": {"query": "iran", "results": [], "source": "tavily"},
                "source": "native",
            }
        ],
    )

    assert response_text.count("source=tavily") == 1


def test_tool_result_response_text_uses_literal_search_source_fallback() -> None:
    response_text = _tool_result_response_text(
        response_text="Here are the latest headlines about Iran.",
        tool_results_payload=[
            {
                "tool_name": "web.search",
                "ok": True,
                "verified": True,
                "content": 'Web search for "iran" returned 3 result(s).\nsource=brave',
                "data": {"query": "iran", "results": []},
                "source": "fallback",
            }
        ],
    )

    assert response_text.endswith("source=brave")


def test_tool_result_response_text_leaves_non_search_turns_unchanged() -> None:
    response_text = _tool_result_response_text(
        response_text="The current time in UTC is 12:00.",
        tool_results_payload=[
            {
                "tool_name": "time",
                "ok": True,
                "verified": True,
                "content": "2026-04-11T12:00:00Z",
                "data": {"timezone": "UTC"},
                "source": "native",
            }
        ],
    )

    assert response_text == "The current time in UTC is 12:00."


def test_tool_result_response_text_renders_stable_multi_provider_marker() -> None:
    response_text = _tool_result_response_text(
        response_text="Here are the latest headlines about Iran.",
        tool_results_payload=[
            {
                "tool_name": "web.search",
                "ok": True,
                "verified": True,
                "content": "search body",
                "data": {"query": "iran", "results": [], "source": "tavily"},
                "source": "native",
            },
            {
                "tool_name": "web.search",
                "ok": True,
                "verified": True,
                "content": "search body",
                "data": {"query": "iran", "results": [], "source": "brave"},
                "source": "native",
            },
        ],
    )

    assert response_text.endswith("source=brave,tavily")


def test_looks_like_embedded_tool_call_detects_blocked_envelope_marker() -> None:
    bridge = DummyBridge()
    assert bridge._looks_like_embedded_tool_call(
        "[system: UNEXECUTABLE_TOOL_ENVELOPE] blocked"
    )
    assert not bridge._looks_like_embedded_tool_call(
        "The phrase unexecutable_tool_envelope appears in this explanation only."
    )


def test_looks_like_embedded_tool_call_detects_raw_minimax_markup() -> None:
    bridge = DummyBridge()
    assert bridge._looks_like_embedded_tool_call(
        '<minimax:tool_call><invoke name="web.search"></invoke></minimax:tool_call>'
    )


def test_postprocess_turn_emits_mode_aware_tool_and_tick_telemetry() -> None:
    bridge = DummyBridge()
    bridge._config = SimpleNamespace(
        agent=SimpleNamespace(name="agent"),
        agents={"agent": SimpleNamespace(name="agent")},
        default_agent="agent",
        runtime=SimpleNamespace(env={}),
    )
    bridge._provider = SimpleNamespace(name="provider")
    bridge._telemetryctl = _DummyTelemetry()
    bridge._identity_metadata = dict
    bridge._resolve_command = lambda *, step_out: {  # type: ignore[assignment]
        "kind": "tool",
        "tool_name": "weather",
    }
    runner = SimpleNamespace(
        session_api=SimpleNamespace(
            get_active_task_plan=lambda _sid: None,
            list_events=lambda _sid, **_filters: [],
        ),
        profile=SimpleNamespace(structural_tool_results=False),
    )
    step_out = SimpleNamespace(
        status="done",
        message="completed.",
        action_result=SimpleNamespace(
            summary="It is 72F and sunny.",
            status="success",
            command_id="cmd-1",
            data={},
            outputs={},
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            llm_calls_used=1,
            active_mode_name="plan",
            trace_id="trace-1",
        ),
    )
    message = Message(channel="console", target="user", body="weather in sf")

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=message,
            history=[],
            session_id="sess-1",
            request_id="trace-1",
            turn_id="turn-1",
            turn_start_time=0.0,
        )
    )

    assert "It is 72F and sunny." in response.text
    assert (
        "tool_call",
        "sess-1",
        "turn-1",
        "weather",
        True,
        "plan",
    ) in bridge._telemetryctl.events
    assert any(
        event[0] == "tick"
        and event[1] == "sess-1"
        and event[2] == "turn-1"
        and event[3] == "plan"
        for event in bridge._telemetryctl.events
    )


def _fael_make_step_out(message_text: str) -> SimpleNamespace:
    return SimpleNamespace(
        message=message_text,
        status="done",
        action_result=SimpleNamespace(
            status="success",
            summary="Done.",
            command_id="cmd-fael",
            outputs={},
        ),
        working_state=SimpleNamespace(
            pending_confirmation_command=None,
            plan=SimpleNamespace(steps=[]),
            llm_calls_used=1,
            active_mode_name="act",
            unresolved_clarify_items=[],
        ),
    )


def test_postprocess_turn_unwraps_final_answer_envelope() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    envelope_body = json.dumps(
        {
            "status": "final_answer",
            "summary": "Answered weather question with stored Austin default.",
            "output": "It is 68F and partly cloudy in Austin today.",
        }
    )
    step_out = _fael_make_step_out(envelope_body)

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather"),
            history=[],
            session_id="s-fael-unwrap",
            request_id="trace-fael-unwrap",
            turn_id="turn-fael-unwrap",
            turn_start_time=0.0,
        )
    )

    # The CLI/transcript surface must see ONLY the `output` text, never the
    # raw JSON envelope.
    assert "{" not in response.text
    assert "status" not in response.text
    assert response.text.endswith("It is 68F and partly cloudy in Austin today.")
    # The structured payload is preserved via the existing metadata channel
    # so downstream consumers can still react to status.
    payload = json.loads(response.metadata["adaptive.finalization_status"])
    assert payload["status"] == "final_answer"
    assert payload["reasoning"] == (
        "Answered weather question with stored Austin default."
    )


def test_postprocess_turn_preserves_plain_text_body() -> None:
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    plain_body = "It is 68F and partly cloudy in Austin today."
    step_out = _fael_make_step_out(plain_body)

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather"),
            history=[],
            session_id="s-fael-plain",
            request_id="trace-fael-plain",
            turn_id="turn-fael-plain",
            turn_start_time=0.0,
        )
    )

    assert response.text.endswith(plain_body)
    # No envelope was unwrapped, so finalization metadata must not be invented.
    assert "adaptive.finalization_status" not in response.metadata


def test_postprocess_turn_preserves_nonmatching_json_body() -> None:
    # A JSON object that does not match the exact schema must be left alone.
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    non_matching_body = json.dumps(
        {"status": "final_answer", "output": "missing summary key"}
    )
    step_out = _fael_make_step_out(non_matching_body)

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather"),
            history=[],
            session_id="s-fael-nonmatch",
            request_id="trace-fael-nonmatch",
            turn_id="turn-fael-nonmatch",
            turn_start_time=0.0,
        )
    )

    # Body preserved verbatim; no unwrap happened.
    assert non_matching_body in response.text
    assert "adaptive.finalization_status" not in response.metadata


def test_postprocess_turn_unwraps_incomplete_envelope() -> None:
    # Same contract holds for `incomplete` and `blocked` statuses.
    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    runner = _DummyRunner({})
    envelope_body = json.dumps(
        {
            "status": "incomplete",
            "summary": "Awaiting tool data.",
            "output": "Still working on the weather lookup.",
        }
    )
    step_out = _fael_make_step_out(envelope_body)

    response = asyncio.run(
        bridge._postprocess_turn(
            runner=runner,
            step_out=step_out,
            message=Message(channel="console", target="user", body="weather"),
            history=[],
            session_id="s-fael-incomplete",
            request_id="trace-fael-incomplete",
            turn_id="turn-fael-incomplete",
            turn_start_time=0.0,
        )
    )

    assert response.text.endswith("Still working on the weather lookup.")
    assert "{" not in response.text
    payload = json.loads(response.metadata["adaptive.finalization_status"])
    assert payload["status"] == "incomplete"


def test_structural_tool_result_projection_retains_existing_facts() -> None:
    raw = {
        "tool_name": "security.publish_report",
        "ok": True,
        "verified": True,
        "call_id": "publication",
        "source": "native",
        "data": {
            "execution_status": "completed",
            "finding_count": 1,
            "artifact_refs": ["artifact://sha256/" + "a" * 64],
            "stdout": "private-output-canary",
        },
    }
    projected = structural_tool_result(raw)
    assert projected["data"] == {
        "result_status": "completed",
        "finding_count": 1,
        "artifact_refs": ["artifact://sha256/" + "a" * 64],
        "artifact_count": 1,
    }
    assert structural_tool_result(projected) == projected
