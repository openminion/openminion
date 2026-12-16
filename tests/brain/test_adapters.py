from __future__ import annotations

import importlib
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openminion.modules.brain.adapters.llm import _extract_structured_output
from openminion.modules.brain.interfaces import (
    BRAIN_ADAPTER_INTERFACE_VERSION,
    BRAIN_RUNNER_INTERFACE_VERSION,
    ensure_adapter_compatibility,
    ensure_runner_compatibility,
)
from openminion.modules.brain.adapters.session import LocalSessionStore
from openminion.modules.brain.adapters.context import LocalContextAdapter
from openminion.modules.brain.runner import BrainRunner
from openminion.modules.brain.schemas import (
    AgentBudgets,
    AgentProfile,
    BudgetCounters,
    DecisionAdapter,
    LLMProfiles,
    Plan,
    WorkingState,
)
from openminion.modules.brain.schemas.simple import (
    _ActPayload,
)
from openminion.modules.telemetry.trace.structured import trace_context_payload
from openminion.modules.telemetry.trace.layout import resolve_trace_root
from tests.brain.runner_test_support import (
    fake_context_pack,
    fake_context_service,
    fake_llm_client,
)


def _find_retry_message(messages: list[object]) -> str:
    for message in messages:
        role = str(getattr(message, "role", "")).strip().lower()
        content = str(getattr(message, "content", "")).strip()
        if role == "system" and content:
            return content
    raise AssertionError("missing retry system message")


def test_satisfied_approval_keeps_hard_policy_denials() -> None:
    from openminion.modules.brain.adapters.tool.policy_context import (
        _compose_policy_adapter,
    )
    from openminion.modules.tool.plugin_api import PolicyDecision

    class _Adapter:
        def __init__(self, decision: PolicyDecision) -> None:
            self.decision = decision

        def evaluate(self, **_kwargs: object) -> PolicyDecision:
            return self.decision

    allowed = PolicyDecision(allowed=True, reason="allowed", code="OK")
    approval = PolicyDecision(
        allowed=False,
        reason="approval required",
        code="require_approval",
        requires_confirm=True,
    )
    denied = PolicyDecision(allowed=False, reason="denied", code="POLICY_DENIED")

    approved = _compose_policy_adapter(
        base_adapter=_Adapter(allowed),
        extra_adapter=_Adapter(approval),
        approval_satisfied=True,
    ).evaluate(tool_name="file.write", tool_spec=object(), args={})
    blocked = _compose_policy_adapter(
        base_adapter=_Adapter(allowed),
        extra_adapter=_Adapter(denied),
        approval_satisfied=True,
    ).evaluate(tool_name="file.write", tool_spec=object(), args={})

    assert approved.allowed is True
    assert blocked.allowed is False
    assert blocked.code == "POLICY_DENIED"


class LocalSessionStoreTests(unittest.TestCase):
    def test_working_state_serialization_and_versioning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalSessionStore(root)

            state1 = WorkingState(
                session_id="session_1",
                agent_id="agent_1",
                budgets_remaining=BudgetCounters(
                    ticks=10, tool_calls=5, a2a_calls=5, tokens=1000, time_ms=10000
                ),
                status="active",
                trace_id="t1",
            )

            v1 = store.put_working_state(
                "session_1", state_inline=state1.model_dump(mode="json")
            )
            self.assertEqual(v1, 1)

            latest = store.get_latest_working_state("session_1")
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest["version"], 1)
            self.assertEqual(latest["state_inline"]["status"], "active")

            state2 = state1.model_copy(update={"status": "waiting_user"})
            v2 = store.put_working_state(
                "session_1", state_inline=state2.model_dump(mode="json")
            )
            self.assertEqual(v2, 2)

            latest2 = store.get_latest_working_state("session_1")
            self.assertIsNotNone(latest2)
            assert latest2 is not None
            self.assertEqual(latest2["version"], 2)
            self.assertEqual(latest2["state_inline"]["status"], "waiting_user")

            reloaded_state = WorkingState.model_validate(latest2["state_inline"])
            self.assertEqual(reloaded_state.status, "waiting_user")
            self.assertEqual(reloaded_state.budgets_remaining.tokens, 1000)

    def test_tool_adapter_forwards_turn_approval_to_delegation_seam(self) -> None:
        callbacks: list[object | None] = []

        class _DelegateSeam:
            def set_approval_callback(self, callback: object | None) -> None:
                callbacks.append(callback)

        with tempfile.TemporaryDirectory() as tmp:
            from openminion.modules.brain.adapters.tool.runtime import ToolAdapter

            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                a2a_delegate_api=_DelegateSeam(),
            )

            def callback(*_args: object) -> bool:
                return True

            previous = adapter.set_approval_callback(callback)
            restored = adapter.set_approval_callback(previous)

        self.assertIsNone(previous)
        self.assertIs(restored, callback)
        self.assertEqual(callbacks, [callback, None])

    def test_extract_structured_output_accepts_fallback_submit_output_tool_calls(
        self,
    ) -> None:
        response = SimpleNamespace(
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "respond",
                        "confidence": 1.0,
                        "reason_code": "greeting",
                        "respond_kind": "answer",
                        "sub_intents": [],
                        "rationale": "",
                        "answer": "hello",
                    },
                    status="fallback",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsInstance(parsed, dict)
        assert isinstance(parsed, dict)
        self.assertEqual(parsed.get("route"), "respond")

    def test_extract_structured_output_rejects_incomplete_act_payload(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-4o",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.95,
                        "reason_code": "web_search_simple",
                        "act_profile": "general",
                        "sub_intents": ["fetch_latest_news"],
                        "rationale": "Search the latest news on Iran.",
                        "tool_name": "web.search",
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsNone(parsed)

    def test_extract_structured_output_unwraps_nested_arguments_inside_args(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-5.4",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "objective": "Fetch example domain",
                        "steps": [
                            {
                                "kind": "tool",
                                "title": "Fetch page",
                                "tool_name": "web.fetch",
                                "args": {
                                    "arguments": {
                                        "url": "https://example.com",
                                    }
                                },
                                "success_criteria": {"status": "success"},
                            }
                        ],
                        "stop_conditions": ["done"],
                        "assumptions": [],
                        "risk_summary": "low",
                        "success_criteria": {"status": "success"},
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, Plan)

        self.assertIsInstance(parsed, dict)
        assert isinstance(parsed, dict)
        step = parsed["steps"][0]
        self.assertEqual(step["tool_name"], "web.fetch")
        self.assertEqual(step["args"], {"url": "https://example.com"})

    def test_extract_structured_output_rejects_act_payload_missing_profile(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openai",
            model="MiniMax-M2.5",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.95,
                        "reason_code": "simple_factual_query",
                        "execution_target": {"kind": "local"},
                        "sub_intents": ["fetch_iran_news"],
                        "rationale": (
                            "User wants current news on Iran - a single web "
                            "search can retrieve the latest headlines and "
                            "developments."
                        ),
                        "tool_name": "web.search",
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsNone(parsed)

    def test_extract_structured_output_rejects_act_payload_with_string_target(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-4o",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.95,
                        "reason_code": "simple_weather",
                        "act_profile": "general",
                        "execution_target": "local",
                        "sub_intents": ["fetch_weather"],
                        "rationale": "One tool call is enough.",
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsNone(parsed)

    def test_extract_structured_output_writes_ordered_structured_trace_sidecar(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"OPENMINION_TRACE_REQUESTS": "1"}),
        ):
            response = SimpleNamespace(
                provider="openai",
                model="gpt-5.4",
                tool_calls=[
                    SimpleNamespace(
                        name="submit_output",
                        arguments={
                            "mode": "respond",
                            "confidence": 0.8,
                            "reason_code": "invalid_first",
                            "sub_intents": [],
                            "rationale": "",
                        },
                        status="parsed",
                    )
                ],
                output_text=json.dumps(
                    {
                        "mode": "respond",
                        "confidence": 0.8,
                        "reason_code": "json_body",
                        "respond_kind": "answer",
                        "sub_intents": [],
                        "rationale": "",
                        "answer": "hello",
                    }
                ),
            )
            trace_context = trace_context_payload(
                session_id="sess",
                turn_id="turn",
                inference_step=1,
                label="call01",
                provider="openai",
                model="gpt-5.4",
                home_root=Path(tmp),
            )

            parsed = _extract_structured_output(
                response,
                DecisionAdapter,
                trace_context=trace_context,
            )

            self.assertIsInstance(parsed, dict)
            trace_path = resolve_trace_root(home_root=Path(tmp)) / str(
                trace_context["structured_trace_filename"]
            )
            self.assertTrue(trace_path.exists())
            payload = json.loads(trace_path.read_text(encoding="utf-8"))
            attempts = payload["extraction_attempts"]
            self.assertEqual(
                [item["strategy"] for item in attempts], ["tool_calls", "json_body"]
            )
            self.assertEqual(attempts[0]["outcome"], "validation_failed")
            self.assertEqual(
                attempts[0]["validation_errors"][0]["path"], "respond_kind"
            )
            self.assertTrue(attempts[0]["validation_errors"][0]["category"])
            self.assertEqual(attempts[1]["outcome"], "validated")
            self.assertEqual(payload["selected_extraction_strategy"], "json_body")

    def test_extract_structured_output_rejects_act_payload_with_invalid_target_mapping(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-4o-mini",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.92,
                        "reason_code": "latest_news",
                        "act_profile": "general",
                        "execution_target": {"target_agent_id": "agent.weather"},
                        "sub_intents": ["search_news"],
                        "rationale": "Search once for current headlines.",
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsNone(parsed)

    def test_extract_structured_output_rejects_act_payload_with_list_target(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="google/gemini-2.5-pro",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.8,
                        "reason_code": "one_step_search",
                        "act_profile": "general",
                        "execution_target": ["local"],
                        "sub_intents": ["web_search", "summarize"],
                        "rationale": "A single web search can gather the latest news.",
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsNone(parsed)

    def test_extract_structured_output_accepts_minimal_act_payload_shape_without_llm_strategy(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-5.4-nano",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "title": "Get San Francisco weather",
                        "tool_name": "weather",
                        "args": {"location": "San Francisco"},
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, _ActPayload)

        self.assertEqual(
            parsed,
            {
                "act_profile": None,
                "execution_target": None,
                "max_steps_hint": None,
                "rationale": "",
                "subtasks": [],
            },
        )

    def test_extract_structured_output_rejects_decision_payload_missing_target(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-5.4",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.91,
                        "reason_code": "time_now",
                        "act_profile": "general",
                        "sub_intents": ["time_now"],
                        "rationale": "One time tool call can answer the request.",
                        "tool_name": "time",
                        "args": {},
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, DecisionAdapter)

        self.assertIsNone(parsed)

    def test_extract_structured_output_keeps_minimal_act_payload_when_tool_fields_are_extra(
        self,
    ) -> None:
        response = SimpleNamespace(
            provider="openrouter",
            model="openai/gpt-5.4",
            session_id="default",
            tool_calls=[
                SimpleNamespace(
                    name="submit_output",
                    arguments={
                        "mode": "act",
                        "confidence": 0.88,
                        "reason_code": "weather_now",
                        "act_profile": "general",
                        "execution_target": {"kind": "local"},
                        "sub_intents": ["weather_now"],
                        "rationale": "One weather call is enough.",
                        "tool_name": "weather",
                        "args": {"location": "Tokyo"},
                    },
                    status="parsed",
                )
            ],
            output_text="",
        )

        parsed = _extract_structured_output(response, _ActPayload)

        self.assertEqual(
            parsed,
            {
                "act_profile": "general",
                "execution_target": {
                    "kind": "local",
                    "target_agent_id": "",
                    "target_capability": "",
                    "expect_async": False,
                },
                "max_steps_hint": None,
                "rationale": "One weather call is enough.",
                "subtasks": [],
            },
        )

    def test_append_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalSessionStore(root)

            t1 = store.append_turn("session_2", "user", "help")
            t2 = store.append_turn("session_2", "assistant", "what?")

            turns = store.list_turns("session_2")
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[0]["turn_id"], t1)
            self.assertEqual(turns[0]["role"], "user")
            self.assertEqual(turns[0]["content"], "help")
            self.assertEqual(turns[1]["turn_id"], t2)

    def test_append_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalSessionStore(root)

            e1 = store.append_event("session_3", "brain.decide", {"mode": "plan"})

            events = store.list_events("session_3")
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_id"], e1)
            self.assertEqual(events[0]["type"], "brain.decide")
            self.assertEqual(events[0]["payload"]["mode"], "plan")

    def test_get_slice_includes_recent_turns_and_active_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalSessionStore(root)

            store.append_turn("session_ctx", "user", "hello")
            store.append_turn("session_ctx", "assistant", "hi there")
            state = WorkingState(
                session_id="session_ctx",
                agent_id="agent_1",
                budgets_remaining=BudgetCounters(
                    ticks=10, tool_calls=5, a2a_calls=5, tokens=1000, time_ms=10000
                ),
                status="active",
                trace_id="trace-1",
                open_questions=["next?"],
            )
            store.put_working_state(
                "session_ctx", state_inline=state.model_dump(mode="json")
            )

            slice_payload = store.get_slice("session_ctx", "decide", {"max_turns": 8})
            self.assertTrue(str(slice_payload["slice_version"]).startswith("local:"))
            self.assertEqual(len(slice_payload["recent_turns"]), 2)
            self.assertEqual(slice_payload["recent_turns"][0]["role"], "user")
            self.assertEqual(slice_payload["recent_turns"][1]["role"], "assistant")
            self.assertIsInstance(slice_payload.get("active_state"), dict)
            self.assertEqual(slice_payload["open_tasks"], ["next?"])


class ContextAndLLMAdapterTests(unittest.TestCase):
    def test_local_context_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalSessionStore(root)
            ctx = LocalContextAdapter(session_store=store)

            store.append_turn("s1", "user", "input")
            store.append_event("s1", "brain.interpret", {"x": 1})

            built = ctx.build(
                session_id="s1",
                agent_id="a1",
                purpose="decide",
                budget={"max_tokens": 1000},
                hints={"h": "hi"},
            )
            self.assertEqual(built["session_id"], "s1")
            self.assertEqual(built["agent_id"], "a1")
            self.assertEqual(built["purpose"], "decide")
            self.assertEqual(built["hints"]["h"], "hi")
            self.assertEqual(len(built["turns"]), 1)
            self.assertEqual(len(built["events"]), 1)

            delta = ctx.make_delta(session_id="s1", agent_id="a1")
            self.assertTrue(delta.startswith("delta://s1/a1/"))

    def test_local_llm_adapter(self) -> None:
        from openminion.modules.brain.adapters.llm import LocalLLMAdapter
        from openminion.modules.brain.schemas import DecisionAdapter

        llm = LocalLLMAdapter()
        est = llm.estimate_tokens(model="mock", context={})
        self.assertEqual(est, 50)

        dec_payload = llm.call_structured(
            model="mock",
            purpose="decide",
            context={"hints": {"user_input": "plan something"}},
            schema=DecisionAdapter,
        )
        decision = DecisionAdapter.validate_python(dec_payload)
        self.assertEqual(decision.mode, "respond")

        plan_payload = llm.call_structured(
            model="mock", purpose="plan", context={}, schema=Plan
        )
        plan = Plan.model_validate(plan_payload)
        self.assertEqual(plan.objective, "mock_plan_objective")
        self.assertEqual(len(plan.steps), 1)


class ToolAdapterTests(unittest.TestCase):
    def test_local_tool_adapter(self) -> None:
        from openminion.modules.brain.adapters.tool import LocalToolAdapter

        adapter = LocalToolAdapter()

        res_echo = adapter.execute(
            command={"tool_name": "echo", "args": {"x": 1}},
            session_id="s1",
            trace_id="t1",
        )
        self.assertEqual(res_echo["status"], "success")
        self.assertEqual(res_echo["outputs"]["echo"]["x"], 1)

        res_fail = adapter.execute(
            command={"tool_name": "fail"}, session_id="s1", trace_id="t1"
        )
        self.assertEqual(res_fail["status"], "failed")

        res_art = adapter.execute(
            command={"tool_name": "create_artifact"}, session_id="s1", trace_id="t1"
        )
        self.assertEqual(res_art["status"], "success")
        self.assertEqual(len(res_art["artifact_refs"]), 1)
        self.assertEqual(res_art["artifact_refs"][0]["ref"], "art_123")

    def test_tool_adapter_decodes_declared_structured_fields(self) -> None:
        from pydantic import BaseModel

        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool import ToolRegistry, ToolSpec

        class _StructuredArgs(BaseModel):
            options: dict[str, str]
            items: list[str]

        registry = ToolRegistry()
        registry.add(
            ToolSpec(
                name="file.read",
                args_model=_StructuredArgs,
                min_scope="READ_ONLY",
                handler=lambda arguments, _ctx: {
                    "ok": True,
                    "content": json.dumps(arguments, sort_keys=True),
                },
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            result = ToolAdapter(
                workspace_root=Path(tmp),
                runtime_registry=registry,
            ).execute(
                command={
                    "tool_name": "file.read",
                    "args": {
                        "options": '{"mode":"safe"}',
                        "items": '["one","two"]',
                    },
                },
                session_id="s1",
                trace_id="t1",
            )

        assert result["status"] == "success"
        assert json.loads(result["summary"]) == {
            "items": ["one", "two"],
            "options": {"mode": "safe"},
        }

    def test_tool_adapter_closes_only_its_default_artifactctl(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter

        default_artifactctl = MagicMock()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "openminion.modules.brain.adapters.tool.runtime.create_default_artifactctl",
                return_value=default_artifactctl,
            ),
        ):
            adapter = ToolAdapter(workspace_root=Path(tmp))
            adapter.close()
            adapter.close()

        default_artifactctl.close.assert_called_once_with()

        injected_artifactctl = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                artifactctl=injected_artifactctl,
            )
            adapter.close()

        injected_artifactctl.close.assert_not_called()

    def test_tool_adapter_uses_policy_workspace_root(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool import Policy

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "parent"
            focused = Path(tmp) / "focused"
            adapter = ToolAdapter(
                workspace_root=parent,
                policy=Policy(raw={"workspace_root": str(focused)}),
            )

            self.assertEqual(adapter._effective_workspace_root(), focused)

    def test_tool_adapter_workspace_override_is_context_local(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            adapter = ToolAdapter(workspace_root=root)
            barrier = Barrier(2)

            def _resolve(path: Path) -> Path:
                with adapter.workspace_override(path):
                    barrier.wait()
                    return adapter._effective_workspace_root()

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(_resolve, first),
                    executor.submit(_resolve, second),
                ]
                resolved = {future.result() for future in futures}

            self.assertEqual(resolved, {first, second})
            self.assertEqual(adapter._effective_workspace_root(), root)

    def test_tool_adapter_workspace_context_crosses_copied_worker_context(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import copy_context

        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root / "child"
            child.mkdir()
            adapter = ToolAdapter(workspace_root=root)

            with adapter.workspace_override(child):
                with ThreadPoolExecutor(max_workers=1) as executor:
                    resolved = executor.submit(
                        copy_context().run, adapter._effective_workspace_root
                    ).result()

            self.assertEqual(resolved, child)
            self.assertEqual(adapter._effective_workspace_root(), root)

    def test_tool_adapter_rebases_parent_path_into_child_workspace(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool.base import ToolExecutionResult

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "parent"
            child = Path(tmp) / "child"
            parent.mkdir()
            child.mkdir()
            captured: dict[str, object] = {}

            class _RuntimeTool:
                name = "file.write"

                def execute(self, arguments, context):
                    captured.update(arguments)
                    captured["workspace_root"] = context.metadata["workspace_root"]
                    return ToolExecutionResult(
                        tool_name=self.name,
                        ok=True,
                        content="ok",
                        verified=True,
                    )

            class _Registry:
                def get(self, name):
                    if name != "file.write":
                        raise KeyError(name)
                    return _RuntimeTool()

            adapter = ToolAdapter(workspace_root=parent)
            adapter.registry = _Registry()
            with adapter.workspace_override(child):
                result = adapter.execute(
                    command={
                        "tool_name": "file.write",
                        "args": {
                            "path": str(parent / "accepted.txt"),
                            "content": "accepted",
                        },
                        "meta": {"runtime_execution": {"workspace_root": str(child)}},
                    },
                    session_id="s1",
                    trace_id="t1",
                )

            self.assertEqual(result["status"], "success")
            self.assertEqual(captured["path"], str(child / "accepted.txt"))
            self.assertEqual(captured["workspace_root"], str(child))

    def test_tool_adapter_keeps_absolute_child_workspace_path(self) -> None:
        from openminion.modules.brain.adapters.tool.workspace_policy import (
            rebase_child_path_argument,
        )

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "parent"
            child = parent / "openminion"
            child.mkdir(parents=True)
            target = child / "hello.py"
            args = {"path": str(target)}

            rebase_child_path_argument(args, parent=parent, child=child)

            self.assertEqual(args["path"], str(target))

    def test_exec_run_reports_missing_sandbox_before_policy_confirmation(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool.plugin_api import PolicyDecision

        class _TrackingPolicyAdapter:
            def __init__(self) -> None:
                self.calls = 0

            def evaluate(self, **_kwargs: object) -> PolicyDecision:
                self.calls += 1
                return PolicyDecision(
                    allowed=False,
                    reason="approval required",
                    code="CONFIRM_REQUIRED",
                    requires_confirm=True,
                )

        with tempfile.TemporaryDirectory() as tmp:
            policy_adapter = _TrackingPolicyAdapter()
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                policy_adapter=policy_adapter,
            )

            result = adapter.execute(
                command={"tool_name": "exec.run", "args": {"command": "echo hi"}},
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "SANDBOX_UNAVAILABLE")
        self.assertEqual(policy_adapter.calls, 0)

    @unittest.skipIf(os.name == "nt", "host exec smoke uses POSIX printf")
    def test_exec_run_confirmation_replay_carries_through_command_allowlist(
        self,
    ) -> None:
        import copy

        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool import DEFAULT_POLICY, Policy

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            policy_raw = copy.deepcopy(DEFAULT_POLICY)
            policy_raw["workspace_root"] = str(workspace)
            policy_raw["paths"]["read_allow"] = [str(workspace)]
            policy_raw["paths"]["write_allow"] = [str(workspace)]
            policy_raw["exec"]["host_enabled"] = True
            adapter = ToolAdapter(
                workspace_root=workspace,
                policy=Policy(raw=policy_raw),
            )
            approvals: list[str] = []
            adapter.set_approval_callback(
                lambda tool_name, *_args: approvals.append(tool_name) or True
            )
            result = adapter.execute(
                command={
                    "tool_name": "exec.run",
                    "args": {
                        "command": "printf approved",
                        "workdir": str(workspace),
                    },
                    "inputs": {"permission_mode": "ask"},
                },
                session_id="issue-239",
                trace_id="issue-239",
            )
            adapter.close()

        self.assertEqual(result["status"], "success")
        self.assertEqual(approvals, ["exec.run"])
        self.assertIn("approved", result["summary"])

    def test_tool_adapter_applies_added_roots_without_mutating_base_policy(
        self,
    ) -> None:
        import copy

        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool import DEFAULT_POLICY, Policy, ToolRegistry
        from openminion.tools.file.plugin import register

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            added = Path(tmp) / "added"
            workspace.mkdir()
            added.mkdir()
            policy_raw = copy.deepcopy(DEFAULT_POLICY)
            policy_raw["workspace_root"] = str(workspace)
            adapter = ToolAdapter(
                workspace_root=workspace,
                runtime_registry=ToolRegistry(),
                policy=Policy(raw=policy_raw),
            )
            register(adapter.registry)
            original_paths = copy.deepcopy(adapter.policy.raw["paths"])

            with adapter.workspace_override(workspace, added_roots=(added,)):
                result = adapter.execute(
                    command={
                        "tool_name": "file.write",
                        "args": {
                            "path": str((added / "notes.txt").resolve()),
                            "content": "ok",
                        },
                        "inputs": {"permission_mode": "bypass"},
                    },
                    session_id="s1",
                    trace_id="t1",
                )

            self.assertEqual(result["status"], "success")
            self.assertEqual((added / "notes.txt").read_text(), "ok")
            self.assertEqual(adapter.policy.raw["paths"], original_paths)

    def test_tool_adapter_rejects_retargeted_added_root(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            added = Path(tmp) / "added"
            replacement = Path(tmp) / "replacement"
            workspace.mkdir()
            added.mkdir()
            replacement.mkdir()
            adapter = ToolAdapter(workspace_root=workspace)

            with adapter.workspace_override(workspace, added_roots=(added,)):
                added.rmdir()
                added.symlink_to(replacement, target_is_directory=True)
                result = adapter.execute(
                    command={"tool_name": "file.read", "args": {"path": "."}},
                    session_id="s1",
                    trace_id="t1",
                )

            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error"]["code"], "INVALID_RUNTIME_CONTEXT")

    def test_tool_adapter_passes_a2a_delegate_seam_to_runtime_context(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool.runtime.delegation import A2ADelegateResult

        calls = []
        observability = []

        class _DelegateSeam:
            def bind_observability(self, **kwargs):
                observability.append(dict(kwargs))

            def delegate(
                self,
                *,
                agent_id,
                instruction,
                timeout_seconds,
                permission_mode="ask",
                workspace_root="",
                cwd="",
            ):
                calls.append(
                    {
                        "agent_id": agent_id,
                        "instruction": instruction,
                        "timeout_seconds": timeout_seconds,
                        "permission_mode": permission_mode,
                        "workspace_root": workspace_root,
                        "cwd": cwd,
                    }
                )
                return A2ADelegateResult(
                    ok=True,
                    status="success",
                    content="child done",
                    target_agent_id=agent_id,
                    trace_id="trace-child",
                    task_id="task-child",
                    outputs={"artifact": {"status": "read_only"}},
                )

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                a2a_delegate_api=_DelegateSeam(),
            )
            result = adapter.execute(
                command={
                    "tool_name": "task.delegate",
                    "args": {
                        "agent_id": "child-agent",
                        "instruction": "inspect",
                        "timeout_seconds": 45,
                    },
                    "inputs": {"permission_mode": "bypass"},
                },
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["outputs"]["agent_id"], "child-agent")
        self.assertEqual(
            result["outputs"]["outputs"]["artifact"], {"status": "read_only"}
        )
        self.assertEqual(observability[0]["session_id"], "s1")
        self.assertEqual(observability[0]["turn_id"], "t1")
        self.assertEqual(
            calls,
            [
                {
                    "agent_id": "child-agent",
                    "instruction": "inspect",
                    "timeout_seconds": 45,
                    "permission_mode": "bypass",
                    "workspace_root": tmp,
                    "cwd": tmp,
                }
            ],
        )

    def test_prompt_visible_runtime_tool_gets_run_local_exact_policy_access(
        self,
    ) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.modules.tool import ToolRegistry, ToolSpec

        registry = ToolRegistry()
        registry.add(
            ToolSpec(
                name="transfer_to_test_child",
                args_model=dict,
                min_scope="WRITE_SAFE",
                handler=lambda arguments, _ctx: {
                    "ok": True,
                    "content": str(arguments.get("message", "")),
                },
                prompt_visible_runtime_name=True,
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                runtime_registry=registry,
            )
            result = adapter.execute(
                command={
                    "tool_name": "transfer_to_test_child",
                    "args": {"message": "delegated"},
                },
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["summary"], "delegated")

    def test_tool_workspace_binding_is_context_local(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.services.brain.post_execution.mixin import (
            _bind_tool_workspace_root,
        )

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "parent"
            focused = Path(tmp) / "focused"
            focused.mkdir()
            adapter = ToolAdapter(workspace_root=parent)
            metadata = {"workspace_root": str(focused)}

            with _bind_tool_workspace_root(adapter, metadata, ()):
                self.assertEqual(adapter._effective_workspace_root(), focused)

            self.assertEqual(adapter.workspace_root, parent)
            self.assertEqual(adapter._effective_workspace_root(), parent)

    def test_tool_workspace_binding_consumes_ephemeral_added_roots(self) -> None:
        from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
        from openminion.services.brain.post_execution.mixin import (
            _bind_tool_workspace_root,
        )

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            added = Path(tmp) / "added"
            workspace.mkdir()
            added.mkdir()
            adapter = ToolAdapter(workspace_root=Path(tmp) / "parent")
            metadata = {
                "workspace_root": str(workspace),
                "openminion_ephemeral_workspace_roots": json.dumps([str(added)]),
            }

            raw_roots = metadata.pop("openminion_ephemeral_workspace_roots")
            added_roots = tuple(Path(value) for value in json.loads(raw_roots))
            with _bind_tool_workspace_root(adapter, metadata, added_roots):
                from openminion.modules.brain.adapters.tool.runtime import (
                    _ADDED_WORKSPACE_ROOTS,
                )

                self.assertEqual(_ADDED_WORKSPACE_ROOTS.get(), (added.resolve(),))

            self.assertNotIn("openminion_ephemeral_workspace_roots", metadata)


class A2AAndPolicyAdapterTests(unittest.TestCase):
    def test_local_a2a_adapter(self) -> None:
        from openminion.modules.brain.adapters.a2a import LocalA2AAdapter

        adapter = LocalA2AAdapter()

        res_sync = adapter.call(
            command={"target_agent_id": "agent2", "method": "do_work"},
            session_id="s1",
            trace_id="t1",
        )
        self.assertEqual(res_sync["status"], "success")
        self.assertEqual(res_sync["outputs"]["target_agent_id"], "agent2")

        res_async = adapter.call(
            command={"expect_async": True}, session_id="s1", trace_id="t1"
        )
        self.assertEqual(res_async["status"], "running")
        self.assertIn("task_id", res_async)

    def test_local_policy_adapter(self) -> None:
        from openminion.modules.brain.adapters.policy import LocalPolicyAdapter
        from openminion.modules.brain.schemas import (
            ToolCommand,
            WorkingState,
            BudgetCounters,
        )

        adapter = LocalPolicyAdapter()

        state = WorkingState(
            session_id="s1",
            agent_id="a1",
            budgets_remaining=BudgetCounters(
                ticks=10, tool_calls=5, a2a_calls=5, tokens=100, time_ms=1000
            ),
            status="active",
            trace_id="t1",
        )

        cmd_high = ToolCommand(
            title="x",
            tool_name="echo",
            args={},
            risk_level="high",
            idempotency_key="i1",
            success_criteria={},
        )
        res_high = adapter.evaluate(
            command=cmd_high, working_state=state, session_context={}
        )
        self.assertEqual(res_high.outcome, "REQUIRE_CONFIRMATION")

        cmd_rm = ToolCommand(
            title="x",
            tool_name="rm",
            args={},
            risk_level="low",
            idempotency_key="i2",
            success_criteria={},
        )
        res_rm = adapter.evaluate(
            command=cmd_rm, working_state=state, session_context={}
        )
        self.assertEqual(res_rm.outcome, "DENY")

        cmd_trav = ToolCommand(
            title="x",
            tool_name="cat",
            args={},
            cwd="../secret",
            risk_level="low",
            idempotency_key="i3",
            success_criteria={},
        )
        res_trav = adapter.evaluate(
            command=cmd_trav, working_state=state, session_context={}
        )
        self.assertEqual(res_trav.outcome, "MODIFY")
        self.assertIsNotNone(res_trav.patched_command)
        assert res_trav.patched_command is not None
        self.assertEqual(getattr(res_trav.patched_command, "cwd"), "/secret")

        # Test allow
        cmd_ok = ToolCommand(
            title="x",
            tool_name="cat",
            args={},
            cwd="/tmp",
            risk_level="low",
            idempotency_key="i4",
            success_criteria={},
        )
        res_ok = adapter.evaluate(
            command=cmd_ok, working_state=state, session_context={}
        )
        self.assertEqual(res_ok.outcome, "ALLOW")


class MemoryAdapterTests(unittest.TestCase):
    def test_local_memory_adapter(self) -> None:
        from openminion.modules.brain.adapters.memory import LocalMemoryAdapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = LocalMemoryAdapter(root)

            r_id = adapter.put_record(
                scope="brain", record_type="fact", title="t", content={"x": 1}
            )
            self.assertTrue(r_id.startswith("mem_"))

            c_id = adapter.stage_candidate(
                scope="brain", record_type="fact", title="t", content={"x": 2}
            )
            self.assertTrue(c_id.startswith("cand_"))

            lines = (root / "memory.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            import json

            j1 = json.loads(lines[0])
            self.assertEqual(j1["id"], r_id)
            self.assertEqual(j1["content"]["x"], 1)

            j2 = json.loads(lines[1])
            self.assertEqual(j2["id"], c_id)
            self.assertEqual(j2["content"]["x"], 2)


class SessctlAdapterTests(unittest.TestCase):
    def test_first_user_message_sets_session_title(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(Path(tmp) / "sessions.db")
            sid = adapter.store.create_session()
            adapter.append_turn(sid, "user", "  Plan   the launch  ")
            session = adapter.store.get_session(sid)

        assert session is not None
        assert session["meta"]["name"] == "Plan the launch"
        assert session["title"] == "Plan the launch"

    def test_first_user_message_does_not_override_existing_title(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(Path(tmp) / "sessions.db")
            sid = adapter.store.create_session(title="Kept", meta={"name": "Kept"})
            adapter.append_turn(sid, "user", "ignored")
            session = adapter.store.get_session(sid)

        assert session is not None
        assert session["meta"]["name"] == "Kept"
        assert session["title"] == "Kept"

    def test_first_user_message_title_is_bounded_and_has_fallback(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(Path(tmp) / "sessions.db")
            long_sid = adapter.store.create_session()
            empty_sid = adapter.store.create_session()
            adapter.append_turn(long_sid, "user", "x" * 200)
            adapter.append_turn(empty_sid, "user", "   ")
            long_session = adapter.store.get_session(long_sid)
            empty_session = adapter.store.get_session(empty_sid)

        assert long_session is not None
        assert empty_session is not None
        assert long_session["meta"]["name"] == "x" * 80
        assert empty_session["meta"]["name"] == "New session"

    def test_first_user_message_preserves_neighboring_metadata(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(Path(tmp) / "sessions.db")
            sid = adapter.store.create_session(meta={"neighbor": "kept"})
            adapter.append_turn(sid, "user", "  Plan  ")
            session = adapter.store.get_session(sid)

        assert session is not None
        assert session["title"] == "Plan"
        assert session["meta"] == {"neighbor": "kept", "name": "Plan"}

    def test_first_user_message_preserves_explicit_title_column(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(Path(tmp) / "sessions.db")
            sid = adapter.store.create_session(
                title="Manual title", meta={"neighbor": "kept"}
            )
            adapter.append_turn(sid, "user", "New message")
            session = adapter.store.get_session(sid)

        assert session is not None
        assert session["title"] == "Manual title"
        assert session["meta"] == {"neighbor": "kept"}

    def test_first_user_message_keeps_interleaved_title_and_metadata(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(Path(tmp) / "sessions.db")
            sid = adapter.store.create_session()
            store = adapter.store
            helper = store._session_helper
            original_get_session = store.get_session
            interleaved = False

            def get_session_then_commit(session_id: str):
                nonlocal interleaved
                session = original_get_session(session_id)
                if not interleaved:
                    interleaved = True
                    helper.update_session(
                        session_id,
                        {
                            "title": "Manual title",
                            "meta": {
                                "name": "Manual title",
                                "neighbor": "kept",
                            },
                        },
                    )
                return session

            with patch.object(store, "get_session", get_session_then_commit):
                adapter.append_turn(sid, "user", "New message")
            session = store.get_session(sid)

        assert session is not None
        assert session["title"] == "Manual title"
        assert session["meta"] == {"name": "Manual title", "neighbor": "kept"}

    def test_owned_artifactctl_closes_with_borrowed_store(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        close_calls: list[str] = []
        artifactctl = SimpleNamespace(close=lambda: close_calls.append("artifact"))
        adapter = SessctlAdapter(
            SimpleNamespace(),
            owned_artifactctl=artifactctl,
        )

        adapter.close()
        adapter.close()

        self.assertEqual(close_calls, ["artifact"])

    def test_owned_artifactctl_closes_with_adapter(self) -> None:
        from openminion.modules.brain.adapters.session import SessctlAdapter

        close_calls: list[str] = []
        artifactctl = SimpleNamespace(close=lambda: close_calls.append("artifact"))
        with tempfile.TemporaryDirectory() as tmp:
            adapter = SessctlAdapter(
                Path(tmp) / "sessions.db",
                artifactctl=artifactctl,
                owned_artifactctl=artifactctl,
            )
            adapter.close()
            adapter.close()
        self.assertEqual(close_calls, ["artifact"])

    def test_real_session_adapter(self) -> None:
        try:
            importlib.import_module("openminion.modules.session")
        except ImportError:
            self.skipTest("openminion_session not installed")

        from openminion.modules.brain.adapters.factory import create_session_adapter

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mock.db"
            adapter = create_session_adapter(mode="strict", db_path=db_path)

            self.assertEqual(adapter.list_turns("missing-session"), [])
            sid = adapter.store.create_session()

            adapter.append_turn(sid, "user", "hi")
            adapter.append_event(sid, "brain.interpret", {"msg": "yo"})

            turns = adapter.store.list_turns(sid)
            events = adapter.store.list_events(sid)
            self.assertEqual(len(turns), 1)
            self.assertEqual(len(events), 2)
            self.assertEqual(
                [event.get("type") for event in events],
                ["turn.user", "brain.interpret"],
            )

            adapter.put_working_state(sid, state_inline={"status": "active"})
            ls = adapter.get_latest_working_state(sid)
            assert ls is not None
            self.assertEqual(ls["state_inline"], {"status": "active"})

            adapter.update_summary(
                sid,
                summary_short="short summary",
                summary_long="long summary",
            )
            summary = adapter.store.get_summary(sid)
            self.assertIn("short summary", summary)


class RealCtxAndLlmAdapterTests(unittest.TestCase):
    def test_decision_request_includes_pending_turn_context_guidance(self) -> None:
        from openminion.modules.brain.adapters.llm.request import _build_request

        request = _build_request(
            model="test",
            purpose="decide",
            context={
                "messages": [{"role": "user", "content": "what is your location?"}]
            },
            schema=DecisionAdapter,
            temperature=0.0,
        )

        system_text = "\n".join(
            str(message.content)
            for message in request.messages
            if str(message.role).lower() == "system"
        )
        self.assertIn("Decision.pending_turn_context", system_text)
        self.assertIn("active_work_summary", system_text)
        self.assertIn("detail each day", system_text)
        self.assertIn("break down each step", system_text)
        self.assertIn("latest price", system_text)
        self.assertIn("market cap", system_text)
        self.assertIn("who created it", system_text)
        self.assertNotIn("<pending_turn_context>", system_text)

    def test_pending_turn_context_guidance_is_decision_schema_only(self) -> None:
        from openminion.modules.brain.adapters.llm.request import _build_request

        plan_request = _build_request(
            model="test",
            purpose="plan",
            context={"messages": [{"role": "user", "content": "make a plan"}]},
            schema=Plan,
            temperature=0.0,
        )
        decide_plan_schema_request = _build_request(
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "make a plan"}]},
            schema=Plan,
            temperature=0.0,
        )

        plan_system_text = "\n".join(
            str(message.content)
            for message in plan_request.messages
            if str(message.role).lower() == "system"
        )
        decide_plan_schema_system_text = "\n".join(
            str(message.content)
            for message in decide_plan_schema_request.messages
            if str(message.role).lower() == "system"
        )
        self.assertNotIn("Decision.pending_turn_context", plan_system_text)
        self.assertNotIn(
            "Decision.pending_turn_context",
            decide_plan_schema_system_text,
        )

    def test_decision_request_includes_clarify_context_guidance(self) -> None:
        from openminion.modules.brain.adapters.llm.request import _build_request

        request = _build_request(
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "plan my trip"}]},
            schema=DecisionAdapter,
            temperature=0.0,
        )

        system_text = "\n".join(
            str(message.content)
            for message in request.messages
            if str(message.role).lower() == "system"
        )
        self.assertIn("respond_kind", system_text)
        self.assertIn("clarify_context", system_text)
        self.assertIn("clarify_question", system_text)
        self.assertIn("original_user_input", system_text)
        self.assertIn("Set question to the same user-facing", system_text)

    def test_exact_date_decision_guidance_asks_for_missing_user_date(self) -> None:
        from openminion.modules.brain.adapters.llm.request import _build_request

        request = _build_request(
            model="test",
            purpose="decide",
            context={
                "messages": [{"role": "user", "content": "plan my train trip"}],
                "hints": {
                    "freshness_obligations": {"require_exact_date": True},
                },
            },
            schema=DecisionAdapter,
            temperature=0.0,
        )

        system_text = "\n".join(
            str(message.content)
            for message in request.messages
            if str(message.role).lower() == "system"
        )
        self.assertIn("user-chosen date or time window", system_text)
        self.assertIn('respond_kind="clarify"', system_text)
        self.assertIn("Do not silently choose", system_text)

    def test_decision_request_includes_research_profile_guidance(self) -> None:
        from openminion.modules.brain.adapters.llm.request import _build_request

        request = _build_request(
            model="test",
            purpose="decide",
            context={
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "check latest iran news and do deep research with at least "
                            "two passes before proposing a stock basket"
                        ),
                    }
                ]
            },
            schema=DecisionAdapter,
            temperature=0.0,
        )

        system_text = "\n".join(
            str(message.content)
            for message in request.messages
            if str(message.role).lower() == "system"
        )
        self.assertIn('act_profile="research"', system_text)
        self.assertIn("deep research", system_text)
        self.assertIn("iterate twice", system_text)
        self.assertIn("multiple searches", system_text)
        self.assertIn("mixed workflow", system_text)
        self.assertIn("runnable code", system_text)
        self.assertIn("decompose control tool", system_text)
        self.assertIn("independent subtasks", system_text)
        self.assertIn('act_profile="general"', system_text)

    def test_clarify_context_guidance_is_decision_schema_only(self) -> None:
        from openminion.modules.brain.adapters.llm.request import _build_request

        plan_request = _build_request(
            model="test",
            purpose="plan",
            context={"messages": [{"role": "user", "content": "make a plan"}]},
            schema=Plan,
            temperature=0.0,
        )
        decide_plan_schema_request = _build_request(
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "make a plan"}]},
            schema=Plan,
            temperature=0.0,
        )

        plan_system_text = "\n".join(
            str(message.content)
            for message in plan_request.messages
            if str(message.role).lower() == "system"
        )
        decide_plan_schema_system_text = "\n".join(
            str(message.content)
            for message in decide_plan_schema_request.messages
            if str(message.role).lower() == "system"
        )
        self.assertNotIn("clarify_context.original_user_input", plan_system_text)
        self.assertNotIn(
            "clarify_context.original_user_input",
            decide_plan_schema_system_text,
        )
        self.assertNotIn('act_profile="research"', plan_system_text)
        self.assertNotIn('act_profile="research"', decide_plan_schema_system_text)

    def test_context_adapter(self) -> None:
        try:
            importlib.import_module("openminion.modules.context.schemas")
        except ImportError:
            self.skipTest("openminion_context not installed")

        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_pack = fake_context_pack({"pack_version": "123"})
        mock_svc = fake_context_service(pack=mock_pack)

        adapter = ContextCtlAdapter(mock_svc)
        res = adapter.build(session_id="s1", agent_id="a1", purpose="decide", budget={})
        self.assertEqual(res, {"pack_version": "123"})
        mock_svc.build_pack.assert_called_once()

    def test_context_adapter_maps_continuity_query(self) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_svc = fake_context_service(pack=fake_context_pack({"pack_version": "123"}))
        adapter = ContextCtlAdapter(mock_svc)

        adapter.build(
            session_id="s1",
            agent_id="a1",
            purpose="decide",
            budget={},
            hints={
                "user_input": "continue",
                "continuity_query": "deploy release alpha",
            },
        )

        request = mock_svc.build_pack.call_args.args[0]
        self.assertEqual(request.query, "continue")
        self.assertEqual(request.continuity_query, "deploy release alpha")

    def test_context_adapter_preserves_temporal_phase_facts(self) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_svc = fake_context_service(pack=fake_context_pack({"pack_version": "123"}))
        adapter = ContextCtlAdapter(mock_svc)

        adapter.build(
            session_id="s1",
            agent_id="a1",
            purpose="act",
            budget={},
            hints={
                "user_input": "Find lodging tomorrow.",
                "current_datetime": "2026-09-12T21:00:00-07:00",
                "freshness_contract": {"needs_exact_date": True},
                "freshness_obligations": {"require_exact_date": True},
            },
        )

        request = mock_svc.build_pack.call_args.args[0]
        self.assertEqual(
            request.phase_hints,
            {
                "current_datetime": "2026-09-12T21:00:00-07:00",
                "freshness_contract": {"needs_exact_date": True},
                "freshness_obligations": {"require_exact_date": True},
            },
        )

    def test_context_adapter_close_delegates_to_service(self) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_svc = fake_context_service(pack=fake_context_pack({"pack_version": "1"}))
        owned_clients = [MagicMock() for _ in range(4)]
        adapter = ContextCtlAdapter(
            mock_svc,
            owned_identity_client=owned_clients[0],
            owned_memory_client=owned_clients[1],
            owned_artifact_client=owned_clients[2],
            owned_skill_client=owned_clients[3],
        )

        adapter.close()
        adapter.close()

        mock_svc.close.assert_called_once_with()
        for client in owned_clients:
            client.close.assert_called_once_with()

    def test_context_bridge_close_uses_only_realized_resources(self) -> None:
        from openminion.modules.brain.adapters.context.bridges import (
            BridgeArtifactClient,
            BridgeIdentityClient,
            BridgeMemoryClient,
            BridgeSkillClient,
        )

        identity = BridgeIdentityClient(backing_store=object())
        identity._identity_ctl = MagicMock()
        identity._skill_client = MagicMock()
        identity_ctl = identity._identity_ctl
        nested_skill = identity._skill_client

        memory = BridgeMemoryClient(backing_store=object())
        memory._memory_ctl = MagicMock()
        memory_ctl = memory._memory_ctl

        artifact_ctl = MagicMock()
        artifact = BridgeArtifactClient(
            artifact_ctl=artifact_ctl,
            owns_artifactctl=True,
        )

        skill = BridgeSkillClient(backing_store=object())
        skill._skill_svc = MagicMock()
        skill_svc = skill._skill_svc

        for client in (identity, memory, artifact, skill):
            client.close()
            client.close()

        identity_ctl.close.assert_called_once_with()
        nested_skill.close.assert_called_once_with()
        memory_ctl.close.assert_called_once_with()
        artifact_ctl.close.assert_called_once_with()
        skill_svc.close.assert_called_once_with()

        unrealized = BridgeIdentityClient(backing_store=object())
        unrealized.close()
        self.assertIsNone(unrealized._identity_ctl)
        self.assertIsNone(unrealized._skill_client)

    def test_context_session_bridge_persists_canonical_events(self) -> None:
        from openminion.modules.brain.adapters.context.bridges import (
            BridgeSessionClient,
        )

        store = MagicMock()
        store.emit_canonical_event.return_value = "event-1"
        bridge = BridgeSessionClient(backing_store=store)

        event_id = bridge.emit_canonical_event(
            session_id="session-1",
            event_type="context.manifest.created",
            payload={"pack_version": "pack-1"},
            actor_id="agent-1",
        )

        self.assertEqual(event_id, "event-1")
        store.emit_canonical_event.assert_called_once_with(
            session_id="session-1",
            event_type="context.manifest.created",
            payload={"pack_version": "pack-1"},
            actor_type="system",
            actor_id="agent-1",
        )

    def test_context_adapter_derives_prompt_and_runtime_tools_from_single_bundle(
        self,
    ) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_pack = fake_context_pack({"pack_version": "123"})
        mock_svc = fake_context_service(pack=mock_pack)
        adapter = ContextCtlAdapter(mock_svc)

        raw_runtime = [
            {
                "name": "web.search",
                "description": "Search the web",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
            {
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            },
        ]
        result = adapter.build(
            session_id="s1",
            agent_id="a1",
            purpose="decide",
            budget={},
            hints={
                "user_input": "weather in san francisco",
                "prompt_tool_schemas_enabled": True,
                "runtime_tool_schemas": raw_runtime,
            },
        )
        self.assertIn("hints", result)
        self.assertEqual(
            sorted(
                item.get("name")
                for item in result["hints"].get("runtime_tool_schemas", [])
            ),
            ["weather", "web.search"],
        )
        self.assertGreaterEqual(len(result["hints"].get("tool_schemas", [])), 1)

        req = mock_svc.build_pack.call_args.args[0]
        self.assertEqual(
            sorted(item.get("name") for item in req.constraints.runtime_tool_schemas),
            ["weather", "web.search"],
        )
        self.assertGreaterEqual(len(req.constraints.tool_schemas), 1)

    def test_context_adapter_forces_prompt_schemas_for_decide_when_runtime_tools_exist(
        self,
    ) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_pack = fake_context_pack({"pack_version": "123"})
        mock_svc = fake_context_service(pack=mock_pack)
        adapter = ContextCtlAdapter(mock_svc)

        adapter.build(
            session_id="s1",
            agent_id="a1",
            purpose="decide",
            budget={},
            hints={
                "user_input": "weather in san francisco",
                "prompt_tool_schemas_enabled": False,
                "runtime_tool_schemas": [
                    {
                        "name": "weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    }
                ],
            },
        )
        req = mock_svc.build_pack.call_args.args[0]
        self.assertEqual(
            [item.get("name") for item in req.constraints.runtime_tool_schemas],
            ["weather"],
        )
        self.assertEqual(
            [item.get("name") for item in req.constraints.tool_schemas], ["weather"]
        )

    def test_context_adapter_respects_prompt_schema_flag_for_chat(self) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_pack = fake_context_pack({"pack_version": "123"})
        mock_svc = fake_context_service(pack=mock_pack)
        adapter = ContextCtlAdapter(mock_svc)

        adapter.build(
            session_id="s1",
            agent_id="a1",
            purpose="chat",
            budget={},
            hints={
                "user_input": "weather in san francisco",
                "prompt_tool_schemas_enabled": False,
                "runtime_tool_schemas": [
                    {
                        "name": "weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    }
                ],
            },
        )
        req = mock_svc.build_pack.call_args.args[0]
        self.assertEqual(
            [item.get("name") for item in req.constraints.runtime_tool_schemas],
            ["weather"],
        )
        self.assertEqual(req.constraints.tool_schemas, [])

    def test_context_adapter_applies_runtime_budget_cap(self) -> None:
        from openminion.modules.brain.adapters.context import ContextCtlAdapter

        mock_pack = fake_context_pack({"pack_version": "123"})
        mock_svc = fake_context_service(pack=mock_pack)
        adapter = ContextCtlAdapter(mock_svc, runtime_token_budget=1200)

        adapter.build(
            session_id="s1",
            agent_id="a1",
            purpose="decide",
            budget={"max_tokens": 3000},
            hints={"user_input": "hello"},
        )

        req = mock_svc.build_pack.call_args.args[0]
        self.assertEqual(req.budgets_override.total_max_tokens, 1200)


class AdapterInterfaceContractTests(unittest.TestCase):
    def test_local_adapters_satisfy_interface_contract(self) -> None:
        from openminion.modules.brain.adapters.a2a import LocalA2AAdapter
        from openminion.modules.brain.adapters.context import LocalContextAdapter
        from openminion.modules.brain.adapters.factory import create_safety_adapter
        from openminion.modules.brain.adapters.llm import LocalLLMAdapter
        from openminion.modules.brain.adapters.memory import LocalMemoryAdapter
        from openminion.modules.brain.adapters.policy import LocalPolicyAdapter
        from openminion.modules.brain.adapters.recursive import LocalRLMAdapter
        from openminion.modules.brain.adapters.retrieve import LocalRetrieveAdapter
        from openminion.modules.brain.adapters.session import LocalSessionStore
        from openminion.modules.brain.adapters.tool import LocalToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = LocalSessionStore(root / "sessions")
            context = LocalContextAdapter(session_store=session)
            llm = LocalLLMAdapter()
            tool = LocalToolAdapter()
            a2a = LocalA2AAdapter()
            memory = LocalMemoryAdapter(root / "memory")
            policy = LocalPolicyAdapter()
            rlm = LocalRLMAdapter()
            retrieve = LocalRetrieveAdapter()
            safety = create_safety_adapter(mode="local")

            self.assertEqual(session.contract_version, BRAIN_ADAPTER_INTERFACE_VERSION)
            self.assertEqual(context.contract_version, BRAIN_ADAPTER_INTERFACE_VERSION)
            self.assertEqual(llm.contract_version, BRAIN_ADAPTER_INTERFACE_VERSION)
            self.assertEqual(tool.contract_version, BRAIN_ADAPTER_INTERFACE_VERSION)

            ensure_adapter_compatibility(session, adapter_type="session")
            ensure_adapter_compatibility(context, adapter_type="context")
            ensure_adapter_compatibility(llm, adapter_type="llm")
            ensure_adapter_compatibility(tool, adapter_type="tool")
            ensure_adapter_compatibility(a2a, adapter_type="a2a")
            ensure_adapter_compatibility(memory, adapter_type="memory")
            ensure_adapter_compatibility(policy, adapter_type="policy")
            ensure_adapter_compatibility(safety, adapter_type="safety")
            ensure_adapter_compatibility(rlm, adapter_type="rlm")
            ensure_adapter_compatibility(retrieve, adapter_type="retrieve")

    def test_local_retrieve_adapter_logs_noop_methods(self) -> None:
        from openminion.modules.brain.adapters.retrieve import LocalRetrieveAdapter

        adapter = LocalRetrieveAdapter()
        with self.assertLogs(
            "openminion.modules.brain.adapters.retrieve.local", level="DEBUG"
        ) as captured:
            self.assertEqual(adapter.retrieve_with_context("q", {}, top_k=1), [])
            self.assertEqual(
                adapter.ingest_skill(
                    skill_id="skill",
                    version_hash="v1",
                    source_ref="ref",
                ),
                {},
            )

        logs = "\n".join(captured.output)
        self.assertIn("retrieve_with_context", logs)
        self.assertIn("ingest_skill", logs)

    def test_local_llm_skill_selection_requires_explicit_skill_id_mention(self) -> None:
        from openminion.modules.brain.adapters.llm import LocalLLMAdapter
        from openminion.modules.brain.bootstrap.skill.selection import (
            SkillSubsetSelection,
        )

        adapter = LocalLLMAdapter()
        catalog_message = (
            "- github.skill: GitHub workflow support\n"
            "- deploy.skill: Deployment workflow support\n"
        )

        no_match = adapter.call_structured(
            model="local",
            purpose="skill_select",
            context={
                "messages": [
                    {
                        "role": "system",
                        "content": catalog_message
                        + 'User message: "please help me debug pytest failures"',
                    }
                ]
            },
            schema=SkillSubsetSelection,
        )
        self.assertEqual(no_match.get("skill_ids"), [])

        explicit_match = adapter.call_structured(
            model="local",
            purpose="skill_select",
            context={
                "messages": [
                    {
                        "role": "system",
                        "content": catalog_message
                        + 'User message: "use github.skill for this task"',
                    }
                ]
            },
            schema=SkillSubsetSelection,
        )
        self.assertEqual(explicit_match.get("skill_ids"), ["github.skill"])

    def test_local_llm_single_weather_tool_uses_current_location_fallback(self) -> None:
        from openminion.modules.brain.adapters.llm import LocalLLMAdapter
        from openminion.modules.llm.schemas import LLMRequest, Message, ToolSpec

        adapter = LocalLLMAdapter()
        response = adapter.call(
            LLMRequest(
                messages=[Message(role="user", content="weather")],
                model="local",
                tools=[
                    ToolSpec(
                        name="weather", description="Get weather", input_schema={}
                    ),
                    ToolSpec(
                        name="clarify", description="Ask a question", input_schema={}
                    ),
                ],
                metadata={},
            )
        )

        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "weather")
        self.assertEqual(response.tool_calls[0].arguments, {})

    def test_interface_validator_rejects_incompatible_adapter(self) -> None:
        class _Broken:
            contract_version = "v1"

            def build(self):  # pragma: no cover - shape only
                return {}

        with self.assertRaises(TypeError):
            ensure_adapter_compatibility(_Broken(), adapter_type="context")

    def test_interface_validator_rejects_incompatible_safety_adapter(self) -> None:
        class _BrokenSafety:
            contract_version = "v1"

            def is_normal(self) -> bool:  # pragma: no cover - shape only
                return True

            def stop(
                self,
                *,
                session_id: str | None = None,
                reason: str = "",
            ) -> bool:  # pragma: no cover - shape only
                del session_id, reason
                return True

            def kill(
                self,
                *,
                session_id: str | None = None,
                reason: str = "",
            ) -> bool:  # pragma: no cover - shape only
                del session_id, reason
                return True

        with self.assertRaises(TypeError):
            ensure_adapter_compatibility(_BrokenSafety(), adapter_type="safety")

    def test_runner_contract_validator_accepts_state_machine_runner(self) -> None:
        profile = AgentProfile(
            agent_id="test-agent",
            role="general",
            llm_profiles=LLMProfiles(
                decide_model="test-decide",
                plan_model="test-plan",
                reflect_model="test-reflect",
                summarize_model="test-summarize",
            ),
            budgets=AgentBudgets(
                max_ticks_per_user_turn=10,
                max_tool_calls=10,
                max_a2a_calls=2,
                max_total_llm_tokens=5000,
                max_elapsed_ms=10000,
            ),
        )
        runner = BrainRunner(profile=profile, session_api=MagicMock())
        self.assertEqual(runner.contract_version, BRAIN_RUNNER_INTERFACE_VERSION)
        ensure_runner_compatibility(runner)

    def test_runner_contract_validator_rejects_broken_runner(self) -> None:
        class _BrokenRunner:
            contract_version = "v1"

            def run(
                self,
                *,
                session_id: str,
                user_input: str | None = None,
                trace_id: str | None = None,
            ):
                del session_id, user_input, trace_id
                return {}

        with self.assertRaises(TypeError):
            ensure_runner_compatibility(_BrokenRunner())

    def test_factory_context_adapter_contract_smoke(self) -> None:
        try:
            from openminion.modules.brain.adapters.factory import create_context_adapter
            from openminion.modules.context.service import ContextCtlService  # noqa: F401
        except ImportError:
            self.skipTest("factory adapter not importable")

        class _SessionStore:
            def get_slice(
                self, *, session_id: str, purpose: str, limits: dict[str, int]
            ):
                del purpose, limits
                return {
                    "session_id": session_id,
                    "slice_version": "slice:v1",
                    "summary": {"summary_short": "recent summary"},
                    "recent_turns": [
                        {"turn_id": "t-user", "role": "user", "text": "hello"},
                        {"turn_id": "t-assistant", "role": "assistant", "text": "hi"},
                    ],
                    "open_tasks": [],
                    "active_state": {},
                    "recent_tool_events": [],
                }

        adapter = create_context_adapter(mode="auto", session_store=_SessionStore())
        if isinstance(adapter, LocalContextAdapter):
            self.skipTest("openminion_context not available in this test environment")
        payload = adapter.build(
            session_id="s-ctx",
            agent_id="a-ctx",
            purpose="decide",
            budget={"max_tokens": 512},
            hints={"query": "hello"},
        )

        self.assertEqual(payload.get("session_id"), "s-ctx")
        self.assertIn("messages", payload)
        rendered = "\n".join(
            str(item.get("content", ""))
            for item in payload.get("messages", [])
            if isinstance(item, dict)
        )
        self.assertIn("agent_id=a-ctx", rendered)
        self.assertNotIn("identity_mode=brain-bridge-stub", rendered)

    def test_factory_context_adapter_identity_fallback_emits_debug_sentinel(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.factory import create_context_adapter
            from openminion.modules.context.service import ContextCtlService  # noqa: F401
        except ImportError:
            self.skipTest("factory adapter not importable")

        class _SessionStore:
            def get_slice(
                self, *, session_id: str, purpose: str, limits: dict[str, int]
            ):
                del purpose, limits
                return {
                    "session_id": session_id,
                    "slice_version": "slice:v1",
                    "summary": {"summary_short": "recent summary"},
                    "recent_turns": [],
                    "open_tasks": [],
                    "active_state": {},
                    "recent_tool_events": [],
                }

        with self.assertLogs(
            "openminion.modules.brain.adapters.context.bridges", level="DEBUG"
        ) as captured:
            adapter = create_context_adapter(
                mode="auto",
                session_store=_SessionStore(),
                identity_system_prompt="System instruction: fallback prompt",
            )
            if isinstance(adapter, LocalContextAdapter):
                self.skipTest(
                    "openminion_context not available in this test environment"
                )
            payload = adapter.build(
                session_id="s-ctx",
                agent_id="a-ctx",
                purpose="decide",
                budget={"max_tokens": 512},
                hints={"query": "hello"},
            )

        self.assertEqual(payload.get("profile_version"), "brain-bridge:fallback:v1")
        self.assertEqual(payload.get("render_version"), "brain-bridge:fallback:v1")
        fallback_records = [
            record
            for record in captured.records
            if "identity.bridge_fallback" in record.getMessage()
        ]
        self.assertTrue(fallback_records)
        # assertLogs(level="DEBUG") would also accept WARNING; pin the level so a
        # regression back to the noisy WARNING behaviour fails this test.
        self.assertTrue(
            all(
                "reason=profile_absent" in record.getMessage()
                and record.levelno == logging.DEBUG
                for record in fallback_records
            ),
            [(record.levelname, record.getMessage()) for record in fallback_records],
        )
        self.assertTrue(
            any(
                "sentinel=brain-bridge:fallback:v1" in entry
                for entry in captured.output
            )
        )

    def test_factory_context_adapter_cold_agent_uses_explicit_fallback(self) -> None:
        try:
            from openminion.modules.brain.adapters.factory import create_context_adapter
            from openminion.modules.context.service import ContextCtlService  # noqa: F401
        except ImportError:
            self.skipTest("factory adapter not importable")

        with tempfile.TemporaryDirectory() as tmp:
            openminion_dir = Path(tmp) / ".openminion"
            session_dir = openminion_dir / "session"
            session_dir.mkdir(parents=True)
            session_db = session_dir / "sessions.db"
            session_db.touch()

            class _SessionStore:
                sqlite_path = str(session_db)

                def get_slice(
                    self, *, session_id: str, purpose: str, limits: dict[str, int]
                ):
                    del purpose, limits
                    return {
                        "session_id": session_id,
                        "slice_version": "slice:v1",
                        "summary": {"summary_short": ""},
                        "recent_turns": [],
                        "open_tasks": [],
                        "active_state": {},
                        "recent_tool_events": [],
                    }

            adapter = create_context_adapter(
                mode="auto",
                session_store=_SessionStore(),
                identity_system_prompt="You are a cold agent with no prior profile.",
            )
            if isinstance(adapter, LocalContextAdapter):
                self.skipTest(
                    "openminion_context not available in this test environment"
                )

            with self.assertLogs(
                "openminion.modules.brain.adapters.context.bridges", level="DEBUG"
            ) as captured:
                payload = adapter.build(
                    session_id="s-cold",
                    agent_id="cold-agent-test",
                    purpose="decide",
                    budget={"max_tokens": 512},
                    hints={"query": "hello"},
                )

        self.assertEqual(payload.get("profile_version"), "brain-bridge:fallback:v1")
        self.assertEqual(payload.get("render_version"), "brain-bridge:fallback:v1")
        self.assertTrue(
            any(
                "reason=profile_absent" in record.getMessage()
                and record.levelno == logging.DEBUG
                for record in captured.records
            )
        )

    def test_identity_bridge_unavailable_still_warns(self) -> None:
        from openminion.modules.brain.adapters.context.bridges.identity import (
            BridgeIdentityClient,
        )

        client = BridgeIdentityClient(backing_store=object())
        with patch.object(
            BridgeIdentityClient, "_resolve_identityctl", return_value=None
        ):
            with self.assertLogs(
                "openminion.modules.brain.adapters.context.bridges", level="WARNING"
            ) as captured:
                client.render(agent_id="ops-agent", purpose="act", max_tokens=180)

        # The genuinely degraded condition keeps its WARNING level.
        self.assertTrue(
            any(
                "reason=identityctl_unavailable" in record.getMessage()
                and record.levelno == logging.WARNING
                for record in captured.records
            ),
            [record.levelname for record in captured.records],
        )

    def test_identity_bridge_does_not_mask_invalid_identity_config(self) -> None:
        from openminion.modules.brain.adapters.context.bridges.identity import (
            BridgeIdentityClient,
        )

        client = BridgeIdentityClient(backing_store=object())
        with (
            patch(
                "openminion.modules.identity.config.load_config",
                side_effect=ValueError("invalid identity config"),
            ),
            self.assertRaisesRegex(ValueError, "invalid identity config"),
        ):
            client.render(agent_id="ops-agent", purpose="act", max_tokens=180)

    def test_identity_bridge_opens_runtime_identity_db_path(self) -> None:
        from openminion.modules.brain.adapters.context.bridges.identity import (
            BridgeIdentityClient,
        )

        with tempfile.TemporaryDirectory() as tmp:
            identity_db = Path(tmp) / ".openminion" / "identity" / "identity.db"
            client = BridgeIdentityClient(
                backing_store=object(), identity_db_path=identity_db
            )
            with (
                patch("openminion.modules.identity.config.load_config") as load,
                self.assertLogs(
                    "openminion.modules.brain.adapters.context.bridges",
                    level="DEBUG",
                ) as captured,
            ):
                client.render(agent_id="ops-agent", purpose="act", max_tokens=180)
            self.assertTrue(
                any(
                    "reason=profile_absent" in record.getMessage()
                    and record.levelno == logging.DEBUG
                    for record in captured.records
                )
            )
            client.close()

            load.assert_not_called()
            self.assertTrue(identity_db.is_file())

    def test_factory_context_adapter_sanitizes_technical_error_turns(self) -> None:
        try:
            from openminion.modules.brain.adapters.factory import create_context_adapter
            from openminion.modules.context.service import ContextCtlService  # noqa: F401
        except ImportError:
            self.skipTest("factory adapter not importable")

        class _SessionStore:
            def get_slice(
                self, *, session_id: str, purpose: str, limits: dict[str, int]
            ):
                del purpose, limits
                return {
                    "session_id": session_id,
                    "slice_version": "slice:v1",
                    "summary": {
                        "summary_short": (
                            "assistant: [system: UNEXECUTABLE_TOOL_ENVELOPE]\n"
                            "The model generated a tool envelope that could not be executed.\n"
                            "Target: cli-mcp-server_run_command\n"
                            "Reason: tool_not_allowed\n"
                            "This response has been blocked to prevent raw markup leak."
                        ),
                        "is_error": True,
                    },
                    "recent_turns": [
                        {
                            "turn_id": "t-user",
                            "role": "user",
                            "text": "show me file on this dir",
                        },
                        {
                            "turn_id": "t-assistant-error",
                            "role": "assistant",
                            "text": "'no browser provider specified and no default configured'",
                            "is_error": True,
                        },
                        {
                            "turn_id": "t-assistant-ok",
                            "role": "assistant",
                            "text": "Sure, I can help with that.",
                        },
                    ],
                    "open_tasks": [],
                    "active_state": {},
                    "recent_tool_events": [],
                }

        adapter = create_context_adapter(mode="auto", session_store=_SessionStore())
        if isinstance(adapter, LocalContextAdapter):
            self.skipTest("openminion_context not available in this test environment")
        payload = adapter.build(
            session_id="s-ctx",
            agent_id="a-ctx",
            purpose="decide",
            budget={"max_tokens": 512},
            hints={"query": "show me file on this dir"},
        )

        rendered = "\n".join(
            str(item.get("content", ""))
            for item in payload.get("messages", [])
            if isinstance(item, dict)
        ).lower()
        self.assertNotIn("unexecutable_tool_envelope", rendered)
        self.assertNotIn(
            "no browser provider specified and no default configured", rendered
        )

    def test_llm_adapter(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.llm.errors import LLMCtlError
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
        except ImportError:
            self.skipTest("openminion.modules.llm not installed")

        from pydantic import BaseModel

        class DummySchema(BaseModel):
            x: int

        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_call = ToolCall(id="1", name="submit_output", arguments={"x": 42})
        mock_resp.tool_calls = [mock_call]
        mock_client = fake_llm_client(response=mock_resp)

        adapter = LlmctlAdapter(mock_client)

        res = adapter.call_structured(
            model="test", purpose="decide", context={}, schema=DummySchema
        )
        self.assertEqual(res.get("x"), 42)

        failing_resp = MagicMock()
        failing_resp.ok = False
        failing_resp.error = SimpleNamespace(
            code="RATE_LIMITED",
            message='openai rate limited: {"error":{"message":"insufficient balance (1008)","http_code":"429"}}',
            details={"status_code": 429, "response_text": "insufficient balance"},
        )
        mock_client.call.return_value = failing_resp

        with self.assertRaises(LLMCtlError) as ctx:
            adapter.call_structured(
                model="test", purpose="decide", context={}, schema=DummySchema
            )

        self.assertEqual(ctx.exception.code, "RATE_LIMITED")
        self.assertEqual(ctx.exception.details.get("status_code"), 429)

    def test_llm_adapter_without_runtime_provider_has_no_retry_cap(self) -> None:
        from openminion.modules.brain.adapters.llm import LlmctlAdapter

        adapter = LlmctlAdapter(SimpleNamespace())

        self.assertIsNone(adapter.get_provider_retry_max_attempts())

    def test_llm_adapter_decide_is_schema_only_and_submit_output_forced(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
        except ImportError:
            self.skipTest("openminion.modules.llm not installed")

        from pydantic import BaseModel

        class DummySchema(BaseModel):
            x: int

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.tool_calls = [
            ToolCall(id="1", name="submit_output", arguments={"x": 7})
        ]
        mock_client = fake_llm_client(response=mock_resp)
        adapter = LlmctlAdapter(mock_client)

        res = adapter.call_structured(
            model="test",
            purpose="decide",
            context={
                "hints": {
                    "user_input": "open browser and go to google",
                    "runtime_tool_schemas": [
                        {
                            "name": "browser",
                            "description": "Navigate pages",
                            "parameters": {"type": "object"},
                        },
                        {
                            "name": "weather",
                            "description": "Current weather",
                            "parameters": {"type": "object"},
                        },
                    ],
                }
            },
            schema=DummySchema,
        )

        self.assertEqual(res.get("x"), 7)
        sent_request = mock_client.call.call_args[0][0]
        self.assertEqual(
            sent_request.tool_choice,
            {"type": "function", "function": {"name": "submit_output"}},
        )
        sent_tool_names = [tool.name for tool in (sent_request.tools or [])]
        self.assertEqual(sent_tool_names, ["submit_output"])

    def test_llm_adapter_judge_is_schema_only_and_submit_output_forced(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.execution import ClosureJudgment
        except ImportError:
            self.skipTest("openminion modules not installed")

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.tool_calls = [
            ToolCall(
                id="judge-1",
                name="submit_output",
                arguments={
                    "satisfied": False,
                    "reason": "need follow-up",
                    "next_action": "replan",
                },
            )
        ]
        mock_client = fake_llm_client(response=mock_resp)
        adapter = LlmctlAdapter(mock_client)

        res = adapter.call_structured(
            model="test",
            purpose="judge",
            context={
                "hints": {
                    "runtime_tool_schemas": [
                        {
                            "name": "weather",
                            "description": "Current weather",
                            "parameters": {"type": "object"},
                        },
                        {
                            "name": "browser",
                            "description": "Navigate web pages",
                            "parameters": {"type": "object"},
                        },
                    ]
                }
            },
            schema=ClosureJudgment,
        )

        self.assertIsInstance(res, dict)
        self.assertEqual(res.get("next_action"), "replan")
        sent_request = mock_client.call.call_args[0][0]
        self.assertEqual(
            sent_request.tool_choice,
            {"type": "function", "function": {"name": "submit_output"}},
        )
        sent_tool_names = [tool.name for tool in (sent_request.tools or [])]
        self.assertEqual(sent_tool_names, ["submit_output"])

    def test_llm_adapter_plan_is_schema_only_and_submit_output_forced(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.tool_calls = [
            ToolCall(
                id="plan-1",
                name="submit_output",
                arguments={
                    "objective": "collect weather and summarize",
                    "steps": [
                        {
                            "kind": "tool",
                            "title": "search weather",
                            "tool_name": "weather",
                            "args": {"location": "Tokyo"},
                            "success_criteria": {"status": "success"},
                        }
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        mock_client = fake_llm_client(response=mock_resp)
        adapter = LlmctlAdapter(mock_client)

        res = adapter.call_structured(
            model="test",
            purpose="plan",
            context={
                "hints": {
                    "runtime_tool_schemas": [
                        {
                            "name": "weather",
                            "description": "Current weather",
                            "parameters": {"type": "object"},
                        },
                        {
                            "name": "browser",
                            "description": "Navigate web pages",
                            "parameters": {"type": "object"},
                        },
                    ]
                }
            },
            schema=Plan,
        )

        self.assertIsInstance(res, dict)
        self.assertEqual(res.get("objective"), "collect weather and summarize")
        sent_request = mock_client.call.call_args[0][0]
        self.assertEqual(
            sent_request.tool_choice,
            {"type": "function", "function": {"name": "submit_output"}},
        )
        sent_tool_names = [tool.name for tool in (sent_request.tools or [])]
        self.assertEqual(sent_tool_names, ["submit_output"])

    def test_llm_adapter_plan_rejects_native_tool_calls(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_resp = MagicMock()
        invalid_resp.ok = True
        invalid_resp.tool_calls = [
            ToolCall(
                id="tool-1",
                name="weather",
                arguments={"location": "Tokyo"},
            )
        ]
        mock_client = fake_llm_client(response=invalid_resp)
        adapter = LlmctlAdapter(mock_client)

        with self.assertRaisesRegex(RuntimeError, "structured output"):
            _ = call_structured_with_retry(
                adapter,
                model="test",
                purpose="plan",
                context={"messages": [{"role": "user", "content": "plan a trip"}]},
                schema=Plan,
            )

    def test_llm_adapter_validate_retries_plain_text_until_submit_output(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import FeasibilityReport
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_resp = MagicMock()
        invalid_resp.ok = True
        invalid_resp.tool_calls = []
        invalid_resp.output_text = "I'll check the weather in Tokyo for you."

        valid_resp = MagicMock()
        valid_resp.ok = True
        valid_resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "plan_viable": True,
                    "recommendation": "proceed_full",
                    "user_message": "",
                    "requires_user_choice": False,
                    "viable_intent_ids": ["intent_01_check_weather"],
                    "blocked_intent_ids": [],
                    "assessments": [
                        {
                            "intent_id": "intent_01_check_weather",
                            "status": "covered",
                            "reason": "",
                            "covering_tools": ["weather"],
                        }
                    ],
                },
            )
        ]
        valid_resp.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_resp, valid_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="validate",
            context={"messages": [{"role": "user", "content": "weather in tokyo"}]},
            schema=FeasibilityReport,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("recommendation"), "proceed_full")
        self.assertEqual(mock_client.call.call_count, 2)

    def test_llm_adapter_plan_retry_includes_viable_subset_guidance(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_resp = MagicMock()
        invalid_resp.ok = True
        invalid_resp.tool_calls = []
        invalid_resp.output_text = "I can do part of this request, but not all of it."

        valid_resp = MagicMock()
        valid_resp.ok = True
        valid_resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "objective": "weather",
                    "steps": [
                        {
                            "kind": "tool",
                            "title": "Weather",
                            "tool_name": "weather",
                            "args": {"location": "Tokyo"},
                            "success_criteria": {"status": "success"},
                        }
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        valid_resp.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_resp, valid_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="plan",
            context={
                "messages": [{"role": "user", "content": "weather and book a flight"}]
            },
            schema=Plan,
        )

        self.assertEqual(result.get("objective"), "weather")
        self.assertEqual(mock_client.call.call_count, 2)
        retry_req = mock_client.call.call_args_list[1].args[0]
        retry_message = _find_retry_message(retry_req.messages)
        self.assertEqual(retry_req.messages[0].role, "system")
        self.assertIn("viable subset", retry_message)
        self.assertIn(
            "do not explain capability gaps in prose",
            retry_message.lower(),
        )
        self.assertIn("objective, steps, stop_conditions", retry_message)

    def test_llm_adapter_plan_retry_rejects_unresolved_placeholder_steps(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_resp = MagicMock()
        invalid_resp.ok = True
        invalid_resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "objective": "Get latest news on Iran",
                    "steps": [
                        {
                            "kind": "tool",
                            "title": "Search latest Iran news",
                            "tool_name": "web.search",
                            "args": {"query": "latest news iran"},
                            "success_criteria": {"status": "success"},
                        },
                        {
                            "kind": "tool",
                            "title": "Review result",
                            "tool_name": "web.fetch",
                            "args": {"url": "<UNKNOWN>"},
                            "success_criteria": {"status": "success"},
                        },
                        {
                            "kind": "finish",
                            "title": "Deliver summary",
                            "final_message": (
                                "Based on the web searches, the latest news on Iran "
                                "includes [SUMMARY]."
                            ),
                        },
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        invalid_resp.output_text = ""

        valid_resp = MagicMock()
        valid_resp.ok = True
        valid_resp.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={
                    "objective": "Get latest news on Iran",
                    "steps": [
                        {
                            "kind": "tool",
                            "title": "Search latest Iran news",
                            "tool_name": "web.search",
                            "args": {"query": "latest news iran"},
                            "success_criteria": {"status": "success"},
                        }
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        valid_resp.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_resp, valid_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="plan",
            context={"messages": [{"role": "user", "content": "latest news on iran"}]},
            schema=Plan,
        )

        self.assertEqual(result.get("objective"), "Get latest news on Iran")
        self.assertEqual(mock_client.call.call_count, 2)
        retry_req = mock_client.call.call_args_list[1].args[0]
        retry_message = _find_retry_message(retry_req.messages)
        self.assertIn("Do not emit unresolved placeholders", retry_message)
        self.assertIn("[SUMMARY]", retry_message)
        self.assertIn("<UNKNOWN>", retry_message)

    def test_llm_adapter_plan_accepts_json_output_text_when_schema_valid(self) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        resp = MagicMock()
        resp.ok = True
        resp.tool_calls = []
        resp.output_text = (
            '{"objective":"weather","steps":[{"kind":"tool","title":"Weather",'
            '"tool_name":"weather","args":{"location":"Tokyo"},'
            '"success_criteria":{"status":"success"}}],'
            '"stop_conditions":["done"],"assumptions":[],"risk_summary":"low",'
            '"success_criteria":{"status":"success"}}'
        )
        mock_client = fake_llm_client(response=resp)
        adapter = LlmctlAdapter(mock_client)

        result = adapter.call_structured(
            model="test",
            purpose="plan",
            context={"messages": [{"role": "user", "content": "weather"}]},
            schema=Plan,
        )

        self.assertEqual(result.get("objective"), "weather")
        self.assertEqual(mock_client.call.call_count, 1)

    def test_llm_adapter_plan_normalizes_nested_wrapper_and_drifted_step_shapes(
        self,
    ) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        resp = MagicMock()
        resp.ok = True
        resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "plan": {
                        "objective": "Find the latest news on Iran",
                        "steps": json.dumps(
                            [
                                {
                                    "kind": "web.search",
                                    "title": "Search latest Iran news",
                                    "inputs": {"query": "latest news on iran"},
                                },
                                {
                                    "kind": "FinishCommand",
                                    "title": "Close",
                                    "final_message": "Search completed successfully.",
                                },
                            ]
                        ),
                        "stop_conditions": ["done"],
                        "assumptions": [],
                        "risk_summary": "low",
                        "success_criteria": {"status": "success"},
                    }
                },
            )
        ]
        resp.output_text = ""
        mock_client = fake_llm_client(response=resp)
        adapter = LlmctlAdapter(mock_client)

        with self.assertLogs(
            "openminion.modules.brain.adapters.llm.normalize",
            level="WARNING",
        ) as logs:
            result = adapter.call_structured(
                model="test",
                purpose="plan",
                context={"messages": [{"role": "user", "content": "latest news"}]},
                schema=Plan,
            )

        self.assertEqual(result.get("objective"), "Find the latest news on Iran")
        steps = result.get("steps")
        self.assertIsInstance(steps, list)
        assert isinstance(steps, list)
        self.assertEqual(steps[0].get("kind"), "tool")
        self.assertEqual(steps[0].get("tool_name"), "web.search")
        self.assertEqual(steps[0].get("args", {}).get("query"), "latest news on iran")
        self.assertEqual(steps[1].get("kind"), "finish")
        joined_logs = "\n".join(logs.output)
        self.assertIn("plan_unwrapped", joined_logs)
        self.assertIn("steps.parsed_json_string", joined_logs)
        self.assertIn("steps[0].tool_name", joined_logs)

    def test_llm_adapter_plan_normalizes_params_alias_to_args(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        resp = MagicMock()
        resp.ok = True
        resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "objective": "Find the latest news on Iran",
                    "steps": [
                        {
                            "kind": "tool",
                            "tool_name": "web.search",
                            "title": "Search latest Iran news",
                            "params": {"query": "latest news on iran"},
                        },
                        {
                            "kind": "finish",
                            "title": "Close",
                            "final_message": "Search completed successfully.",
                        },
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        resp.output_text = ""
        mock_client = fake_llm_client(response=resp)
        adapter = LlmctlAdapter(mock_client)

        with self.assertLogs(
            "openminion.modules.brain.adapters.llm.normalize",
            level="WARNING",
        ) as logs:
            result = adapter.call_structured(
                model="test",
                purpose="plan",
                context={"messages": [{"role": "user", "content": "latest news"}]},
                schema=Plan,
            )

        steps = result.get("steps")
        self.assertIsInstance(steps, list)
        assert isinstance(steps, list)
        self.assertEqual(steps[0].get("kind"), "tool")
        self.assertEqual(steps[0].get("tool_name"), "web.search")
        self.assertEqual(steps[0].get("args", {}).get("query"), "latest news on iran")
        self.assertNotIn("params", steps[0])
        joined_logs = "\n".join(logs.output)
        self.assertIn("structured.submit_output_normalized", joined_logs)
        self.assertIn("steps[0].args", joined_logs)

    def test_llm_adapter_plan_replaces_empty_args_with_parameters_payload(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        resp = MagicMock()
        resp.ok = True
        resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "objective": "Check the time and latest news",
                    "steps": [
                        {
                            "kind": "functions.time",
                            "title": "Check UTC time",
                            "args": {},
                            "parameters": {"utc_offset": "+00:00"},
                        },
                        {
                            "kind": "tool",
                            "tool_name": "functions.web.search",
                            "title": "Search current OpenAI news",
                            "args": {},
                            "parameters": {"query": "latest OpenAI news"},
                        },
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        resp.output_text = ""
        mock_client = fake_llm_client(response=resp)
        adapter = LlmctlAdapter(mock_client)

        with self.assertLogs(
            "openminion.modules.brain.adapters.llm.normalize",
            level="WARNING",
        ) as logs:
            result = adapter.call_structured(
                model="openai/gpt-4o-mini",
                purpose="plan",
                context={
                    "messages": [
                        {"role": "user", "content": "time and latest OpenAI news"}
                    ]
                },
                schema=Plan,
            )

        steps = result.get("steps")
        self.assertIsInstance(steps, list)
        assert isinstance(steps, list)
        self.assertEqual(steps[0].get("kind"), "tool")
        self.assertEqual(steps[0].get("tool_name"), "functions.time")
        self.assertEqual(steps[0].get("args", {}).get("utc_offset"), "+00:00")
        self.assertNotIn("parameters", steps[0])
        self.assertEqual(steps[1].get("tool_name"), "functions.web.search")
        self.assertEqual(
            steps[1].get("args", {}).get("query"),
            "latest OpenAI news",
        )
        self.assertNotIn("parameters", steps[1])
        joined_logs = "\n".join(logs.output)
        self.assertIn("steps[0].parameters_replaced_empty_args", joined_logs)
        self.assertIn("steps[1].parameters_replaced_empty_args", joined_logs)
        self.assertNotIn("steps[0].parameters_conflict", joined_logs)
        self.assertNotIn("steps[1].parameters_conflict", joined_logs)

    def test_llm_adapter_plan_rejects_string_steps_without_explicit_llm_structure(
        self,
    ) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import Plan
        except ImportError:
            self.skipTest("openminion modules not installed")

        resp = MagicMock()
        resp.ok = True
        resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "objective": "Check the latest news on Iran",
                    "steps": [
                        "call tool:web.search, query: latest news on iran",
                        {
                            "kind": "finish",
                            "title": "Close",
                            "final_message": "Done.",
                        },
                    ],
                    "stop_conditions": ["done"],
                    "assumptions": [],
                    "risk_summary": "low",
                    "success_criteria": {"status": "success"},
                },
            )
        ]
        resp.output_text = ""
        mock_client = fake_llm_client(response=resp)
        adapter = LlmctlAdapter(mock_client)

        result = adapter.call_structured(
            model="google/gemini-2.5-flash-lite",
            purpose="plan",
            context={
                "messages": [{"role": "user", "content": "check latest Iran news"}]
            },
            schema=Plan,
        )

        self.assertTrue(result.get("_structured_retryable"))
        self.assertEqual(
            result.get("_structured_failure_kind"), "invalid_structured_output"
        )

    def test_llm_adapter_decide_fails_closed_on_native_tool_calls(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
        except ImportError:
            self.skipTest("openminion modules not installed")

        first_resp = MagicMock()
        first_resp.ok = True
        first_resp.tool_calls = [
            ToolCall(
                id="tool-1",
                name="weather.openmeteo.current",
                arguments={"location": "Tokyo"},
            )
        ]
        first_resp.output_text = ""

        second_resp = MagicMock()
        second_resp.ok = True
        second_resp.tool_calls = [
            ToolCall(
                id="tool-2",
                name="web.search",
                arguments={"query": "tokyo weather"},
            )
        ]
        second_resp.output_text = ""

        third_resp = MagicMock()
        third_resp.ok = True
        third_resp.tool_calls = [
            ToolCall(
                id="tool-3",
                name="location.get",
                arguments={},
            )
        ]
        third_resp.output_text = ""

        mock_client = fake_llm_client(responses=[first_resp, second_resp, third_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "what's weather?"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("reason_code"), "invalid_decide_tool_call")
        self.assertIn("internal decision error", str(result.get("answer", "")).lower())
        self.assertEqual(mock_client.call.call_count, 3)

    def test_llm_adapter_decide_retry_accepts_submit_output(self) -> None:
        try:
            from openminion.modules.llm.schemas import ToolCall
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_resp = MagicMock()
        invalid_resp.ok = True
        invalid_resp.tool_calls = [
            ToolCall(
                id="tool-1",
                name="weather.openmeteo.current",
                arguments={"location": "Tokyo"},
            )
        ]
        invalid_resp.output_text = ""

        valid_resp = MagicMock()
        valid_resp.ok = True
        valid_resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 0.8,
                    "reason_code": "needs_clarification",
                    "respond_kind": "clarify",
                    "question": "Which city?",
                },
            )
        ]
        valid_resp.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_resp, valid_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "weather"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("respond_kind"), "clarify")
        self.assertEqual(result.get("reason_code"), "needs_clarification")
        self.assertEqual(mock_client.call.call_count, 2)

    def test_llm_adapter_decide_progressive_retry_preserves_empty_answer_when_respond_answer_is_missing(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        response = MagicMock()
        response.ok = True
        response.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 1.0,
                    "reason_code": "greeting",
                    "respond_kind": "answer",
                    "sub_intents": ["greet_user"],
                    "rationale": "",
                    "answer": None,
                },
            )
        ]
        response.output_text = "<think>Simple greeting.</think>\n\n"
        mock_client = fake_llm_client(response=response)
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="MiniMax-M2.7",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "hi"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("reason_code"), "greeting")
        self.assertEqual(result.get("respond_kind"), "answer")
        self.assertEqual(result.get("answer"), "")
        self.assertEqual(mock_client.call.call_count, 2)

    def test_llm_adapter_decide_does_not_recover_answer_from_visible_output_text(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        response = MagicMock()
        response.ok = True
        response.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 1.0,
                    "reason_code": "greeting",
                    "respond_kind": "answer",
                    "sub_intents": ["greet_user"],
                    "rationale": "",
                    "answer": None,
                },
            )
        ]
        response.output_text = "<think>Simple greeting.</think>\n\nHello there!"
        mock_client = fake_llm_client(response=response)
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="MiniMax-M2.7",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "hi"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("reason_code"), "greeting")
        self.assertEqual(result.get("respond_kind"), "answer")
        self.assertEqual(result.get("answer"), "")
        self.assertEqual(mock_client.call.call_count, 2)

    def test_llm_adapter_decide_retry_recovers_from_invalid_submit_output_shape(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_resp = MagicMock()
        invalid_resp.ok = True
        invalid_resp.tool_calls = [
            ToolCall(
                id="submit-1", name="submit_output", arguments={"message": "Hi there!"}
            )
        ]
        invalid_resp.output_text = ""

        valid_resp = MagicMock()
        valid_resp.ok = True
        valid_resp.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 0.95,
                    "reason_code": "greeting",
                    "respond_kind": "answer",
                    "sub_intents": [],
                    "rationale": "",
                    "answer": "Hi there!",
                },
            )
        ]
        valid_resp.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_resp, valid_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "hi"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("reason_code"), "greeting")
        self.assertEqual(mock_client.call.call_count, 2)

    def test_llm_adapter_decide_normalizes_legacy_decompose_subtask_wrappers(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        response = MagicMock()
        response.ok = True
        response.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "plan",
                    "confidence": 0.92,
                    "reason_code": "compound_trip_plan",
                    "plan_strategy": "decomposed",
                    "subtasks": [
                        {
                            "intent_id": "research",
                            "description": "Research current travel requirements",
                            "kind": "research",
                        },
                        {
                            "id": "1",
                            "goal": "Plan Tokyo days",
                            "subtasks": [{"id": "1.1", "goal": "Nested detail"}],
                        },
                    ],
                },
            )
        ]
        response.output_text = ""
        mock_client = fake_llm_client(response=response)
        adapter = LlmctlAdapter(mock_client)

        result = adapter.call_structured(
            model="MiniMax-M2.7",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "plan japan trip"}]},
            schema=DecisionAdapter,
        )

        self.assertEqual(result.get("route"), "act")
        self.assertEqual(result.get("act_profile"), "orchestrate")
        subtasks = result.get("subtasks")
        assert isinstance(subtasks, list)
        self.assertEqual(subtasks[0].get("subtask_id"), "research")
        self.assertEqual(
            subtasks[0].get("goal"), "Research current travel requirements"
        )
        self.assertNotIn("description", subtasks[0])
        self.assertNotIn("kind", subtasks[0])
        self.assertNotIn("intent_id", subtasks[0])
        self.assertEqual(subtasks[1].get("subtask_id"), "1")
        self.assertEqual(subtasks[1].get("goal"), "Plan Tokyo days")
        self.assertNotIn("id", subtasks[0])
        self.assertNotIn("subtasks", subtasks[1])

    def test_llm_adapter_decide_accepts_minimal_act_payload_without_retry(self) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_structured = MagicMock()
        invalid_structured.ok = True
        invalid_structured.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "act",
                    "confidence": 1.0,
                    "reason_code": "simple_weather_query",
                },
            )
        ]
        invalid_structured.output_text = ""

        valid_act = MagicMock()
        valid_act.ok = True
        valid_act.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={
                    "mode": "act",
                    "confidence": 0.9,
                    "reason_code": "simple_weather_query",
                    "act_profile": "general",
                    "execution_target": {"kind": "local"},
                    "sub_intents": ["check_weather"],
                    "rationale": "Use the shared act loop.",
                },
            )
        ]
        valid_act.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_structured, valid_act])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={
                "messages": [{"role": "user", "content": "what's weather at sf?"}],
                "hints": {"tool_aware": True},
            },
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "act")
        self.assertEqual(mock_client.call.call_count, 1)
        self.assertIsNone(result.get("execution_target"))

    def test_llm_adapter_decide_accepts_missing_execution_target_without_retry(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_structured = MagicMock()
        invalid_structured.ok = True
        invalid_structured.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "act",
                    "confidence": 1.0,
                    "reason_code": "simple_weather_query",
                    "act_profile": "general",
                    "rationale": "Missing execution target should trigger retry.",
                },
            )
        ]
        invalid_structured.output_text = ""

        valid_act = MagicMock()
        valid_act.ok = True
        valid_act.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={
                    "mode": "act",
                    "confidence": 0.9,
                    "reason_code": "simple_weather_query",
                    "act_profile": "general",
                    "execution_target": {"kind": "local"},
                    "sub_intents": ["check_weather"],
                    "rationale": "Use the shared act loop.",
                },
            )
        ]
        valid_act.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_structured, valid_act])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={
                "messages": [
                    {"role": "user", "content": "what's weather at san francisco?"}
                ],
                "hints": {"tool_aware": True},
            },
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "act")
        self.assertEqual(mock_client.call.call_count, 1)
        self.assertIsNone(result.get("execution_target"))

    def test_llm_adapter_decide_semantic_tool_denial_no_longer_retries(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        semantic_respond = MagicMock()
        semantic_respond.ok = True
        semantic_respond.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 1.0,
                    "reason_code": "simple_factual_question",
                    "respond_kind": "answer",
                    "sub_intents": ["check_weather"],
                    "rationale": "",
                    "answer": (
                        "No action taken. Request interpreted as conversational input: "
                        "what's weather at sf?"
                    ),
                },
            )
        ]
        semantic_respond.output_text = ""

        mock_client = fake_llm_client(response=semantic_respond)
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={
                "messages": [{"role": "user", "content": "what's weather at sf?"}],
                "hints": {"tool_aware": True},
            },
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(mock_client.call.call_count, 1)

    def test_llm_adapter_decide_tool_denial_without_tool_aware_does_not_retry(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        direct_respond = MagicMock()
        direct_respond.ok = True
        direct_respond.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 1.0,
                    "reason_code": "simple_factual_question",
                    "respond_kind": "answer",
                    "sub_intents": [],
                    "rationale": "",
                    "answer": "I don't have access to real-time weather data.",
                },
            )
        ]
        direct_respond.output_text = ""

        mock_client = fake_llm_client(response=direct_respond)
        adapter = LlmctlAdapter(mock_client)

        result = adapter.call_structured(
            model="test",
            purpose="decide",
            context={
                "messages": [{"role": "user", "content": "what's weather at sf?"}]
            },
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(mock_client.call.call_count, 1)

    def test_llm_adapter_decide_retry_prompt_uses_existing_results_on_replan(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_structured = MagicMock()
        invalid_structured.ok = True
        invalid_structured.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={
                    "mode": "act",
                    "confidence": 1.0,
                    "reason_code": "simple_weather_query",
                },
            )
        ]
        invalid_structured.output_text = ""

        valid_respond = MagicMock()
        valid_respond.ok = True
        valid_respond.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 0.9,
                    "reason_code": "existing_result_sufficient",
                    "respond_kind": "answer",
                    "sub_intents": ["check_weather"],
                    "rationale": "",
                    "answer": "San Diego is 16C and cloudy.",
                },
            )
        ]
        valid_respond.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_structured, valid_respond])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={
                "messages": [{"role": "user", "content": "what's weather at sf?"}],
                "hints": {"tool_aware": True, "has_prior_results": True},
            },
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "act")
        self.assertEqual(mock_client.call.call_count, 1)

    def test_llm_adapter_retry_inserts_system_prompt_before_first_user_message(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        invalid_structured = MagicMock()
        invalid_structured.ok = True
        invalid_structured.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={"mode": "act", "confidence": 1.0},
            )
        ]
        invalid_structured.output_text = ""

        valid_response = MagicMock()
        valid_response.ok = True
        valid_response.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={
                    "mode": "respond",
                    "confidence": 0.8,
                    "reason_code": "fallback_answer",
                    "respond_kind": "answer",
                    "answer": "hello",
                },
            )
        ]
        valid_response.output_text = ""

        mock_client = fake_llm_client(responses=[invalid_structured, valid_response])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={
                "messages": [
                    {"role": "system", "content": "System contract."},
                    {"role": "user", "content": "hello"},
                ]
            },
            schema=DecisionAdapter,
        )

        self.assertEqual(result.get("route"), "act")
        self.assertEqual(mock_client.call.call_count, 1)

    def test_llm_adapter_decide_plain_text_retry_fails_closed(self) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
        except ImportError:
            self.skipTest("openminion modules not installed")

        first_resp = MagicMock()
        first_resp.ok = True
        first_resp.tool_calls = []
        first_resp.output_text = "hello"

        second_resp = MagicMock()
        second_resp.ok = True
        second_resp.tool_calls = []
        second_resp.output_text = "hello again"

        third_resp = MagicMock()
        third_resp.ok = True
        third_resp.tool_calls = []
        third_resp.output_text = "still wrong"

        mock_client = fake_llm_client(responses=[first_resp, second_resp, third_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "hi"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("reason_code"), "invalid_decide_structured_output")
        self.assertIn("internal decision error", str(result.get("answer", "")).lower())
        self.assertEqual(mock_client.call.call_count, 3)

    def test_llm_adapter_decide_invalid_submit_output_args_fail_closed(self) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.retry import call_structured_with_retry
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.modules.llm.schemas import ToolCall
        except ImportError:
            self.skipTest("openminion modules not installed")

        first_resp = MagicMock()
        first_resp.ok = True
        first_resp.tool_calls = [
            ToolCall(
                id="submit-1",
                name="submit_output",
                arguments={"title": "Greeting response", "kind": "finish"},
            )
        ]
        first_resp.output_text = ""

        second_resp = MagicMock()
        second_resp.ok = True
        second_resp.tool_calls = [
            ToolCall(
                id="submit-2",
                name="submit_output",
                arguments={"command_id": "bad-shape", "kind": "decision"},
            )
        ]
        second_resp.output_text = ""

        third_resp = MagicMock()
        third_resp.ok = True
        third_resp.tool_calls = [
            ToolCall(
                id="submit-3",
                name="submit_output",
                arguments={"question": "still wrong"},
            )
        ]
        third_resp.output_text = ""

        mock_client = fake_llm_client(responses=[first_resp, second_resp, third_resp])
        adapter = LlmctlAdapter(mock_client)

        result = call_structured_with_retry(
            adapter,
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "hi"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("reason_code"), "invalid_decide_tool_call")
        self.assertIn("internal decision error", str(result.get("answer", "")).lower())
        self.assertEqual(mock_client.call.call_count, 3)

    def test_llm_adapter_decide_tool_choice_survives_through_wrapper(self) -> None:
        try:
            from openminion.modules.brain.adapters.llm import LlmctlAdapter
            from openminion.modules.brain.schemas import DecisionAdapter
            from openminion.services.brain.client import OpenMinionLLMClient
        except ImportError:
            self.skipTest("openminion modules not installed")

        class _Provider:
            name = "test-provider"

            def __init__(self) -> None:
                self.last_request = None

            async def generate(self, req):
                self.last_request = req
                return {
                    "text": "",
                    "model": "test-model",
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                    "tool_calls": [
                        {
                            "id": "submit-1",
                            "name": "submit_output",
                            "arguments": {
                                "mode": "respond",
                                "confidence": 0.8,
                                "reason_code": "clarify",
                                "respond_kind": "clarify",
                                "question": "Which one?",
                            },
                        }
                    ],
                    "finish_reason": "tool_calls",
                }

        provider = _Provider()
        wrapper = OpenMinionLLMClient(provider)
        adapter = LlmctlAdapter(wrapper)

        result = adapter.call_structured(
            model="test",
            purpose="decide",
            context={"messages": [{"role": "user", "content": "hi"}]},
            schema=DecisionAdapter,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("route"), "respond")
        self.assertEqual(result.get("respond_kind"), "clarify")
        self.assertIsNotNone(provider.last_request)
        assert provider.last_request is not None
        self.assertEqual(
            provider.last_request.tool_choice,
            {"type": "function", "function": {"name": "submit_output"}},
        )


class RealToolAndArtifactAdapterTests(unittest.TestCase):
    def test_agent_profile_extends_command_policy_without_changing_defaults(
        self,
    ) -> None:
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            default_adapter = ToolAdapter(workspace_root=Path(tmp))
            enabled_adapter = ToolAdapter(
                workspace_root=Path(tmp),
                agent_profile=SimpleNamespace(
                    command_policy={
                        "allow": ["docker", "open"],
                        "allow_host": True,
                    },
                ),
            )

        self.assertNotIn("docker", default_adapter.policy.raw["commands"]["allow"])
        self.assertFalse(default_adapter.policy.exec_host_enabled())
        self.assertIn("docker", enabled_adapter.policy.raw["commands"]["allow"])
        self.assertIn("docker", enabled_adapter.policy.exec_allowlist())
        self.assertIn("open", enabled_adapter.policy.raw["commands"]["allow"])
        self.assertIn("open", enabled_adapter.policy.exec_allowlist())
        self.assertEqual(
            enabled_adapter.policy.ensure_command_allowed(
                ["docker", "desktop", "start"]
            ),
            "docker",
        )
        self.assertEqual(
            enabled_adapter.policy.ensure_command_allowed(["open", "-a", "Docker"]),
            "open",
        )
        self.assertTrue(enabled_adapter.policy.exec_host_enabled())

    def test_os_adapter_rejects_incompatible_policy_objects(self) -> None:
        try:
            from openminion.modules.brain.adapters.tool import ToolAdapter
        except ImportError:
            self.skipTest("openminion_tool not installed")

        class _IncompatiblePolicy:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                ToolAdapter(workspace_root=Path(tmp), policy=_IncompatiblePolicy())
            self.assertIn("policy_mismatch", str(ctx.exception))

    def test_os_adapter_executes_openminion_runtime_registry_tools(self) -> None:
        try:
            from openminion.modules.tool.base import Tool, ToolExecutionResult
            from openminion.modules.brain.adapters.tool import ToolAdapter
        except ImportError:
            self.skipTest("openminion runtime tools not installed")

        class _FakeTool(Tool):
            name = "fake_tool"
            description = "fake tool for adapter compatibility"
            parameters = {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }

            def execute(self, arguments, context):
                del arguments, context
                return ToolExecutionResult(
                    tool_name=self.name,
                    ok=True,
                    content="ok-from-runtime-tool",
                    verified=True,
                    data={"result": "ok"},
                )

        class _RuntimeRegistry:
            def __init__(self) -> None:
                self._tools = {"fake_tool": _FakeTool()}

        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "openminion.modules.tool.build_default_tool_registry",
                return_value=_RuntimeRegistry(),
            ),
        ):
            adapter = ToolAdapter(workspace_root=Path(tmp))
            res = adapter.execute(
                command={"tool_name": "fake_tool", "args": {}},
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["summary"], "ok-from-runtime-tool")
        self.assertEqual(res["outputs"]["result"], "ok")

    def test_runtime_tool_starts_sidecar_after_operator_approval(self) -> None:
        from openminion.modules.brain.adapters.tool import ToolAdapter
        from openminion.modules.tool.base import Tool, ToolExecutionResult

        calls: list[dict[str, str]] = []
        approvals: list[tuple[str, dict[str, object]]] = []

        class _SidecarTool(Tool):
            name = "browser"
            description = "browser"
            sidecar = "pinchtab"

            def execute(self, arguments, context):
                del arguments, context
                return ToolExecutionResult(
                    tool_name=self.name,
                    ok=True,
                    content="browser ready",
                    verified=True,
                )

        class _RuntimeRegistry:
            def __init__(self) -> None:
                self._tools = {"browser": _SidecarTool()}

            def ensure_sidecar_autostart(self, **kwargs):
                runtime_env = dict(kwargs.get("runtime_env") or {})
                calls.append(runtime_env)
                return {"enabled": runtime_env.get("PINCHTAB_AUTOSTART") == "1"}

        runtime_config = SimpleNamespace(
            env={"OPENMINION_PINCHTAB_ALLOW_EXTERNAL": "1"},
            tools=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                runtime_config=runtime_config,
                runtime_registry=_RuntimeRegistry(),
            )
            adapter.set_approval_callback(
                lambda tool_name, _args, _approval_id, policy_facts: (
                    approvals.append((tool_name, policy_facts)) or True
                )
            )
            res = adapter.execute(
                command={"tool_name": "browser", "args": {"op": "tab.list"}},
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(res["status"], "success")
        self.assertEqual(
            approvals,
            [
                (
                    "sidecar.pinchtab.autostart",
                    {
                        "canonical_tool": "sidecar.pinchtab.autostart",
                        "reason_code": "sidecar_autostart_required",
                    },
                )
            ],
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["OPENMINION_PINCHTAB_ALLOW_EXTERNAL"], "1")
        self.assertEqual(calls[1]["PINCHTAB_AUTOSTART"], "1")

    def test_runtime_tool_replay_receives_operator_confirmation(self) -> None:
        from openminion.modules.brain.adapters.tool import ToolAdapter
        from openminion.modules.tool.base import Tool, ToolExecutionResult

        confirmations: list[bool] = []
        executed_args: list[dict[str, object]] = []
        approval_args: list[dict[str, object]] = []

        class _ConfirmingTool(Tool):
            name = "browser"
            description = "browser"

            def execute(self, arguments, context):
                executed_args.append(dict(arguments))
                confirmations.append(context.confirm)
                if not context.confirm:
                    return ToolExecutionResult(
                        tool_name=self.name,
                        ok=False,
                        content="",
                        error="approval required",
                        data={
                            "error_code": "CONFIRM_REQUIRED",
                            "details": {
                                "approval_id": "browser-upload",
                                "preview": {
                                    "op": "tab.upload",
                                    "tab_id": "tab-7",
                                    "origin": "https://example.com",
                                    "files": ["final.pdf"],
                                },
                                "replay_args": {
                                    "op": "tab.upload",
                                    "approved_origin": "https://example.com",
                                },
                            },
                        },
                    )
                return ToolExecutionResult(
                    tool_name=self.name,
                    ok=True,
                    content="upload complete",
                    verified=True,
                )

        class _RuntimeRegistry:
            def __init__(self) -> None:
                self._tools = {"browser": _ConfirmingTool()}

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                runtime_registry=_RuntimeRegistry(),
            )
            adapter.set_approval_callback(
                lambda _tool, args, *_rest: approval_args.append(args) or True
            )
            result = adapter.execute(
                command={"tool_name": "browser", "args": {"op": "tab.upload"}},
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(confirmations, [False, True])
        self.assertEqual(
            executed_args,
            [
                {"op": "tab.upload"},
                {
                    "op": "tab.upload",
                    "approved_origin": "https://example.com",
                },
            ],
        )
        self.assertEqual(
            approval_args,
            [
                {
                    "op": "tab.upload",
                    "tab_id": "tab-7",
                    "origin": "https://example.com",
                    "files": ["final.pdf"],
                }
            ],
        )

    def test_os_adapter_runtime_registry_tools_receive_workspace_metadata(
        self,
    ) -> None:
        try:
            from openminion.modules.brain.adapters.tool import ToolAdapter
            from openminion.modules.tool.base import Tool, ToolExecutionResult
            from openminion.modules.tool.runtime.policy import Policy
        except ImportError:
            self.skipTest("openminion runtime tools not installed")

        captured_metadata: dict[str, object] = {}

        class _FakeTool(Tool):
            name = "fake_tool"
            description = "fake tool for adapter metadata compatibility"
            parameters = {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }

            def execute(self, arguments, context):
                del arguments
                captured_metadata.update(context.metadata)
                return ToolExecutionResult(
                    tool_name=self.name,
                    ok=True,
                    content="ok",
                    verified=True,
                    data={"result": "ok"},
                )

        class _RuntimeRegistry:
            def __init__(self) -> None:
                self._tools = {"fake_tool": _FakeTool()}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cwd = root / "project"
            cwd.mkdir()
            adapter = ToolAdapter(
                workspace_root=root,
                runtime_registry=_RuntimeRegistry(),
                policy=Policy(
                    raw={
                        "workspace_root": str(root),
                        "context_metadata": {"cwd": str(cwd)},
                    }
                ),
            )
            res = adapter.execute(
                command={"tool_name": "fake_tool", "args": {}},
                session_id="s1",
                trace_id="t1",
            )

        self.assertEqual(res["status"], "success")
        self.assertEqual(captured_metadata["workspace_root"], str(root))
        self.assertEqual(captured_metadata["cwd"], str(cwd))
        self.assertEqual(captured_metadata["agent_id"], adapter.agent_id)

    def test_os_adapter_reuses_prebuilt_runtime_registry(self) -> None:
        try:
            from openminion.modules.brain.adapters.tool import ToolAdapter
            from openminion.modules.tool.registry import ToolRegistry
        except ImportError:
            self.skipTest("openminion runtime tools not installed")

        from unittest.mock import patch

        runtime_registry = ToolRegistry()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "openminion.modules.tool.build_default_tool_registry",
                side_effect=AssertionError("should not rebuild runtime registry"),
            ),
        ):
            adapter = ToolAdapter(
                workspace_root=Path(tmp),
                runtime_registry=runtime_registry,
            )

        self.assertIs(adapter.registry, runtime_registry)

    def test_os_adapter(self) -> None:
        try:
            from openminion.modules.brain.adapters.tool import ToolAdapter
        except ImportError:
            self.skipTest(
                "openminion_tool (or its dependencies like pyyaml) not installed"
            )

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))
            res = adapter.execute(
                command={"tool_name": "os.exec.run", "args": {"command": "echo hello"}},
                session_id="s1",
                trace_id="t1",
            )
            self.assertIsInstance(res, dict)
            self.assertIn("status", res)

    def test_os_adapter_reactions_accepts_message_context_from_command_inputs(
        self,
    ) -> None:
        try:
            from openminion.modules.tool.runtime.policy import Policy
            from openminion.tools.reaction.plugin import (
                clear_channel_adapters,
                register_channel_adapter,
            )
        except ImportError:
            self.skipTest("openminion.tools.reaction not installed")

        from openminion.modules.brain.adapters.tool import ToolAdapter

        class _Adapter:
            def __init__(self) -> None:
                self.calls: list[tuple] = []

            def react_add(self, message, emoji) -> None:
                self.calls.append(
                    (
                        "add",
                        message.channel,
                        message.conversation_id,
                        message.message_id,
                        emoji,
                    )
                )

        with tempfile.TemporaryDirectory() as tmp:
            reaction_adapter = _Adapter()
            register_channel_adapter("discord", reaction_adapter)
            try:
                adapter = ToolAdapter(workspace_root=Path(tmp), policy=Policy(raw={}))
                res = adapter.execute(
                    command={
                        "tool_name": "reactions.set",
                        "args": {"emoji": "✅"},
                        "inputs": {
                            "message": {
                                "channel": "discord",
                                "conversation_id": "conv-1",
                                "message_id": "msg-1",
                            }
                        },
                    },
                    session_id="s1",
                    trace_id="t1",
                )
            finally:
                clear_channel_adapters()

            self.assertEqual(res["status"], "success")
            self.assertEqual(res["outputs"]["applied"]["action"], "added")
            self.assertEqual(
                reaction_adapter.calls,
                [("add", "discord", "conv-1", "msg-1", "✅")],
            )

    def test_artifact_adapter(self) -> None:
        try:
            from openminion.modules.artifact.control import ArtifactCtl
            from openminion.modules.brain.adapters.artifact import (
                ArtifactctlAdapter,
            )
        except ImportError:
            self.skipTest("openminion.modules.artifact not installed")

        home_root_env = str(os.getenv("OPENMINION_HOME", "")).strip()
        data_root_env = str(os.getenv("OPENMINION_DATA_ROOT", "")).strip()
        home_root = (
            Path(home_root_env).expanduser().resolve()
            if home_root_env
            else Path.cwd().resolve()
        )
        data_root = (
            Path(data_root_env).expanduser().resolve()
            if data_root_env
            else (home_root / ".openminion").resolve()
        )
        temp_root = (data_root / "runtime" / "tests" / "brain-adapters").resolve()
        temp_root.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            config = {
                "blob_store": {
                    "backend": "filesystem_cas",
                    "root_dir": str(Path(tmp) / "blobs"),
                },
                "index": {
                    "backend": "sqlite",
                    "sqlite_path": str(Path(tmp) / "index.db"),
                    "wal": False,
                },
                "security": {"store_original_path": False, "redaction_enabled": False},
                "retention": {
                    "keep_days": 30,
                    "delete_unreferenced_after_days": 7,
                    "purge_grace_days": 3,
                },
                "aliases": {"expire_default_days": 0},
                "views": {
                    "auto_generate": [],
                    "digest_max_lines": 50,
                    "digest_max_chars": 2000,
                    "text_max_chars": 20000,
                    "table_max_chars": 50000,
                    "table_max_rows": 100,
                },
            }
            actl = ArtifactCtl(config)
            adapter = ArtifactctlAdapter(actl)

            res = adapter.execute(
                command={
                    "tool_name": "create_artifact",
                    "args": {"content": "hello world", "mime": "text/plain"},
                },
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertIn("id", res["outputs"])

            ref_id = res["outputs"]["id"]
            res_read = adapter.execute(
                command={
                    "tool_name": "read_artifact",
                    "args": {"id": ref_id, "view_type": "text"},
                },
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res_read["status"], "success")
            self.assertEqual(res_read["outputs"]["content"], "hello world")

            oversized = adapter.execute(
                command={
                    "tool_name": "create_artifact",
                    "args": {"content": "x" * 20001, "mime": "text/plain"},
                },
                session_id="s1",
                trace_id="t2",
            )
            oversized_read = adapter.execute(
                command={
                    "tool_name": "read_artifact",
                    "args": {"id": oversized["outputs"]["id"]},
                },
                session_id="s1",
                trace_id="t2",
            )
            self.assertEqual(oversized_read["status"], "error")
            self.assertEqual(oversized_read["error"]["code"], "ARTIFACT_ERROR")
            self.assertIn("VIEW_TOO_LARGE", oversized_read["error"]["message"])

    def test_artifact_adapter_unknown_tool_contract(self) -> None:
        from unittest.mock import MagicMock

        from openminion.modules.brain.adapters.artifact import ArtifactctlAdapter

        adapter = ArtifactctlAdapter(MagicMock())
        res = adapter.execute(
            command={"tool_name": "missing_tool", "args": {}},
            session_id="s1",
            trace_id="t1",
        )

        self.assertEqual(res["status"], "error")
        self.assertEqual(res["summary"], "Unknown artifact tool: missing_tool")
        self.assertEqual(res["error"]["code"], "NOT_FOUND")
        self.assertIn("missing_tool", res["error"]["message"])
        self.assertIn("latency_ms", res["metrics"])

    def test_tool_adapter_propagates_canonical_bootstrap_failure(self) -> None:
        from unittest.mock import patch
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:

            def failing_build_default_tool_registry(**kwargs):
                raise RuntimeError(
                    "Module-only runtime requires openminion-tool-search-tavily. Module import failed"
                )

            with (
                patch(
                    "openminion.modules.tool.build_default_tool_registry",
                    side_effect=failing_build_default_tool_registry,
                ),
                self.assertRaisesRegex(RuntimeError, "requires openminion-tool-search"),
            ):
                ToolAdapter(workspace_root=Path(tmp))

    def test_tool_adapter_accepts_specs_without_args_model(self) -> None:
        from types import SimpleNamespace
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            def _handler(arguments, _ctx):
                return {
                    "status": "ok",
                    "summary": f"path={arguments.get('path', '')}",
                    "outputs": {"path": arguments.get("path", "")},
                }

            class _Registry:
                def get(self, name):
                    if name != "file.list":
                        raise KeyError(name)
                    return SimpleNamespace(handler=_handler)

            adapter.registry = _Registry()
            res = adapter.execute(
                command={"tool_name": "file.list", "args": {"path": "."}},
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertIn("path=.", str(res.get("summary", "")))

    def test_tool_adapter_error_summary_uses_handler_error_message(self) -> None:
        from types import SimpleNamespace
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            def _handler(_arguments, _ctx):
                return {
                    "ok": False,
                    "error": {
                        "code": "DEPENDENCY_MISSING",
                        "message": "Playwright browser runtime is not ready",
                        "details": {"dependency": "playwright"},
                    },
                }

            class _Registry:
                def get(self, name):
                    if name != "browser.playwright.health":
                        raise KeyError(name)
                    return SimpleNamespace(handler=_handler)

            adapter.registry = _Registry()
            res = adapter.execute(
                command={"tool_name": "browser.playwright.health", "args": {}},
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "error")
            self.assertIn("not ready", str(res.get("summary", "")).lower())
            self.assertEqual(
                str(res.get("error", {}).get("code", "")), "DEPENDENCY_MISSING"
            )
            self.assertEqual(
                res.get("error", {}).get("details"), {"dependency": "playwright"}
            )

    def test_tool_adapter_success_summary_uses_content_when_summary_missing(
        self,
    ) -> None:
        from types import SimpleNamespace
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            def _handler(_arguments, _ctx):
                return {
                    "ok": True,
                    "content": "search results content",
                    "source": "tavily",
                    "data": {"results": [{"title": "example"}]},
                }

            class _Registry:
                def get(self, name):
                    if name != "web.search":
                        raise KeyError(name)
                    return SimpleNamespace(handler=_handler)

            adapter.registry = _Registry()
            res = adapter.execute(
                command={"tool_name": "web.search", "args": {"query": "korea news"}},
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["summary"], "search results content")

    def test_tool_adapter_success_summary_uses_data_when_content_missing(self) -> None:
        from types import SimpleNamespace
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            def _handler(_arguments, _ctx):
                return {
                    "ok": True,
                    "data": {"content": "Fetched https://example.com (200)"},
                }

            class _Registry:
                def get(self, name):
                    if name != "web.fetch":
                        raise KeyError(name)
                    return SimpleNamespace(handler=_handler)

            adapter.registry = _Registry()
            res = adapter.execute(
                command={
                    "tool_name": "web.fetch",
                    "args": {"url": "https://example.com"},
                },
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["summary"], "Fetched https://example.com (200)")

    def test_tool_adapter_success_summary_synthesizes_from_data_payload(self) -> None:
        from types import SimpleNamespace
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            def _handler(_arguments, _ctx):
                return {
                    "ok": True,
                    "data": {
                        "city": "San Francisco",
                        "timezone": "America/Los_Angeles",
                    },
                }

            class _Registry:
                def get(self, name):
                    if name != "location":
                        raise KeyError(name)
                    return SimpleNamespace(handler=_handler)

            adapter.registry = _Registry()
            res = adapter.execute(
                command={"tool_name": "location", "args": {"city": "San Francisco"}},
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertIn("San Francisco", res["summary"])

    def test_tool_adapter_success_summary_synthesizes_from_payload_fields(self) -> None:
        from types import SimpleNamespace
        from openminion.modules.brain.adapters.tool import ToolAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            def _handler(_arguments, _ctx):
                return {
                    "ok": True,
                    "task_id": "task-123",
                    "name": "Joke Generator",
                    "schedule": {"kind": "every", "every_ms": 60000},
                }

            class _Registry:
                def get(self, name):
                    if name != "task.schedule":
                        raise KeyError(name)
                    return SimpleNamespace(handler=_handler)

            adapter.registry = _Registry()
            res = adapter.execute(
                command={
                    "tool_name": "task.schedule",
                    "args": {"name": "Joke Generator"},
                },
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertIn("task-123", str(res.get("summary", "")))
            self.assertNotEqual(res.get("summary"), "Tool executed successfully")

    def test_tool_adapter_handles_runtime_tool_from_registry_get(self) -> None:
        from openminion.modules.brain.adapters.tool import ToolAdapter
        from openminion.modules.tool.base import ToolExecutionResult

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))

            class _RuntimeTool:
                name = "list_files"

                def execute(self, arguments, context):
                    del context
                    return ToolExecutionResult(
                        tool_name="list_files",
                        ok=True,
                        content=f"path={arguments.get('path', '')}",
                        verified=True,
                    )

            class _Registry:
                def get(self, name):
                    if name != "list_files":
                        raise KeyError(name)
                    return _RuntimeTool()

            adapter.registry = _Registry()
            res = adapter.execute(
                command={"tool_name": "list_files", "args": {"path": "."}},
                session_id="s1",
                trace_id="t1",
            )
            self.assertEqual(res["status"], "success")
            self.assertIn("path=.", str(res.get("summary", "")))

    def test_tool_adapter_runtime_tool_receives_policy_replay_metadata(self) -> None:
        from openminion.modules.brain.adapters.tool import ToolAdapter
        from openminion.modules.tool.base import ToolExecutionResult

        with tempfile.TemporaryDirectory() as tmp:
            adapter = ToolAdapter(workspace_root=Path(tmp))
            captured: dict[str, object] = {}

            class _RuntimeTool:
                name = "file.write"

                def execute(self, arguments, context):
                    del arguments
                    captured["metadata"] = dict(context.metadata)
                    return ToolExecutionResult(
                        tool_name="file.write",
                        ok=True,
                        content="ok",
                        verified=True,
                    )

            class _Registry:
                def get(self, name):
                    if name != "file.write":
                        raise KeyError(name)
                    return _RuntimeTool()

            adapter.registry = _Registry()
            res = adapter.execute(
                command={
                    "tool_name": "file.write",
                    "args": {"path": "x.txt", "content": "x"},
                    "inputs": {
                        "confirmation_source": "policy_replay",
                        "confirmation_grant_id": "grant-test",
                    },
                },
                session_id="s1",
                trace_id="t1",
            )

            self.assertEqual(res["status"], "success")
            self.assertEqual(
                captured["metadata"]["confirmation_source"], "policy_replay"
            )
            self.assertEqual(
                captured["metadata"]["confirmation_grant_id"], "grant-test"
            )


class RealPolicyAndA2aAdapterTests(unittest.TestCase):
    def test_a2a_adapter(self) -> None:
        from openminion.modules.brain.adapters.a2a import A2actlAdapter

        with tempfile.TemporaryDirectory() as tmp:
            adapter = A2actlAdapter(home_root=Path(tmp))
            try:
                res_sync = adapter.call(
                    command={
                        "target_agent_id": "agent.echo",
                        "method": "echo.ping",
                        "params": {"message": "hi"},
                    },
                    session_id="s1",
                    trace_id="t1",
                )
                self.assertEqual(res_sync["status"], "success")
                self.assertEqual(res_sync["outputs"]["agent"], "agent.echo")
                self.assertEqual(res_sync["outputs"]["method"], "echo.ping")

                res_async = adapter.call(
                    command={
                        "target_agent_id": "agent.worker",
                        "method": "job.sleep",
                        "params": {"seconds": 0.01},
                        "expect_async": True,
                    },
                    session_id="s1",
                    trace_id="t1",
                )
                self.assertEqual(res_async["status"], "running")
                self.assertIn("task_id", res_async)
            finally:
                adapter.close()

    def test_policy_adapter(self) -> None:
        try:
            from openminion.modules.policy.runtime.service import PolicyCtl
            from openminion.modules.policy.adapters.brain import PolicyCtlBrainAdapter
            from openminion.modules.brain.schemas import (
                ToolCommand,
                WorkingState,
                BudgetCounters,
            )
        except ImportError:
            self.skipTest("openminion.modules.policy not installed")

        with tempfile.TemporaryDirectory() as tmp:
            actl = PolicyCtl.with_sqlite(Path(tmp) / "policy.db")
            adapter = PolicyCtlBrainAdapter(actl)

            state = WorkingState(
                session_id="s1",
                agent_id="a1",
                budgets_remaining=BudgetCounters(
                    ticks=10, tool_calls=5, a2a_calls=5, tokens=100, time_ms=1000
                ),
                status="active",
                trace_id="t1",
            )
            cmd = ToolCommand(
                title="x",
                tool_name="echo",
                args={"message": "hello"},
                risk_level="low",
                idempotency_key="i1",
                success_criteria={},
            )

            res = adapter.evaluate(
                command=cmd,
                working_state=state,
                session_context={"subject_id": "user1"},
            )

            self.assertEqual(res.outcome, "ALLOW")

    def test_policy_adapter_maps_require_clarification_decision(self) -> None:
        from openminion.modules.policy.adapters.brain import PolicyCtlBrainAdapter
        from openminion.modules.brain.schemas import (
            ToolCommand,
            WorkingState,
            BudgetCounters,
        )

        class _PolicyCtl:
            def check(self, invocation, ctx, *, risk_override=None):
                del invocation, ctx, risk_override
                return SimpleNamespace(
                    decision="REQUIRE_CLARIFICATION",
                    reason_code="MISSING_REQUIRED_FIELD",
                    reason="Missing required field.",
                    details={"clarification_question": "Which location should I use?"},
                )

        adapter = PolicyCtlBrainAdapter(_PolicyCtl())
        state = WorkingState(
            session_id="s1",
            agent_id="a1",
            budgets_remaining=BudgetCounters(
                ticks=10, tool_calls=5, a2a_calls=5, tokens=100, time_ms=1000
            ),
            status="active",
            trace_id="t1",
        )
        cmd = ToolCommand(
            title="weather",
            tool_name="weather.openmeteo.current",
            args={},
            risk_level="low",
            idempotency_key="i1",
            success_criteria={},
        )

        result = adapter.evaluate(
            command=cmd,
            working_state=state,
            session_context={},
        )
        self.assertEqual(result.outcome, "REQUIRE_CLARIFICATION")
        self.assertTrue(result.require_clarification)
        self.assertEqual(result.clarification_question, "Which location should I use?")

    def test_policy_adapter_promotes_details_require_clarification(self) -> None:
        from openminion.modules.policy.adapters.brain import PolicyCtlBrainAdapter
        from openminion.modules.brain.schemas import (
            ToolCommand,
            WorkingState,
            BudgetCounters,
        )

        class _PolicyCtl:
            def check(self, invocation, ctx, *, risk_override=None):
                del invocation, ctx, risk_override
                return SimpleNamespace(
                    decision="ALLOW",
                    reason_code="ALLOW_WITH_CLARIFY",
                    reason="Need one missing argument before execution.",
                    details={
                        "require_clarification": True,
                        "clarification_question": "What value should `path` use?",
                    },
                )

        adapter = PolicyCtlBrainAdapter(_PolicyCtl())
        state = WorkingState(
            session_id="s1",
            agent_id="a1",
            budgets_remaining=BudgetCounters(
                ticks=10, tool_calls=5, a2a_calls=5, tokens=100, time_ms=1000
            ),
            status="active",
            trace_id="t1",
        )
        cmd = ToolCommand(
            title="read",
            tool_name="read_file",
            args={},
            risk_level="low",
            idempotency_key="i2",
            success_criteria={},
        )

        result = adapter.evaluate(
            command=cmd,
            working_state=state,
            session_context={},
        )
        self.assertEqual(result.outcome, "REQUIRE_CLARIFICATION")
        self.assertTrue(result.require_clarification)
        self.assertEqual(result.clarification_question, "What value should `path` use?")


class RealMemctlAndSafetyctlAdapterTests(unittest.TestCase):
    def test_safety_adapter(self) -> None:
        from openminion.modules.brain.adapters.safety import SafetyctlAdapter
        from openminion.modules.brain.schemas import (
            ToolCommand,
            WorkingState,
            BudgetCounters,
        )

        adapter = SafetyctlAdapter()
        state = WorkingState(
            session_id="s1",
            agent_id="a1",
            budgets_remaining=BudgetCounters(
                ticks=10, tool_calls=5, a2a_calls=5, tokens=100, time_ms=1000
            ),
            status="active",
            trace_id="t1",
        )
        cmd = ToolCommand(
            title="x",
            tool_name="rm",
            args={"path": "/"},
            risk_level="high",
            idempotency_key="i1",
            success_criteria={},
        )

        res = adapter.evaluate(
            command=cmd, working_state=state, session_context={"subject_id": "user1"}
        )

        self.assertEqual(res.outcome, "ALLOW")

    def test_memory_adapter(self) -> None:
        try:
            from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore
            from openminion.modules.brain.adapters.memory import MemctlAdapter
        except ImportError:
            self.skipTest("openminion_memory not installed")

        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteMemoryStore(Path(tmp) / "memory.db")
            adapter = MemctlAdapter(store)

            rec_id = adapter.put_record(
                scope="brain", record_type="fact", title="test", content={"x": 1}
            )
            self.assertTrue(rec_id.startswith("mem_"))

            cand_id = adapter.stage_candidate(
                scope="brain", record_type="fact", title="test cand", content={"y": 2}
            )
            self.assertTrue(cand_id.startswith("cand_"))
