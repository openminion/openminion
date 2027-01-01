"""Adaptive tool-loop execution and neighboring contract controls."""

from __future__ import annotations

import json
import time
from contextlib import closing
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from openminion.modules.brain.bootstrap.resolve import (
    apply_resolved_act_route,
    build_internal_dispatch,
    resolve_working_act_route,
)
from openminion.modules.brain.loop.adaptive import ActLoopMode
from openminion.modules.brain.schemas import (
    ActionError,
    ActionResult,
    ActDecision,
    AdaptiveBudgetConfig,
    BudgetCounters,
    Decision,
    JobHandle,
    MemoryConsolidationResult,
    ToolCommand,
    WorkingState,
    iso_now,
    new_uuid,
)
from openminion.modules.brain.loop.tools import (
    ADAPTIVE_TERM_CIRCULAR_PATTERN,
    ADAPTIVE_TERM_CONFIDENT_COMPLETE,
    ADAPTIVE_TERM_DECOMPOSE_INVALID,
    ADAPTIVE_TERM_DECOMPOSE_REQUESTED,
    ADAPTIVE_TERM_DIRECT_TOOL_CLOSURE_FAILED,
    ADAPTIVE_TERM_DISALLOWED_TOOL,
    ADAPTIVE_TERM_FINALIZATION_BLOCKED,
    ADAPTIVE_TERM_FINALIZATION_INCOMPLETE,
    ADAPTIVE_TERM_FINAL_TEXT,
    ADAPTIVE_TERM_ITERATION_CAP,
    ADAPTIVE_TERM_JOB_PENDING,
    ADAPTIVE_TERM_NEEDS_USER,
    ADAPTIVE_TERM_REQUESTED_TOOL_NOT_EXECUTED,
    ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY,
    AdaptiveToolLoopProfile,
    AdaptiveToolLoopState,
    DefaultAdaptiveToolLoopLLMRuntime,
    DirectToolTurnContext,
    PLAN_TOOL_ATTEMPTED_SCRATCHPAD_KEY,
    PLAN_TOOL_NAME,
    PLAN_TOOL_USED_SCRATCHPAD_KEY,
    TOOL_REQUEST_TOOL_NAME,
    run_adaptive_tool_loop,
    semantic_batch_signature,
)
from openminion.modules.brain.loop.constants import (
    PLAN_TOOL_LAST_SUBSTANTIVE_COUNT_SCRATCHPAD_KEY,
)
from openminion.modules.brain.loop.entry import decompose_tool_spec
from openminion.modules.brain.loop.adaptive import context as adaptive_context
from openminion.modules.brain.loop.adaptive.context import _AdaptiveLoopContextAdapter
from openminion.modules.brain.loop.services import apply_turn_steering
from openminion.modules.brain.loop.tools.engine import (
    _repeated_plan_only_without_substantive_work,
    _suppress_plan_family_tools,
)
from openminion.modules.brain.loop.tools.dispatch import _tool_request_result
from openminion.modules.brain.loop.tools.confirmation import (
    confirmation_required_user_message,
    extract_confirmation_replay_queue,
)
from openminion.modules.brain.loop.tools.response_payloads import (
    _FINALIZATION_STATUS_GUIDANCE,
)
from openminion.modules.brain.loop.tools.shortlisting import shortlist_tool_schemas
from openminion.modules.brain.loop.tools.budget_answer import (
    _missing_contract_outcome,
)
from openminion.modules.brain.loop.tools.snapshot import LoopSnapshot
from openminion.modules.brain.tools.executor import CommandExecutionOutcome
from openminion.modules.llm.schemas import (
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    UsageInfo,
)
from openminion.modules.session import SQLiteSessionStore
from openminion.services.runtime.turn_input import TurnInputIntent, TurnInputQueue


def test_finalization_guidance_preserves_user_requested_answer_format() -> None:
    assert "Preserve any user-specified final-answer format" in (
        _FINALIZATION_STATUS_GUIDANCE
    )
    assert "do not replace a requested format with a generic completion summary" in (
        _FINALIZATION_STATUS_GUIDANCE
    )
    assert "<finalization_status>" in _FINALIZATION_STATUS_GUIDANCE


@dataclass
class _FakeRuntime:
    responses: list[LLMResponse] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    _index: int = 0

    def complete(
        self,
        *,
        messages,
        tools,
        model,
        tool_choice="auto",
        max_output_tokens=None,
        metadata=None,
    ):
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools),
                "model": model,
                "tool_choice": tool_choice,
                "max_output_tokens": max_output_tokens,
                "metadata": metadata,
            }
        )
        response = self.responses[self._index]
        self._index += 1
        return response


@dataclass
class _FakeClient:
    response: LLMResponse
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, messages, tools, **kwargs):
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools or []),
                "kwargs": dict(kwargs),
            }
        )
        return self.response


def test_confident_complete_bare_json_signal_is_stripped_from_final_text() -> None:
    response_text = (
        "Weather summary.\n\n"
        '{\n"confident_complete": true,\n"reasoning": "Weather data returned."\n}'
    )
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=response_text,
            assistant_messages=[Message(role="assistant", content=response_text)],
            finish_reason="stop",
        )
    )
    runtime = DefaultAdaptiveToolLoopLLMRuntime(client)

    response = runtime.complete(messages=[], tools=[], model="fake-model")

    assert response.output_text == "Weather summary."
    assert response.assistant_messages[-1].content == "Weather summary."
    assert response.confident_complete == {
        "complete": True,
        "reasoning": "Weather data returned.",
    }


def test_confident_complete_pure_json_response_stays_visible() -> None:
    response_text = '{"confident_complete": true, "reasoning": "Only control JSON."}'
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=response_text,
            assistant_messages=[Message(role="assistant", content=response_text)],
            finish_reason="stop",
        )
    )
    runtime = DefaultAdaptiveToolLoopLLMRuntime(client)

    response = runtime.complete(messages=[], tools=[], model="fake-model")

    assert response.output_text == response_text
    assert response.assistant_messages[-1].content == response_text
    assert response.confident_complete is None


def test_non_signal_trailing_json_response_stays_visible() -> None:
    response_text = 'Here is JSON.\n{"city": "San Francisco"}'
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=response_text,
            assistant_messages=[Message(role="assistant", content=response_text)],
            finish_reason="stop",
        )
    )
    runtime = DefaultAdaptiveToolLoopLLMRuntime(client)

    response = runtime.complete(messages=[], tools=[], model="fake-model")

    assert response.output_text == response_text
    assert response.assistant_messages[-1].content == response_text
    assert response.confident_complete is None
    assert response.finalization_status is None


def test_finalization_status_bare_json_signal_is_stripped_from_final_text() -> None:
    response_text = (
        'Done.\n\n{"status": "final_answer", "reasoning": "Complete enough to answer."}'
    )
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=response_text,
            assistant_messages=[Message(role="assistant", content=response_text)],
            finish_reason="stop",
        )
    )
    runtime = DefaultAdaptiveToolLoopLLMRuntime(client)

    response = runtime.complete(messages=[], tools=[], model="fake-model")

    assert response.output_text == "Done."
    assert response.assistant_messages[-1].content == "Done."
    assert response.finalization_status == {
        "status": "final_answer",
        "reasoning": "Complete enough to answer.",
        "remaining_work": "",
        "blocking_reason": "",
    }


@dataclass
class _LoopContext:
    state: WorkingState
    outcomes: list[CommandExecutionOutcome] = field(default_factory=list)
    outcomes_by_path: dict[str, CommandExecutionOutcome] = field(default_factory=dict)
    commands: list[Any] = field(default_factory=list)
    statuses: list[dict[str, Any]] = field(default_factory=list)
    delays_by_path: dict[str, float] = field(default_factory=dict)
    call_windows: list[tuple[str, float, float]] = field(default_factory=list)
    session_api: Any | None = None
    provider_retry_max_attempts: int = 3
    steering_by_call: dict[int, list[Message]] = field(default_factory=dict)
    steering_calls: int = 0
    _index: int = 0

    def execute_command(self, *, command, include_reflect: bool = False):
        del include_reflect
        self.commands.append(command)
        path = str(getattr(command, "args", {}).get("path", "") or "")
        started = time.monotonic()
        delay = float(self.delays_by_path.get(path, 0.0) or 0.0)
        if delay > 0:
            time.sleep(delay)
        if path and path in self.outcomes_by_path:
            outcome = self.outcomes_by_path[path]
        else:
            outcome = self.outcomes[self._index]
            self._index += 1
        finished = time.monotonic()
        self.call_windows.append((path, started, finished))
        return outcome

    def emit_status(self, **kwargs) -> None:
        self.statuses.append(dict(kwargs))

    def apply_turn_steering(self, messages: list[Message]) -> list[Message]:
        self.steering_calls += 1
        added = list(self.steering_by_call.get(self.steering_calls, []))
        messages.extend(added)
        return added


@dataclass
class _FakeSessionAPI:
    active_plan: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def append_event(
        self,
        session_id: str,
        type: str | None = None,
        payload: dict[str, Any] | None = None,
        *,
        event_type: str | None = None,
        **kwargs: Any,
    ) -> str:
        event_name = str(event_type or type or "")
        self.events.append(
            {
                "session_id": session_id,
                "event_type": event_name,
                "payload": dict(payload or {}),
                "kwargs": dict(kwargs),
            }
        )
        return f"event-{len(self.events)}"

    def get_active_task_plan(self, session_id: str) -> dict[str, Any] | None:
        del session_id
        return dict(self.active_plan) if isinstance(self.active_plan, dict) else None

    def list_events(
        self,
        session_id: str,
        *,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {"type": item["event_type"], "payload": item["payload"]}
            for item in self.events
            if item["session_id"] == session_id
            and (event_type is None or item["event_type"] == event_type)
        ]

    def emit_canonical_event(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        **kwargs: Any,
    ) -> str:
        return self.append_event(
            session_id,
            event_type=event_type,
            payload=payload,
            **kwargs,
        )


def _state(
    *,
    tool_calls: int = 5,
    tokens: int = 5000,
    llm_calls_max: int = 5,
    trace_id: str | None = None,
) -> WorkingState:
    return WorkingState(
        session_id="s-adaptive",
        agent_id="agent",
        trace_id=trace_id,
        budgets_remaining=BudgetCounters(
            ticks=10,
            tool_calls=tool_calls,
            a2a_calls=0,
            tokens=tokens,
            time_ms=120000,
        ),
        llm_calls_max=llm_calls_max,
    )


def _tool_specs(*names: str) -> list[ToolSpec]:
    return [
        ToolSpec(
            name=name,
            description=name,
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            },
        )
        for name in names
    ]


def _profile(
    *,
    allowed_tools: frozenset[str],
    max_iterations: int = 4,
    max_tool_calls_per_loop: int | None = None,
    allow_llm_recovery_after_tool_failure: bool = True,
    provider_parallel_tool_capacity: int = 1,
    profile_name: str = "shared_adaptive_test",
    adaptive_budget_config: AdaptiveBudgetConfig | None = None,
) -> AdaptiveToolLoopProfile:
    return AdaptiveToolLoopProfile(
        profile_name=profile_name,
        mode_name="act_adaptive",
        allowed_tools=allowed_tools,
        max_iterations=max_iterations,
        max_tool_calls_per_loop=max_tool_calls_per_loop,
        allow_llm_recovery_after_tool_failure=allow_llm_recovery_after_tool_failure,
        tool_choice="auto" if allowed_tools else "none",
        provider_parallel_tool_capacity=provider_parallel_tool_capacity,
        adaptive_budget_config=adaptive_budget_config,
    )


def test_missing_typed_closeout_preserves_successful_web_evidence() -> None:
    state = AdaptiveToolLoopState(
        scratchpad={
            "adaptive.tool_results": [
                {
                    "tool_name": "web.search",
                    "ok": True,
                    "content": "Kyoto to Hakata timetable evidence",
                    "data": {
                        "results": [
                            {
                                "url": "https://example.test/timetable",
                            }
                        ]
                    },
                }
            ]
        }
    )

    outcome = _missing_contract_outcome(
        loop_ctx=SimpleNamespace(),
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search"}),
        ),
        loop_state=state,
        runtime=None,
        model="fake-model",
        max_output_tokens=None,
        metadata=None,
        allowed_tools=frozenset({"web.search"}),
        public_mode_tag="[act]",
        response=SimpleNamespace(tool_calls=[]),
        final_text="",
        has_successful_tool_evidence=True,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert outcome.finalization_status["status"] == "incomplete"
    assert "https://example.test/timetable" in outcome.final_text


def test_engine_runs_multiple_rounds_and_appends_tool_messages() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1", name="file.read", arguments={"path": "app.py"}
                    ),
                    ToolCall(
                        id="call-2", name="exec.run", arguments={"cmd": "pytest -q"}
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The requested page was fetched.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                    outputs={"content": "AUTH=1"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="tests passed",
                    outputs={"exit_code": 0},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read", "exec.run"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and test")],
        tool_specs=_tool_specs("file.read", "exec.run"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "done"
    assert [command.tool_name for command in loop_ctx.commands] == [
        "file.read",
        "exec.run",
    ]
    assert len(runtime.calls) == 2

    second_call_messages = runtime.calls[1]["messages"]
    tool_messages = [
        message for message in second_call_messages if message.role == "tool"
    ]
    assert len(tool_messages) == 2
    assert json.loads(tool_messages[0].content)["summary"] == "read ok"
    assert tool_messages[0].tool_call_id == "call-1"
    assert any(
        (item.get("payload") or {}).get("adaptive.tool_calls_total") == 2
        for item in loop_ctx.statuses
    )


def test_engine_applies_steering_after_tool_result_before_next_primary_call() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[ToolCall(id="call-1", name="file.read", arguments={})],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="revised answer",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Applied the new requirement.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, trace_id="trace-steer"),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                ),
            )
        ],
        steering_by_call={
            2: [
                Message(
                    role="user",
                    content="Use the new acceptance criterion.",
                    meta={"turn_input_intent": "steer_current"},
                ),
                Message(
                    role="user",
                    content="Keep the response concise.",
                    meta={"turn_input_intent": "steer_current"},
                ),
            ]
        },
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.final_text == "revised answer"
    second_messages = runtime.calls[1]["messages"]
    tool_index = next(
        index for index, message in enumerate(second_messages) if message.role == "tool"
    )
    steering_index = next(
        index
        for index, message in enumerate(second_messages)
        if message.content == "Use the new acceptance criterion."
    )
    assert tool_index < steering_index
    assert [
        message.content
        for message in second_messages
        if message.meta.get("turn_input_intent") == "steer_current"
    ] == ["Use the new acceptance criterion.", "Keep the response concise."]


def test_seeded_response_does_not_consume_steering_before_fresh_call() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Applied after the seeded tool result.",
                },
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, trace_id="trace-seeded"),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="seeded read ok"
                ),
            )
        ],
        steering_by_call={
            1: [Message(role="user", content="Apply only at the fresh call.")]
        },
    )
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[ToolCall(id="seed-call", name="file.read", arguments={})],
        finish_reason="tool_calls",
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect")],
        tool_specs=_tool_specs("file.read"),
        seed_response=seed_response,
    )

    assert outcome.final_text == "done"
    assert loop_ctx.steering_calls == 1
    assert any(
        message.content == "Apply only at the fresh call."
        for message in runtime.calls[0]["messages"]
    )


def test_steering_failure_propagates_before_provider_call() -> None:
    runtime = _FakeRuntime(responses=[])
    loop_ctx = _LoopContext(state=_state(trace_id="trace-steer-failure"))

    with (
        patch.object(
            loop_ctx,
            "apply_turn_steering",
            side_effect=OSError("steering event unavailable"),
        ),
        pytest.raises(OSError, match="steering event unavailable"),
    ):
        run_adaptive_tool_loop(
            loop_ctx,
            profile=_profile(allowed_tools=frozenset()),
            runtime=runtime,
            model="fake-model",
            initial_messages=[Message(role="user", content="inspect")],
            tool_specs=[],
        )

    assert runtime.calls == []


def test_turn_steering_helper_records_bounded_batch_and_requeues_on_event_failure() -> (
    None
):
    queue = TurnInputQueue(id_factory=lambda: "steer-1")
    queue.enqueue(
        session_id="s-adaptive",
        agent_id="agent",
        text="Use secret token abc123 only in the model input.",
        intent=TurnInputIntent.STEER_CURRENT,
        steer_supported=True,
        target_trace_id="trace-steer",
        metadata={"unbounded": "must not be copied"},
    )
    session_api = _FakeSessionAPI()
    runner = SimpleNamespace(turn_input_queue=queue, session_api=session_api)
    messages = [Message(role="user", content="original")]

    applied = apply_turn_steering(
        runner=runner,
        state=_state(trace_id="trace-steer"),
        messages=messages,
    )

    assert [message.content for message in applied] == [
        "Use secret token abc123 only in the model input."
    ]
    assert session_api.events[0]["event_type"] == "turn_input.steer_applied"
    fact = session_api.events[0]["payload"]["entries"][0]
    assert "text" not in fact
    assert "metadata" not in fact
    assert fact["status"] == "completed"

    retry_queue = TurnInputQueue(id_factory=lambda: "steer-2")
    retry_queue.enqueue(
        session_id="s-adaptive",
        agent_id="agent",
        text="retry me",
        intent=TurnInputIntent.STEER_CURRENT,
        steer_supported=True,
        target_trace_id="trace-steer",
    )

    class _FailingSessionAPI:
        def emit_canonical_event(self, *args, **kwargs):  # noqa: ANN002, ANN003
            del args, kwargs
            raise OSError("event store unavailable")

    retry_messages = [Message(role="user", content="original")]
    with pytest.raises(OSError, match="event store unavailable"):
        apply_turn_steering(
            runner=SimpleNamespace(
                turn_input_queue=retry_queue,
                session_api=_FailingSessionAPI(),
            ),
            state=_state(trace_id="trace-steer"),
            messages=retry_messages,
        )
    assert [message.content for message in retry_messages] == ["original"]
    assert retry_queue.list_entries(session_id="s-adaptive")[0].status.value == (
        "queued"
    )

    completion_queue = TurnInputQueue(id_factory=lambda: "steer-3")
    completion_queue.enqueue(
        session_id="s-adaptive",
        agent_id="agent",
        text="retry completion",
        intent=TurnInputIntent.STEER_CURRENT,
        steer_supported=True,
        target_trace_id="trace-steer",
    )
    completion_messages = [Message(role="user", content="original")]
    with (
        patch.object(
            completion_queue,
            "complete_steering",
            side_effect=OSError("completion store unavailable"),
        ),
        pytest.raises(OSError, match="completion store unavailable"),
    ):
        apply_turn_steering(
            runner=SimpleNamespace(
                turn_input_queue=completion_queue,
                session_api=_FakeSessionAPI(),
            ),
            state=_state(trace_id="trace-steer"),
            messages=completion_messages,
        )
    assert [message.content for message in completion_messages] == ["original"]
    assert completion_queue.list_entries(session_id="s-adaptive")[0].status.value == (
        "queued"
    )


def test_adaptive_context_forwards_turn_steering_to_shared_helper() -> None:
    runner = SimpleNamespace()
    state = _state(trace_id="trace-adapter")
    adapter = object.__new__(_AdaptiveLoopContextAdapter)
    adapter._runner = runner
    adapter.state = state
    messages = [Message(role="user", content="original")]
    expected = [Message(role="user", content="steer")]

    with patch.object(
        adaptive_context,
        "apply_turn_steering",
        return_value=expected,
    ) as shared:
        result = adapter.apply_turn_steering(messages)

    assert result == expected
    shared.assert_called_once_with(runner=runner, state=state, messages=messages)


def test_engine_debits_each_tool_result_once() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={}),
                    ToolCall(id="call-2", name="exec.run", arguments={}),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    state = _state(tool_calls=8)
    managed = CommandExecutionOutcome(
        approved_command=SimpleNamespace(),
        action_result=ActionResult(
            command_id=new_uuid(), status="success", summary="read ok"
        ),
        tool_budget_debited=True,
    )
    denied = CommandExecutionOutcome(
        approved_command=SimpleNamespace(),
        action_result=ActionResult(
            command_id=new_uuid(), status="failed", summary="denied"
        ),
    )

    @dataclass
    class _MixedBudgetContext(_LoopContext):
        def execute_command(self, *, command, include_reflect: bool = False):
            outcome = super().execute_command(
                command=command,
                include_reflect=include_reflect,
            )
            if outcome.tool_budget_debited:
                self.state.budgets_remaining.tool_calls -= 1
            return outcome

    loop_ctx = _MixedBudgetContext(state=state, outcomes=[managed, denied])

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read", "exec.run"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and test")],
        tool_specs=_tool_specs("file.read", "exec.run"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert loop_ctx.state.budgets_remaining.tool_calls == 6


def test_engine_retries_empty_plan_lookup_after_substantive_tool_results() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.read",
                        arguments={"path": "pyproject.toml"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="plan-call",
                        name="plan.list",
                        arguments={},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\n- used prior results\n\nCHANGES\n- updated files\n\nTESTS\n- passed",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The final answer used the prior task results.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        session_api=_FakeSessionAPI(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                    outputs={"content": "[project]\nname = 'demo'"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read", "plan.list"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and answer")],
        tool_specs=_tool_specs("file.read", "plan.list"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text.startswith("SOURCES")
    assert [command.tool_name for command in loop_ctx.commands] == ["file.read"]
    assert runtime.calls[1]["tools"]
    assert runtime.calls[2]["tools"]
    assert any(
        "Do not call plan.list" in message.content
        for message in runtime.calls[2]["messages"]
        if message.role == "system"
    )
    assert outcome.state.scratchpad["empty_plan_lookup_diversion_count"] == 1


def test_engine_redirects_invalid_loop_control_plan_call_to_substantive_work() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="plan-declare",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "declare",
                            "plan_id": "build-demo",
                            "objective": "Build the demo",
                            "steps": [
                                {
                                    "step_id": "write",
                                    "description": "Write the app",
                                }
                            ],
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                assistant_messages=[
                    Message(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="plan-noop",
                                name=PLAN_TOOL_NAME,
                                arguments={},
                            )
                        ],
                    )
                ],
                tool_calls=[
                    ToolCall(
                        id="plan-noop",
                        name=PLAN_TOOL_NAME,
                        arguments={},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="write",
                        name="file.write",
                        arguments={"path": "app.py", "content": "print('ok')\n"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\n- wrote app.py\n\nCHANGES\n- created app\n\nTESTS\n- not run",
                finalization_status={
                    "status": "incomplete",
                    "reasoning": "The file was written but the active plan remains.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, llm_calls_max=6),
        session_api=_FakeSessionAPI(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote file",
                    outputs={"path": "app.py"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.write"}),
            max_iterations=6,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="build the demo")],
        tool_specs=_tool_specs("file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert [command.tool_name for command in loop_ctx.commands] == ["file.write"]
    assert outcome.state.scratchpad["plan_control.noop_retries"] == 1
    assert outcome.state.scratchpad[PLAN_TOOL_ATTEMPTED_SCRATCHPAD_KEY] is True
    assert any(
        any(call.id == "plan-declare" for call in message.tool_calls)
        for message in runtime.calls[1]["messages"]
    )
    assert any(
        "It cannot inspect or list the current plan" in message.content
        for message in runtime.calls[2]["messages"]
        if message.role == "system"
    )
    assert not any(
        any(call.id == "plan-noop" for call in message.tool_calls)
        for message in runtime.calls[2]["messages"]
    )


def test_engine_redirects_repeated_plan_only_calls_to_substantive_work() -> None:
    plan_call = ToolCall(
        id="plan-call",
        name=PLAN_TOOL_NAME,
        arguments={
            "action": "declare",
            "plan_id": "demo",
            "objective": "Build the demo",
            "steps": [
                {
                    "step_id": "write",
                    "description": "Write app.py",
                    "depends_on": [],
                    "estimated_difficulty": "low",
                    "tool_families": ["file"],
                }
            ],
        },
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[plan_call],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="plan-call-2",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            **dict(plan_call.arguments),
                            "plan_id": "demo-again",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="plan-call-3",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            **dict(plan_call.arguments),
                            "plan_id": "demo-third",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="write-call",
                        name="file.write",
                        arguments={"path": "app.py", "content": "print('ok')\n"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Wrote app.py and validated the loop.",
                finalization_status={
                    "status": "incomplete",
                    "reasoning": "The file was written but the active plan remains.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, llm_calls_max=6),
        session_api=session_api,
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote file",
                    outputs={"path": "app.py"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.write"}),
            max_iterations=6,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="build the demo")],
        tool_specs=_tool_specs("file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert [command.tool_name for command in loop_ctx.commands] == ["file.write"]
    assert outcome.state.scratchpad["plan_control.noop_retries"] == 2
    assert outcome.state.scratchpad["plan_control.tool_suppressed"] is True
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == ["task_plan.declared"]
    assert PLAN_TOOL_NAME not in {spec.name for spec in runtime.calls[3]["tools"]}
    assert any(
        "already recorded a plan update" in message.content
        for message in runtime.calls[2]["messages"]
        if message.role == "system"
    )


def test_engine_preserves_plan_completion_validation_and_recovery() -> None:
    plan_id = "completion-recovery"
    calls = [
        {
            "action": "declare",
            "objective": "Finish the remaining plan step",
            "steps": [{"step_id": "remaining", "description": "Record the result"}],
        },
        {"action": "complete", "reason": "Work is finished"},
        {"action": "complete", "reason": "The result is ready"},
        {
            "action": "step_completed",
            "step_id": "remaining",
            "output_summary": "Result recorded",
        },
        {"action": "complete", "reason": "Work is finished"},
    ]
    runtime = _FakeRuntime(
        responses=[
            *[
                LLMResponse(
                    ok=True,
                    provider="fake",
                    model="fake-model",
                    tool_calls=[
                        ToolCall(
                            id=f"plan-{index}",
                            name=PLAN_TOOL_NAME,
                            arguments={"plan_id": plan_id, **arguments},
                        )
                    ],
                    finish_reason="tool_calls",
                )
                for index, arguments in enumerate(calls)
            ],
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Plan completed.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The remaining step and plan are complete.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, llm_calls_max=8), session_api=session_api
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=8),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the active plan")],
        tool_specs=[],
    )

    errors = [
        json.loads(message.content)["error"]
        for message in runtime.calls[3]["messages"]
        if message.role == "tool" and message.tool_call_id in {"plan-1", "plan-2"}
    ]
    assert [error["code"] for error in errors] == ["PLAN_STEPS_UNRESOLVED"] * 2
    assert all(error["details"]["step_ids"] == ["remaining"] for error in errors)
    assert PLAN_TOOL_NAME in {spec.name for spec in runtime.calls[3]["tools"]}
    assert loop_ctx.commands == []
    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Plan completed."
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == ["task_plan.declared", "task_plan.step_completed", "task_plan.completed"]


def test_repeated_plan_only_detection_treats_plan_family_as_control() -> None:
    loop_state = AdaptiveToolLoopState()
    loop_state.scratchpad[PLAN_TOOL_LAST_SUBSTANTIVE_COUNT_SCRATCHPAD_KEY] = 0

    assert _repeated_plan_only_without_substantive_work(
        loop_state,
        [
            ToolCall(
                id="plan-set",
                name="plan.set",
                arguments={"plan_id": "demo", "objective": "Build demo"},
            )
        ],
    )

    loop_state.scratchpad["adaptive.tool_results"] = [
        {
            "tool_name": "file.write",
            "ok": True,
            "summary": "wrote file",
            "path": "app.py",
        }
    ]

    assert not _repeated_plan_only_without_substantive_work(
        loop_state,
        [
            ToolCall(
                id="plan-set-2",
                name="plan.set",
                arguments={"plan_id": "demo", "objective": "Build demo"},
            )
        ],
    )


def test_suppress_plan_family_tools_removes_plan_family_variants() -> None:
    filtered_specs, filtered_allowed = _suppress_plan_family_tools(
        _tool_specs("plan", "plan.set", "plan.update", "file.write"),
        frozenset({"plan", "plan.set", "plan.update", "file.write"}),
    )

    assert [spec.name for spec in filtered_specs] == ["file.write"]
    assert filtered_allowed == frozenset({"file.write"})


def test_engine_recovers_seeded_policy_denial_with_suggested_tool() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="file.read",
                        arguments={"path": "pyproject.toml"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\n- used structured file evidence\n\nCHANGES\n- none\n\nTESTS\n- not needed",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Recovered from the blocked seeded command.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="redirection blocked",
                    error=ActionError(
                        code="POLICY_DENIED",
                        message="redirection blocked",
                        details={
                            "tool_name": "exec.run",
                            "suggested_tool": "file.read",
                            "suggested_fix": "Use file.read for workspace inspection.",
                        },
                    ),
                    outputs={},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                    outputs={"content": "[project]\nname = 'demo'"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.read"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and answer")],
        tool_specs=_tool_specs("exec.run", "file.read"),
        seeded_commands=[
            ToolCommand(
                title="grep project scripts",
                kind="tool",
                tool_name="exec.run",
                args={"command": "grep project.scripts pyproject.toml 2>/dev/null"},
                inputs={"command": "grep project.scripts pyproject.toml 2>/dev/null"},
            )
        ],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text.startswith("SOURCES")
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.run",
        "file.read",
    ]
    assert any(
        "Retry the same user task using file.read" in message.content
        for message in runtime.calls[0]["messages"]
        if message.role == "system"
    )


def test_engine_recovers_nested_seeded_policy_denial_before_replaying_siblings() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="file.read",
                        arguments={"path": "README.md"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\n- structured file evidence\n\nCHANGES\n- none\n\nTESTS\n- not needed",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Recovered from the nested policy denial.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="blocked",
                    summary="redirection blocked",
                    outputs={
                        "error": {
                            "code": "POLICY_DENIED",
                            "message": "redirections are not supported",
                            "details": {
                                "command": "cat pyproject.toml && cat README.md 2>/dev/null",
                                "suggested_tool": "file.list_dir",
                                "suggested_fix": (
                                    "Use file.list_dir and file.read instead."
                                ),
                            },
                        }
                    },
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                    outputs={"content": "usage: task-summary"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.list_dir", "file.read"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and answer")],
        tool_specs=_tool_specs("exec.run", "file.list_dir", "file.read"),
        seeded_commands=[
            ToolCommand(
                title="read project files",
                kind="tool",
                tool_name="exec.run",
                args={"command": "cat pyproject.toml && cat README.md 2>/dev/null"},
                inputs={"command": "cat pyproject.toml && cat README.md 2>/dev/null"},
            ),
            ToolCommand(
                title="stale sibling shell read",
                kind="tool",
                tool_name="exec.run",
                args={"command": "find . -type f"},
                inputs={"command": "find . -type f"},
            ),
        ],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text.startswith("SOURCES")
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.run",
        "file.read",
    ]
    assert any(
        "Retry the same user task using file.list_dir" in message.content
        for message in runtime.calls[0]["messages"]
        if message.role == "system"
    )


def test_engine_recovers_seeded_invalid_workdir_with_llm_guidance() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="exec.run",
                        arguments={
                            "command": "python -m pytest -q tests",
                            "workdir": "/tmp/workspace",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\n- verified\n\nCHANGES\n- none\n\nTESTS\n- pytest passed",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Recovered with an absolute workdir.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="blocked",
                    summary="workdir does not exist or is not a directory",
                    outputs={
                        "error": {
                            "code": "INVALID_ARGUMENT",
                            "message": "workdir does not exist or is not a directory",
                            "details": {"workdir": "research-project-123"},
                        }
                    },
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="pytest passed",
                    outputs={"exit_code": 0},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.list_dir", "file.read"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests")],
        tool_specs=_tool_specs("exec.run", "file.list_dir", "file.read"),
        seeded_commands=[
            ToolCommand(
                title="run pytest",
                kind="tool",
                tool_name="exec.run",
                args={
                    "command": "python -m pytest -q tests",
                    "workdir": "research-project-123",
                },
                inputs={
                    "command": "python -m pytest -q tests",
                    "workdir": "research-project-123",
                },
            )
        ],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.run",
        "exec.run",
    ]
    assert any(
        "already runs from the current workspace root" in message.content
        for message in runtime.calls[0]["messages"]
        if message.role == "system"
    )


def test_engine_retries_when_model_stops_after_recoverable_argument_failure() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={
                            "command": "python -m pytest -q tests",
                            "workdir": "scratch/project",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The workdir was invalid.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="exec.run",
                        arguments={"command": "python -m pytest -q tests"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Tests passed.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Verification succeeded after corrected arguments.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="blocked",
                    summary="workdir does not exist or is not a directory",
                    outputs={
                        "error": {
                            "code": "INVALID_ARGUMENT",
                            "message": "workdir does not exist or is not a directory",
                            "details": {"workdir": "scratch/project"},
                        }
                    },
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="pytest passed",
                    outputs={"exit_code": 0},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests")],
        tool_specs=_tool_specs("exec.run"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.run",
        "exec.run",
    ]
    assert len(runtime.calls) == 4
    assert any(
        "Use the tool schema and these structured error facts" in message.content
        for message in runtime.calls[2]["messages"]
        if message.role == "system"
    )


def test_engine_seeded_recovery_drops_direct_tool_latch_for_later_validation() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="verify-1",
                        name="exec.run",
                        arguments={"command": "python -m pytest -q tests"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Validation failure diagnosed; adding __main__.py next.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="seeded command failed",
                    outputs={
                        "error": {
                            "code": "EXEC_ERROR",
                            "message": "command exited with code 1",
                        },
                        "stderr_preview": "Usage: loopcalc <numbers>",
                    },
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed",
                    outputs={
                        "error": {
                            "code": "EXEC_ERROR",
                            "message": "command exited with code 1",
                        },
                        "stderr_preview": (
                            "No module named loopcalc.__main__; "
                            "'loopcalc' is a package and cannot be directly executed"
                        ),
                    },
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.write"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content="create a small package and validate it")
        ],
        tool_specs=_tool_specs("exec.run", "file.write"),
        seeded_commands=[
            ToolCommand(
                title="run pytest",
                kind="tool",
                tool_name="exec.run",
                args={"command": "python -m pytest -q tests"},
                inputs={"command": "python -m pytest -q tests"},
            )
        ],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert (
        outcome.final_text == "Validation failure diagnosed; adding __main__.py next."
    )
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.run",
        "exec.run",
    ]
    assert runtime.calls, "the seeded failure should reopen model recovery"
    assert len(runtime.calls) == 2, "the later pytest failure should stay recoverable"
    assert any(
        "confirmed seeded tool command failed" in message.content
        for message in runtime.calls[0]["messages"]
        if message.role == "system"
    )
    assert any(
        "loopcalc.__main__" in message.content
        for message in runtime.calls[1]["messages"]
        if message.role in {"tool", "system"}
    )


def test_engine_recovers_blocked_policy_denial_with_suggested_tool() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={"command": "find . -type f | head -5"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="file.find",
                        arguments={"path": ".", "pattern": "*.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\n- used structured file.find evidence\n\nCHANGES\n- none\n\nTESTS\n- not needed",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Recovered from the blocked policy denial.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="blocked",
                    summary="Denied by policy: command 'find' is not allowlisted",
                    error=ActionError(
                        code="POLICY_DENIED",
                        message="Denied by policy: command 'find' is not allowlisted",
                        details={
                            "tool_name": "exec.run",
                            "suggested_tool": "file.find",
                            "suggested_fix": (
                                "Use file.find instead of shelling out to find."
                            ),
                        },
                    ),
                    outputs={},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="found files",
                    outputs={"matches": [{"path": "task_summary/report.py"}]},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.find"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and answer")],
        tool_specs=_tool_specs("exec.run", "file.find"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text.startswith("SOURCES")
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.run",
        "file.find",
    ]
    assert any(
        '"suggested_tool": "file.find"' in message.content
        for message in runtime.calls[1]["messages"]
        if message.role == "system"
    )


def test_engine_preserves_confirm_required_sibling_batch_for_replay() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.write",
                        arguments={"path": "demo/pyproject.toml", "body": "[project]"},
                    ),
                    ToolCall(
                        id="call-2",
                        name="file.write",
                        arguments={"path": "demo/README.md", "body": "# demo"},
                    ),
                    ToolCall(
                        id="call-3",
                        name="file.write",
                        arguments={
                            "path": "demo/sample_tasks.csv",
                            "body": "owner,title\nalice,ship\n",
                        },
                    ),
                    ToolCall(
                        id="call-4",
                        name="file.write",
                        arguments={
                            "path": "demo/task_summary/__init__.py",
                            "body": '"""pkg"""',
                        },
                    ),
                ],
                finish_reason="tool_calls",
            )
        ]
    )

    def _needs_user(path: str, body: str) -> CommandExecutionOutcome:
        return CommandExecutionOutcome(
            approved_command=ToolCommand(
                title=f"write {path}",
                tool_name="file.write",
                args={"path": path, "body": body},
                inputs={"path": path, "body": body},
                requires_confirmation=True,
            ),
            action_result=ActionResult(
                command_id=new_uuid(),
                status="needs_user",
                summary="confirm write",
                error=ActionError(code="CONFIRM_REQUIRED", message="confirm write"),
            ),
        )

    @dataclass
    class _ConfirmingLoopContext(_LoopContext):
        def execute_command(self, *, command, include_reflect: bool = False):
            outcome = super().execute_command(
                command=command,
                include_reflect=include_reflect,
            )
            action_result = getattr(outcome, "action_result", None)
            if (
                action_result is not None
                and str(getattr(action_result, "status", "") or "") == "needs_user"
                and getattr(getattr(action_result, "error", None), "code", "")
                == "CONFIRM_REQUIRED"
                and self.state.pending_confirmation_command is None
            ):
                self.state.pending_confirmation_command = (
                    outcome.approved_command.model_copy(deep=True)
                )
                self.state.post_action_user_message = (
                    confirmation_required_user_message(
                        self.state.pending_confirmation_command
                    )
                )
            return outcome

    loop_ctx = _ConfirmingLoopContext(
        state=_state(tool_calls=8),
        outcomes_by_path={
            "demo/pyproject.toml": _needs_user("demo/pyproject.toml", "[project]"),
            "demo/README.md": _needs_user("demo/README.md", "# demo"),
            "demo/sample_tasks.csv": _needs_user(
                "demo/sample_tasks.csv", "owner,title\nalice,ship\n"
            ),
            "demo/task_summary/__init__.py": _needs_user(
                "demo/task_summary/__init__.py", '"""pkg"""'
            ),
        },
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.write"}),
            provider_parallel_tool_capacity=2,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="create demo project")],
        tool_specs=_tool_specs("file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_NEEDS_USER
    pending = loop_ctx.state.pending_confirmation_command
    assert pending is not None
    assert pending.args == {"path": "demo/pyproject.toml", "body": "[project]"}
    queued = extract_confirmation_replay_queue(pending)
    assert [item.args for item in queued] == [
        {"path": "demo/README.md", "body": "# demo"},
        {"path": "demo/sample_tasks.csv", "body": "owner,title\nalice,ship\n"},
        {"path": "demo/task_summary/__init__.py", "body": '"""pkg"""'},
    ]
    assert "covers 3 queued commands" in loop_ctx.state.post_action_user_message
    assert [
        message.tool_call_id
        for message in outcome.state.messages
        if message.role == "tool"
    ] == ["call-1", "call-2", "call-3", "call-4"]


def test_engine_mid_loop_decompose_non_empty_returns_structured_handoff() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call",
                        name="decompose",
                        arguments={
                            "subtasks": [
                                {
                                    "id": "inspect",
                                    "description": "Inspect current files",
                                    "inputs": {"path": "openminion"},
                                },
                                {
                                    "id": "summarize",
                                    "description": "Summarize findings",
                                    "depends_on": ["inspect"],
                                },
                            ]
                        },
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read",
                    args={"path": "README.md"},
                ),
                action_result=ActionResult(
                    command_id="read-command",
                    status="success",
                    summary="read ok",
                    outputs={"content": "README"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="split the remaining work")],
        tool_specs=[decompose_tool_spec()],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_DECOMPOSE_REQUESTED
    assert outcome.decompose_subtasks == [
        {
            "subtask_id": "inspect",
            "goal": "Inspect current files",
            "inputs": {"path": "openminion"},
            "depends_on": [],
            "suggested_mode": None,
            "priority": 0,
        },
        {
            "subtask_id": "summarize",
            "goal": "Summarize findings",
            "inputs": {},
            "depends_on": ["inspect"],
            "suggested_mode": None,
            "priority": 0,
        },
    ]
    assert loop_ctx.commands == []


def test_engine_mid_loop_decompose_empty_stays_in_loop_without_tool_execution() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call",
                        name="decompose",
                        arguments={"subtasks": []},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done without decomposition",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read",
                    args={"path": "README.md"},
                ),
                action_result=ActionResult(
                    command_id="read-command",
                    status="success",
                    summary="read ok",
                    outputs={"content": "README"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose"}), max_iterations=3),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="continue")],
        tool_specs=[decompose_tool_spec()],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "done without decomposition"
    assert loop_ctx.commands == []
    assert any(
        message.role == "tool" and message.tool_call_id == "decompose-call"
        for message in outcome.state.messages
    )


def test_engine_mid_loop_decompose_malformed_fails_closed() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call",
                        name="decompose",
                        arguments={"subtasks": [{"id": "missing-description"}]},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call-2",
                        name="decompose",
                        arguments={
                            "subtasks": [
                                {"id": "different", "description": "Still one"}
                            ]
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read",
                    args={"path": "README.md"},
                ),
                action_result=ActionResult(
                    command_id="read-command",
                    status="success",
                    summary="read ok",
                    outputs={"content": "README"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="continue")],
        tool_specs=[decompose_tool_spec()],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_DECOMPOSE_INVALID
    assert "at least two" in str(outcome.error_message)
    assert loop_ctx.commands == []


def test_engine_mid_loop_decompose_invalid_payload_retries_once() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call",
                        name="decompose",
                        arguments={
                            "subtasks": [{"id": "only", "description": "Only one"}]
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call-2",
                        name="decompose",
                        arguments={
                            "subtasks": [
                                {"id": "first", "description": "First"},
                                {"id": "second", "description": "Second"},
                            ]
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="continue")],
        tool_specs=[decompose_tool_spec()],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_DECOMPOSE_REQUESTED
    assert [item["subtask_id"] for item in outcome.decompose_subtasks or []] == [
        "first",
        "second",
    ]
    assert any(
        message.role == "tool" and message.tool_call_id == "decompose-call"
        for message in runtime.calls[1]["messages"]
    )


def test_engine_mid_loop_decompose_mixed_tool_calls_retries_once_then_executes_regular_tools() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call",
                        name="decompose",
                        arguments={"subtasks": []},
                    ),
                    ToolCall(
                        id="read-call",
                        name="file.read",
                        arguments={"path": "README.md"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="read-call-2",
                        name="file.read",
                        arguments={"path": "README.md"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read",
                    args={"path": "README.md"},
                ),
                action_result=ActionResult(
                    command_id="read-command",
                    status="success",
                    summary="read ok",
                    outputs={"content": "README"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose", "file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="continue")],
        tool_specs=[decompose_tool_spec(), *_tool_specs("file.read")],
    )

    assert outcome.termination_reason != ADAPTIVE_TERM_DECOMPOSE_INVALID
    assert loop_ctx.commands
    assert loop_ctx.commands[0].tool_name == "file.read"
    blocked_result_ids = {
        message.tool_call_id
        for message in runtime.calls[1]["messages"]
        if message.role == "tool"
    }
    assert {"decompose-call", "read-call"} <= blocked_result_ids


def test_engine_mid_loop_decompose_mixed_tool_calls_repeated_still_fail_closed() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call",
                        name="decompose",
                        arguments={"subtasks": []},
                    ),
                    ToolCall(
                        id="read-call",
                        name="file.read",
                        arguments={"path": "README.md"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="decompose-call-2",
                        name="decompose",
                        arguments={"subtasks": []},
                    ),
                    ToolCall(
                        id="read-call-2",
                        name="file.read",
                        arguments={"path": "README.md"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose", "file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="continue")],
        tool_specs=[decompose_tool_spec(), *_tool_specs("file.read")],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_DECOMPOSE_INVALID
    assert "mixed" in outcome.state.scratchpad["adaptive.decompose_error"]["reason"]
    assert loop_ctx.commands == []


def test_engine_does_not_auto_decompose_from_tool_call_count() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="read-a", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="read-b", name="file.read", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Both tool results were incorporated.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="a"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="b"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"decompose", "file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content="read several files and answer")
        ],
        tool_specs=[decompose_tool_spec(), *_tool_specs("file.read")],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.decompose_subtasks is None
    assert [command.tool_name for command in loop_ctx.commands] == [
        "file.read",
        "file.read",
    ]


@pytest.mark.parametrize("invalid_field", [None, "steps", "criterion_ids"])
def test_engine_handles_plan_control_tool_without_tool_budget_debit(
    invalid_field: str | None,
) -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="plan-call",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "declare",
                            "plan_id": "apd-proof",
                            "objective": "Research Japan trip requirements",
                            "criterion_ids": ["criterion-entry"],
                            "steps": [
                                {
                                    "step_id": "entry",
                                    "description": "Research entry requirements",
                                    "depends_on": [],
                                    "estimated_difficulty": "low",
                                    "tool_families": ["web", "search"],
                                }
                            ],
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="planned",
                finalization_status={
                    "status": "incomplete",
                    "reasoning": "The plan is recorded and its work remains.",
                },
                finish_reason="stop",
            ),
        ]
    )
    if invalid_field:
        arguments = dict(runtime.responses[0].tool_calls[0].arguments)
        arguments[invalid_field] = 1
        runtime.responses.insert(
            0,
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="invalid-plan", name=PLAN_TOOL_NAME, arguments=arguments
                    )
                ],
                finish_reason="tool_calls",
            ),
        )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=3),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="plan this")],
        tool_specs=[],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert outcome.state.total_tool_calls == 0
    assert loop_ctx.state.budgets_remaining.tool_calls == 2
    assert PLAN_TOOL_NAME in {spec.name for spec in runtime.calls[0]["tools"]}
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == (["task_plan.invalid_trailer"] if invalid_field else []) + [
        "task_plan.declared"
    ]
    if invalid_field:
        feedback = next(
            message
            for message in runtime.calls[1]["messages"]
            if message.role == "tool"
        )
        assert feedback.tool_call_id == "invalid-plan"
        assert json.loads(feedback.content)["error"]["code"] == "PLAN_VALIDATION_FAILED"
    assert outcome.telemetry_payload()["task_plan"]["criterion_ids"] == [
        "criterion-entry"
    ]


def test_plan_control_reaches_persisted_project_checkpoint(tmp_path) -> None:
    import asyncio

    from openminion.base.config import OpenMinionConfig
    from openminion.base.types import Message as ChannelMessage
    from openminion.modules.brain.loop.adaptive import ActLoopMode
    from openminion.modules.task import TaskManager, load_latest_project_checkpoint
    from openminion.modules.task.project.turn import project_turn_from_payload
    from openminion.services.runtime.project_worker import ProjectWorker
    from tests._csc_fixtures import _csc_install_default_agent
    from tests.brain.modes.test_act_adaptive import (
        _FakeCommandExecutor,
        _FakeLLMClient,
        _FakeServices,
        _ctx,
    )
    from tests.services.brain.test_post_execution import DummyBridge, _DummyRunner
    from tests.services.runtime.test_project_worker import (
        _TestEvidenceStatus,
        _evidence,
        _project,
    )

    llm = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="plan-call",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "declare",
                            "plan_id": "plan-1",
                            "objective": "Ship the fixture",
                            "criterion_ids": ["criterion-tests"],
                            "steps": [{"step_id": "build", "description": "Build it"}],
                            "continue_plan_autonomously": True,
                        },
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    plan_runner = SimpleNamespace(
        session_api=_FakeSessionAPI(),
        options=SimpleNamespace(failure_strategy="halt"),
        tool_api=None,
        profile=SimpleNamespace(),
        turn_input_queue=None,
    )
    ctx, _services = _ctx(
        llm,
        _FakeCommandExecutor(),
        services=_FakeServices(runner=plan_runner),
    )
    step_out = ActLoopMode().execute(ctx)

    bridge = DummyBridge()
    bridge._config = OpenMinionConfig()
    _csc_install_default_agent(bridge._config)
    bridge._provider = SimpleNamespace(name="fake-provider")
    bridge._telemetryctl = None
    bridge._identity_metadata = dict
    response = asyncio.run(
        bridge._postprocess_turn(
            runner=_DummyRunner({}),
            step_out=step_out,
            message=ChannelMessage(channel="console", target="user", body="plan this"),
            history=[],
            session_id="session-1",
            request_id="trace-1",
            turn_id="turn-1",
            turn_start_time=0.0,
        )
    )

    store, manager, run = _project(tmp_path, max_iterations=1)
    ProjectWorker(
        task_manager=manager,
        autonomy_store=store,
        turn=lambda request: project_turn_from_payload(
            request,
            payload={},
            execute=lambda _payload: {
                "summary": "planned",
                "metadata": response.metadata,
            },
        ),
        verify=lambda: (_evidence(_TestEvidenceStatus.PASSED),),
        owner_id="worker-1",
    ).run_cycle(run.run_id)
    restored = load_latest_project_checkpoint(
        TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db"),
        task_id="task-1",
    )

    assert restored is not None
    assert restored.payload["task_plan"]["plan_id"] == "plan-1"
    assert restored.payload["task_plan"]["criterion_ids"] == ["criterion-tests"]
    assert restored.payload["plan_revision_count"] == 0


def test_engine_allows_consecutive_plan_lifecycle_transitions() -> None:
    plan_id = "cross-turn-plan"

    def _plan_call(call_id: str, action: str, **arguments: Any) -> LLMResponse:
        return LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[
                ToolCall(
                    id=call_id,
                    name=PLAN_TOOL_NAME,
                    arguments={"action": action, "plan_id": plan_id, **arguments},
                )
            ],
            finish_reason="tool_calls",
        )

    steps = [
        {
            "step_id": f"step-{index}",
            "description": description,
            "status": "pending",
        }
        for index, description in enumerate(("start", "midpoint", "finish"), 1)
    ]
    runtime = _FakeRuntime(
        responses=[
            _plan_call(
                "declare",
                "declare",
                objective="Practice cross-turn plan continuity",
                steps=steps,
            ),
            *[
                _plan_call(
                    f"complete-step-{index}",
                    "step_completed",
                    step_id=f"step-{index}",
                    output_summary=f"completed step {index}",
                )
                for index in range(1, 4)
            ],
            _plan_call("complete-plan", "complete", reason="all steps completed"),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Completed all three plan steps.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The plan reached its terminal state.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, llm_calls_max=10),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=8),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="complete a three-step plan")],
        tool_specs=[],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Completed all three plan steps."
    assert outcome.telemetry_payload()["task_plan.completed"] == {
        "plan_id": plan_id,
        "reason": "all steps completed",
    }
    assert [
        step["status"] for step in outcome.telemetry_payload()["task_plan"]["steps"]
    ] == [
        "completed",
        "completed",
        "completed",
    ]
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == [
        "task_plan.declared",
        "task_plan.step_completed",
        "task_plan.step_completed",
        "task_plan.step_completed",
        "task_plan.completed",
    ]
    assert any(
        message.role == "system" and "exact-response constraint" in message.content
        for message in runtime.calls[-1]["messages"]
    )


def test_engine_rejects_redeclaring_a_completed_plan_in_the_same_turn() -> None:
    plan_id = "completed-plan"

    def _plan_call(call_id: str, action: str, **arguments: Any) -> LLMResponse:
        return LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[
                ToolCall(
                    id=call_id,
                    name=PLAN_TOOL_NAME,
                    arguments={"action": action, "plan_id": plan_id, **arguments},
                )
            ],
            finish_reason="tool_calls",
        )

    runtime = _FakeRuntime(
        responses=[
            _plan_call(
                "declare",
                "declare",
                objective="Complete once",
                steps=[{"step_id": "work", "description": "Do the work"}],
            ),
            _plan_call(
                "complete-step",
                "step_completed",
                step_id="work",
                output_summary="done",
            ),
            _plan_call("complete-plan", "complete", reason="all steps completed"),
            _plan_call(
                "redeclare",
                "declare",
                objective="Start over",
                steps=[{"step_id": "replacement", "description": "Repeat work"}],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Completed once.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The original plan completed.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()

    outcome = run_adaptive_tool_loop(
        _LoopContext(
            state=_state(tool_calls=2, llm_calls_max=10),
            session_api=session_api,
        ),
        profile=_profile(allowed_tools=frozenset(), max_iterations=8),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="complete one plan")],
        tool_specs=[],
    )

    assert outcome.final_text == "Completed once."
    assert outcome.telemetry_payload()["task_plan.completed"]["plan_id"] == plan_id
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"] == "task_plan.declared"
    ] == ["task_plan.declared"]


def test_engine_preserves_final_answer_while_completing_active_plan() -> None:
    plan_id = "closeout-plan"

    def _plan_call(call_id: str, action: str, **arguments: Any) -> LLMResponse:
        return LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[
                ToolCall(
                    id=call_id,
                    name=PLAN_TOOL_NAME,
                    arguments={"action": action, "plan_id": plan_id, **arguments},
                )
            ],
            finish_reason="tool_calls",
        )

    exact_answer = "CWCR_CLOSEOUT_OK"
    runtime = _FakeRuntime(
        responses=[
            _plan_call(
                "declare",
                "declare",
                objective="Complete one step and preserve exact closeout text",
                steps=[
                    {
                        "step_id": "step-1",
                        "description": "finish",
                        "status": "pending",
                    }
                ],
            ),
            _plan_call(
                "complete-step",
                "step_completed",
                step_id="step-1",
                output_summary="finished",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text=exact_answer,
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The requested work is complete.",
                },
                finish_reason="stop",
            ),
            _plan_call("complete-plan", "complete", reason="all steps completed"),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The plan reached its terminal state.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, llm_calls_max=10),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=7),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="return the exact marker")],
        tool_specs=[],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == exact_answer
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == [
        "task_plan.declared",
        "task_plan.step_completed",
        "task_plan.completed",
    ]
    assert runtime.calls[-1]["tools"] == []


def test_autonomous_plan_signal_ends_current_loop_turn() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="declare",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "declare",
                            "plan_id": "autonomous-plan",
                            "objective": "Continue in a fresh turn",
                            "steps": [
                                {
                                    "step_id": "step-1",
                                    "description": "First step",
                                    "status": "pending",
                                }
                            ],
                            "continue_plan_autonomously": True,
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="This response belongs to the next turn.",
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, llm_calls_max=5),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=4),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="start an autonomous plan")],
        tool_specs=[],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Recorded task plan: autonomous-plan"
    assert len(runtime.calls) == 1
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == ["task_plan.declared"]


def _completed_project_checkpoint(tmp_path, session_id, case):
    from openminion.modules.task.project.checkpoints import save_project_run_checkpoint
    from tests.task.test_project_run import _create_project_task

    path = tmp_path / "sessions.db"
    step = {"step_id": "build", "description": "Repair the fixture"}
    plan = {
        "plan_id": "plan-1",
        "objective": "Repair the fixture",
        "criterion_ids": ["criterion-tests"],
        "root_goal_id": "goal-1",
        "steps": [{**step, "status": "completed"}],
    }
    with closing(SQLiteSessionStore(path)) as sessions:
        sessions.create_session(session_id=session_id, initial_agent_id="agent")
        sessions.append_event(session_id, "task_plan.declared", {"plan": plan})
        terminal = "abandoned" if case == "abandoned" else "completed"
        sessions.append_event(
            session_id, f"task_plan.{terminal}", {"plan_id": "plan-1"}
        )
        if case == "superseded":
            sessions.append_event(
                session_id, "task_plan.declared", {"plan": {**plan, "plan_id": "new"}}
            )
            sessions.append_event(session_id, "task_plan.completed", {"plan_id": "new"})

    plan["status"] = "completed"
    if case == "incomplete":
        plan["steps"] = [step]
    manager, run = _create_project_task(tmp_path)
    ref = "verification:cycle-1:failed"
    checkpoint = save_project_run_checkpoint(
        manager,
        run.model_copy(update={"session_id": session_id, "verifier_refs": (ref,)}),
        checkpoint_id="failed-verifier",
        payload={"task_plan": plan, "plan_revision_required": True},
    )
    return manager, checkpoint


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "padded",
        "stale",
        "wrong_task",
        "wrong_ref",
        "stale_lineage",
        "incomplete",
        "abandoned",
        "superseded",
        "unknown_workflow",
    ],
)
def test_required_project_revision_ends_turn_and_blocks_sibling_tools(
    tmp_path, case
) -> None:
    state = _state(tool_calls=2, trace_id="revision")
    state.resume_task_id_hint = "other" if case == "wrong_task" else "task-1"
    session_id = state.session_id
    path = tmp_path / "sessions.db"
    manager, checkpoint = _completed_project_checkpoint(tmp_path, session_id, case)
    ref = checkpoint.project_run.verifier_refs[0]
    revision = {
        "action": " revise " if case == "padded" else "revise",
        "plan_id": "stale" if case == "stale" else "plan-1",
        "revision_id": "revision-1",
        "criterion_ids": ["criterion-tests"],
        "verifier_refs": ["other:failed" if case == "wrong_ref" else ref],
        "revised_steps": [{"step_id": "build", "description": "Repair the fixture"}],
    }
    if case == "stale_lineage":
        revision["predecessor_revision_id"] = "not-current"
    if case == "unknown_workflow":
        revision["workflow_id"] = "missing"
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(id="revise", name=PLAN_TOOL_NAME, arguments=revision),
                    ToolCall(
                        id="read-after-revise",
                        name="file.read",
                        arguments={"path": "result.txt"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Revision rejected.",
                finalization_status={
                    "status": "incomplete",
                    "reasoning": "Stale plan.",
                },
                finish_reason="stop",
            ),
        ]
    )
    with closing(SQLiteSessionStore(path)) as sessions:
        assert sessions.get_active_task_plan(session_id) is None
        loop_ctx = _LoopContext(state=state, session_api=sessions)
        loop_ctx._runner = SimpleNamespace(task_manager=manager)
        outcome = run_adaptive_tool_loop(
            loop_ctx,
            profile=_profile(allowed_tools=frozenset({"file.read"})),
            runtime=runtime,
            model="fake-model",
            initial_messages=[Message(role="user", content="revise the failed plan")],
            initial_state=AdaptiveToolLoopState(
                task_plan=checkpoint.payload["task_plan"],
                scratchpad={"project.plan_revision_required": True},
            ),
            tool_specs=_tool_specs("file.read"),
        )
    with closing(SQLiteSessionStore(path)) as sessions:
        active = sessions.get_active_task_plan(session_id)
        events = sessions.list_events(session_id)
    assert loop_ctx.commands == []
    assert [
        event["payload"]["call_id"]
        for event in events
        if event["type"] == "tool.call.blocked"
        and event["payload"]["error"]["code"] == "PROJECT_PLAN_REVISION_TERMINAL"
    ] == ["read-after-revise"]
    writes = [
        event["type"]
        for event in events
        if event["trace_id"] == "revision"
        and event["type"] in {"task_plan.declared", "task_plan.revised"}
    ]
    if case in {"valid", "padded"}:
        assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
        assert outcome.state.task_plan_revision["revision_id"] == "revision-1"
        assert len(runtime.calls) == 1
        assert writes == ["task_plan.declared", "task_plan.revised"]
        assert active["root_goal_id"] == "goal-1"
        assert active["steps"][0]["status"] == "pending"
    else:
        assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
        assert outcome.state.task_plan_revision is None
        assert writes == []
        assert active is None


def test_autonomous_plan_final_step_continues_to_final_answer() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="declare-plan",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "declare",
                            "plan_id": "autonomous-plan",
                            "objective": "Finish and report",
                            "steps": [
                                {
                                    "step_id": "step-1",
                                    "description": "Finish the work",
                                    "status": "in_progress",
                                }
                            ],
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="complete-step",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "step_completed",
                            "plan_id": "autonomous-plan",
                            "step_id": "step-1",
                            "outcome": "success",
                            "continue_plan_autonomously": True,
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="complete-plan",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "complete",
                            "plan_id": "autonomous-plan",
                            "reason": "all steps completed",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="design: simple\nvalidation: passed",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The active plan is complete.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI()
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, llm_calls_max=5),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=6),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the active plan")],
        tool_specs=[],
    )

    assert outcome.final_text == "design: simple\nvalidation: passed"
    assert len(runtime.calls) == 4
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == [
        "task_plan.declared",
        "task_plan.step_completed",
        "task_plan.completed",
    ]


@pytest.mark.parametrize("prior_success", [False, True])
def test_engine_marks_plan_tool_attempt_even_when_control_call_fails(
    prior_success,
) -> None:
    prior = ToolCall(
        id="valid-step",
        name=PLAN_TOOL_NAME,
        arguments={"action": "step_completed", "plan_id": "plan-1", "step_id": "entry"},
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    *([prior] if prior_success else []),
                    ToolCall(
                        id="plan-call",
                        name=PLAN_TOOL_NAME,
                        arguments={
                            "action": "step_completed",
                            "plan_id": "plan-1",
                            "step_id": "missing",
                            "outcome": "success",
                        },
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="I completed the missing step.",
                finalization_status={
                    "status": "incomplete",
                    "reasoning": "The invalid plan event left the plan unresolved.",
                },
                finish_reason="stop",
            ),
        ]
    )
    session_api = _FakeSessionAPI(
        active_plan={
            "plan_id": "plan-1",
            "objective": "Prove structural plan failure",
            "status": "active",
            "steps": [
                {
                    "step_id": "entry",
                    "description": "Valid active step",
                    "status": "pending",
                    "depends_on": [],
                    "estimated_difficulty": "low",
                    "tool_families": ["file"],
                }
            ],
        }
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=3),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="complete the plan")],
        tool_specs=[],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert outcome.state.scratchpad[PLAN_TOOL_ATTEMPTED_SCRATCHPAD_KEY] is True
    assert not outcome.state.scratchpad.get(PLAN_TOOL_USED_SCRATCHPAD_KEY)
    assert [
        event["event_type"]
        for event in session_api.events
        if event["event_type"].startswith("task_plan.")
    ] == (["task_plan.step_completed"] if prior_success else []) + [
        "task_plan.invalid_trailer"
    ]


def test_engine_does_not_complete_plan_step_from_prose_only() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The entry step is done.",
                finalization_status={
                    "status": "incomplete",
                    "reasoning": "No typed step completion was recorded.",
                },
                finish_reason="stop",
            )
        ]
    )
    session_api = _FakeSessionAPI(
        active_plan={
            "plan_id": "plan-1",
            "objective": "Keep plan updates typed",
            "status": "active",
            "steps": [
                {
                    "step_id": "entry",
                    "description": "Valid active step",
                    "status": "pending",
                    "depends_on": [],
                    "estimated_difficulty": "low",
                    "tool_families": ["file"],
                }
            ],
        }
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2),
        session_api=session_api,
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset(), max_iterations=2),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="complete the entry step")],
        tool_specs=[],
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert session_api.events == []


def test_default_runtime_parses_task_plan_trailer() -> None:
    response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text=(
            "I will track this plan.\n"
            '<task_plan>{"plan_id":"plan-1","objective":"Ship APD","steps":['
            '{"step_id":"inspect","description":"Inspect seams",'
            '"tool_families":["file"],"estimated_difficulty":"low"}'
            "]}</task_plan>"
        ),
        assistant_messages=[Message(role="assistant", content="placeholder")],
    )
    client = _FakeClient(response=response)
    runtime = DefaultAdaptiveToolLoopLLMRuntime.from_adapter(client)

    normalized = runtime.complete(
        messages=[Message(role="user", content="plan this")],
        tools=[],
        model="fake-model",
    )

    assert normalized.output_text == "I will track this plan."
    assert normalized.assistant_messages[-1].content == "I will track this plan."
    assert normalized.task_plan is not None
    assert normalized.task_plan["plan_id"] == "plan-1"
    assert normalized.task_plan["steps"][0]["tool_families"] == ["file"]


def test_default_runtime_parses_inline_task_plan_control_block() -> None:
    response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text=(
            "I will track this plan.\n"
            '<task_plan>{"plan_id":"plan-1","objective":"Ship APD","steps":['
            '{"step_id":"inspect","description":"Inspect seams",'
            '"tool_families":["file"],"estimated_difficulty":"low"}'
            "]}</task_plan>\n\n"
            "Step 1 is complete."
        ),
        assistant_messages=[Message(role="assistant", content="placeholder")],
    )
    client = _FakeClient(response=response)
    runtime = DefaultAdaptiveToolLoopLLMRuntime.from_adapter(client)

    normalized = runtime.complete(
        messages=[Message(role="user", content="plan this")],
        tools=[],
        model="fake-model",
    )

    assert normalized.output_text == "I will track this plan.\n\nStep 1 is complete."
    assert normalized.assistant_messages[-1].content == normalized.output_text
    assert normalized.task_plan is not None
    assert normalized.task_plan["plan_id"] == "plan-1"


def test_default_runtime_parses_plan_revision_trailer() -> None:
    response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text=(
            "I revised the plan.\n"
            '<plan_revision>{"plan_id":"plan-1","reason":"scope changed",'
            '"revised_steps":[{"step_id":"ship","description":"Ship it",'
            '"tool_families":["code"]}]}</plan_revision>'
        ),
    )
    client = _FakeClient(response=response)
    runtime = DefaultAdaptiveToolLoopLLMRuntime.from_adapter(client)

    normalized = runtime.complete(
        messages=[Message(role="user", content="revise")],
        tools=[],
        model="fake-model",
    )

    assert normalized.output_text == "I revised the plan."
    assert normalized.task_plan_revision is not None
    assert normalized.task_plan_revision["plan_id"] == "plan-1"
    assert normalized.task_plan_revision["reason"] == "scope changed"
    assert normalized.task_plan_revision["revised_steps"][0]["step_id"] == "ship"


@pytest.mark.parametrize(
    ("user_input", "target_tool", "target_arguments"),
    [
        (
            (
                "Research the current OpenMinion contributor guidance, verify it "
                "against the repository README, and report whether they agree."
            ),
            "file.read",
            {"path": "README.md"},
        ),
        (
            (
                "Research Acme staking, discover where its public state lives, "
                "inspect the current rate, and prepare changing it to 5 percent."
            ),
            "fixture.blockchain.action",
            {"intent": "inspect_and_prepare", "rate_percent": 5},
        ),
    ],
)
def test_general_act_route_composes_research_with_requested_action(
    user_input: str,
    target_tool: str,
    target_arguments: dict[str, Any],
) -> None:
    research_summary = "found canonical public evidence"
    target_summary = "verified the requested target action"
    final_text = "Research and target verification are complete."

    def _tool_call_response(
        *, call_id: str, name: str, arguments: dict[str, Any]
    ) -> LLMResponse:
        return LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
            finish_reason="tool_calls",
        )

    state = _state(tool_calls=4, llm_calls_max=6)
    decision = ActDecision(mode="act")
    route = resolve_working_act_route(
        decision=decision,
        state=state,
        default_act_profile=None,
        has_new_user_input=True,
    )
    apply_resolved_act_route(decision=decision, route=route)
    dispatch = build_internal_dispatch(
        SimpleNamespace(state=state, decision=decision, user_input=user_input)
    )

    assert route.act_profile == "general"
    assert isinstance(dispatch.handler, ActLoopMode)
    assert dispatch.decision.act_profile == "general"

    candidate_specs = _tool_specs(
        "web.search",
        target_tool,
        "web.fetch",
        "file.find",
        "file.search",
        "exec.run",
        "exec.status",
        "artifact.read",
        "time",
        "weather",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text='{"tool_ids":["web.search"]}',
            ),
            _tool_call_response(
                call_id="research",
                name="web.search",
                arguments={"query": user_input},
            ),
            _tool_call_response(
                call_id="request-target",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": target_tool},
            ),
            _tool_call_response(
                call_id="use-target",
                name=target_tool,
                arguments=target_arguments,
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text=final_text,
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Research and requested action both completed.",
                },
                finish_reason="stop",
            ),
        ]
    )
    shortlist = shortlist_tool_schemas(
        runtime=runtime,
        model="fake-model",
        user_messages=[Message(role="user", content=user_input)],
        tool_specs=candidate_specs,
        metadata={"purpose": "tool_schema_shortlist"},
    )
    loop_ctx = _LoopContext(
        state=state,
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary=research_summary,
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary=target_summary,
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset(spec.name for spec in candidate_specs),
            max_iterations=5,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content=user_input)],
        tool_specs=shortlist.active_tool_specs,
        requestable_tool_specs=shortlist.requestable_tool_specs,
    )

    assert shortlist.selected_tool_names == ("web.search",)
    assert runtime.calls[0]["tool_choice"] == "none"
    assert all(call["tool_choice"] == "auto" for call in runtime.calls[1:])
    first_loop_tools = {spec.name for spec in runtime.calls[1]["tools"]}
    assert TOOL_REQUEST_TOOL_NAME in first_loop_tools
    assert target_tool not in first_loop_tools
    assert any(
        target_tool in {spec.name for spec in call["tools"]}
        for call in runtime.calls[2:]
    )
    assert {command.tool_name for command in loop_ctx.commands} == {
        "web.search",
        target_tool,
    }
    assert any(
        research_summary in str(message.content)
        for call in runtime.calls[2:]
        for message in call["messages"]
        if message.role == "tool"
    )
    assert any(
        target_summary in str(message.content)
        for call in runtime.calls[2:]
        for message in call["messages"]
        if message.role == "tool"
    )
    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == final_text


def test_tool_request_activates_inactive_schema_for_next_loop_call() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="request-fetch",
                        name=TOOL_REQUEST_TOOL_NAME,
                        arguments={"name": "web.fetch"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="fetch",
                        name="web.fetch",
                        arguments={"url": "https://example.test"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Both requested files were read.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetched",
                    outputs={"url": "https://example.test"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.search", "web.fetch", "time"}),
            max_iterations=4,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="fetch the page")],
        tool_specs=_tool_specs("web.search"),
        requestable_tool_specs=_tool_specs("web.search", "web.fetch", "time"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["web.fetch"]
    assert [spec.name for spec in runtime.calls[0]["tools"]] == [
        "web.search",
        TOOL_REQUEST_TOOL_NAME,
        PLAN_TOOL_NAME,
    ]
    assert "web.fetch" in [spec.name for spec in runtime.calls[1]["tools"]]
    assert runtime.calls[1]["tool_choice"] == "auto"
    inactive_directories = [
        message
        for message in runtime.calls[1]["messages"]
        if message.role == "system"
        and message.meta.get("tool_schema_shortlisting") == "inactive_directory"
    ]
    assert len(inactive_directories) == 1
    assert "web.fetch" not in inactive_directories[0].content
    assert "time" in inactive_directories[0].content
    tool_messages = [
        message for message in runtime.calls[1]["messages"] if message.role == "tool"
    ]
    assert json.loads(tool_messages[-1].content)["outputs"] == {
        "tool_name": "web.fetch",
        "activated": True,
    }
    assert (
        outcome.state.scratchpad["tool_schema_shortlisting.initial_active_count"] == 1
    )
    assert outcome.state.scratchpad["tool_schema_shortlisting.max_active_count"] == 2
    assert (
        outcome.state.scratchpad["tool_schema_shortlisting.control_schema_count"] == 2
    )
    assert (
        outcome.state.scratchpad["tool_schema_shortlisting.inactive_directory_count"]
        == 1
    )
    assert (
        outcome.state.scratchpad["tool_schema_shortlisting.inactive_directory_bytes"]
        > 0
    )
    assert loop_ctx.state.budgets_remaining.tool_calls == 4
    assert outcome.final_text == "done"


def test_exact_inactive_tool_activates_before_dispatch() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="fetch",
                        name="web.fetch",
                        arguments={"url": "https://example.test"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The page was fetched.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2, llm_calls_max=3),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetched",
                    outputs={"url": "https://example.test"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="fetch the page")],
        tool_specs=_tool_specs("web.search"),
        requestable_tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["web.fetch"]
    assert "web.fetch" in [spec.name for spec in runtime.calls[1]["tools"]]
    assert outcome.state.scratchpad["tool_schema_shortlisting.requested_tools"] == [
        "web.fetch"
    ]


def test_visible_tool_cannot_bypass_profile_allowlist() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="fetch",
                        name="web.fetch",
                        arguments={"url": "https://example.test"},
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=2, llm_calls_max=2))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.search"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="fetch the page")],
        tool_specs=_tool_specs("web.fetch"),
        requestable_tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_DISALLOWED_TOOL
    assert outcome.tool_name == "web.fetch"
    assert "web.search" in outcome.allowed_tools
    assert "web.fetch" not in outcome.allowed_tools
    assert loop_ctx.commands == []


def test_direct_tool_clamp_preserves_seeded_tool_request() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="request-write",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": "file.write"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="write",
                        name="file.write",
                        arguments={"path": "slug.py", "content": "pass\n"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=3, llm_calls_max=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote slug.py",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.write"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="create slug.py")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="create slug.py")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.write",),
                requested_batch_signature="",
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("file.write"),
        requestable_tool_specs=_tool_specs("file.write"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["file.write"]
    request_messages = [
        message for message in runtime.calls[0]["messages"] if message.role == "tool"
    ]
    assert json.loads(request_messages[-1].content)["outputs"] == {
        "tool_name": "file.write",
        "activated": False,
    }


def test_direct_tool_clamp_does_not_leave_mismatched_seed_call_unpaired() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="cannot continue",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=2, llm_calls_max=3))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.write"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="create slug.py")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="create slug.py")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.write",),
                requested_batch_signature="",
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("file.write"),
        seed_response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[ToolCall(id="wrong", name="exec.run", arguments={})],
            finish_reason="tool_calls",
        ),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_REQUESTED_TOOL_NOT_EXECUTED
    assert not any(
        message.tool_calls
        for message in runtime.calls[0]["messages"]
        if message.role == "assistant"
    )


def test_tool_request_rejects_malformed_arguments_before_activation() -> None:
    requestable = {spec.name: spec for spec in _tool_specs("web.fetch")}
    for arguments in (
        {"name": 7},
        {"name": "web.fetch", "terminal_after_success": "yes"},
        {"name": "web.fetch", "extra": True},
    ):
        active_names: set[str] = set()
        active_specs: list[ToolSpec] = []
        raw_name = arguments.get("name")
        result, activated = _tool_request_result(
            requested_name=raw_name.strip() if isinstance(raw_name, str) else "",
            active_tool_names=active_names,
            requestable_specs_by_name=requestable,
            active_tool_specs=active_specs,
            arguments=arguments,
        )

        assert activated is False
        assert result.error is not None
        assert result.error.code == "TOOL_REQUEST_INVALID_ARGUMENTS"
        assert active_names == set()
        assert active_specs == []


def test_tool_request_normalizes_json_boolean_string_before_activation() -> None:
    requestable = {spec.name: spec for spec in _tool_specs("web.fetch")}
    active_names: set[str] = set()
    active_specs: list[ToolSpec] = []

    result, activated = _tool_request_result(
        requested_name="web.fetch",
        active_tool_names=active_names,
        requestable_specs_by_name=requestable,
        active_tool_specs=active_specs,
        arguments={"name": "web.fetch", "terminal_after_success": "false"},
    )

    assert activated is True
    assert result.status == "success"
    assert active_names == {"web.fetch"}
    assert [spec.name for spec in active_specs] == [
        "web.fetch",
        TOOL_REQUEST_TOOL_NAME,
    ]


def test_runtime_scope_excludes_loop_control_tools() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "No tools were needed.",
                },
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=1, llm_calls_max=1))
    loop_ctx._runner = SimpleNamespace(
        tool_api=SimpleNamespace(
            is_tool_allowed=lambda name: name == "web.search",
        )
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="answer directly")],
        tool_specs=_tool_specs("web.search"),
        requestable_tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [spec.name for spec in runtime.calls[0]["tools"]] == ["web.search"]


def test_generic_file_request_recovers_with_exact_active_file_tool() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="request-file",
                        name=TOOL_REQUEST_TOOL_NAME,
                        arguments={"name": "file"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="list-files",
                        name="file.list_dir",
                        arguments={"path": "."},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The directory was listed.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="listed",
                    outputs={"entries": []},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.list_dir", "file.read", "file.write"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="list the workspace")],
        tool_specs=_tool_specs("file.list_dir"),
        requestable_tool_specs=_tool_specs(
            "file.list_dir",
            "file.read",
            "file.write",
        ),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["file.list_dir"]
    first_tools = [spec.name for spec in runtime.calls[0]["tools"]]
    second_tools = [spec.name for spec in runtime.calls[1]["tools"]]
    assert first_tools == second_tools
    assert "file.list_dir" in second_tools
    request_result = next(
        message for message in runtime.calls[1]["messages"] if message.role == "tool"
    )
    assert json.loads(request_result.content)["error"]["code"] == (
        "TOOL_REQUEST_UNAVAILABLE"
    )
    assert outcome.final_text == "done"


def test_terminal_tool_request_uses_existing_direct_tool_closure() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="request-time",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": "time", "terminal_after_success": True},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="time",
                        name="time",
                        arguments={"timezone": "UTC"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The current UTC time is 09:10.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="time",
                    args={"timezone": "UTC"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="09:10 UTC",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"time"}),
            max_iterations=4,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Tell me the UTC time")],
        tool_specs=[],
        requestable_tool_specs=_tool_specs("time"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "The current UTC time is 09:10."
    assert [command.tool_name for command in loop_ctx.commands] == ["time"]
    assert [spec.name for spec in runtime.calls[0]["tools"]] == ["time"]
    assert [spec.name for spec in runtime.calls[1]["tools"]] == ["time"]
    assert runtime.calls[1]["tool_choice"] == "none"
    assert outcome.state.scratchpad["tool_schema_shortlisting.terminal_tool"] == (
        "time"
    )


def test_terminal_watch_tool_request_retries_missing_outcome() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="request-read",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": "file.read", "terminal_after_success": True},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="read",
                        name="file.read",
                        arguments={"path": "release-status.json"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Status is ready; no alert.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Status is ready; no alert.",
                watch_outcome={
                    "condition_met": False,
                    "summary": "Status is ready; no alert.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read",
                    args={"path": "release-status.json"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary='{"status":"ready"}',
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read"}),
            max_iterations=5,
            profile_name="watch_check_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Check release status")],
        tool_specs=[],
        requestable_tool_specs=_tool_specs("file.read"),
        seed_response=seed_response,
    )

    assert len(runtime.calls) == 3
    assert outcome.watch_condition_met is False
    assert outcome.watch_summary == "Status is ready; no alert."


@pytest.mark.parametrize(
    ("executions", "satisfied", "prior_scope", "pending_job"),
    [
        ([("time", "success")], True, None, False),
        ([], False, None, False),
        ([("file.read", "success")], False, None, False),
        ([("time", "failed")], False, None, False),
        ([("time", "success"), ("time", "failed")], False, None, False),
        ([], False, "", False),
        ([], False, "previous-turn", False),
        ([], True, "current-turn", False),
        ([("exec.run", "success")], False, None, True),
    ],
)
def test_late_terminal_request_uses_latest_matching_execution(
    executions: list[tuple[str, str]],
    satisfied: bool,
    prior_scope: str | None,
    pending_job: bool,
) -> None:
    answer = "2026-09-19T10:00:00Z"
    requested_name = "exec.run" if pending_job else "time"
    initial_state = AdaptiveToolLoopState()
    if prior_scope is not None:
        initial_state.scratchpad["adaptive.tool_results"] = [
            {
                "tool_name": "time",
                "ok": True,
                "turn_scope_id": prior_scope,
                "job_pending": False,
            }
        ]
    responses = [
        LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[
                ToolCall(
                    id=f"execute-{index}",
                    name=name,
                    arguments={"timezone": "UTC" if index == 0 else "GMT"},
                )
            ],
            finish_reason="tool_calls",
        )
        for index, (name, _) in enumerate(executions)
    ]
    responses.append(
        LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            tool_calls=[
                ToolCall(
                    id="terminal-time",
                    name=TOOL_REQUEST_TOOL_NAME,
                    arguments={"name": requested_name, "terminal_after_success": True},
                )
            ],
            finish_reason="tool_calls",
        )
    )
    responses.extend(
        LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=answer,
            finish_reason="stop",
        )
        for _ in range(2)
    )
    runtime = _FakeRuntime(responses=responses)
    loop_ctx = _LoopContext(
        state=_state(tool_calls=8, llm_calls_max=10, trace_id="current-turn"),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(tool_name=name, args={}),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status=status,
                    summary=answer if status == "success" else "tool failed",
                ),
                job=JobHandle(
                    task_id="pending-task",
                    command_id="pending-command",
                    provider="tool",
                    status="pending",
                )
                if pending_job
                else None,
            )
            for name, status in executions
        ],
    )
    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=AdaptiveToolLoopProfile(
            mode_name="act_adaptive",
            stop_on_job_pending=False,
            allowed_tools=frozenset({"time", "file.read", "exec.run"}),
            max_iterations=8,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Return current UTC")],
        tool_specs=_tool_specs("time", "file.read", "exec.run"),
        requestable_tool_specs=_tool_specs("time", "file.read", "exec.run"),
        initial_state=initial_state,
    )

    assert [command.tool_name for command in loop_ctx.commands] == [
        name for name, _ in executions
    ]
    assert outcome.state.direct_tool_requested_batch_satisfied is satisfied
    if satisfied:
        assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
        assert outcome.final_text == answer
        assert runtime.calls[-1]["tool_choice"] == "none"
    else:
        assert outcome.termination_reason == ADAPTIVE_TERM_REQUESTED_TOOL_NOT_EXECUTED
        assert "requested tool was not executed" in outcome.error_message.lower()


def test_failed_terminal_tool_request_reopens_normal_recovery() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="request-submit",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": "exec.submit", "terminal_after_success": True},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="submit",
                        name="exec.submit",
                        arguments={"session_id": "main"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="request-run",
                        name=TOOL_REQUEST_TOOL_NAME,
                        arguments={
                            "name": "exec.run",
                            "terminal_after_success": False,
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="run",
                        name="exec.run",
                        arguments={"command": "python -m pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="result: validation passed",
                finalization_status={"status": "final_answer"},
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="exec.submit",
                    args={"session_id": "main"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="session not found",
                    error=ActionError(
                        code="NOT_FOUND",
                        message="session not found",
                    ),
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="exec.run",
                    args={"command": "python -m pytest -q"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="1 passed",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "exec.submit"}),
            max_iterations=6,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run the tests")],
        tool_specs=[],
        requestable_tool_specs=_tool_specs("exec.run", "exec.submit"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "result: validation passed"
    assert [command.tool_name for command in loop_ctx.commands] == [
        "exec.submit",
        "exec.run",
    ]
    assert outcome.state.direct_tool_turn is None
    assert (
        outcome.state.scratchpad["tool_schema_shortlisting.failed_terminal_tool"]
        == "exec.submit"
    )


def test_terminal_tool_request_reopens_when_model_continues_with_tools() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="request-read",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": "file.read", "terminal_after_success": True},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="read",
                        name="file.read",
                        arguments={"path": "report.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="suppressed-write-request",
                        name=TOOL_REQUEST_TOOL_NAME,
                        arguments={
                            "name": "file.write",
                            "terminal_after_success": False,
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="write-request",
                        name=TOOL_REQUEST_TOOL_NAME,
                        arguments={
                            "name": "file.write",
                            "terminal_after_success": False,
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="write",
                        name="file.write",
                        arguments={"path": "report.py", "content": "fixed"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Read and updated report.py.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The requested file was read and updated.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=8, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read", args={"path": "report.py"}
                ),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="source"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.write",
                    args={"path": "report.py", "content": "fixed"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="updated"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read", "file.write"}),
            max_iterations=8,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Read and fix report.py")],
        tool_specs=[],
        requestable_tool_specs=_tool_specs("file.read", "file.write"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Read and updated report.py."
    assert [command.tool_name for command in loop_ctx.commands] == [
        "file.read",
        "file.write",
    ]
    assert runtime.calls[1]["tool_choice"] == "none"
    assert runtime.calls[2]["tool_choice"] == "auto"
    assert (
        outcome.state.scratchpad["tool_schema_shortlisting.reopened_terminal_tool"]
        == "file.read"
    )
    assert "tool_choice_none_retry_used" not in outcome.state.scratchpad


def test_terminal_tool_closure_retries_marked_response_once() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="request-time",
                name=TOOL_REQUEST_TOOL_NAME,
                arguments={"name": "time", "terminal_after_success": True},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=[
                    ToolCall(
                        id="time",
                        name="time",
                        arguments={"timezone": "UTC"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="display fallback",
                empty_payload_recovered=True,
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The current UTC time is 09:10.",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="time",
                    args={"timezone": "UTC"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="09:10 UTC",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"time"}),
            max_iterations=4,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Tell me the UTC time")],
        tool_specs=[],
        requestable_tool_specs=_tool_specs("time"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "The current UTC time is 09:10."
    assert len(runtime.calls) == 3
    assert runtime.calls[1]["tool_choice"] == "none"
    assert runtime.calls[2]["tool_choice"] == "none"


def test_engine_confident_complete_exits_early_with_final_text() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="All done.",
                confident_complete={
                    "complete": True,
                    "reasoning": "Verified enough evidence to stop.",
                },
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the task")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_CONFIDENT_COMPLETE
    assert outcome.final_text == "All done."
    assert outcome.confident_complete_reasoning == "Verified enough evidence to stop."
    assert outcome.telemetry_payload()["adaptive.termination_reason"] == (
        ADAPTIVE_TERM_CONFIDENT_COMPLETE
    )
    assert any(
        message.role == "system"
        and "structured confident_complete signal" in message.content
        for message in runtime.calls[0]["messages"]
    )


def test_engine_pending_turn_context_trailer_is_recorded_on_final_text() -> None:
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=(
                "I found Oakland from your IP. Would you like me to get the current "
                "weather in Oakland for you?\n<pending_turn_context>"
                '{"original_user_request": "tell me your location like ip and city?", '
                '"active_work_summary": "If the user agrees, provide current weather for Oakland.", '
                '"known_context": {"location": "Oakland", "region": "California"}, '
                '"missing_fields": [], "artifact_refs": [], "response_preferences": {}}'
                "</pending_turn_context>"
            ),
            finish_reason="stop",
        )
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=2))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"location.get"})),
        runtime=DefaultAdaptiveToolLoopLLMRuntime(client),
        model="fake-model",
        initial_messages=[
            Message(role="user", content="tell me your location like ip and city?")
        ],
        tool_specs=_tool_specs("location.get"),
    )

    assert outcome.final_text == (
        "I found Oakland from your IP. Would you like me to get the current weather in Oakland for you?"
    )
    assert outcome.pending_turn_context == {
        "original_user_request": "tell me your location like ip and city?",
        "active_work_summary": "If the user agrees, provide current weather for Oakland.",
        "known_context": {"location": "Oakland", "region": "California"},
        "missing_fields": [],
        "artifact_refs": [],
        "response_preferences": {},
    }
    assert outcome.telemetry_payload()["pending_turn_context"]["known_context"] == {
        "location": "Oakland",
        "region": "California",
    }
    assert any(
        message.role == "system"
        and "structured pending_turn_context signal" in message.content
        for message in client.calls[0]["messages"]
    )


def test_engine_emits_structured_turn_progress_payloads() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="location.get", arguments={}),
                ],
                usage=UsageInfo(input_tokens=400, output_tokens=400, total_tokens=800),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                usage=UsageInfo(
                    input_tokens=300,
                    output_tokens=400,
                    total_tokens=700,
                ),
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=2),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="location ok",
                    outputs={"city": "Seattle"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"location.get"}), max_iterations=12),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="where am i?")],
        tool_specs=_tool_specs("location.get"),
    )

    status_payloads = [item.get("payload") or {} for item in loop_ctx.statuses]
    assert any(
        payload.get("turn.llm_call_count") == 1
        and payload.get("total_tokens_used") == 0
        and payload.get("turn.progress_phase") == "thinking..."
        for payload in status_payloads
    )
    assert any(
        payload.get("turn.llm_call_count") == 1
        and payload.get("total_tokens_used") == 800
        and payload.get("total_input_tokens_used") == 400
        and payload.get("total_output_tokens_used") == 400
        and payload.get("turn.tool_name") == "location.get"
        for payload in status_payloads
    )
    assert outcome.telemetry_payload()["total_tokens_used"] == 1500
    assert outcome.telemetry_payload()["total_input_tokens_used"] == 700
    assert outcome.telemetry_payload()["total_output_tokens_used"] == 800


def test_engine_confident_complete_without_final_text_continues() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                confident_complete={
                    "complete": True,
                    "reasoning": "I think this is done.",
                },
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Now with the real answer.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"}), max_iterations=3),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the task")],
        tool_specs=_tool_specs("file.read"),
    )

    assert len(runtime.calls) == 2
    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Now with the real answer."
    retry_messages = runtime.calls[1]["messages"]
    assert any(
        message.role == "system" and "without a final answer" in message.content
        for message in retry_messages
    )


def test_engine_unexecutable_tool_envelope_retries_for_plain_text() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text=(
                    "[system: UNEXECUTABLE_TOOL_ENVELOPE]\n"
                    "The model generated a tool envelope that could not be executed.\n"
                    "Target: unknown\nReason: unparseable"
                ),
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Plain text answer after envelope retry.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"}), max_iterations=3),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish with plain text")],
        tool_specs=_tool_specs("file.read"),
    )

    assert len(runtime.calls) == 2
    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Plain text answer after envelope retry."
    retry_messages = runtime.calls[1]["messages"]
    assert any(
        message.role == "system"
        and "unexecutable tool envelope" in message.content.lower()
        for message in retry_messages
    )


def test_engine_confident_complete_with_tool_calls_prefers_tools() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Done, but also one more tool.",
                confident_complete={
                    "complete": True,
                    "reasoning": "Likely complete after one final check.",
                },
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.read",
                        arguments={"path": "README.md"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Verified and complete.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                    outputs={"content": "ok"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the task")],
        tool_specs=_tool_specs("file.read"),
    )

    assert [command.tool_name for command in loop_ctx.commands] == ["file.read"]
    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Verified and complete."


def test_engine_watch_outcome_is_recorded_on_final_text() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Deployment is unhealthy.",
                watch_outcome={
                    "condition_met": True,
                    "summary": "Deployment is unhealthy.",
                },
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=2))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.fetch", "time"}),
            max_iterations=3,
            profile_name="watch_check_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="check the deployment")],
        tool_specs=_tool_specs("web.fetch", "time"),
    )

    assert outcome.final_text == "Deployment is unhealthy."
    assert outcome.watch_condition_met is True
    assert outcome.watch_summary == "Deployment is unhealthy."
    assert outcome.telemetry_payload()["watch.condition_met"] is True
    assert any(
        message.role == "system"
        and "structured watch_outcome signal" in message.content
        for message in runtime.calls[0]["messages"]
    )


def test_engine_watch_check_retries_once_when_outcome_is_missing() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Deployment is healthy.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Deployment is healthy.",
                watch_outcome={
                    "condition_met": False,
                    "summary": "Deployment is healthy.",
                },
                finish_reason="stop",
            ),
        ]
    )
    state = _state(tool_calls=2)
    state.module_state["watch_subscription"] = {
        "alert_condition": "deployment health is not healthy"
    }
    loop_ctx = _LoopContext(state=state)

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.fetch", "time"}),
            max_iterations=3,
            profile_name="watch_check_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="check the deployment")],
        tool_specs=_tool_specs("web.fetch", "time"),
    )

    assert len(runtime.calls) == 2
    assert outcome.final_text == "Deployment is healthy."
    assert outcome.watch_condition_met is False
    assert outcome.watch_summary == "Deployment is healthy."
    assert any(
        message.role == "system" and "<watch_outcome>" in message.content
        for message in runtime.calls[1]["messages"]
    )
    assert any(
        message.role == "user"
        and '"alert_condition": "deployment health is not healthy"' in message.content
        for message in runtime.calls[1]["messages"]
    )
    assert not any(
        message.role == "system"
        and "deployment health is not healthy" in message.content
        for message in runtime.calls[1]["messages"]
    )


def test_watch_outcome_text_trailer_normalizes_to_typed_signal() -> None:
    from openminion.modules.brain.loop.tools.runtime import (
        _normalize_watch_outcome_response,
    )

    response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text=(
            "Deployment is healthy.\n"
            '<watch_outcome>{"condition_met":false,'
            '"summary":"Deployment is healthy."}</watch_outcome>'
        ),
        finish_reason="stop",
    )

    normalized = _normalize_watch_outcome_response(response)

    assert normalized.output_text == "Deployment is healthy."
    assert normalized.watch_outcome == {
        "condition_met": False,
        "summary": "Deployment is healthy.",
    }


def test_engine_watch_action_turn_uses_standard_completion_without_watch_outcome() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Restarted the deployment and verified the pods are healthy.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=2))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.write", "exec.run", "web.fetch"}),
            max_iterations=3,
            profile_name="watch_action_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content="Run kubectl rollout restart deployment/app")
        ],
        tool_specs=_tool_specs("file.write", "exec.run", "web.fetch"),
    )

    assert (
        outcome.final_text
        == "Restarted the deployment and verified the pods are healthy."
    )
    assert outcome.watch_condition_met is None
    assert any(
        message.role == "system" and "watch-triggered action turns" in message.content
        for message in runtime.calls[0]["messages"]
    )
    assert not any(
        message.role == "system"
        and str(message.content or "").strip().startswith("For watch-check turns")
        for message in runtime.calls[0]["messages"]
    )


def test_engine_session_work_summary_is_recorded_on_final_text() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Implemented authentication flow.",
                session_work_summary={
                    "summary": (
                        "Built authentication flow in auth.py and added login tests. "
                        "Next step is wiring token refresh into the API client."
                    )
                },
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=2))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the auth work")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.final_text == "Implemented authentication flow."
    assert outcome.session_work_summary is not None
    assert "Built authentication flow in auth.py" in outcome.session_work_summary
    assert outcome.telemetry_payload()["session_work_summary"].startswith(
        "Built authentication flow"
    )
    assert any(
        message.role == "system"
        and "structured session_work_summary signal" in message.content
        for message in runtime.calls[0]["messages"]
    )


def test_engine_delegation_result_summary_is_recorded_for_child_turn() -> None:
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=(
                "Validated the payment retry path."
                "\n<delegation_result_summary>"
                '{"summary": "Validated retry behavior and produced a short report.", '
                '"artifacts_produced": ["artifact://retry-report"], "status": "complete"}'
                "</delegation_result_summary>"
            ),
            finish_reason="stop",
        )
    )
    state = _state(tool_calls=2)
    state.module_state = {
        "delegation": {
            "enabled": True,
            "parent_context": {
                "summary": "Parent narrowed the issue to payment retries.",
                "artifacts": ["artifact://payment-log"],
                "intent_id": "intent-payments",
            },
        }
    }
    loop_ctx = _LoopContext(state=state)

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=DefaultAdaptiveToolLoopLLMRuntime(client),
        model="fake-model",
        initial_messages=[Message(role="user", content="validate delegated task")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.final_text == "Validated the payment retry path."
    assert outcome.delegation_result_summary == {
        "summary": "Validated retry behavior and produced a short report.",
        "artifacts_produced": ["artifact://retry-report"],
        "status": "complete",
    }
    assert (
        outcome.telemetry_payload()["delegation_result_summary"]["summary"]
        == "Validated retry behavior and produced a short report."
    )
    assert any(
        message.role == "system"
        and "structured delegation_result_summary signal" in message.content
        and "<delegation_result_summary>" in message.content
        for message in client.calls[0]["messages"]
    )
    assert any(
        message.role == "system" and "[PARENT CONTEXT]" in message.content
        for message in client.calls[0]["messages"]
    )


def test_engine_meta_rule_preference_trailer_is_recorded_without_mutating_profile() -> (
    None
):
    profile = _profile(allowed_tools=frozenset({"file.read"}), max_iterations=4)
    client = _FakeClient(
        response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text=(
                "I'll use three retries for broad search tasks next time.\n"
                "<meta_rule_preference>"
                '{"rule": "search_retry_count", "preferred_value": 3, '
                '"reasoning": "Broad web queries often need extra retry headroom."}'
                "</meta_rule_preference>"
            ),
            finish_reason="stop",
        )
    )
    runtime = DefaultAdaptiveToolLoopLLMRuntime(client)
    loop_ctx = _LoopContext(state=_state(tool_calls=2))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=profile,
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="finish the task")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert (
        outcome.final_text == "I'll use three retries for broad search tasks next time."
    )
    assert outcome.meta_rule_preference == {
        "rule": "search_retry_count",
        "preferred_value": 3,
        "reasoning": "Broad web queries often need extra retry headroom.",
    }
    assert outcome.telemetry_payload()["meta_rule_preference"]["rule"] == (
        "search_retry_count"
    )
    assert profile.max_iterations == 4
    assert any(
        message.role == "system"
        and "structured meta_rule_preference signal" in message.content
        for message in client.calls[0]["messages"]
    )


def test_engine_memory_consolidation_decisions_are_recorded_on_final_text() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Consolidation completed.",
                memory_consolidation=MemoryConsolidationResult(
                    decisions=[
                        {
                            "candidate_id": "cand-1",
                            "action": "promote",
                            "reasoning": "High value lesson.",
                        },
                        {
                            "candidate_id": "cand-2",
                            "action": "defer",
                            "reasoning": "Need more evidence.",
                        },
                    ]
                ).model_dump(mode="json"),
            )
        ]
    )
    ctx = _LoopContext(state=_state())
    ctx.state.module_state = {
        "memory_consolidation": {
            "enabled": True,
            "candidates": [
                {
                    "candidate_id": "cand-1",
                    "record_type": "fact",
                    "content_preview": "Remember preferred deploy region is us-west-2.",
                }
            ],
        }
    }

    outcome = run_adaptive_tool_loop(
        ctx,
        profile=_profile(allowed_tools=frozenset()),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="consolidate memory")],
        tool_specs=[],
    )

    assert outcome.final_text == "Consolidation completed."
    assert outcome.memory_consolidation_decisions == [
        {
            "candidate_id": "cand-1",
            "action": "promote",
            "reasoning": "High value lesson.",
        },
        {
            "candidate_id": "cand-2",
            "action": "defer",
            "reasoning": "Need more evidence.",
        },
    ]
    assert any(
        message.role == "system"
        and "structured memory_consolidation signal" in message.content
        for message in runtime.calls[0]["messages"]
    )


def test_engine_discards_stale_snapshot_from_previous_trace_and_executes_tool() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="weather",
                        arguments={"location": "San Francisco"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="sunny",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, trace_id="trace-weather-new"),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="72F and sunny",
                ),
            )
        ],
    )
    loop_ctx.state.module_state = {
        "adaptive_loop": LoopSnapshot(
            turn_scope_id="trace-weather-old",
            iteration_index=7,
            message_transcript=[],
            tool_call_history=[],
            budgets_consumed={"llm_calls": 4, "tool_calls": 4},
            profile_name="shared_adaptive_test",
            model="fake-model",
            allowed_tools=frozenset({"weather"}),
        ).to_dict()
    }

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"weather"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="weather in San Francisco")],
        tool_specs=_tool_specs("weather"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["weather"]
    assert outcome.state.scratchpad["resumed_from_snapshot"] is False
    snapshot = (loop_ctx.state.module_state or {}).get("adaptive_loop") or {}
    assert snapshot["turn_scope_id"] == "trace-weather-new"


def test_engine_forces_answer_only_closure_after_requested_direct_tool_batch() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="file.list_dir",
                arguments={"path": "/repo/openminion"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="file.list_dir",
                        arguments={"path": "/repo/openminion/src"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The top-level entries are src, tests, and pyproject.toml.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="listed root",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.list_dir"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user", content='tool file.list_dir {"path":"/repo/openminion"}'
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool file.list_dir {"path":"/repo/openminion"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.list_dir",),
                requested_batch_signature=semantic_batch_signature(
                    list(seed_response.tool_calls)
                ),
            ),
        ),
        tool_specs=_tool_specs("file.list_dir"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text.startswith("The top-level entries are")
    assert [command.args["path"] for command in loop_ctx.commands] == [
        "/repo/openminion"
    ]
    assert runtime.calls[1]["tool_choice"] == "none"
    assert any(
        "already completed successfully" in str(getattr(message, "content", "") or "")
        for message in runtime.calls[1]["messages"]
        if getattr(message, "role", "") == "system"
    )


def test_engine_forces_answer_only_closure_for_requested_direct_multi_tool_batch() -> (
    None
):
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(id="call-1", name="time", arguments={}),
            ToolCall(
                id="call-2",
                name="file.read",
                arguments={"path": "/repo/openminion/README.md"},
            ),
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="file.list_dir",
                        arguments={"path": "/repo/openminion/src"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The time is 10:00 and README.md starts with project docs.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="10:00",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="README contents",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"time", "file.read", "file.list_dir"})
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content="tool time {} + file.read README")
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="tool time {} + file.read README")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("time", "file.read"),
                requested_batch_signature=semantic_batch_signature(
                    list(seed_response.tool_calls)
                ),
            ),
        ),
        tool_specs=_tool_specs("time", "file.read", "file.list_dir"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert "README.md" in outcome.final_text
    assert [command.tool_name for command in loop_ctx.commands] == [
        "time",
        "file.read",
    ]
    assert runtime.calls[1]["tool_choice"] == "none"


def test_engine_marks_direct_tool_request_satisfied_from_executed_command_args() -> (
    None
):
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="weather",
                arguments={"location": "San Francisco"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="San Francisco is 51F and sunny.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="weather",
                    args={"location": "san francisco"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="51F and sunny",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"weather"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content='tool weather {"location":"san francisco"}')
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool weather {"location":"san francisco"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("weather",),
                requested_batch_signature=semantic_batch_signature(
                    [
                        ToolCall(
                            id="requested",
                            name="weather",
                            arguments={"location": "san francisco"},
                        )
                    ]
                ),
            ),
        ),
        tool_specs=_tool_specs("weather"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert "San Francisco" in outcome.final_text
    assert all(
        call["tool_choice"] != "none"
        or any(
            "completed successfully" in str(getattr(message, "content", "") or "")
            for message in call["messages"]
            if getattr(message, "role", "") == "system"
        )
        for call in runtime.calls
    )


def test_engine_does_not_force_direct_tool_closure_before_requested_batch_succeeds() -> (
    None
):
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="file.list_dir",
                arguments={"path": "/repo/openminion"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(responses=[])
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="permission denied",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.list_dir"}),
            allow_llm_recovery_after_tool_failure=False,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user", content='tool file.list_dir {"path":"/repo/openminion"}'
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool file.list_dir {"path":"/repo/openminion"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.list_dir",),
                requested_batch_signature=semantic_batch_signature(
                    list(seed_response.tool_calls)
                ),
            ),
        ),
        tool_specs=_tool_specs("file.list_dir"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
    assert runtime.calls == []


def test_direct_tool_turn_failed_tool_result_skips_llm_recovery() -> None:
    runtime = _FakeRuntime(responses=[])
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="path does not exist: /repo/missing.txt",
                    error=ActionError(
                        code="NOT_FOUND",
                        message="path does not exist: /repo/missing.txt",
                    ),
                ),
            )
        ],
    )
    requested_call = ToolCall(
        id="call-1",
        name="file.read",
        arguments={"path": "/repo/missing.txt"},
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read"}),
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Read file /repo/missing.txt")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="Read file /repo/missing.txt")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.read",),
                requested_batch_signature=semantic_batch_signature([requested_call]),
                requested_calls=(requested_call,),
            ),
        ),
        tool_specs=_tool_specs("file.read"),
        seed_response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text="",
            tool_calls=[requested_call],
            finish_reason="tool_calls",
        ),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
    assert outcome.action_result is not None
    assert outcome.action_result.error is not None
    assert outcome.action_result.error.code == "NOT_FOUND"
    assert runtime.calls == []


def test_operator_denial_stops_before_llm_recovery() -> None:
    runtime = _FakeRuntime(responses=[])
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="Tool execution denied by operator",
                    error=ActionError(
                        code="POLICY_DENIED",
                        message="Tool execution denied by operator.",
                        details={"reason": "operator_denied"},
                    ),
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"skill.ingest"}),
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Save this as a skill")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="Save this as a skill")]
        ),
        tool_specs=_tool_specs("skill.ingest"),
        seed_response=LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text="",
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="skill.ingest",
                    arguments={"name": "Denied Skill", "markdown": "# Denied"},
                )
            ],
            finish_reason="tool_calls",
        ),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
    assert outcome.action_result is not None
    assert outcome.action_result.error is not None
    assert outcome.action_result.error.details == {"reason": "operator_denied"}
    assert runtime.calls == []


def test_engine_clamps_overexpanded_initial_direct_tool_batch_to_requested_call() -> (
    None
):
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="file.list_dir",
                arguments={"path": "/repo/openminion"},
            ),
            ToolCall(
                id="call-2",
                name="file.read",
                arguments={"path": "/repo/openminion/README.md"},
            ),
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="file.read",
                        arguments={"path": "/repo/openminion/README.md"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The repository root contains src, tests, and docs.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="listed root",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.list_dir", "file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user", content='tool file.list_dir {"path":"/repo/openminion"}'
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool file.list_dir {"path":"/repo/openminion"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.list_dir",),
                requested_batch_signature=semantic_batch_signature(
                    [
                        ToolCall(
                            id="requested",
                            name="file.list_dir",
                            arguments={"path": "/repo/openminion"},
                        )
                    ]
                ),
            ),
        ),
        tool_specs=_tool_specs("file.list_dir", "file.read"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["file.list_dir"]
    assert runtime.calls[1]["tool_choice"] == "none"
    assistant_calls = [
        call
        for message in outcome.state.messages
        if message.role == "assistant"
        for call in message.tool_calls
    ]
    assert [call.id for call in assistant_calls] == ["call-1"]
    assert [
        message.tool_call_id
        for message in outcome.state.messages
        if message.role == "tool"
    ] == ["call-1"]


def test_engine_clamps_single_direct_tool_call_to_explicit_requested_args() -> None:
    requested_call = ToolCall(
        id="requested",
        name="weather",
        arguments={"location": "san francisco"},
    )
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="weather",
                arguments={"location": "San Francisco"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="San Francisco is 55F and clear.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="San Francisco, United States: 10.2°C, clear.",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"weather"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content='tool weather {"location":"san francisco"}',
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool weather {"location":"san francisco"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("weather",),
                requested_batch_signature=semantic_batch_signature([requested_call]),
                requested_calls=(requested_call,),
            ),
        ),
        tool_specs=_tool_specs("weather"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["weather"]
    assert loop_ctx.commands[0].args == {"location": "san francisco"}
    assert outcome.state.direct_tool_requested_batch_satisfied is True


def test_engine_preserves_direct_tool_requested_inputs_when_clamping() -> None:
    requested_call = SimpleNamespace(
        id="requested",
        name="file.write",
        arguments={"path": "README.md", "content": "ok"},
        inputs={
            "confirmation_source": "policy_replay",
            "confirmation_grant_id": "grant-123",
        },
    )
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="file.write",
                arguments={"path": "README.md", "content": "different"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Wrote README.md.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote README.md",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.write"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="write README.md")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="write README.md")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.write",),
                requested_batch_signature=semantic_batch_signature([requested_call]),
                requested_calls=(requested_call,),
            ),
        ),
        tool_specs=_tool_specs("file.write"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.tool_name for command in loop_ctx.commands] == ["file.write"]
    assert loop_ctx.commands[0].args == {"path": "README.md", "content": "ok"}
    assert loop_ctx.commands[0].inputs == {
        "confirmation_source": "policy_replay",
        "confirmation_grant_id": "grant-123",
    }


def test_engine_accepts_zero_arg_direct_tool_execution_without_runtime_arg_echo() -> (
    None
):
    requested_call = ToolCall(
        id="requested",
        name="location",
        arguments={},
    )
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="location",
                arguments={},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="You appear to be in Seattle, Washington.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="Location (identity.default): Seattle, Washington, United States",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"location"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content="tool location {}",
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content="tool location {}",
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("location",),
                requested_batch_signature=semantic_batch_signature([requested_call]),
                requested_calls=(requested_call,),
            ),
        ),
        tool_specs=_tool_specs("location"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "You appear to be in Seattle, Washington."
    assert [command.tool_name for command in loop_ctx.commands] == ["location"]
    assert loop_ctx.commands[0].args == {}
    assert outcome.state.direct_tool_requested_batch_satisfied is True


def test_engine_preserves_homogeneous_file_write_batch_after_single_requested_call() -> (
    None
):
    requested_call = ToolCall(
        id="call-1",
        name="file.write",
        arguments={
            "path": "/tmp/workspace/tests/__init__.py",
            "content": '"""Tests."""',
        },
    )
    expanded_batch = [
        ToolCall(
            id="call-2",
            name="file.write",
            arguments={
                "path": "/tmp/workspace/pyproject.toml",
                "content": "[project]\nname='task-summary'\n",
            },
        ),
        ToolCall(
            id="call-3",
            name="file.write",
            arguments={
                "path": "/tmp/workspace/tests/__init__.py",
                "content": '"""Tests."""',
            },
        ),
    ]
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=expanded_batch,
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Created the files.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.write",
                    args=dict(expanded_batch[0].arguments),
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote pyproject",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.write",
                    args=dict(expanded_batch[1].arguments),
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote tests init",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.write"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="write the project files")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="write the project files")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.write",),
                requested_calls=(requested_call,),
                requested_batch_signature=semantic_batch_signature([requested_call]),
            ),
        ),
        tool_specs=_tool_specs("file.write"),
        seed_response=None,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Created the files."
    assert [command.args["path"] for command in loop_ctx.commands] == [
        "/tmp/workspace/pyproject.toml",
        "/tmp/workspace/tests/__init__.py",
    ]
    assert outcome.state.direct_tool_requested_batch_satisfied is True
    assert outcome.state.scratchpad["direct_tool_requested_batch_expanded"] is True


def test_engine_accepts_single_requested_direct_tool_with_runtime_default_args() -> (
    None
):
    requested_call = ToolCall(
        id="requested-1",
        name="file.list_dir",
        arguments={"path": "/repo"},
    )
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="file.list_dir",
                arguments={"path": "/repo"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="/repo contains src, tests, and docs.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.list_dir",
                    args={"path": "/repo", "recursive": False},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="listed repo",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.list_dir"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content='tool file.list_dir {"path":"/repo"}')
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(role="user", content='tool file.list_dir {"path":"/repo"}')
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.list_dir",),
                requested_batch_signature=semantic_batch_signature([requested_call]),
                requested_calls=(requested_call,),
            ),
        ),
        tool_specs=_tool_specs("file.list_dir"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "/repo contains src, tests, and docs."
    assert outcome.state.direct_tool_requested_batch_satisfied is True


def test_engine_retries_once_when_explicit_direct_tool_turn_returns_zero_call_success_text() -> (
    None
):
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text='Tool is returning a result: {"success": true}',
        tool_calls=[],
        finish_reason="stop",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Policy confirmation required.",
                tool_calls=[],
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.write"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content='tool file.write {"path":"/tmp/demo.txt","content":"demo"}',
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool file.write {"path":"/tmp/demo.txt","content":"demo"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.write",),
                requested_batch_signature=semantic_batch_signature(
                    [
                        ToolCall(
                            id="requested",
                            name="file.write",
                            arguments={"path": "/tmp/demo.txt", "content": "demo"},
                        )
                    ]
                ),
            ),
        ),
        tool_specs=_tool_specs("file.write"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_REQUESTED_TOOL_NOT_EXECUTED
    assert outcome.error_message == (
        "The requested tool was not executed, so I cannot truthfully claim it succeeded."
    )
    assert len(runtime.calls) == 1


def test_engine_tracks_multi_step_direct_tool_sequence_across_iterations() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "pipx official documentation pypa"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={
                            "url": "https://docs.astral.sh/uv/getting-started/installation/"
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="web.fetch",
                        arguments={"url": "https://pipx.pypa.io/"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Used the requested tool sequence.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="web.search",
                    args={"query": "pipx official documentation pypa"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"query": "pipx official documentation pypa"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="web.fetch",
                    args={
                        "url": "https://docs.astral.sh/uv/getting-started/installation/"
                    },
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="uv docs ok",
                    outputs={
                        "url": "https://docs.astral.sh/uv/getting-started/installation/"
                    },
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="web.fetch",
                    args={"url": "https://pipx.pypa.io/"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="pipx docs ok",
                    outputs={"url": "https://pipx.pypa.io/"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"web.search", "web.fetch"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content="Use `web.search`, then `web.fetch`, then `web.fetch`.",
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content="Use `web.search`, then `web.fetch`, then `web.fetch`.",
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("web.search", "web.fetch", "web.fetch"),
                requested_batch_signature="",
                requested_calls=(),
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "done"
    assert outcome.state.direct_tool_requested_batch_satisfied is True
    assert [command.tool_name for command in loop_ctx.commands] == [
        "web.search",
        "web.fetch",
        "web.fetch",
    ]
    assert len(runtime.calls) == 4


def test_engine_fails_cleanly_when_answer_only_closure_still_returns_tool_calls() -> (
    None
):
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="file.list_dir",
                arguments={"path": "/repo/openminion"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="file.list_dir",
                        arguments={"path": "/repo/openminion/src"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="file.list_dir",
                        arguments={"path": "/repo/openminion/tests"},
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="listed root",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.list_dir"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user", content='tool file.list_dir {"path":"/repo/openminion"}'
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool file.list_dir {"path":"/repo/openminion"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.list_dir",),
                requested_batch_signature=semantic_batch_signature(
                    list(seed_response.tool_calls)
                ),
            ),
        ),
        tool_specs=_tool_specs("file.list_dir"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_DIRECT_TOOL_CLOSURE_FAILED
    assert [command.args["path"] for command in loop_ctx.commands] == [
        "/repo/openminion"
    ]


def test_engine_accepts_name_only_direct_tool_turn_without_typed_finalization() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.read",
                        arguments={"path": "/repo/README.md"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Workspace for OpenMinion-aligned local-first agent orchestration modules.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.read",
                    args={"path": "/repo/README.md"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="Read file",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content="use file.read on /repo/README.md and reply with the first sentence only",
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content="use file.read on /repo/README.md and reply with the first sentence only",
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("file.read",),
                requested_batch_signature="",
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == (
        "Workspace for OpenMinion-aligned local-first agent orchestration modules."
    )
    assert outcome.error_message is None


def test_engine_accepts_name_only_direct_tool_turn_for_provider_specific_family_tool() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="weather",
                        arguments={"location": "San Francisco"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="San Francisco is 17.1°C and clear.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="weather.openmeteo.current",
                    args={"location": "San Francisco"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="San Francisco, United States: 17.1°C, clear.",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"weather"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content=(
                    "Please use the weather tool to get the current weather in "
                    "San Francisco, then answer with one concise sentence."
                ),
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content=(
                        "Please use the weather tool to get the current weather in "
                        "San Francisco, then answer with one concise sentence."
                    ),
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("weather",),
                requested_batch_signature="",
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("weather"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "San Francisco is 17.1°C and clear."
    assert outcome.state.direct_tool_requested_batch_satisfied is True


def test_engine_retries_name_only_direct_tool_batch_after_mismatched_tools() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="seed-1",
                name="file.list_dir",
                arguments={"path": "/tmp/workspace"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.fetch",
                        arguments={
                            "url": "https://packaging.python.org/en/latest/guides/writing-pyproject-toml/"
                        },
                    ),
                    ToolCall(
                        id="call-2",
                        name="file.list_dir",
                        arguments={"path": "/tmp/workspace"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="file.list_dir",
                        arguments={"path": "/tmp/workspace"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-4",
                        name="file.write",
                        arguments={"path": "pyproject.toml", "content": "[project]"},
                    ),
                    ToolCall(
                        id="call-5",
                        name="file.write",
                        arguments={"path": "README.md", "content": "# demo"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="SOURCES\nDATE: 2026-06-21\nCHANGES\nupdated files\nTESTS\npassed",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=8),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="web.fetch",
                    args={
                        "url": "https://packaging.python.org/en/latest/guides/writing-pyproject-toml/"
                    },
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetched guide",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.write",
                    args={"path": "pyproject.toml", "content": "[project]"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote pyproject",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="file.write",
                    args={"path": "README.md", "content": "# demo"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote readme",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"web.fetch", "file.write", "file.list_dir"})
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="update packaging files")],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content="update packaging files")],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("web.fetch", "file.write", "file.write"),
                requested_batch_signature="",
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("web.fetch", "file.write", "file.list_dir"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.state.direct_tool_requested_batch_satisfied is True
    assert [command.tool_name for command in loop_ctx.commands] == [
        "web.fetch",
        "file.write",
        "file.write",
    ]
    assert len(runtime.calls) == 4


def test_engine_limits_visible_tools_for_direct_tool_turn() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="time",
                        arguments={"timezone": "UTC"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The current time is 10:00 UTC.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="time",
                    args={"timezone": "UTC"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="10:00 UTC",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"time", "exec.run", "file.read"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content='tool time {"timezone":"UTC"}')],
        initial_state=AdaptiveToolLoopState(
            messages=[Message(role="user", content='tool time {"timezone":"UTC"}')],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("time",),
                requested_batch_signature="",
                match_by_name_only=True,
            ),
        ),
        tool_specs=_tool_specs("time", "exec.run", "file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [spec.name for spec in runtime.calls[0]["tools"]] == ["time"]
    assert all(spec.name != "exec.run" for spec in runtime.calls[0]["tools"])


def test_engine_retries_direct_tool_finalization_with_requested_tool_schema() -> None:
    seed_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        tool_calls=[
            ToolCall(
                id="call-1",
                name="weather",
                arguments={"location": "san francisco"},
            )
        ],
        finish_reason="tool_calls",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The current weather is foggy and 11.4C.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="The current weather is foggy and 11.4C.",
                finalization_status={"status": "final_answer"},
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(
                    tool_name="weather",
                    args={"location": "san francisco"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="weather ok",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"weather"}),
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content='tool weather {"location":"san francisco"}',
            )
        ],
        initial_state=AdaptiveToolLoopState(
            messages=[
                Message(
                    role="user",
                    content='tool weather {"location":"san francisco"}',
                )
            ],
            direct_tool_turn=DirectToolTurnContext(
                requested_tool_names=("weather",),
                requested_batch_signature=semantic_batch_signature(
                    list(seed_response.tool_calls)
                ),
            ),
        ),
        tool_specs=_tool_specs("weather"),
        seed_response=seed_response,
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "The current weather is foggy and 11.4C."
    assert len(runtime.calls) == 1
    assert [spec.name for spec in runtime.calls[0]["tools"]] == ["weather"]
    assert runtime.calls[0]["tool_choice"] == "none"


def test_engine_requires_typed_finalization_after_substantive_tool_work() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "python release notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={"url": "https://example.com/release-notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="web.fetch",
                        arguments={"url": "https://example.com/second-source"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Good recovery so far. Let me gather the last source.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Final comparison table delivered.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Two substantive tool-backed sources were synthesized.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "release note snippets"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetch ok",
                    outputs={"content": "full release notes"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="second fetch ok",
                    outputs={"content": "second primary source"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=6,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research and compare")],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Final comparison table delivered."
    assert outcome.finalization_status == {
        "status": "final_answer",
        "reasoning": "Two substantive tool-backed sources were synthesized.",
        "remaining_work": "",
        "blocking_reason": "",
    }
    retry_system_messages = [
        str(message.content)
        for message in runtime.calls[3]["messages"]
        if getattr(message, "role", "") == "system"
    ]
    assert any("finalization_status" in message for message in retry_system_messages)


def test_engine_requires_typed_finalization_after_substantive_tool_work_for_coding_profile() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "python release notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={"url": "https://example.com/release-notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="web.fetch",
                        arguments={"url": "https://example.com/second-source"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Good recovery so far. Let me gather the last source.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Final comparison table delivered.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Two substantive tool-backed sources were synthesized.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "release note snippets"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetch ok",
                    outputs={"content": "full release notes"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="second fetch ok",
                    outputs={"content": "second primary source"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="coding_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=6,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research and compare")],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Final comparison table delivered."
    assert outcome.finalization_status == {
        "status": "final_answer",
        "reasoning": "Two substantive tool-backed sources were synthesized.",
        "remaining_work": "",
        "blocking_reason": "",
    }
    retry_system_messages = [
        str(message.content)
        for message in runtime.calls[3]["messages"]
        if getattr(message, "role", "") == "system"
    ]
    assert any("finalization_status" in message for message in retry_system_messages)


def test_engine_preserves_evidence_backed_answer_when_typed_finalization_is_missing() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "python release notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={"url": "https://example.com/release-notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="web.fetch",
                        arguments={"url": "https://example.com/second-source"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Still working on it.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Still working on it.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Still working on it.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6, llm_calls_max=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "release note snippets"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetch ok",
                    outputs={"content": "full release notes"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="second fetch ok",
                    outputs={"content": "second primary source"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=7,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research and compare")],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert outcome.final_text == "Still working on it."
    assert outcome.state.scratchpad["typed_finalization_status_conservative_fallback"]


def test_engine_preserves_tool_evidence_when_typed_finalization_is_empty() -> None:
    empty_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="",
        finish_reason="stop",
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "python release notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            *[empty_response for _ in range(12)],
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={
                        "content": "release note snippets",
                        "results": [
                            {
                                "title": "Python release notes",
                                "url": "https://example.com/release-notes",
                            }
                        ],
                    },
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search"}),
            max_iterations=7,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research and compare")],
        tool_specs=_tool_specs("web.search"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert "https://example.com/release-notes" in outcome.final_text
    assert outcome.finalization_status == {
        "status": "incomplete",
        "reasoning": (
            "The provider did not return the required typed closeout; "
            "successful tool evidence was preserved."
        ),
        "remaining_work": (
            "Review the preserved evidence and complete the answer in a later turn."
        ),
        "blocking_reason": "",
    }
    assert outcome.state.scratchpad["typed_finalization_status_evidence_fallback"]


def test_engine_retries_raw_tool_result_json_as_final_answer() -> None:
    raw_tool_result_answer = json.dumps(
        {
            "status": "success",
            "summary": json.dumps(
                {
                    "bytes_written": 5,
                    "mode": "write",
                    "ok": True,
                    "path": "sample.txt",
                    "source": "file_module",
                }
            ),
            "outputs": {
                "ok": True,
                "path": "sample.txt",
                "bytes_written": 5,
                "mode": "write",
                "source": "file_module",
            },
        }
    )
    second_raw_tool_result_answer = json.dumps(
        {
            "ok": True,
            "path": "sample.txt",
            "returned_length": 5,
            "content": "hello",
        }
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.write",
                        arguments={"path": "sample.txt", "content": "hello"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text=raw_tool_result_answer,
                assistant_messages=[
                    Message(role="assistant", content=raw_tool_result_answer)
                ],
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text=second_raw_tool_result_answer,
                assistant_messages=[
                    Message(role="assistant", content=second_raw_tool_result_answer)
                ],
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Created sample.txt with the requested content.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The file write succeeded and the answer is user-facing.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, llm_calls_max=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary=json.dumps(
                        {
                            "bytes_written": 5,
                            "mode": "write",
                            "ok": True,
                            "path": "sample.txt",
                            "source": "file_module",
                        }
                    ),
                    outputs={"ok": True, "path": "sample.txt", "bytes_written": 5},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"file.write"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="write sample.txt")],
        tool_specs=_tool_specs("file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Created sample.txt with the requested content."
    retry_system_messages = [
        str(message.content)
        for message in runtime.calls[3]["messages"]
        if message.role == "system"
    ]
    assert (
        sum(
            "raw tool-result JSON envelope" in message
            for message in retry_system_messages
        )
        == 2
    )
    retry_assistant_messages = [
        str(message.content)
        for message in runtime.calls[3]["messages"]
        if message.role == "assistant"
    ]
    assert raw_tool_result_answer not in retry_assistant_messages
    assert second_raw_tool_result_answer not in retry_assistant_messages


def test_engine_retries_provider_fallback_final_answer_after_tool_work() -> None:
    fallback_text = (
        "I could not parse a usable model response on this turn. Please retry."
    )
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.read",
                        arguments={"path": "sample.txt"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="openrouter",
                model="fake-model",
                output_text=fallback_text,
                assistant_messages=[Message(role="assistant", content=fallback_text)],
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "fallback",
                },
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="sample.txt currently contains the expected content.",
                assistant_messages=[
                    Message(
                        role="assistant",
                        content="sample.txt currently contains the expected content.",
                    )
                ],
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The read result is already sufficient.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, llm_calls_max=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="sample.txt => hello",
                    outputs={"content": "hello"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"file.read"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read sample.txt and report")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == fallback_text
    assert len(runtime.calls) == 2


def test_engine_salvages_typed_finalization_with_status_only_follow_up() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "python release notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={"url": "https://example.com/release-notes"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="web.fetch",
                        arguments={"url": "https://example.com/second-source"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Final comparison table delivered.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Final comparison table delivered.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Two substantive tool-backed sources were synthesized.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6, llm_calls_max=7),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "release note snippets"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetch ok",
                    outputs={"content": "full release notes"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="second fetch ok",
                    outputs={"content": "second primary source"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=7,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research and compare")],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Final comparison table delivered."
    assert outcome.finalization_status == {
        "status": "final_answer",
        "reasoning": "Two substantive tool-backed sources were synthesized.",
        "remaining_work": "",
        "blocking_reason": "",
    }
    assert runtime.calls[-1]["tool_choice"] == {
        "type": "function",
        "function": {"name": "submit_output"},
    }
    assert runtime.calls[-1]["tools"][0].name == "submit_output"
    salvage_messages = [
        str(message.content)
        for message in runtime.calls[-1]["messages"]
        if getattr(message, "role", "") == "system"
    ]
    assert any(
        "Return only the structured finalization_status signal" in message
        for message in salvage_messages
    )


def test_engine_accepts_reason_alias_in_finalization_trailer() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "uv vs pipx"},
                    ),
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={
                            "url": "https://docs.astral.sh/uv/getting-started/installation/"
                        },
                    ),
                    ToolCall(
                        id="call-3",
                        name="web.fetch",
                        arguments={"url": "https://pipx.pypa.io/"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="PLAN\n- done\n\nTABLE\n- compared\n\nUNCERTAINTIES\n- none",
                finalization_status={
                    "status": "final_answer",
                    "reason": "alias accepted",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "release note snippets"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetch ok",
                    outputs={"content": "full release notes"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="second fetch ok",
                    outputs={"content": "second primary source"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research and compare")],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert (
        outcome.final_text
        == "PLAN\n- done\n\nTABLE\n- compared\n\nUNCERTAINTIES\n- none"
    )
    assert outcome.finalization_status == {
        "status": "final_answer",
        "reasoning": "alias accepted",
        "remaining_work": "",
        "blocking_reason": "",
    }


def test_engine_does_not_require_typed_finalization_for_no_tool_general_act_answer() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text=(
                    "# PLAN\n- Done\n\n# TABLE\n| Item | Status |\n| --- | --- |\n| Work | Complete |"
                ),
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"file.read"}),
            max_iterations=3,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content="complex multi-step answer with plan and table",
            )
        ],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert (
        outcome.final_text
        == "# PLAN\n- Done\n\n# TABLE\n| Item | Status |\n| --- | --- |\n| Work | Complete |"
    )
    assert outcome.finalization_status is None
    assert len(runtime.calls) == 1


def test_engine_requires_typed_finalization_after_failed_tool_work() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.fetch",
                        arguments={"url": "https://example.com/blocked"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="I hit a blocker and need to explain it clearly.",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                finalization_status={
                    "status": "blocked",
                    "reasoning": "The failed tool result prevented completion.",
                    "blocking_reason": "network denied",
                },
                output_text="I hit a blocker and need to explain it clearly.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, llm_calls_max=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="fetch denied",
                    outputs={"error": "network denied"},
                    error=ActionError(
                        code="NETWORK_DENIED",
                        message="network denied",
                    ),
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.fetch"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="check the blocked source")],
        tool_specs=_tool_specs("web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_BLOCKED
    assert outcome.final_text == "I hit a blocker and need to explain it clearly."
    assert outcome.finalization_status == {
        "status": "blocked",
        "reasoning": "The failed tool result prevented completion.",
        "remaining_work": "",
        "blocking_reason": "network denied",
    }
    retry_system_messages = [
        str(message.content)
        for message in runtime.calls[2]["messages"]
        if getattr(message, "role", "") == "system"
    ]
    assert any(
        "route that requires typed finalization" in message
        for message in retry_system_messages
    )


def test_engine_requires_typed_finalization_after_multiple_research_calls() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1", name="web.search", arguments={"query": "topic a"}
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.fetch",
                        arguments={"url": "https://example.com/topic-a"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Here is a concise researched answer from two light lookups.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The requested research is complete.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4, llm_calls_max=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"results": ["topic a"]},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fetch ok",
                    outputs={"content": "topic a details"},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=4,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content="give me a light researched answer")
        ],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert (
        outcome.final_text
        == "Here is a concise researched answer from two light lookups."
    )
    assert outcome.finalization_status == {
        "status": "final_answer",
        "reasoning": "The requested research is complete.",
        "remaining_work": "",
        "blocking_reason": "",
    }
    assert len(runtime.calls) == 3


def test_engine_does_not_require_finalization_for_non_general_profile_no_tool_answer() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Done without general act route finalization.",
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state(tool_calls=4))

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="shared_adaptive_test",
            allowed_tools=frozenset({"file.read"}),
            max_iterations=2,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="complex is just a word")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Done without general act route finalization."


def test_respond_decision_routes_do_not_require_finalization_status() -> None:
    answer = Decision(
        route="respond",
        respond_kind="answer",
        answer="Plain answer.",
    )
    clarify = Decision(
        route="respond",
        respond_kind="clarify",
        question="Which file should I inspect?",
    )

    assert answer.finalization_status is None
    assert clarify.finalization_status is None


def test_engine_allows_one_duplicate_tool_batch_retry_before_stopping() -> None:
    duplicate_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-2", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done after retry",
                finish_reason="stop",
            ),
        ]
    )
    duplicate_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read a"
                ),
            )
        ],
    )

    duplicate_outcome = run_adaptive_tool_loop(
        duplicate_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=duplicate_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read twice")],
        tool_specs=_tool_specs("file.read"),
    )

    assert duplicate_outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert duplicate_outcome.final_text == "done after retry"
    assert len(duplicate_ctx.commands) == 1
    assert len(duplicate_runtime.calls) == 3
    assert duplicate_runtime.calls[2]["tool_choice"] == "none"
    third_call_messages = duplicate_runtime.calls[2]["messages"]
    assert len(third_call_messages) <= 3
    assert any(
        "Do not call more tools" in str(getattr(message, "content", "") or "")
        for message in third_call_messages
        if getattr(message, "role", "") == "system"
    )
    assert any(
        "Tool evidence already gathered" in str(getattr(message, "content", "") or "")
        for message in third_call_messages
        if getattr(message, "role", "") == "user"
    )


def test_engine_closes_duplicate_read_when_other_tools_remain() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-2", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done after considering alternatives",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read a"
                ),
            )
        ],
    )
    tools = frozenset(
        {"file.read", "file.write", "file.find", "exec.run", "git.diff", "git.status"}
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=tools),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect and edit")],
        tool_specs=_tool_specs(*sorted(tools)),
    )

    assert outcome.final_text == "done after considering alternatives"
    assert len(runtime.calls) == 3
    assert runtime.calls[2]["tool_choice"] == "none"


def test_engine_keeps_retryable_duplicate_batch_on_normal_tool_path() -> None:
    duplicate_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-2", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done after retry guidance",
                finish_reason="stop",
            ),
        ]
    )
    duplicate_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="retry",
                    summary="retry with a fresh snapshot",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="fresh snapshot"
                ),
            ),
        ],
    )

    duplicate_outcome = run_adaptive_tool_loop(
        duplicate_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=duplicate_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read twice")],
        tool_specs=_tool_specs("file.read"),
    )

    assert duplicate_outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert duplicate_outcome.final_text == "done after retry guidance"
    assert len(duplicate_ctx.commands) == 2
    assert len(duplicate_runtime.calls) == 3
    assert duplicate_runtime.calls[2]["tool_choice"] == "auto"


def test_engine_keeps_pending_duplicate_batch_on_normal_tool_path() -> None:
    duplicate_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="exec.run", arguments={"cmd": "sleep 1"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-2", name="exec.run", arguments={"cmd": "sleep 1"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="still pending",
                finish_reason="stop",
            ),
        ]
    )
    duplicate_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="started background job",
                ),
                job=JobHandle(
                    task_id="task-1",
                    command_id="cmd-1",
                    provider="tool",
                    status="pending",
                ),
            )
        ],
    )

    duplicate_outcome = run_adaptive_tool_loop(
        duplicate_ctx,
        profile=AdaptiveToolLoopProfile(
            profile_name="shared_adaptive_test",
            mode_name="act_adaptive",
            allowed_tools=frozenset({"exec.run"}),
            max_iterations=4,
            allow_llm_recovery_after_tool_failure=True,
            tool_choice="auto",
            provider_parallel_tool_capacity=1,
            stop_on_job_pending=False,
        ),
        runtime=duplicate_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run sleep")],
        tool_specs=_tool_specs("exec.run"),
    )

    assert duplicate_outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert duplicate_outcome.final_text == "still pending"
    assert len(duplicate_runtime.calls) == 3
    assert duplicate_runtime.calls[2]["tool_choice"] == "auto"


def test_engine_retries_pending_duplicate_batch_with_compact_closeout() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-repeated",
                        name="file.write",
                        arguments={"path": "a.py", "content": "value = 1\n"},
                    )
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="result: wrote a.py from recorded tool evidence",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(state=_state())
    initial_state = AdaptiveToolLoopState(
        messages=[Message(role="user", content="write a.py and report result")],
        scratchpad={
            "duplicate_batch_answer_only_closure_pending": True,
            "adaptive.tool_results": [
                {
                    "tool_name": "file.write",
                    "ok": True,
                    "content": "wrote a.py",
                    "data": {"path": "a.py"},
                }
            ],
        },
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.write"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=list(initial_state.messages),
        initial_state=initial_state,
        tool_specs=_tool_specs("file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "result: wrote a.py from recorded tool evidence"
    assert len(runtime.calls) == 2
    assert runtime.calls[0]["tool_choice"] == "none"
    assert runtime.calls[1]["tool_choice"] == "none"
    assert runtime.calls[1]["tools"] == []
    assert bool(
        outcome.state.scratchpad.get("tool_choice_none_compact_answer_only_retry_used")
    )


def test_engine_finalizes_from_evidence_when_duplicate_closure_returns_tools() -> None:
    duplicate_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-2", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-3", name="file.read", arguments={"path": "a.py"})
                ],
            ),
        ]
    )
    duplicate_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read a"
                ),
            )
        ],
    )

    duplicate_outcome = run_adaptive_tool_loop(
        duplicate_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=duplicate_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read twice")],
        tool_specs=_tool_specs("file.read"),
    )

    assert duplicate_outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert duplicate_outcome.final_text
    assert "result:" in duplicate_outcome.final_text
    assert "file.read" in duplicate_outcome.final_text
    assert "read a" in duplicate_outcome.final_text
    assert len(duplicate_ctx.commands) == 1
    assert len(duplicate_runtime.calls) == 3
    assert duplicate_runtime.calls[2]["tools"] == []
    assert duplicate_runtime.calls[2]["tool_choice"] == "none"
    assert bool(
        duplicate_outcome.state.scratchpad.get(
            "duplicate_batch_answer_only_closure_used_evidence_fallback"
        )
    )

    distinct_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-2", name="file.read", arguments={"path": "b.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
            ),
        ]
    )
    distinct_ctx = _LoopContext(
        state=_state(tool_calls=3),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read a"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read b"
                ),
            ),
        ],
    )

    distinct_outcome = run_adaptive_tool_loop(
        distinct_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"})),
        runtime=distinct_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read both")],
        tool_specs=_tool_specs("file.read"),
    )

    assert distinct_outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert [command.args["path"] for command in distinct_ctx.commands] == [
        "a.py",
        "b.py",
    ]


def test_seeded_unavailable_exec_stops_before_model_recovery() -> None:
    command = ToolCommand(
        title="Run tests", tool_name="exec.run", args={"command": "pytest"}
    )
    action = ActionResult(
        command_id=command.command_id,
        status="needs_user",
        summary="Configure a sandbox before retrying.",
        error=ActionError(code="SANDBOX_UNAVAILABLE", message="No runner configured."),
    )
    runtime = _FakeRuntime(responses=[])
    ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(approved_command=command, action_result=action)
        ],
    )
    outcome = run_adaptive_tool_loop(
        ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run"}),
            allow_llm_recovery_after_tool_failure=True,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests")],
        tool_specs=_tool_specs("exec.run"),
        seeded_commands=[command],
    )
    assert outcome.termination_reason == ADAPTIVE_TERM_NEEDS_USER
    assert outcome.action_result == action
    assert runtime.calls == []
    assert ctx.commands == [command]
    assert ctx.state.pending_confirmation_command is None
    assert any(
        "waiting for user input" in item.get("detail_text", "") for item in ctx.statuses
    )


def test_engine_stops_on_needs_user_and_job_pending() -> None:
    needs_user_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1", name="exec.run", arguments={"cmd": "rm -rf build"}
                    )
                ],
            )
        ]
    )
    needs_user_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="needs_user",
                    summary="Please approve the command.",
                ),
            )
        ],
    )
    needs_user_outcome = run_adaptive_tool_loop(
        needs_user_ctx,
        profile=_profile(allowed_tools=frozenset({"exec.run"})),
        runtime=needs_user_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run command")],
        tool_specs=_tool_specs("exec.run"),
    )
    assert needs_user_outcome.termination_reason == ADAPTIVE_TERM_NEEDS_USER
    assert needs_user_outcome.action_result is not None
    assert needs_user_outcome.action_result.summary == "Please approve the command."

    job = JobHandle(
        task_id="job-1",
        command_id=new_uuid(),
        provider="tool",
        status="pending",
        poll_after_ms=1000,
        created_at=iso_now(),
    )
    job_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1", name="exec.run", arguments={"cmd": "long-job"}
                    )
                ],
            )
        ]
    )
    job_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="job started",
                ),
                job=job,
            )
        ],
    )
    job_outcome = run_adaptive_tool_loop(
        job_ctx,
        profile=_profile(allowed_tools=frozenset({"exec.run"})),
        runtime=job_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run long job")],
        tool_specs=_tool_specs("exec.run"),
    )
    assert job_outcome.termination_reason == ADAPTIVE_TERM_JOB_PENDING
    assert job_outcome.job is not None


def test_engine_stops_on_budget_iteration_cap_and_nonrecoverable_tool_failure() -> None:
    budget_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                finish_reason="stop",
            ),
        ]
    )
    budget_ctx = _LoopContext(
        state=_state(tool_calls=1),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read ok"
                ),
            )
        ],
    )
    budget_outcome = run_adaptive_tool_loop(
        budget_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"}), max_iterations=4),
        runtime=budget_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read once")],
        tool_specs=_tool_specs("file.read"),
    )
    assert budget_outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
    assert "tool evidence:" in budget_outcome.final_text
    assert budget_outcome.finalization_status == {
        "status": "incomplete",
        "reasoning": (
            "The provider did not return a polished closeout before the budget "
            "ended; successful tool evidence was preserved."
        ),
        "remaining_work": "Synthesize or verify any unresolved details.",
        "blocking_reason": "",
    }
    assert bool(budget_outcome.state.scratchpad.get("budget_used_evidence_fallback"))

    cap_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            )
        ]
    )
    cap_ctx = _LoopContext(
        state=_state(tool_calls=3),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read ok"
                ),
            )
        ],
    )
    cap_outcome = run_adaptive_tool_loop(
        cap_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"}), max_iterations=1),
        runtime=cap_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read repeatedly")],
        tool_specs=_tool_specs("file.read"),
    )
    assert cap_outcome.termination_reason == ADAPTIVE_TERM_ITERATION_CAP

    autonomous_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done after extension",
            ),
        ]
    )
    autonomous_session_api = _FakeSessionAPI()
    autonomous_ctx = _LoopContext(
        state=_state(tool_calls=3),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read ok"
                ),
            )
        ],
        session_api=autonomous_session_api,
    )
    autonomous_outcome = run_adaptive_tool_loop(
        autonomous_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read"}),
            max_iterations=1,
            adaptive_budget_config=AdaptiveBudgetConfig(
                mode="autonomous",
                soft_cap=1,
                extend_by=1,
                max_extensions_per_turn=1,
            ),
        ),
        runtime=autonomous_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read then answer")],
        tool_specs=_tool_specs("file.read"),
    )
    assert autonomous_outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert autonomous_outcome.final_text == "done after extension"
    assert autonomous_outcome.state.effective_max_iterations == 2
    assert autonomous_outcome.state.extensions_used == 1
    assert [
        event["event_type"]
        for event in autonomous_session_api.events
        if event["event_type"].startswith("budget.")
    ] == [
        "budget.allocated",
        "budget.extended",
    ]

    interactive_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="file.read", arguments={"path": "a.py"})
                ],
            )
        ]
    )
    interactive_session_api = _FakeSessionAPI()
    interactive_state = _state(tool_calls=3)
    interactive_ctx = _LoopContext(
        state=interactive_state,
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="read ok"
                ),
            )
        ],
        session_api=interactive_session_api,
    )
    interactive_outcome = run_adaptive_tool_loop(
        interactive_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read"}),
            max_iterations=1,
            adaptive_budget_config=AdaptiveBudgetConfig(
                mode="interactive",
                soft_cap=1,
                extend_by=1,
                max_extensions_per_turn=1,
            ),
        ),
        runtime=interactive_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read then ask")],
        tool_specs=_tool_specs("file.read"),
    )
    assert interactive_outcome.termination_reason == ADAPTIVE_TERM_NEEDS_USER
    assert interactive_state.pending_confirmation_command is not None
    assert interactive_state.pending_confirmation_command.kind == "ask_user"
    assert [
        event["event_type"]
        for event in interactive_session_api.events
        if event["event_type"].startswith("budget.")
    ] == [
        "budget.allocated",
        "budget.exhausted",
    ]
    assert interactive_session_api.events[-1]["payload"]["reason"] == (
        "awaiting_user_extension_approval"
    )

    failure_runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="call-1", name="exec.run", arguments={"cmd": "pytest"})
                ],
            )
        ]
    )
    failure_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="failed", summary="pytest failed"
                ),
            )
        ],
    )
    failure_outcome = run_adaptive_tool_loop(
        failure_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run"}),
            allow_llm_recovery_after_tool_failure=False,
        ),
        runtime=failure_runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests")],
        tool_specs=_tool_specs("exec.run"),
    )
    assert failure_outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY


def test_engine_parallelizes_independent_reads_and_preserves_result_order() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-slow",
                        name="file.read",
                        arguments={"path": "/src/slow.py"},
                    ),
                    ToolCall(
                        id="call-fast",
                        name="file.read",
                        arguments={"path": "/src/fast.py"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Requested file reads completed and final answer is present.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        delays_by_path={"/src/slow.py": 0.2, "/src/fast.py": 0.01},
        outcomes_by_path={
            "/src/slow.py": CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="slow result",
                ),
            ),
            "/src/fast.py": CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="fast result",
                ),
            ),
        },
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read"}),
            provider_parallel_tool_capacity=0,  # unlimited parallelism
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read two files")],
        tool_specs=_tool_specs("file.read"),
    )
    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    windows = {
        path: (started, finished) for path, started, finished in loop_ctx.call_windows
    }
    slow_started, slow_finished = windows["/src/slow.py"]
    fast_started, fast_finished = windows["/src/fast.py"]
    assert slow_started < fast_finished
    assert fast_started < slow_finished
    second_call_messages = runtime.calls[1]["messages"]
    tool_messages = [
        message for message in second_call_messages if message.role == "tool"
    ]
    assert [json.loads(message.content)["summary"] for message in tool_messages] == [
        "slow result",
        "fast result",
    ]
    payload = outcome.telemetry_payload()
    assert payload["loop.parallel_fan_out_count"] == 1
    assert payload["loop.tool_calls_parallel"] == 2
    assert payload["loop.tool_calls_sequential"] == 0


def _read_call(call_id: str, *dependencies: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        name="file.read",
        arguments={"path": {"X": "a.txt", "Y": "b.txt"}.get(call_id, call_id)},
        depends_on=list(dependencies),
    )


def _run_tool_graph(
    loop_ctx,
    calls: list[ToolCall],
    *,
    capacity: int = 2,
    profile_name: str = "general_adaptive_v1",
    tool_batch_runner=None,
):
    names = frozenset(call.name for call in calls)
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=calls,
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Processed the requested calls.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Tool results are available.",
                },
                finish_reason="stop",
            ),
        ]
    )
    return run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=names,
            profile_name=profile_name,
            provider_parallel_tool_capacity=capacity,
            allow_llm_recovery_after_tool_failure=False,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="Read a.txt before b.txt.")],
        tool_specs=_tool_specs(*sorted(names)),
        tool_batch_runner=tool_batch_runner,
    )


@pytest.mark.parametrize("profile_name", ["general_adaptive_v1", "coding_v1"])
@pytest.mark.parametrize("capacity", [1, 2])
def test_engine_fallback_runs_prerequisite_before_reversed_dependent(
    profile_name, capacity
) -> None:
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes_by_path={
            path: CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=call_id, status="success", summary=path
                ),
            )
            for call_id, path in (("X", "a.txt"), ("Y", "b.txt"))
        },
    )

    outcome = _run_tool_graph(
        loop_ctx,
        [_read_call("Y", "X"), _read_call("X")],
        capacity=capacity,
        profile_name=profile_name,
    )

    assert [command.command_id for command in loop_ctx.commands] == ["X", "Y"]
    iterations = [
        status["payload"]
        for status in loop_ctx.statuses
        if status.get("source_event") == "adaptive_loop_iteration"
    ]
    assert (
        iterations[0]["tool_calls"]
        == [
            {
                "tool_name": "file.read",
                "duration_ms": 0,
                "status": "success",
                "cache_hit": False,
                "parallel": False,
            }
        ]
        * 2
    )
    messages = [m for m in outcome.state.messages if m.role == "tool"]
    assert [
        (m.tool_call_id, m.tool_status, json.loads(m.content)["summary"])
        for m in messages
    ] == [
        ("Y", "success", "b.txt"),
        ("X", "success", "a.txt"),
    ]


@pytest.mark.parametrize(
    ("status", "termination"),
    [
        ("timeout", ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY),
        ("needs_user", ADAPTIVE_TERM_NEEDS_USER),
        ("success", ADAPTIVE_TERM_JOB_PENDING),
    ],
)
def test_graph_skip_does_not_override_prerequisite_stop(status, termination) -> None:
    result = ActionResult(command_id="X", status=status, summary="Not finished")
    job = None
    if termination == ADAPTIVE_TERM_JOB_PENDING:
        job = JobHandle(
            task_id="job-X",
            command_id="X",
            provider="tool",
            status="pending",
            poll_after_ms=1000,
            created_at=iso_now(),
        )
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(), action_result=result, job=job
            )
        ],
    )

    outcome = _run_tool_graph(loop_ctx, [_read_call("Y", "X"), _read_call("X")])

    assert [command.command_id for command in loop_ctx.commands] == ["X"]
    assert outcome.termination_reason == termination
    assert outcome.action_result == result
    assert outcome.job == job
    assert outcome.state.total_tool_calls == 1
    telemetry = outcome.telemetry_payload()
    assert telemetry["adaptive.tool_calls_total"] == telemetry["tool_calls_count"] == 1
    assert telemetry["loop.tool_calls_sequential"] == 1
    assert telemetry["loop.tool_calls_parallel"] == 0
    messages = [m for m in outcome.state.messages if m.role == "tool"]
    assert [m.tool_call_id for m in messages] == ["Y", "X"]
    assert messages[0].tool_error["code"] == "DEPENDENCY_FAILED"


def _prepared_graph_context(tmp_path):
    from openminion.modules.brain.diagnostics.events import CanonicalEventLogger
    from openminion.modules.brain.tools.executor import RunnerCommandExecutor
    from tests.brain.test_mission_mode import _build_runner

    runner, session = _build_runner(tmp_path)
    state = runner._load_or_init_state("tool-graph")
    loop_ctx = _AdaptiveLoopContextAdapter(
        SimpleNamespace(
            state=state,
            _services=SimpleNamespace(runner=runner),
            command_executor=RunnerCommandExecutor(runner),
            logger=CanonicalEventLogger(
                session_api=session,
                session_id=state.session_id,
                agent_id=runner.profile.agent_id,
            ),
            emit_status=lambda **kwargs: None,
        )
    )

    return runner, loop_ctx


def test_engine_skips_preparation_after_failed_prerequisite(tmp_path) -> None:
    runner, loop_ctx = _prepared_graph_context(tmp_path)

    def read(*, command, session_id, trace_id):
        if command["args"]["path"] == "a.txt":
            return {
                "status": "failed",
                "summary": "Missing file",
                "error": {"code": "NOT_FOUND", "message": "Missing file"},
            }
        return {"status": "success", "summary": "b.txt"}

    with (
        patch.object(
            loop_ctx, "prepare_tool_dispatch", wraps=loop_ctx.prepare_tool_dispatch
        ) as prepare,
        patch.object(
            runner.tool_api, "list_tools", return_value=[{"name": "file.read"}]
        ),
        patch.object(runner.tool_api, "execute", side_effect=read) as execute,
    ):
        outcome = _run_tool_graph(loop_ctx, [_read_call("Y", "X"), _read_call("X")])

    prepared = [call.kwargs["command"].command_id for call in prepare.call_args_list]
    invoked = [c.kwargs["command"]["args"]["path"] for c in execute.call_args_list]
    assert (prepared, invoked) == (["X"], ["a.txt"])
    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
    assert outcome.action_result.command_id == "X"
    assert outcome.state.total_tool_calls == 1
    messages = [m for m in outcome.state.messages if m.role == "tool"]
    assert [
        (m.tool_call_id, m.tool_status, m.tool_error["code"]) for m in messages
    ] == [
        ("Y", "error", "DEPENDENCY_FAILED"),
        ("X", "error", "NOT_FOUND"),
    ]


def test_graph_cancellation_during_preparation_stops_before_worker(tmp_path) -> None:
    import asyncio
    from threading import Event

    from openminion.modules.brain.loop.tools import PreparedToolDispatch
    from openminion.modules.runtime.sync import _turn_cancellations

    runner, loop_ctx = _prepared_graph_context(tmp_path)
    cancelled = Event()
    prepare = loop_ctx.prepare_tool_dispatch

    def cancel_after_prepare(**kwargs):
        entry = prepare(**kwargs)
        assert isinstance(entry, PreparedToolDispatch)
        cancelled.set()
        return entry

    token = _turn_cancellations.set((cancelled,))
    try:
        with (
            patch.object(
                runner.tool_api, "list_tools", return_value=[{"name": "file.read"}]
            ),
            patch.object(loop_ctx, "prepare_tool_dispatch", cancel_after_prepare),
            patch.object(
                loop_ctx,
                "execute_prepared_tool_dispatch",
                wraps=loop_ctx.execute_prepared_tool_dispatch,
            ) as worker,
            pytest.raises(asyncio.CancelledError),
        ):
            _run_tool_graph(loop_ctx, [_read_call("Y", "X"), _read_call("X")])
    finally:
        _turn_cancellations.reset(token)

    worker.assert_not_called()
    transcript = runner.session_api.get_tool_transcript(loop_ctx.state.session_id)
    assert [
        (event["payload"]["call_id"], event["payload"]["error"]["code"])
        for event in transcript["events"]
        if event["event_type"] != "tool.call.requested"
    ] == [("Y", "TURN_INTERRUPTED"), ("X", "TURN_INTERRUPTED")]


def test_graph_only_real_approval_can_prompt_and_resume(tmp_path) -> None:
    from openminion.modules.brain.schemas import PolicyDecision

    runner, loop_ctx = _prepared_graph_context(tmp_path)
    calls = [
        ToolCall(
            id="Y",
            name="ops.command.run",
            arguments={"command": "run-Y"},
            depends_on=["X"],
        ),
        ToolCall(id="Z", name="ops.command.run", arguments={"command": "run-Z"}),
        _read_call("X"),
    ]
    with (
        patch.object(
            runner.policy_api,
            "evaluate",
            side_effect=[
                PolicyDecision(
                    outcome="REQUIRE_CONFIRMATION",
                    approval_id="approve-Z",
                    explanation="Confirm Z",
                ),
                PolicyDecision(outcome="ALLOW", explanation="Read X"),
            ],
        ) as policy,
        patch.object(
            runner.tool_api, "list_tools", return_value=[{"name": "file.read"}]
        ),
        patch.object(
            runner.tool_api,
            "execute",
            return_value={"status": "success", "summary": "a"},
        ) as execute,
    ):
        outcome = _run_tool_graph(loop_ctx, calls)

    assert [c.kwargs["command"].command_id for c in policy.call_args_list] == ["Z", "X"]
    execute.assert_called_once()
    assert execute.call_args.kwargs["command"]["args"]["path"] == "a.txt"
    assert outcome.termination_reason == ADAPTIVE_TERM_NEEDS_USER
    assert outcome.state.tool_calls_made == ["ops.command.run", "file.read"]
    assert outcome.state.total_tool_calls == 2
    assert loop_ctx.state.pending_policy_approval_id == "approve-Z"
    assert "run-Z" in loop_ctx.state.post_action_user_message
    assert "run-Y" not in loop_ctx.state.post_action_user_message
    pending = loop_ctx.state.pending_confirmation_command
    assert pending.command_id == "Z"
    assert not extract_confirmation_replay_queue(pending)


def test_graph_custom_runner_only_receives_ready_calls() -> None:
    calls = [
        _read_call("Y", "X"),
        _read_call("X", "missing"),
        _read_call("A", "B"),
        _read_call("B", "A"),
        _read_call("Z"),
        _read_call("C", "Y", "Z"),
    ]
    invoked = []

    def run_batch(*, tool_calls, **kwargs):
        [call] = tool_calls
        invoked.append(call.id)
        result = CommandExecutionOutcome(
            approved_command=SimpleNamespace(),
            action_result=ActionResult(
                command_id=call.id, status="success", summary="ok"
            ),
        )
        return [(call, result)]

    outcome = _run_tool_graph(
        _LoopContext(state=_state(tool_calls=8)), calls, tool_batch_runner=run_batch
    )

    assert invoked == ["Z"]
    assert outcome.state.total_tool_calls == 1
    assert [
        (m.tool_call_id, m.tool_error["code"] if m.tool_error else m.tool_status)
        for m in outcome.state.messages
        if m.role == "tool"
    ] == [
        ("Y", "DEPENDENCY_FAILED"),
        ("X", "UNKNOWN_DEPENDENCY"),
        ("A", "DEPENDENCY_CYCLE"),
        ("B", "DEPENDENCY_CYCLE"),
        ("Z", "success"),
        ("C", "DEPENDENCY_FAILED"),
    ]


def test_engine_serializes_write_then_read_same_path() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-write",
                        name="file.write",
                        arguments={"path": "/src/alpha.py", "content": "updated"},
                    ),
                    ToolCall(
                        id="call-read",
                        name="file.read",
                        arguments={"path": "/src/alpha.py"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Requested file reads completed and final answer is present.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        delays_by_path={"/src/alpha.py": 0.1},
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="write ok",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read ok",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read", "file.write"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="write then read")],
        tool_specs=_tool_specs("file.read", "file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    write_call, read_call = loop_ctx.call_windows
    assert write_call[2] <= read_call[1]
    payload = outcome.telemetry_payload()
    assert payload["loop.parallel_fan_out_count"] == 0
    assert payload["loop.tool_calls_parallel"] == 0
    assert payload["loop.tool_calls_sequential"] == 2


def _profile_with_recovery(
    *,
    allowed_tools: frozenset[str],
    max_iterations: int = 6,
) -> AdaptiveToolLoopProfile:
    return AdaptiveToolLoopProfile(
        profile_name="shared_adaptive_test",
        mode_name="act_adaptive",
        allowed_tools=allowed_tools,
        max_iterations=max_iterations,
        allow_llm_recovery_after_tool_failure=True,
    )


def test_anomalous_result_appends_enrichment() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={"cmd": "pytest"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed with exit code 1",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(allowed_tools=frozenset({"exec.run"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests")],
        tool_specs=_tool_specs("exec.run"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT

    second_call_messages = runtime.calls[1]["messages"]
    system_messages = [m for m in second_call_messages if m.role == "system"]
    assert any(
        "[system]" in m.content and "exec.run" in m.content for m in system_messages
    )

    scratchpad = outcome.state.scratchpad
    assert scratchpad.get("micro_correction_count") == 1


def test_failed_tool_result_appends_recovery_hint() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="weather",
                        arguments={},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="ask for location",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="Tool execution failed",
                    error={
                        "code": "EXEC_ERROR",
                        "message": (
                            "One of location/city/query/place or latitude+longitude "
                            "is required"
                        ),
                    },
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(allowed_tools=frozenset({"weather"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="weather in San Francisco")],
        tool_specs=_tool_specs("weather"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    second_call_messages = runtime.calls[1]["messages"]
    system_messages = [m for m in second_call_messages if m.role == "system"]
    assert any(
        "Use the tool schema" in m.content and "weather" in m.content
        for m in system_messages
    )


def test_general_loop_requires_success_after_failed_exec_before_final_answer() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="verify-failed",
                        name="exec.run",
                        arguments={"command": "pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Tests passed.",
                finalization_status={"status": "final_answer"},
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="write-fix",
                        name="file.write",
                        arguments={"path": "app.py", "content": "fixed"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="verify-passed",
                        name="exec.run",
                        arguments={"command": "pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Tests passed after the correction.",
                finalization_status={"status": "final_answer"},
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed",
                    error=ActionError(
                        code="EXEC_ERROR",
                        message="command exited with code 1",
                    ),
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="file updated",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="pytest passed",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.write"}),
            max_iterations=6,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="fix the failing tests")],
        tool_specs=_tool_specs("exec.run", "file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Tests passed after the correction."
    assert any(
        "no later exec.run call has succeeded" in message.content
        for message in runtime.calls[2]["messages"]
        if message.role == "system"
    )


def test_general_loop_does_not_clear_failed_exec_with_successful_read() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="verify-failed",
                        name="exec.run",
                        arguments={"command": "pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Tests passed.",
                finalization_status={"status": "final_answer"},
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="read-source",
                        name="file.read",
                        arguments={"path": "app.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Everything is fixed.",
                finalization_status={"status": "final_answer"},
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=4),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed",
                    error=ActionError(
                        code="EXEC_ERROR",
                        message="command exited with code 1",
                    ),
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="source read",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"exec.run", "file.read"}),
            max_iterations=5,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="fix the failing tests")],
        tool_specs=_tool_specs("exec.run", "file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
    assert outcome.error_message is not None
    assert "latest exec.run result was still failed" in outcome.error_message


def _run_general_loop_with_tool_results(
    tool_results: list[tuple[str, dict[str, Any], ActionResult]],
):
    tool_responses = [
        LLMResponse(
            ok=True,
            provider="fake",
            model="fake-model",
            output_text="",
            tool_calls=[ToolCall(id=f"call-{index}", name=name, arguments=arguments)],
            finish_reason="tool_calls",
        )
        for index, (name, arguments, _result) in enumerate(tool_results)
    ]
    final_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text="Workspace inspected.",
        finalization_status={"status": "final_answer"},
        finish_reason="stop",
    )
    runtime = _FakeRuntime(responses=[*tool_responses, final_response, final_response])
    loop_ctx = _LoopContext(
        state=_state(
            tool_calls=len(tool_results) + 1,
            llm_calls_max=len(tool_results) + 3,
        ),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=result,
            )
            for _name, _arguments, result in tool_results
        ],
    )
    tool_names = frozenset(name for name, _arguments, _result in tool_results)
    return run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=tool_names,
            max_iterations=len(tool_results) + 2,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="inspect the workspace")],
        tool_specs=_tool_specs(*sorted(tool_names)),
    )


def _policy_denied_exec_result() -> ActionResult:
    return ActionResult(
        command_id=new_uuid(),
        status="failed",
        summary="read-only shell discovery denied",
        error=ActionError(
            code="POLICY_DENIED",
            message="Use the structured read-only tool instead.",
            details={"suggested_tool": "file.list_dir"},
        ),
    )


def _tool_result(*, status: str, summary: str) -> ActionResult:
    return ActionResult(
        command_id=new_uuid(),
        status=status,
        summary=summary,
        error=(
            ActionError(code="TOOL_ERROR", message=summary)
            if status == "failed"
            else None
        ),
    )


def test_general_loop_clears_policy_denied_exec_after_suggested_tool_succeeds() -> None:
    outcome = _run_general_loop_with_tool_results(
        [
            ("exec.run", {"command": "ls"}, _policy_denied_exec_result()),
            (
                "file.list_dir",
                {"path": "."},
                _tool_result(status="success", summary="workspace entries"),
            ),
        ]
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Workspace inspected."
    assert not outcome.state.scratchpad.get("unresolved_exec_failure_retry_used", False)


def test_general_loop_does_not_clear_policy_denial_with_different_tool() -> None:
    outcome = _run_general_loop_with_tool_results(
        [
            ("exec.run", {"command": "ls"}, _policy_denied_exec_result()),
            (
                "file.read",
                {"path": "README.md"},
                _tool_result(status="success", summary="file content"),
            ),
        ]
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY


def test_general_loop_does_not_clear_policy_denial_when_suggested_tool_fails() -> None:
    outcome = _run_general_loop_with_tool_results(
        [
            ("exec.run", {"command": "ls"}, _policy_denied_exec_result()),
            (
                "file.list_dir",
                {"path": "."},
                _tool_result(status="failed", summary="listing failed"),
            ),
        ]
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY


def test_general_loop_does_not_use_suggested_tool_success_before_denial() -> None:
    outcome = _run_general_loop_with_tool_results(
        [
            (
                "file.list_dir",
                {"path": "."},
                _tool_result(status="success", summary="workspace entries"),
            ),
            ("exec.run", {"command": "ls"}, _policy_denied_exec_result()),
        ]
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY


def test_general_loop_keeps_later_genuine_exec_failure_authoritative() -> None:
    outcome = _run_general_loop_with_tool_results(
        [
            ("exec.run", {"command": "ls"}, _policy_denied_exec_result()),
            (
                "file.list_dir",
                {"path": "."},
                _tool_result(status="success", summary="workspace entries"),
            ),
            (
                "exec.run",
                {"command": "pytest -q"},
                ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed",
                    error=ActionError(
                        code="EXEC_ERROR",
                        message="command exited with code 1",
                    ),
                ),
            ),
        ]
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY


def test_normal_result_no_enrichment() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.read",
                        arguments={"path": "app.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="file content here",
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(allowed_tools=frozenset({"file.read"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read file")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT

    second_call_messages = runtime.calls[1]["messages"]
    system_messages = [m for m in second_call_messages if m.role == "system"]
    assert not any("[system]" in m.content for m in system_messages)

    scratchpad = outcome.state.scratchpad
    assert scratchpad.get("micro_correction_count", 0) == 0


def test_enrichment_contains_tool_name_and_score() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={"cmd": "bad-cmd"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="command not found",
                ),
            )
        ],
    )

    run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(allowed_tools=frozenset({"exec.run"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run command")],
        tool_specs=_tool_specs("exec.run"),
    )

    second_call_messages = runtime.calls[1]["messages"]
    system_messages = [m for m in second_call_messages if m.role == "system"]
    enrichment = next(m for m in system_messages if "[system]" in m.content)

    assert "exec.run" in enrichment.content
    assert "1.00" in enrichment.content  # score formatted to 2 decimal places
    assert "command not found" in enrichment.content
    assert "Review before proceeding." in enrichment.content


def test_repeated_failure_sets_escalation_flag() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={"cmd": "pytest"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="exec.run",
                        arguments={"cmd": "pytest"},
                    ),
                    ToolCall(
                        id="call-3",
                        name="file.read",
                        arguments={"path": "log.txt"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed first time",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed second time",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="log content",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(
            allowed_tools=frozenset({"exec.run", "file.read"})
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests")],
        tool_specs=_tool_specs("exec.run", "file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    scratchpad = outcome.state.scratchpad
    assert scratchpad.get("micro_correction_count", 0) >= 2
    assert scratchpad.get("layer2_escalation_needed") is True


def test_different_failures_no_escalation() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={"cmd": "pytest"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="exec.run",
                        arguments={"cmd": "make build"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=5, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="make failed",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(allowed_tools=frozenset({"exec.run"})),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="run tests then build")],
        tool_specs=_tool_specs("exec.run"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    scratchpad = outcome.state.scratchpad
    assert scratchpad.get("layer2_escalation_needed") is not True


def test_successful_file_mutation_resets_duplicate_batch_memory() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="exec.run",
                        arguments={"cmd": "pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="file.write",
                        arguments={
                            "path": "greeting.py",
                            "content": "print('fixed')\n",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-3",
                        name="exec.run",
                        arguments={"cmd": "pytest -q"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="fixed and verified",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The fix was applied and the verification rerun passed.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6, llm_calls_max=10),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="pytest failed",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="file updated",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="pytest passed",
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_recovery(
            allowed_tools=frozenset({"exec.run", "file.write"})
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(role="user", content="fix the failing test and rerun it")
        ],
        tool_specs=_tool_specs("exec.run", "file.write"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "fixed and verified"
    assert [call["tool_choice"] for call in runtime.calls[:3]] == [
        "auto",
        "auto",
        "auto",
    ]


def _profile_with_budget_hint(
    *,
    allowed_tools: frozenset[str],
    max_iterations: int = 6,
    max_llm_calls_per_loop: int = 5,
    max_tool_calls_per_loop: int | None = None,
    budget_conserve_threshold: float = 0.20,
    profile_name: str = "shared_adaptive_test",
) -> AdaptiveToolLoopProfile:
    return AdaptiveToolLoopProfile(
        profile_name=profile_name,
        mode_name="act_adaptive",
        allowed_tools=allowed_tools,
        max_iterations=max_iterations,
        max_tool_calls_per_loop=max_tool_calls_per_loop,
        max_llm_calls_per_loop=max_llm_calls_per_loop,
        budget_conserve_threshold=budget_conserve_threshold,
        allow_llm_recovery_after_tool_failure=True,
    )


def test_tool_efficiency_guidance_injected_for_general_profile_with_budget_numbers() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Here are three snippet-backed headlines.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The model declares the general act answer complete.",
                },
                finish_reason="stop",
            )
        ]
    )
    loop_ctx = _LoopContext(state=_state())

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search", "web.fetch"}),
            max_iterations=12,
            max_tool_calls_per_loop=18,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="top 3 news today")],
        tool_specs=_tool_specs("web.search", "web.fetch"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    system_text = "\n".join(
        str(message.content)
        for message in runtime.calls[0]["messages"]
        if message.role == "system"
    )
    assert "Tool efficiency rules:" in system_text
    assert "summarize from the snippets directly" in system_text
    assert "current-events, latest-news, or top-N requests" in system_text
    assert "override any skill or example procedure" in system_text
    assert "Follow any operation order the user specifies" in system_text
    assert "Stop after completing the requested operations" in system_text
    assert "budget or per-tool limit error" in system_text
    assert "preserve the original task's named places" in system_text
    assert "12 iterations / 18 tool calls" in system_text


def test_tool_efficiency_guidance_is_absent_for_watch_and_consolidation_profiles() -> (
    None
):
    for profile_name, allowed_tools, tool_specs in (
        ("watch_check_v1", frozenset({"web.search"}), _tool_specs("web.search")),
        ("watch_action_v1", frozenset({"web.search"}), _tool_specs("web.search")),
        ("memory_consolidation_v1", frozenset(), []),
    ):
        runtime = _FakeRuntime(
            responses=[
                LLMResponse(
                    ok=True,
                    provider="fake",
                    model="fake-model",
                    output_text="Done.",
                    finish_reason="stop",
                )
            ]
        )
        loop_ctx = _LoopContext(state=_state())

        run_adaptive_tool_loop(
            loop_ctx,
            profile=_profile(
                profile_name=profile_name,
                allowed_tools=allowed_tools,
                max_iterations=3,
                max_tool_calls_per_loop=5,
            ),
            runtime=runtime,
            model="fake-model",
            initial_messages=[Message(role="user", content="background turn")],
            tool_specs=tool_specs,
        )

        system_text = "\n".join(
            str(message.content)
            for message in runtime.calls[0]["messages"]
            if message.role == "system"
        )
        assert "Tool efficiency rules:" not in system_text
        assert "summarize from the snippets directly" not in system_text
        assert "current-events, latest-news, or top-N requests" not in system_text


def test_general_profile_forces_answer_only_finalization_after_tool_budget_denial() -> (
    None
):
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "latest news"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-2",
                        name="web.search",
                        arguments={"query": "more latest news"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Here are the top three snippet-backed stories.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The available evidence supports the summary.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "Search snippets for three current stories."},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="tool_budget_calls_exceeded",
                    error=ActionError(
                        code="tool_budget_calls_exceeded",
                        message="tool_budget_calls_exceeded",
                        details={
                            "max_calls_per_tool": 8,
                            "tool_calls": 8,
                            "tool_name": "search.dispatch",
                        },
                    ),
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search"}),
            max_iterations=6,
            max_tool_calls_per_loop=18,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content="gather latest news last 48h and summarize top 3",
            )
        ],
        tool_specs=_tool_specs("web.search"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Here are the top three snippet-backed stories."
    assert runtime.calls[-1]["tool_choice"] == "none"
    assert runtime.calls[-1]["tools"] == []
    assert outcome.state.scratchpad["budget_answer_only_finalization_forced"] is True
    finalization_system_text = "\n".join(
        str(message.content)
        for message in runtime.calls[-1]["messages"]
        if message.role == "system"
    )
    assert (
        "No further tool calls are available in this turn." in finalization_system_text
    )
    assert "write the best user-facing final answer now" in finalization_system_text


def test_general_profile_forces_answer_only_finalization_after_tool_call_cap() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "latest news"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Here are the top three snippet-backed stories.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The available evidence supports the summary.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=6),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="search ok",
                    outputs={"content": "Search snippets for three current stories."},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search"}),
            max_iterations=6,
            max_tool_calls_per_loop=1,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[
            Message(
                role="user",
                content="gather latest news last 48h and summarize top 3",
            )
        ],
        tool_specs=_tool_specs("web.search"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Here are the top three snippet-backed stories."
    assert runtime.calls[-1]["tool_choice"] == "none"
    assert runtime.calls[-1]["tools"] == []
    assert outcome.state.scratchpad["budget_answer_only_finalization_forced"] is True


@pytest.mark.parametrize(
    "dependencies", [None, [], ["missing"]], ids=["unavailable", "valid", "dependency"]
)
def test_budget_closeout_status_recovery(dependencies: list[str] | None) -> None:
    status_call = ToolCall(
        id="status",
        name="submit_output",
        arguments={"status": "final_answer", "reasoning": "Written."},
        depends_on=dependencies or [],
    )
    has_status = dependencies is not None
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="file.write",
                        arguments={"path": "result.txt", "content": "done"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="files: result.txt\nvalidation: written",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="" if has_status else "typed status unavailable",
                tool_calls=[status_call] if has_status else [],
                finish_reason="tool_calls" if has_status else "stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=3),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="wrote result.txt",
                    outputs={"path": "result.txt", "bytes_written": 4},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"file.write"}),
            max_iterations=4,
            max_tool_calls_per_loop=1,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="write result.txt")],
        tool_specs=_tool_specs("file.write"),
    )

    assert len(runtime.calls) == outcome.state.llm_calls == 3
    assert runtime.calls[-1]["tool_choice"]["function"]["name"] == "submit_output"
    assert len(loop_ctx.commands) == 1
    if dependencies:
        assert outcome.termination_reason == ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
        assert outcome.action_result.error.code == "INVALID_DEPENDENCY_GRAPH"
        assert not outcome.final_text
        return
    assert outcome.final_text == "files: result.txt\nvalidation: written"
    if has_status:
        assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
        assert outcome.finalization_status["status"] == "final_answer"
    else:
        assert outcome.termination_reason == ADAPTIVE_TERM_FINALIZATION_INCOMPLETE
        assert outcome.state.scratchpad[
            "typed_finalization_status_conservative_fallback"
        ]


def test_engine_reserves_remaining_tokens_for_final_answer_after_tool_work() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="web.search",
                        arguments={"query": "Kyoto to Hakata timetable"},
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(input_tokens=60, output_tokens=1, total_tokens=61),
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Sourced itinerary delivered.",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "The available route evidence was synthesized.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tokens=100),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="route evidence found",
                    outputs={"content": "Kyoto to Hakata timetable evidence"},
                ),
            )
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            profile_name="general_adaptive_v1",
            allowed_tools=frozenset({"web.search"}),
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="research a train route")],
        tool_specs=_tool_specs("web.search"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "Sourced itinerary delivered."
    assert runtime.calls[1]["tools"] == []
    assert runtime.calls[1]["tool_choice"] == "none"
    assert outcome.state.scratchpad["final_answer_token_reserve_used"] is True
    assert loop_ctx.state.budgets_remaining.tool_calls > 0
    prompt = "\n".join(str(message.content) for message in runtime.calls[1]["messages"])
    assert "No further tool calls are available in this turn." in prompt
    assert "The tool budget or a per-tool limit has been reached." not in prompt


def test_budget_hint_injected_when_budget_below_threshold() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="file.read", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finalization_status={
                    "status": "final_answer",
                    "reasoning": "Requested file reads completed and final answer is present.",
                },
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_budget_hint(
            allowed_tools=frozenset({"file.read"}),
            profile_name="general_adaptive_v1",
            max_llm_calls_per_loop=3,
            max_tool_calls_per_loop=6,
            budget_conserve_threshold=0.50,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read files")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.state.scratchpad.get("budget_hint_injected") is True

    third_call_messages = runtime.calls[2]["messages"]
    system_messages = [m for m in third_call_messages if m.role == "system"]
    assert any("Budget is running low" in m.content for m in system_messages)
    assert any("Tool efficiency rules:" in m.content for m in system_messages)
    assert any("6 iterations / 6 tool calls" in m.content for m in system_messages)


def test_budget_hint_not_injected_above_threshold() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_budget_hint(
            allowed_tools=frozenset({"file.read"}),
            max_llm_calls_per_loop=10,  # 1 call / 10 max → 90% remaining, well above 0.20
            budget_conserve_threshold=0.20,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read one file")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert not outcome.state.scratchpad.get("budget_hint_injected")

    for call in runtime.calls:
        system_messages = [m for m in call["messages"] if m.role == "system"]
        assert not any("Budget is running low" in m.content for m in system_messages)


def test_budget_hint_injected_at_most_once() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="file.read", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_budget_hint(
            allowed_tools=frozenset({"file.read"}),
            max_llm_calls_per_loop=100,
            budget_conserve_threshold=0.99,  # always fires immediately
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read files")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT

    all_budget_hint_messages = 0
    for call in runtime.calls:
        system_messages = [m for m in call["messages"] if m.role == "system"]
        for m in system_messages:
            if "Budget is running low" in m.content:
                all_budget_hint_messages += 1
    assert all_budget_hint_messages >= 1


def test_repeated_tool_names_with_changed_arguments_do_not_stop_the_loop() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="file.read", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c3", name="file.read", arguments={"path": "c.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"}), max_iterations=10),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert outcome.final_text == "done"


def test_duplicate_pattern_finalization_uses_compact_evidence_fallback() -> None:
    large_output = "x" * 5000
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c3", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Final answer from compact evidence.",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read a.py",
                    outputs={"content": large_output},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read b.py",
                    outputs={"content": large_output},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="read c.py",
                    outputs={"content": large_output},
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile_with_budget_hint(
            allowed_tools=frozenset({"file.read"}),
            max_iterations=10,
            max_llm_calls_per_loop=3,
            profile_name="general_adaptive_v1",
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read and summarize")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT
    assert "tool evidence:" in outcome.final_text
    assert "file.read: read a.py" in outcome.final_text
    assert len(runtime.calls) == 3
    final_messages = runtime.calls[-1]["messages"]
    assert len(final_messages) == 2
    assert [message.role for message in final_messages] == ["system", "user"]
    assert "read and summarize" in final_messages[1].content
    assert len(final_messages[1].content) < 6000
    assert runtime.calls[-1]["tool_choice"] == "none"


def test_two_identical_tool_sequences_do_not_trigger_circular_pattern() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="file.read", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.read"}), max_iterations=10),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="read")],
        tool_specs=_tool_specs("file.read"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT


def test_different_tool_sequences_do_not_trigger_circular_pattern() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.read", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="exec.run", arguments={"cmd": "pytest"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c3", name="file.read", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="ok"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=frozenset({"file.read", "exec.run"}),
            max_iterations=10,
        ),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="mix of tools")],
        tool_specs=_tool_specs("file.read", "exec.run"),
    )

    assert outcome.termination_reason == ADAPTIVE_TERM_FINAL_TEXT


def test_productive_file_write_sequences_do_not_trigger_circular_pattern() -> None:
    runtime = _FakeRuntime(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c1", name="file.write", arguments={"path": "a.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c2", name="file.write", arguments={"path": "b.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="c3", name="file.write", arguments={"path": "c.py"})
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="result: scaffold complete",
                finish_reason="stop",
            ),
        ]
    )
    loop_ctx = _LoopContext(
        state=_state(tool_calls=10, llm_calls_max=20),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="wrote a.py"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="wrote b.py"
                ),
            ),
            CommandExecutionOutcome(
                approved_command=SimpleNamespace(),
                action_result=ActionResult(
                    command_id=new_uuid(), status="success", summary="wrote c.py"
                ),
            ),
        ],
    )

    outcome = run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(allowed_tools=frozenset({"file.write"}), max_iterations=10),
        runtime=runtime,
        model="fake-model",
        initial_messages=[Message(role="user", content="scaffold the files")],
        tool_specs=_tool_specs("file.write"),
    )

    assert outcome.termination_reason != ADAPTIVE_TERM_CIRCULAR_PATTERN
    assert len(runtime.calls) >= 4
