"""A truncated or filtered answer is not reported as an ordinary stop.

The controls drive the real entry decision, RESPOND dispatch, meta bridge,
result conversion and metadata owner.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from openminion.modules.brain.constants import TASK_CONTEXT_MAX_CHARS
from openminion.modules.brain.execution.dispatch import _respond_execute
from openminion.modules.brain.execution.loop_contracts import (
    ExecutionContext,
    ExecutionResult,
)
from openminion.modules.brain.execution.services import RunnerExecutionServices
from openminion.modules.brain.loop.context.task_context import updated_task_context
from openminion.modules.brain.loop.context.task_entry import (
    apply_entry_task_context,
    entry_task_preflight,
)
from openminion.modules.brain.meta import (
    MetaDirective,
    MetaMetrics,
    MetaResult,
    MetaState,
)
from openminion.modules.brain.runner import BrainRunner
from openminion.modules.brain.schemas import (
    BudgetCounters,
    RespondDecision,
    StepOutput,
    WorkingState,
)
from openminion.modules.brain.schemas.freshness import (
    FreshnessContract,
    FreshnessObligations,
)
from openminion.modules.llm.schemas import LLMRequest, LLMResponse, Message, UsageInfo
from openminion.services.brain.post_execution import postprocess_response
from tests.brain.runner_test_support import _profile, fake_logger, patch
from tests.brain.test_resolved_task_context import delta
from tests.brain.test_unified_turn_entry import _tool_response

ANSWER = "Order A-104 is ready."
USER_INPUT = "Summarize the report"


class _StaticEntryLLM:
    """The entry decision's provider call, answering once with a fixed response."""

    def __init__(self, response: LLMResponse) -> None:
        self.response = response

    def estimate_tokens(self, *, model: str, context: dict) -> int:
        del model, context
        return 1

    def call(self, request: LLMRequest) -> LLMResponse:
        del request
        return self.response


def _entry_response(
    *, text: str = ANSWER, finish_reason: str = "length"
) -> LLMResponse:
    return LLMResponse(
        ok=True,
        provider="test",
        model="decide-default",
        output_text=text,
        assistant_messages=[Message(role="assistant", content=text)],
        tool_calls=[],
        usage=UsageInfo(total_tokens=1),
        finish_reason=finish_reason,
    )


def _runner(response: LLMResponse) -> BrainRunner:
    return BrainRunner(
        profile=_profile(),
        session_api=_SessionAPI(),
        llm_api=_StaticEntryLLM(response),
        context_api=_ContextAPI(),
        tool_api=_ToolAPI(),
    )


class _SessionAPI:
    def list_events(self, *_args, **_kwargs) -> list:
        return []

    def append_event(self, *_args, **_kwargs) -> None:
        return None

    def append_turn(self, *_args, **_kwargs) -> None:
        return None

    def put_working_state(self, *_args, **_kwargs) -> None:
        return None


class _ContextAPI:
    def build(self, *_args, **_kwargs) -> dict:
        return {}

    def make_delta(self, **_kwargs) -> dict:
        return {"ref": "delta-1"}

    def maybe_compact(self, **_kwargs) -> None:
        return None


class _ToolAPI:
    def __init__(self) -> None:
        self.registry = SimpleNamespace(_tools={})


def _decide(response: LLMResponse, *, user_input: str = USER_INPUT):
    runner = _runner(response)
    state = WorkingState(
        session_id="finish-reason-session",
        agent_id="router-agent",
        budgets_remaining=BudgetCounters(
            ticks=10, tool_calls=5, a2a_calls=5, tokens=20000, time_ms=10000
        ),
    )
    with (
        patch.object(runner, "_estimate_tokens", return_value=1),
        patch.object(runner, "_debit_tokens", return_value=None),
    ):
        decision = runner._decide(
            state=state, user_input=user_input, logger=fake_logger()
        )
    return runner, state, decision


def _meta_override(runner: BrainRunner, directive: MetaDirective) -> None:
    runner.set_meta_override(
        "before_respond",
        MetaResult(
            meta_state=MetaState.NORMAL,
            directive=directive,
            metrics=MetaMetrics(),
        ),
    )


def _respond(
    response: LLMResponse,
    *,
    directive: MetaDirective | None = None,
    state_setup=None,
    decision: RespondDecision | None = None,
    nested: bool = False,
) -> tuple[ExecutionResult, StepOutput, dict[str, str]]:
    runner, state, entry_decision = _decide(response)
    if state_setup is not None:
        state_setup(state)
    if directive is not None:
        _meta_override(runner, directive)
    ctx = ExecutionContext(
        state=state,
        decision=entry_decision if decision is None else decision,
        user_input=USER_INPUT,
        logger=fake_logger(),
        options=runner.options,
        llm_adapter=None,
        command_executor=_NoCommands(),
        _services=RunnerExecutionServices(
            runner=runner, suppress_lifecycle_exit_statuses=nested
        ),
    )
    result = _respond_execute(ctx)
    step_output = result.to_step_output()
    return result, step_output, _turn_metadata(step_output)


class _NoCommands:
    def execute(self, *_args, **_kwargs):
        raise AssertionError("the respond route executes no commands")


def _turn_metadata(
    step_output,
    *,
    tool_results_payload: list | None = None,
    termination_reason: str = "model_final",
) -> dict[str, str]:
    owner = MagicMock(_telemetryctl=None)
    owner._build_turn_response_metadata.return_value = {}
    owner._identity_metadata.return_value = {}
    owner._extract_memory_policy_metadata.return_value = {}
    with patch.object(
        postprocess_response, "_attach_postprocess_action_metadata", autospec=True
    ):
        return postprocess_response._build_postprocess_response_metadata(
            owner,
            runner=MagicMock(),
            step_out=step_output,
            session_id="finish-reason-session",
            request_id=None,
            elapsed_ms=0.0,
            llm_steps=1,
            termination_reason=termination_reason,
            tool_results_payload=list(tool_results_payload or []),
            finalization_payload=None,
            response_text="",
            is_pae_idle_tick_noop=False,
        )


def test_an_unchanged_truncated_answer_reports_the_provider_termination() -> None:
    result, step_output, metadata = _respond(_entry_response(finish_reason="length"))

    assert metadata["finish_reason"] == "length"
    assert step_output.message == ANSWER
    assert result.accepted_finish_reason == "length"


def test_an_unchanged_filtered_answer_reports_the_provider_termination() -> None:
    _, _, metadata = _respond(_entry_response(finish_reason="content_filter"))

    assert metadata["finish_reason"] == "content_filter"


def test_an_ordinary_answer_still_reports_stop() -> None:
    _, _, metadata = _respond(_entry_response(finish_reason="stop"))

    assert metadata["finish_reason"] == "stop"


def test_a_stopped_override_reports_stop() -> None:
    result, step_output, metadata = _respond(
        _entry_response(finish_reason="length"),
        directive=MetaDirective(override_next_state="STOPPED", note_to_user="stop now"),
    )

    assert result.status == "stopped"
    assert step_output.message == "stop now"
    assert metadata["finish_reason"] == "stop"


def test_a_waiting_override_reports_stop() -> None:
    result, step_output, metadata = _respond(
        _entry_response(finish_reason="length"),
        directive=MetaDirective(
            override_next_state="WAITING", escalation_question="clarify now"
        ),
    )

    assert result.status == "waiting_user"
    assert step_output.message == "clarify now"
    assert metadata["finish_reason"] == "stop"


def test_a_byte_identical_respond_override_reports_stop() -> None:
    result, step_output, metadata = _respond(
        _entry_response(finish_reason="length"),
        directive=MetaDirective(override_next_state="RESPOND", note_to_user=ANSWER),
    )

    assert step_output.message == ANSWER
    assert metadata["finish_reason"] == "stop"
    assert result.accepted_finish_reason == ""


def test_a_prepended_note_reports_stop() -> None:
    _, step_output, metadata = _respond(
        _entry_response(finish_reason="length"),
        directive=MetaDirective(note_to_user="NOTE:"),
    )

    assert step_output.message == f"NOTE:\n{ANSWER}"
    assert metadata["finish_reason"] == "stop"


def test_a_freshness_rewrite_reports_stop() -> None:
    def require_live_evidence(state: WorkingState) -> None:
        state.freshness_contract = FreshnessContract(
            domain="shopping", time_sensitive=True
        )
        state.freshness_obligations = FreshnessObligations(require_live_data=True)

    result, step_output, metadata = _respond(
        _entry_response(finish_reason="length"), state_setup=require_live_evidence
    )

    assert step_output.message != ANSWER
    assert "grounded current shopping answer" in str(step_output.message)
    assert result.accepted_finish_reason == ""
    assert metadata["finish_reason"] == "stop"


def test_a_recovered_tool_parity_decision_carries_no_accepted_answer() -> None:
    _, _, decision = _decide(
        _entry_response(finish_reason="length"), user_input="tool time.now"
    )

    assert decision.route == "act"
    assert getattr(decision, "_entry_response", None) is None


def test_a_decision_without_an_accepted_answer_reports_stop() -> None:
    runner, state, decision = _decide(_entry_response(finish_reason="stop"))
    decision._entry_response = None
    ctx = ExecutionContext(
        state=state,
        decision=decision,
        user_input=USER_INPUT,
        logger=fake_logger(),
        options=runner.options,
        llm_adapter=None,
        command_executor=_NoCommands(),
        _services=RunnerExecutionServices(runner=runner),
    )

    step_output = _respond_execute(ctx).to_step_output()

    assert _turn_metadata(step_output)["finish_reason"] == "stop"


def test_an_error_status_still_wins_over_the_provider_termination() -> None:
    _, step_output, _ = _respond(_entry_response(finish_reason="length"))
    failed = ExecutionResult(
        status="failed",
        working_state=step_output.working_state,
        message=step_output.message,
        accepted_finish_reason="length",
    ).to_step_output()

    assert _turn_metadata(failed)["finish_reason"] == "error"


def test_a_tool_final_turn_keeps_its_own_reason() -> None:
    _, step_output, _ = _respond(_entry_response(finish_reason="length"))

    metadata = _turn_metadata(
        step_output,
        tool_results_payload=[{"tool_name": "file.read", "ok": True}],
        termination_reason="tool_final",
    )

    assert metadata["finish_reason"] == "tool_calls"


def test_step_output_public_schema_is_unchanged() -> None:
    """`finish_reason` is not part of the serialized StepOutput contract."""
    assert "finish_reason" not in StepOutput.model_fields
    assert "_accepted_finish_reason" not in StepOutput.model_fields
    assert "_task_context_wait_reason" not in StepOutput.model_fields
    assert "_task_context_wait_reason" not in RespondDecision.model_fields

    working_state = WorkingState(
        session_id="finish-reason-session",
        agent_id="router-agent",
        budgets_remaining=BudgetCounters(
            ticks=1, tool_calls=1, a2a_calls=1, tokens=1, time_ms=1
        ),
    )
    payload = {
        "session_id": "finish-reason-session",
        "status": "done",
        "message": ANSWER,
        "working_state": working_state.model_dump(),
    }

    # It still accepts the payloads it accepted before ...
    step_output = StepOutput.model_validate(payload)
    assert step_output.model_dump() == StepOutput(**payload).model_dump()
    assert "finish_reason" not in step_output.model_dump()

    # ... and still rejects the extra field it never had.
    with pytest.raises(ValidationError) as error:
        StepOutput.model_validate({**payload, "finish_reason": None})
    assert error.value.errors()[0]["type"] == "extra_forbidden"

    step_output._accepted_finish_reason = "length"
    assert step_output.model_dump() == StepOutput(**payload).model_dump()
    assert "finish_reason" not in json.dumps(step_output.model_dump())
    assert "finish_reason" not in json.dumps(StepOutput.model_json_schema())


WAIT_KEY = "task_context_wait_reason"
CAPACITY = "task_context_capacity_exceeded"
INVALID = "invalid_task_context_update"
REQUIRED = "task_context_update_required"
_LONG_INPUT = "x" * (TASK_CONTEXT_MAX_CHARS + 1)


def _active_task():
    text = "Compare ALPHA"
    return updated_task_context(
        None, delta(0, text, operation="start", objective=text), user_input=text
    )


def _producer(reason: str, *, recovery_only: bool = False) -> RespondDecision:
    state = SimpleNamespace(
        resolved_task_context=_active_task() if reason == INVALID else None,
        task_context_needs_update=reason == REQUIRED,
        trace_id="trace-1",
    )
    if reason == REQUIRED:
        decision = entry_task_preflight(state, has_new_input=False)
    else:
        decision = apply_entry_task_context(
            state,
            _tool_response("research", {"sub_intents": []}),
            user_input=_LONG_INPUT,
            clarify=False,
            logger=SimpleNamespace(emit=lambda *_args, **_kwargs: None),
            recovery_only=recovery_only,
        )
    assert decision is not None and decision.reason_code == reason
    return decision


def _model_clarify(reason: str) -> RespondDecision:
    return RespondDecision.model_validate(
        {
            "route": "respond",
            "respond_kind": "clarify",
            "reason_code": reason,
            "question": "Please shorten the request.",
        }
    )


@pytest.mark.parametrize("reason", [CAPACITY, INVALID, REQUIRED])
def test_an_admitted_producer_wait_reports_its_reason(reason: str) -> None:
    result, step_output, metadata = _respond(
        _entry_response(), decision=_producer(reason)
    )

    assert result.status == "waiting_user"
    assert metadata[WAIT_KEY] == reason
    assert metadata["finish_reason"] == "stop"
    assert step_output.status == "waiting_user"


def test_a_model_shaped_clarify_with_a_producer_code_reports_no_reason() -> None:
    result, _, metadata = _respond(_entry_response(), decision=_model_clarify(CAPACITY))

    assert result.status == "waiting_user"
    assert WAIT_KEY not in metadata
    assert metadata["finish_reason"] == "stop"


def test_a_model_cannot_supply_the_private_producer_field() -> None:
    payload = {
        "route": "respond",
        "respond_kind": "clarify",
        "reason_code": CAPACITY,
        "question": "q",
    }
    for key in ("_task_context_wait_reason", WAIT_KEY):
        with pytest.raises(ValidationError) as error:
            RespondDecision.model_validate({**payload, key: CAPACITY})
        assert error.value.errors()[0]["type"] == "extra_forbidden"
    dumped = json.dumps(_producer(CAPACITY).model_dump())
    assert "_task_context_wait_reason" not in dumped and WAIT_KEY not in dumped


def test_a_recovery_only_rejection_keeps_its_text_but_reports_no_reason() -> None:
    admitted = _producer(CAPACITY)
    recovery = _producer(CAPACITY, recovery_only=True)

    assert recovery.reason_code == CAPACITY
    assert recovery.question == admitted.question
    _, _, metadata = _respond(_entry_response(), decision=recovery)
    assert WAIT_KEY not in metadata


@pytest.mark.parametrize(
    "directive",
    [
        MetaDirective(override_next_state="STOPPED", note_to_user="stop now"),
        MetaDirective(override_next_state="WAITING", escalation_question="clarify now"),
        MetaDirective(
            override_next_state="RESPOND", note_to_user=_producer(CAPACITY).question
        ),
        MetaDirective(note_to_user="NOTE:"),
    ],
    ids=["stopped", "waiting", "byte_identical", "prepended"],
)
def test_a_replaced_producer_wait_reports_no_reason(directive: MetaDirective) -> None:
    decision = _producer(CAPACITY)
    result, _, metadata = _respond(
        _entry_response(), directive=directive, decision=decision
    )

    assert result.task_context_wait_reason == ""
    assert WAIT_KEY not in metadata
    assert metadata["finish_reason"] == "stop"


def test_a_respond_without_an_accepted_decision_reports_no_reason() -> None:
    runner, state, _ = _decide(_entry_response())

    step_output = runner._respond_with_meta(
        state=state,
        logger=fake_logger(),
        message="Please restate the request.",
        status="waiting_user",
    )

    assert step_output.status == "waiting_user"
    assert WAIT_KEY not in _turn_metadata(step_output)


def test_the_next_turn_does_not_inherit_a_producer_reason() -> None:
    runner, state, entry_decision = _decide(_entry_response())
    services = RunnerExecutionServices(runner=runner)

    def turn(decision: RespondDecision) -> dict[str, str]:
        ctx = ExecutionContext(
            state=state,
            decision=decision,
            user_input=USER_INPUT,
            logger=fake_logger(),
            options=runner.options,
            llm_adapter=None,
            command_executor=_NoCommands(),
            _services=services,
        )
        return _turn_metadata(_respond_execute(ctx).to_step_output())

    assert turn(_producer(CAPACITY))[WAIT_KEY] == CAPACITY
    assert state.decision_reason_code == ""
    assert WAIT_KEY not in turn(_model_clarify(CAPACITY))
    assert WAIT_KEY not in turn(entry_decision)


def test_a_producer_reason_is_not_persisted_or_inferred_after_restart() -> None:
    _, step_output, metadata = _respond(_entry_response(), decision=_producer(CAPACITY))
    assert metadata[WAIT_KEY] == CAPACITY

    # Even a stored decision_reason_code equal to the producer code is not read.
    step_output.working_state.decision_reason_code = CAPACITY
    restored = StepOutput.model_validate_json(step_output.model_dump_json())

    assert WAIT_KEY not in json.dumps(restored.model_dump())
    assert WAIT_KEY not in _turn_metadata(restored)


def _old_only(*, state, logger, message, status, action_result, accepted_finish_reason):
    return {"accepted_finish_reason": accepted_finish_reason}


def _neither(*, state, logger, message, status, action_result):
    return {}


def _new_only(
    *, state, logger, message, status, action_result, task_context_wait_reason
):
    return {"task_context_wait_reason": task_context_wait_reason}


def _both(**kwargs):
    return kwargs


@pytest.mark.parametrize(
    ("delegate", "expected"),
    [
        (_old_only, {"accepted_finish_reason": "stop"}),
        (_neither, {}),
        (_new_only, {"task_context_wait_reason": CAPACITY}),
        (
            _both,
            {"accepted_finish_reason": "stop", "task_context_wait_reason": CAPACITY},
        ),
    ],
    ids=["old_only", "neither", "new_only", "var_kwargs"],
)
def test_services_pass_each_respond_keyword_the_delegate_accepts(
    delegate, expected: dict[str, str]
) -> None:
    services = RunnerExecutionServices(
        runner=SimpleNamespace(_respond_with_meta=delegate)
    )

    received = services.respond_with_meta(
        state=SimpleNamespace(),
        logger=fake_logger(),
        message=ANSWER,
        status="completed",
        accepted_finish_reason="stop",
        task_context_wait_reason=CAPACITY,
    )

    reason_keys = ("accepted_finish_reason", "task_context_wait_reason")
    assert {key: received[key] for key in reason_keys if key in received} == expected


def test_a_nested_passthrough_wait_reports_no_reason() -> None:
    result, step_output, metadata = _respond(
        _entry_response(), decision=_producer(CAPACITY), nested=True
    )

    assert result.status == "waiting_user"
    assert result.task_context_wait_reason == ""
    assert step_output.status == "waiting_user"
    assert WAIT_KEY not in metadata
