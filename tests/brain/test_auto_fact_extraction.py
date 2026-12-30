from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.modules.brain.adapters.context import LocalContextAdapter
from openminion.modules.brain.adapters.memory import LocalMemoryAdapter
from openminion.modules.brain.adapters.session import LocalSessionStore
from openminion.modules.brain.config import RunnerOptions, from_base_config
from openminion.modules.brain.constants import DEFAULT_CONFIG_FILENAME
from openminion.modules.brain.execution.memory import extract_user_message_candidates
from openminion.modules.brain.runner.tick.context import TickRunContext
from openminion.modules.brain.runner.tick.input_processing import process_user_input
from openminion.modules.brain.schemas import (
    AgentBudgets,
    AgentDefaults,
    AgentProfile,
    AutoFactExtractionConfig,
    BudgetCounters,
    LLMProfiles,
    WorkingState,
)


class _Logger:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict, dict]] = []

    def emit(self, event_type: str, payload: dict, **kwargs: Any) -> None:
        self.events.append((event_type, payload, kwargs))


class _MockLLM:
    def __init__(
        self,
        *,
        report: dict[str, Any] | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._report = report
        self._raise = raise_exc
        self.calls: list[dict[str, Any]] = []

    def estimate_tokens(self, *, model: str, context: dict[str, Any]) -> int:
        del model, context
        return 50

    def call_structured(
        self,
        *,
        model: str,
        purpose: str,
        context: dict[str, Any],
        schema: type,
        on_response=None,
    ) -> dict[str, Any]:
        self.calls.append(
            {"model": model, "purpose": purpose, "schema": schema.__name__}
        )
        if self._raise is not None:
            raise self._raise
        if self._report is None:
            return {"session_id": "s1", "agent_id": "a1", "items": []}
        return self._report


def _profile() -> AgentProfile:
    return AgentProfile(
        agent_id="afe-agent",
        role="general",
        llm_profiles=LLMProfiles(
            decide_model="decide-default",
            plan_model="plan-default",
            act_model=None,
            reflect_model="reflect-default",
            summarize_model="summarize-default",
        ),
        budgets=AgentBudgets(
            max_ticks_per_user_turn=10,
            max_tool_calls=5,
            max_a2a_calls=0,
            max_total_llm_tokens=5000,
            max_elapsed_ms=60_000,
        ),
        defaults=AgentDefaults(),
    )


def _state() -> WorkingState:
    return WorkingState(
        session_id="afe-session",
        agent_id="afe-agent",
        goal="hello",
        budgets_remaining=BudgetCounters(
            ticks=5,
            tool_calls=5,
            a2a_calls=0,
            tokens=5000,
            time_ms=60_000,
        ),
        trace_id="trace-afe-1",
    )


def _runner(
    tmp_path: Path,
    *,
    llm_api: Any,
    afe_config: Any = None,
) -> SimpleNamespace:
    session_store = LocalSessionStore(tmp_path / "sessions")
    context_api = LocalContextAdapter(session_store=session_store)
    memory_api = LocalMemoryAdapter(tmp_path / "memory")

    def _build_context(*, state, purpose, budget, hints, logger):
        del logger
        return context_api.build(
            session_id=state.session_id,
            agent_id=state.agent_id,
            purpose=purpose,
            budget=budget,
            hints=hints,
        )

    options = RunnerOptions()

    profile = _profile()
    if afe_config is not None:
        profile_payload = profile.model_dump(mode="python")
        profile_payload["auto_fact_extraction"] = afe_config
        profile = SimpleNamespace(
            **{k: v for k, v in profile_payload.items() if k != "auto_fact_extraction"}
        )
        profile.llm_profiles = _profile().llm_profiles
        profile.auto_fact_extraction = afe_config
        profile.agent_id = "afe-agent"

    return SimpleNamespace(
        profile=profile,
        options=options,
        llm_api=llm_api,
        context_api=context_api,
        session_api=session_store,
        memory_api=memory_api,
        _call_order_tracker={},
        _build_context=_build_context,
        _debit_tokens=lambda *args, **kwargs: None,
    )


def _candidate_payloads(tmp: str) -> list[dict[str, Any]]:
    jsonl = Path(tmp) / "memory" / "memory.jsonl"
    if not jsonl.exists():
        return []
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    payloads = [json.loads(line) for line in lines if line.strip()]
    return [payload for payload in payloads if payload.get("kind") == "candidate"]


# focused unit tests


def test_afe_report_schema_accepts_model_omitting_transport_ids() -> None:
    from openminion.modules.brain.schemas import UserMessageCandidateReport

    # Valid: items only, no session_id / agent_id.
    r = UserMessageCandidateReport.model_validate({"items": []})
    assert r.session_id is None
    assert r.agent_id is None
    # Still valid if the model echoes them back.
    r2 = UserMessageCandidateReport.model_validate(
        {"session_id": "s1", "agent_id": "a1", "items": []}
    )
    assert r2.session_id == "s1"


def test_process_user_input_skips_afe_for_explicit_tool_commands() -> None:
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM())
        logger = _Logger()
        state = _state()
        tick_ctx = TickRunContext(
            session_id=state.session_id,
            user_input='tool weather {"location":"san francisco"}',
            original_user_input='tool weather {"location":"san francisco"}',
            skip_initial_interpret=True,
        )

        with (
            patch(
                "openminion.modules.brain.execution.extract_user_message_candidates"
            ) as extract_mock,
            patch(
                "openminion.modules.brain.runner.tick.input_processing._runner_delegate",
                return_value=None,
            ),
        ):
            process_user_input(
                runner=runner,
                state=state,
                logger=logger,
                tick_ctx=tick_ctx,
            )

        extract_mock.assert_not_called()


def test_afe_stages_when_model_omits_transport_ids() -> None:
    report = {
        "items": [
            {
                "kind": "fact",
                "normalized_key": "fact:user_name",
                "title": "user name",
                "content": "Jay",
                "tags": [],
            }
        ]
    }
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM(report=report))
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay",
            logger=logger,
        )

        assert len(envelope["items"]) == 1
        assert envelope["items"][0]["content"] == "Jay"
        assert _candidate_payloads(tmp) == []


def test_afe_stages_candidates_from_user_message() -> None:
    report = {
        "session_id": "afe-session",
        "agent_id": "afe-agent",
        "items": [
            {
                "kind": "fact",
                "normalized_key": "fact:user_name",
                "title": "user name",
                "content": "Jay",
                "tags": [],
            },
            {
                "kind": "user_preference",
                "normalized_key": "user_preference:language",
                "title": "preferred language",
                "content": "TypeScript",
                "tags": [],
            },
        ],
    }
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM(report=report))
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay and I prefer TypeScript",
            logger=logger,
        )

        assert len(envelope["items"]) == 2
        record_types = {item["kind"] for item in envelope["items"]}
        assert record_types == {"fact", "user_preference"}
        # AFE-fixed initial confidence (0.3) — not whatever the model said.
        assert all(item["confidence"] == 0.3 for item in envelope["items"])
        assert _candidate_payloads(tmp) == []
        assert any(
            event_type == "brain.auto_fact_extraction.completed"
            for event_type, _p, _k in logger.events
        )


def test_afe_skips_when_user_message_too_short() -> None:
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM(report=None))
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="hi",
            logger=logger,
        )

        assert envelope == {"items": []}
        assert any(
            event_type == "brain.auto_fact_extraction.skipped"
            and payload.get("reason") == "user_message_too_short"
            for event_type, payload, _kw in logger.events
        )
        assert _candidate_payloads(tmp) == []


def test_afe_graceful_degradation_on_llm_failure() -> None:
    with TemporaryDirectory() as tmp:
        runner = _runner(
            Path(tmp),
            llm_api=_MockLLM(raise_exc=RuntimeError("provider timeout")),
        )
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay and I prefer TypeScript",
            logger=logger,
        )

        assert envelope == {"items": [], "error_code": "extraction_failed"}
        skipped = [
            (payload.get("reason"), payload.get("error"))
            for event_type, payload, _kw in logger.events
            if event_type == "brain.auto_fact_extraction.skipped"
        ]
        assert any(reason == "extraction_failed" for reason, _err in skipped)
        # Memory persistence was not touched on LLM failure.
        assert _candidate_payloads(tmp) == []


@pytest.mark.parametrize(
    "report",
    [
        {},
        {"items": "not a list"},
        {"items": [dict(kind="fact", normalized_key="fact:x", title=" ", content="x")]},
        {
            "items": [
                dict(kind="fact", normalized_key="fact:x", title="X", content="\t")
            ]
        },
    ],
)
def test_malformed_capture_is_not_completed_as_empty(tmp_path, report) -> None:
    runner = _runner(tmp_path, llm_api=_MockLLM(report=report))
    logger = _Logger()
    state = _state()
    result = extract_user_message_candidates(
        runner, state=state, user_message="My code is abc.", logger=logger
    )
    assert result == {"items": [], "error_code": "extraction_failed"}
    assert state.llm_calls_used == 1
    assert not any(
        kind == "brain.auto_fact_extraction.completed" for kind, _, _ in logger.events
    )


def test_afe_caps_items_per_turn() -> None:
    report = {
        "session_id": "afe-session",
        "agent_id": "afe-agent",
        "items": [
            {
                "kind": "fact",
                "normalized_key": f"fact:item_{idx}",
                "title": f"item {idx}",
                "content": f"content {idx}",
                "tags": [],
            }
            for idx in range(12)
        ],
    }

    report["items"][0]["title"] = " "

    with TemporaryDirectory() as tmp:
        runner = _runner(
            Path(tmp),
            llm_api=_MockLLM(report=report),
            afe_config=AutoFactExtractionConfig(
                max_items_per_turn=3, min_user_message_chars=1
            ),
        )
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="a long message with many facts",
            logger=logger,
        )

        assert len(envelope["items"]) == 3
        assert envelope["items"][1]["title"] == "item 1"
        completed = [
            payload
            for event_type, payload, _kw in logger.events
            if event_type == "brain.auto_fact_extraction.completed"
        ]
        assert len(completed) == 1
        assert completed[0]["extracted_items"] == 12
        assert completed[0]["staged_candidates"] == 0


def test_afe_does_not_write_before_bundle_commit() -> None:
    report = {
        "session_id": "afe-session",
        "agent_id": "afe-agent",
        "items": [
            {
                "kind": "fact",
                "normalized_key": "fact:user_name",
                "title": "user name",
                "content": "Jay",
                "tags": [],
            }
        ],
    }
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM(report=report))
        logger = _Logger()

        extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay",
            logger=logger,
        )

        assert _candidate_payloads(tmp) == []


def test_afe_preserves_model_authored_normalized_key() -> None:
    report = {
        "session_id": "afe-session",
        "agent_id": "afe-agent",
        "items": [
            {
                "kind": "fact",
                "normalized_key": "NOT A VALID KEY",
                "title": "user name",
                "content": "Jay",
                "tags": [],
            }
        ],
    }
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM(report=report))
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay",
            logger=logger,
        )

        assert envelope["items"][0]["normalized_key"] == "NOT A VALID KEY"


def test_afe_skips_when_memory_api_unavailable() -> None:
    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM())
        runner.memory_api = None
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay",
            logger=logger,
        )

        assert envelope == {"items": []}
        assert any(
            event_type == "brain.auto_fact_extraction.skipped"
            and payload.get("reason") == "memory_api_unavailable"
            for event_type, payload, _kw in logger.events
        )


def test_afe_skips_when_disabled() -> None:
    class _DisabledConfig:
        enabled = False

    with TemporaryDirectory() as tmp:
        runner = _runner(
            Path(tmp),
            llm_api=_MockLLM(),
            afe_config=_DisabledConfig(),
        )
        logger = _Logger()

        envelope = extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay",
            logger=logger,
        )

        assert envelope == {"items": []}
        assert any(
            event_type == "brain.auto_fact_extraction.skipped"
            and payload.get("reason") == "disabled"
            for event_type, payload, _kw in logger.events
        )


@pytest.mark.parametrize("reset_policy", [None, "mission_start"])
def test_afe_usage_survives_user_input_interpretation(tmp_path, reset_policy) -> None:
    from openminion.modules.brain.adapters.llm import LlmctlAdapter
    from openminion.modules.brain.diagnostics.usage import llm_usage_scope
    from openminion.modules.brain.runtime.tokens import debit_tokens
    from openminion.modules.llm.schemas import LLMResponse, UsageInfo
    from openminion.modules.telemetry.usage.coverage import coverage_from_session_events

    response = LLMResponse(
        ok=True,
        provider="test",
        model="reflect-default",
        output_text='{"items": []}',
        usage=UsageInfo(input_tokens=2025, output_tokens=675),
    )
    client = SimpleNamespace(call=Mock(return_value=response))
    runner = _runner(tmp_path, llm_api=LlmctlAdapter(client))
    runner._capture_authorized_for_turn = True
    runner._debit_tokens = lambda state, response, logger: debit_tokens(
        state=state, response=response, logger=logger
    )
    runner._clarify = lambda **kwargs: False
    runner._evaluate_meta = lambda **kwargs: None
    state, logger = _state(), _Logger()
    canonical_events = []
    event_owner = SimpleNamespace(
        emit_canonical_event=lambda session_id, event_type, payload, **kwargs: (
            canonical_events.append({"event_type": event_type, "payload": payload})
        )
    )
    with llm_usage_scope(event_owner, state.session_id, state.trace_id, "afe-run"):
        process_user_input(
            runner=runner,
            state=state,
            logger=logger,
            tick_ctx=TickRunContext(
                session_id=state.session_id,
                user_input="Repair the local adapter.",
                has_new_user_input=True,
                forced_reset_policy_name=reset_policy,
            ),
        )

    assert client.call.call_count == 1
    assert state.budgets_remaining.tokens == 2300
    assert state.llm_calls_used == (0 if reset_policy == "mission_start" else 1)
    assert state.phase == "INTERPRET"
    usage_events = [
        {"event_type": kind, "payload": payload}
        for kind, payload, _ in logger.events
        if kind == "llm.response"
    ]
    assert len(usage_events) == 1
    assert usage_events[0]["payload"]["usage"]["total_tokens"] == 2700
    coverage = coverage_from_session_events(canonical_events + usage_events)
    assert coverage.observed_llm_call_events == 1
    assert coverage.input_tokens.reported == coverage.output_tokens.reported == 1


@pytest.mark.parametrize(
    "outcome,charged,calls_used",
    [
        ("invalid", 2700, 1),
        ("provider_failure", 2700, 0),
        ("missing_usage", 0, 1),
        ("transport_failure", 0, 0),
    ],
)
def test_afe_charges_returned_usage_before_report_validation(
    tmp_path, outcome, charged, calls_used
) -> None:
    from openminion.modules.brain.adapters.llm import LlmctlAdapter
    from openminion.modules.brain.runtime.tokens import debit_tokens
    from openminion.modules.llm.schemas import LLMResponse, UsageInfo

    response = LLMResponse(
        ok=outcome != "provider_failure",
        provider="test",
        model="reflect-default",
        output_text='{"items": []}' if outcome != "invalid" else '{"items": "invalid"}',
        usage=UsageInfo()
        if outcome == "missing_usage"
        else UsageInfo(total_tokens=2700),
    )
    call = Mock(return_value=response)
    if outcome == "transport_failure":
        call.side_effect = RuntimeError("transport failed before response")
    runner = _runner(tmp_path, llm_api=LlmctlAdapter(SimpleNamespace(call=call)))
    runner._debit_tokens = lambda state, response, logger: debit_tokens(
        state=state, response=response, logger=logger
    )
    state = _state()
    report = extract_user_message_candidates(
        runner, state=state, user_message="Repair the local adapter.", logger=_Logger()
    )
    if outcome == "missing_usage":
        assert report == {"items": []}
    else:
        assert report == {"items": [], "error_code": "extraction_failed"}
    assert call.call_count == 1
    assert state.budgets_remaining.tokens == 5000 - charged
    assert state.llm_calls_used == calls_used
    assert _candidate_payloads(str(tmp_path)) == []


def _reflect_request_metadata(afe_config: Any) -> dict[str, Any]:
    """Hints AFE sends, through the reflect phase filter, into request metadata."""
    from openminion.modules.brain.adapters.llm.request import _request_metadata
    from openminion.modules.brain.runtime.context import _is_phase_hint_allowed

    with TemporaryDirectory() as tmp:
        runner = _runner(Path(tmp), llm_api=_MockLLM(), afe_config=afe_config)
        build = runner._build_context
        seen: list[dict[str, Any]] = []

        def _capture(*, hints, **kwargs):
            seen.append(dict(hints))
            return build(hints=hints, **kwargs)

        runner._build_context = _capture
        extract_user_message_candidates(
            runner,
            state=_state(),
            user_message="my name is Jay and I prefer TypeScript",
            logger=_Logger(),
        )

    assert len(seen) == 1
    kept = {
        key: value
        for key, value in seen[0].items()
        if _is_phase_hint_allowed(purpose="reflect", key=key)
    }
    return _request_metadata(purpose="reflect", context={}, hints=kept, mode_name=None)


@pytest.mark.parametrize("source", ["base_config", "brain_file"])
@pytest.mark.parametrize(
    ("brain", "expected"),
    [
        ({}, None),
        ({"thinking": "low"}, None),
        ({"auto_fact_extraction": {"max_items_per_turn": 3}}, None),
        (
            {"thinking": "low", "auto_fact_extraction": {"max_items_per_turn": 3}},
            None,
        ),
        ({"auto_fact_extraction": {"timeout_seconds": 5}}, 5),
        ({"auto_fact_extraction": {"timeout_seconds": 20}}, 20),
    ],
)
def test_afe_sends_only_a_configured_timeout(
    tmp_path: Path, source: str, brain: dict[str, Any], expected: int | None
) -> None:
    payload: dict[str, Any] = {
        "agents": {"openminion": {"name": "openminion", "provider": "echo"}},
        "default_agent": "openminion",
    }
    if source == "base_config":
        payload["brain"] = brain
    else:
        budgets = _profile().budgets.model_dump(mode="json")
        (tmp_path / DEFAULT_CONFIG_FILENAME).write_text(
            json.dumps({"brain": {"budgets": budgets, **brain}}), encoding="utf-8"
        )

    runtime = from_base_config(
        base_config=OpenMinionConfig.from_dict(payload),
        home_root=tmp_path,
        data_root=tmp_path / "data",
    )
    metadata = _reflect_request_metadata(
        runtime.brain.to_agent_profile().auto_fact_extraction
    )

    assert metadata.get("timeout_seconds") == expected
