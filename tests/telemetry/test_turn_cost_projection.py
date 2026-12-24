import pytest

from openminion.modules.brain.diagnostics.usage import (
    llm_usage_scope,
    record_llm_response,
)
from openminion.modules.llm.schemas import LLMResponse, UsageInfo
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore
from openminion.modules.telemetry.trace.turn_cost import project_turn_cost
from openminion.modules.telemetry.usage import StatsService


def test_turn_cost_projects_cadence_payload_and_delivery_boundary() -> None:
    events = [
        {
            "type": "llm.call.completed",
            "timestamp": "2026-07-20T08:00:01Z",
            "payload": {
                "purpose": "entry",
                "usage": {"input_tokens": 120, "output_tokens": 12},
                "request_bytes": 4096,
                "response_bytes": 256,
                "context_segment_count": 3,
                "context_tokens": 90,
                "context_bytes": 2048,
                "tool_schema_count": 8,
                "tool_schema_bytes": 1800,
                "exposed_tool_count": 8,
            },
        },
        {
            "type": "turn.assistant",
            "timestamp": "2026-07-20T08:00:02Z",
            "payload": {"content": "done"},
        },
        {
            "type": "llm.call.completed",
            "timestamp": "2026-07-20T08:00:03Z",
            "payload": {
                "purpose": "memory_reflection",
                "auxiliary": True,
                "usage": {"input_tokens": 20, "output_tokens": 4},
            },
        },
        {
            "type": "llm.call.retry",
            "timestamp": "2026-07-20T08:00:03Z",
            "payload": {"purpose": "memory_reflection"},
        },
        {
            "type": "chat.phase_timing",
            "timestamp": "2026-07-20T08:00:04Z",
            "payload": {
                "turn_id": "turn-1",
                "session_id": "session-1",
                "time_to_first_text_ms": 150,
                "provider_token_ttft_ms": None,
                "total_turn_ms": 400,
            },
        },
    ]

    cost = project_turn_cost(events, run_id="run-1")

    assert cost.provider_calls_critical_path == 1
    assert cost.provider_calls_post_delivery == 1
    assert cost.provider_calls_total == 2
    assert cost.provider_calls_auxiliary == 1
    assert cost.provider_retries == 1
    assert cost.call_purposes == ("entry", "memory_reflection")
    assert cost.input_tokens == 140
    assert cost.output_tokens == 16
    assert cost.request_bytes == 4096
    assert cost.tool_schema_count == 8
    assert cost.tool_schema_bytes == 1800
    assert cost.provider_token_ttft_ms is None
    assert cost.visible_text_ttft_ms == 150
    assert cost.total_wall_ms == 400


def test_turn_cost_preserves_unavailable_provider_facts_as_none() -> None:
    cost = project_turn_cost(
        [
            {
                "type": "llm.call.completed",
                "timestamp": "2026-07-20T08:00:01Z",
                "payload": {"purpose": "entry", "usage": {}},
            }
        ]
    )

    assert cost.request_bytes is None
    assert cost.context_tokens is None
    assert cost.cache_read_tokens is None
    assert cost.provider_token_ttft_ms is None
    assert cost.task_success is None


def test_failed_diagnostic_usage_survives_stats_readback_and_restart(tmp_path):
    database = tmp_path / "session.db"
    store = SQLiteSessionStore(database)
    try:
        session_id = store.create_session(
            initial_agent_id="agent", profile_version="v1"
        )
        with llm_usage_scope(store, session_id, "trace", "run"):
            record_llm_response(
                purpose="plan",
                response=LLMResponse(
                    ok=False,
                    provider="offline",
                    model="fixture",
                    usage=UsageInfo(input_tokens=10, output_tokens=2, total_tokens=12),
                    cost_usd=0.125,
                    cost_source="provider",
                ),
            )
        receipts = store.list_events(session_id, limit=None)
        failures = [event for event in receipts if event["type"] == "llm.call.failed"]
        assert len(failures) == 1
        assert failures[0]["payload"]["usage"]["prompt_tokens"] == 10
        stats = StatsService(store)
        before = stats.get_run_turn_cost("run", session_id=session_id)
        assert before is not None
        assert (
            before.provider_calls_total,
            before.input_tokens,
            before.output_tokens,
        ) == (1, 10, 2)
        summary = stats.get_session_token_usage(session_id)
        assert summary.total_provider_tokens == 12
        assert summary.as_payload()["costs"]["provider_cost_usd"] == 0.125
        assert (
            stats.get_run_turn_cost("run", session_id=session_id, event_limit=1) is None
        )
    finally:
        store.close()

    reopened = SQLiteSessionStore(database)
    try:
        assert reopened.list_events(session_id, limit=None) == receipts
        assert (
            StatsService(reopened).get_run_turn_cost("run", session_id=session_id)
            == before
        )
    finally:
        reopened.close()


@pytest.mark.parametrize("event_type", ["llm.call.completed", "llm.call.failed"])
@pytest.mark.parametrize(
    "value,expected",
    [(0, 0), ("7", 7), (None, None), (True, None), (-1, None), ("bad", None)],
)
def test_terminal_usage_aliases_preserve_reported_zero_and_unknown(
    event_type, value, expected
):
    cost = project_turn_cost(
        [
            {
                "type": event_type,
                "payload": {
                    "usage": {
                        "prompt_tokens": value,
                        "completion_tokens": value,
                        "cache_read_tokens": value,
                        "cache_write_tokens": value,
                    }
                },
            }
        ]
    )
    assert cost.provider_calls_total == 1
    assert (
        cost.input_tokens,
        cost.output_tokens,
        cost.cache_read_tokens,
        cost.cache_write_tokens,
    ) == (expected,) * 4


@pytest.mark.parametrize(
    "completion_scope,failure_scope,failure_payload,expected_calls",
    [
        ({"trace_id": "t"}, {"trace_id": "t"}, {}, 1),
        ({"run_id": "r"}, {"run_id": "r"}, {}, 1),
        ({"trace_id": "t", "run_id": "r"}, {"trace_id": "t"}, {}, 1),
        ({"trace_id": "t", "run_id": "r"}, {"trace_id": "t", "run_id": "other"}, {}, 2),
        ({"trace_id": "t", "run_id": "r"}, {"trace_id": "other", "run_id": "r"}, {}, 2),
        (
            {"trace_id": "t", "session_id": "s"},
            {"trace_id": "t", "session_id": "other"},
            {},
            2,
        ),
        ({}, {}, {}, 2),
        ({"trace_id": "t"}, {"trace_id": "t"}, {"llm_call_id": "call:1"}, 2),
        ({"trace_id": "t"}, {"trace_id": "t"}, {"llm_call_id": ""}, 2),
        ({"trace_id": "t"}, {"trace_id": "t"}, {"usage": {}}, 2),
        ({"trace_id": "t"}, {"trace_id": "t"}, {"usage": None}, 2),
        ({"trace_id": "t"}, {"trace_id": "t"}, {"usage": "invalid"}, 2),
        ({"trace_id": "t"}, {"trace_id": "t"}, {"usage": {"input_tokens": 0}}, 2),
    ],
)
def test_only_identified_status_only_failure_pairs_with_completion(
    completion_scope, failure_scope, failure_payload, expected_calls
):
    cost = project_turn_cost(
        [
            {
                "type": "llm.call.completed",
                "payload": {
                    "llm_call_id": "call",
                    "usage": {"input_tokens": 10},
                    **completion_scope,
                },
            },
            {
                "type": "llm.call.failed",
                "payload": {
                    "llm_call_id": "call",
                    **failure_scope,
                    **failure_payload,
                },
            },
        ]
    )
    assert cost.provider_calls_total == expected_calls
    assert cost.input_tokens == 10


def test_ambiguous_status_receipt_is_not_discarded():
    completions = [
        {
            "type": "llm.call.completed",
            "trace_id": "trace",
            "payload": {
                "llm_call_id": "call",
                "run_id": run,
                "usage": {"input_tokens": 3},
            },
        }
        for run in ("one", "two")
    ]
    failure = {
        "type": "llm.call.failed",
        "trace_id": "trace",
        "payload": {"llm_call_id": "call"},
    }
    cost = project_turn_cost([*completions, failure])
    assert cost.provider_calls_total == 3
    assert cost.input_tokens == 6


@pytest.mark.parametrize(
    "failure_scope,expected_calls,expected_post_delivery",
    [
        ({"session_id": "s", "trace_id": "t"}, 1, 0),
        ({"session_id": "s", "trace_id": "other"}, 2, 1),
        ({"session_id": "other", "trace_id": "t"}, 2, 1),
    ],
)
def test_top_level_status_identity_preserves_delivery_boundary(
    failure_scope, expected_calls, expected_post_delivery
):
    cost = project_turn_cost(
        [
            {
                "type": "llm.call.completed",
                "timestamp": "2026-07-20T08:00:01Z",
                "session_id": "s",
                "trace_id": "t",
                "payload": {
                    "llm_call_id": "call",
                    "run_id": "r",
                    "usage": {"input_tokens": 10},
                },
            },
            {"type": "turn.assistant", "timestamp": "2026-07-20T08:00:02Z"},
            {
                "type": "llm.call.failed",
                "timestamp": "2026-07-20T08:00:03Z",
                **failure_scope,
                "payload": {"llm_call_id": "call"},
            },
        ]
    )
    assert cost.provider_calls_total == expected_calls
    assert cost.provider_calls_post_delivery == expected_post_delivery
    assert cost.provider_calls_critical_path == 1
    assert cost.input_tokens == 10


def test_failed_calls_keep_delivery_retry_and_timing_facts():
    events = [
        {
            "type": "llm.call.failed",
            "timestamp": "2026-07-20T08:00:01Z",
            "payload": {
                "purpose": "plan",
                "usage": {},
            },
        },
        {"type": "llm.call.retry", "timestamp": "2026-07-20T08:00:02Z"},
        {"type": "turn.assistant", "timestamp": "2026-07-20T08:00:03Z"},
        {
            "type": "llm.call.failed",
            "timestamp": "2026-07-20T08:00:04Z",
            "payload": {
                "purpose": "reflect",
                "auxiliary": True,
                "usage": {"input_tokens": 5, "output_tokens": 2},
                "request_bytes": 10,
                "response_bytes": 4,
            },
        },
    ]
    cost = project_turn_cost(events)
    assert (
        cost.provider_calls_total,
        cost.provider_calls_critical_path,
        cost.provider_calls_post_delivery,
        cost.provider_calls_auxiliary,
    ) == (2, 1, 1, 1)
    assert cost.provider_retries == 1
    assert cost.call_purposes == ("plan", "reflect")
    assert (
        cost.input_tokens,
        cost.output_tokens,
        cost.request_bytes,
        cost.response_bytes,
    ) == (5, 2, 10, 4)
    events.append(
        {
            "type": "chat.phase_timing",
            "timestamp": "2026-07-20T08:00:05Z",
            "payload": {
                "provider_calls_total": 4,
                "provider_input_tokens": 0,
                "provider_output_tokens": 9,
                "provider_request_bytes": 20,
            },
        }
    )
    cost = project_turn_cost(events)
    assert cost.provider_calls_total == 4
    assert (cost.input_tokens, cost.output_tokens, cost.request_bytes) == (0, 9, 20)


def test_unpaired_status_failure_remains_an_unknown_call():
    cost = project_turn_cost(
        [{"type": "llm.call.failed", "payload": {"llm_call_id": "call"}}]
    )
    assert cost.provider_calls_total == 1
    assert cost.input_tokens is None
    assert cost.output_tokens is None


def test_unknown_completion_does_not_hide_known_failed_usage():
    cost = project_turn_cost(
        [
            {
                "type": "llm.call.completed",
                "trace_id": "trace",
                "payload": {
                    "llm_call_id": "call",
                    "usage": {},
                },
            },
            {
                "type": "llm.call.failed",
                "trace_id": "trace",
                "payload": {
                    "llm_call_id": "call",
                    "usage": {"prompt_tokens": 5},
                },
            },
        ]
    )
    assert cost.input_tokens == 5
    assert cost.output_tokens is None
