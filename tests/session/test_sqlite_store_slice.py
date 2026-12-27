from __future__ import annotations

from contextlib import closing
from pathlib import Path
import subprocess
import sys
from threading import RLock

import pytest

from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore
from openminion.modules.session.storage.slices import SliceStore


@pytest.fixture()
def store(tmp_path: Path) -> SQLiteSessionStore:
    db_path = tmp_path / "sess-slice.db"
    session_store = SQLiteSessionStore(db_path)
    yield session_store
    session_store.close()


def test_slice_cache_invalidation(store: SQLiteSessionStore) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )

    first = store.get_slice(session_id, purpose="act", limits={"max_turns": 4})
    second = store.get_slice(session_id, purpose="act", limits={"max_turns": 4})
    assert first["slice_version"] == second["slice_version"]

    store.append_turn(session_id, role="user", content="hi")
    third = store.get_slice(session_id, purpose="act", limits={"max_turns": 4})
    assert third["slice_version"] != first["slice_version"]


def test_slice_v15_includes_context_fields(store: SQLiteSessionStore) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )

    prompt_ctx = store.create_prompt_context(session_id)
    checkpoint_id = store.save_compression_checkpoint(session_id, bundle_json="{}")
    seed_id = store.save_seed_bundle(
        session_id, source_bundle_id="bundle", sections_json="[]", total_tokens=1
    )

    store.append_event(
        session_id,
        event_type="session.compaction.archive",
        payload={"relative_path": "archive/2026-03-11.jsonl"},
    )

    slice_v15 = store.get_slice(session_id, purpose="act", limits={"max_turns": 2})
    assert slice_v15["prompt_context_id"] == prompt_ctx
    assert slice_v15["checkpoint_id"] == checkpoint_id
    assert slice_v15["seed_bundle_id"] == seed_id
    assert slice_v15["archive_refs"]


def test_non_decide_slice_carries_first_user_task_anchor(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )
    store.append_turn(session_id, role="user", content="Build the scratch project.")
    store.append_turn(session_id, role="assistant", content="I will start.")
    store.append_turn(session_id, role="tool", content="file.write pyproject")
    store.append_turn(session_id, role="assistant", content="Need confirmation.")
    store.append_turn(session_id, role="user", content="yes")
    store.append_turn(session_id, role="tool", content="file.list_dir result")

    slice_v15 = store.get_slice(session_id, purpose="act", limits={"max_turns": 2})

    recent = slice_v15["recent_turns"]
    assert [turn["role"] for turn in recent] == ["user", "user", "tool"]
    assert recent[0]["text"] == "Build the scratch project."
    assert recent[-1]["text"] == "file.list_dir result"


def test_decide_slice_preserves_tail_only_without_task_anchor(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )
    store.append_turn(session_id, role="user", content="Build the scratch project.")
    store.append_turn(session_id, role="assistant", content="I will start.")
    store.append_turn(session_id, role="tool", content="file.write pyproject")
    store.append_turn(session_id, role="assistant", content="Need confirmation.")
    store.append_turn(session_id, role="user", content="yes")
    store.append_turn(session_id, role="tool", content="file.list_dir result")

    slice_v15 = store.get_slice(session_id, purpose="decide", limits={"max_turns": 2})

    recent = slice_v15["recent_turns"]
    assert [turn["text"] for turn in recent] == ["yes", "file.list_dir result"]


def test_non_decide_slice_does_not_duplicate_anchor_already_in_tail(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )
    store.append_turn(session_id, role="user", content="Build the scratch project.")
    store.append_turn(session_id, role="assistant", content="I will start.")

    slice_v15 = store.get_slice(session_id, purpose="act", limits={"max_turns": 8})

    assert [turn["text"] for turn in slice_v15["recent_turns"]] == [
        "Build the scratch project.",
        "I will start.",
    ]


def test_slice_v15_includes_total_turn_count_and_conversation_summary(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )

    store.append_turn(
        session_id,
        role="user",
        content="Please plan a two week Japan trip with hotels and budget.",
    )
    store.append_event(
        session_id,
        event_type="tool.completed",
        payload={"tool_name": "web.search", "summary": "Japan travel search"},
    )
    store.append_turn(
        session_id,
        role="assistant",
        content=(
            "I created a detailed Japan plan with Tokyo, Kyoto, Hiroshima, "
            "and Osaka hotel areas."
        ),
    )
    store.append_event(
        session_id,
        event_type="turn.outcome",
        payload={"mode_name": "act"},
    )

    slice_v15 = store.get_slice(
        session_id,
        purpose="decide",
        limits={"max_turns": 2},
    )

    assert slice_v15["total_turn_count"] == 2
    assert "conversation_summary" in slice_v15
    assert "turn_index=1" in slice_v15["conversation_summary"]
    assert "user_preview=" in slice_v15["conversation_summary"]
    assert 'route_type="act"' in slice_v15["conversation_summary"]
    assert "assistant_response_tokens=" in slice_v15["conversation_summary"]
    assert 'tool_families_used=["web"]' in slice_v15["conversation_summary"]
    assert "assistant_tail_preview=" in slice_v15["conversation_summary"]


def test_slice_v15_reconstructs_active_task_plan(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )

    store.append_event(
        session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Build APD",
                "steps": [
                    {
                        "step_id": "inspect",
                        "description": "Inspect seams",
                        "tool_families": ["file"],
                    },
                    {
                        "step_id": "patch",
                        "description": "Patch code",
                        "depends_on": ["inspect"],
                        "tool_families": ["code"],
                    },
                ],
            }
        },
    )
    store.append_event(
        session_id,
        event_type="task_plan.step_completed",
        payload={
            "plan_id": "plan-1",
            "step_id": "inspect",
            "output_summary": "Found the context and session seams.",
        },
    )

    slice_v15 = store.get_slice(
        session_id,
        purpose="decide",
        limits={"max_turns": 2},
    )

    active_plan = slice_v15["active_task_plan"]
    assert active_plan["plan_id"] == "plan-1"
    assert active_plan["steps"][0]["status"] == "completed"
    assert active_plan["steps"][0]["output_summary"] == (
        "Found the context and session seams."
    )
    assert active_plan["steps"][1]["depends_on"] == ["inspect"]

    store.append_event(
        session_id,
        event_type="task_plan.revised",
        payload={
            "reason": "scope changed",
            "plan": {
                "plan_id": "plan-1",
                "objective": "Build APD",
                "steps": [
                    {
                        "step_id": "ship",
                        "description": "Ship the feature",
                        "tool_families": ["code"],
                    }
                ],
            },
        },
    )
    after_revision = store.get_slice(
        session_id,
        purpose="decide",
        limits={"max_turns": 2},
    )
    assert after_revision["active_task_plan"]["steps"][0]["step_id"] == "ship"

    with pytest.raises(ValueError, match="every step"):
        store.append_event(session_id, "task_plan.completed", {"plan_id": "plan-1"})
    assert store.get_events(session_id, types=["task_plan.completed"]) == []
    store.append_event(
        session_id, "task_plan.step_completed", {"plan_id": "plan-1", "step_id": "ship"}
    )
    store.append_event(
        session_id,
        event_type="task_plan.completed",
        payload={"plan_id": "plan-1", "reason": "done"},
    )
    after_completion = store.get_slice(
        session_id,
        purpose="decide",
        limits={"max_turns": 2},
    )
    assert after_completion["active_task_plan"] is None


def test_historical_cross_plan_revision_and_pending_completion_reopen(tmp_path) -> None:
    path = tmp_path / "history.db"
    plan = {
        "plan_id": "old",
        "objective": "Ship",
        "steps": [{"step_id": "ship", "description": "Ship it"}],
    }
    with closing(SQLiteSessionStore(path)) as store:
        session_id = store.create_session(initial_agent_id="agent")
        store.append_event(session_id, "task_plan.declared", {"plan": plan})
        # Pre-guard rows must exercise the historical fold, not today's append policy.
        with store._record_store.transaction():
            for event_type, payload in (
                ("task_plan.revised", {"plan": {**plan, "plan_id": "new"}}),
                ("task_plan.completed", {"plan_id": "new"}),
            ):
                store._event_store.insert_session_event_tx(
                    session_id=session_id,
                    event_type=event_type,
                    payload=payload,
                    actor_type="agent",
                    actor_id="agent",
                    trace_id=None,
                    span_id=None,
                    task_id=None,
                    parent_event_id=None,
                    refs=None,
                    importance=1,
                    redaction="none",
                )
    with closing(SQLiteSessionStore(path)) as reopened:
        assert reopened.get_active_task_plan(session_id) is None


def test_task_plan_append_checks_current_dependencies_across_stores(tmp_path) -> None:
    path = tmp_path / "plans.db"
    plan = {
        "plan_id": "plan-1",
        "objective": "Ship",
        "root_goal_id": "goal-1",
        "steps": [
            {"step_id": "build", "description": "Build"},
            {"step_id": "ship", "description": "Ship"},
        ],
    }
    ship = {"plan_id": "plan-1", "step_id": "ship"}
    build = {"plan_id": "plan-1", "step_id": "build"}
    with (
        closing(SQLiteSessionStore(path)) as store,
        closing(SQLiteSessionStore(path)) as other,
    ):
        session_id = store.create_session(initial_agent_id="agent")
        store.append_event(session_id, "task_plan.declared", {"plan": plan})
        assert store.get_active_task_plan(session_id)["steps"][1]["depends_on"] == []
        plan["steps"][1]["depends_on"] = ["build"]
        del plan["root_goal_id"]
        other.append_event(session_id, "task_plan.revised", {"plan": plan})
        with pytest.raises(ValueError, match="depend"):
            store.append_event(session_id, "task_plan.step_completed", ship)
        assert store.get_events(session_id, types=["task_plan.step_completed"]) == []
        store.append_event(session_id, "task_plan.step_completed", build)
        store.append_event(session_id, "task_plan.step_completed", ship)
        stale = other.get_active_task_plan(session_id)
        stale["steps"][0]["output_summary"] = "replacement build"
        with pytest.raises(ValueError, match="ship requires fresh completion"):
            other.append_event(
                session_id,
                "task_plan.step_completed",
                {**build, "output_summary": "replacement build"},
            )
        with pytest.raises(ValueError, match="ship requires fresh completion"):
            other.append_event(session_id, "task_plan.revised", {"plan": stale})
        assert not store.get_active_task_plan(session_id)["steps"][0]["output_summary"]

    readback = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """
import sys
from contextlib import closing
from openminion.modules.session import SQLiteSessionStore

with closing(SQLiteSessionStore(sys.argv[1])) as store:
    print(store.get_active_task_plan(sys.argv[2])["root_goal_id"])
""",
            str(path),
            session_id,
        ],
        text=True,
    )
    assert readback.strip() == "goal-1"
    with closing(SQLiteSessionStore(path)) as reopened:
        active = reopened.get_active_task_plan(session_id)
        assert [step["status"] for step in active["steps"]] == [
            "completed",
            "completed",
        ]
        reopened.append_event(session_id, "task_plan.completed", {"plan_id": "plan-1"})
        with pytest.raises(ValueError):
            reopened.append_event(session_id, "task_plan.step_completed", ship)


@pytest.mark.parametrize(
    "event_type,payload",
    [
        (
            "task_plan.revised",
            {
                "plan_id": "other",
                "objective": "Other",
                "steps": [{"step_id": "build", "description": "Build"}],
            },
        ),
        ("task_plan.step_completed", {"plan_id": "other", "step_id": "build"}),
        ("task_plan.step_completed", {"plan_id": "plan-1", "step_id": "missing"}),
        ("task_plan.abandoned", {"plan_id": "other"}),
    ],
)
def test_task_plan_append_rejects_stale_identity(store, event_type, payload) -> None:
    session_id = store.create_session(initial_agent_id="agent")
    plan = {
        "plan_id": "plan-1",
        "objective": "Ship",
        "steps": [{"step_id": "build", "description": "Build"}],
    }
    store.append_event(session_id, "task_plan.declared", {"plan": plan})
    with pytest.raises(ValueError):
        store.append_event(session_id, event_type, payload)
    assert store.get_events(session_id, types=[event_type]) == []
    assert store.get_active_task_plan(session_id)["plan_id"] == "plan-1"


@pytest.mark.parametrize("event_type", ["task_plan.declared", "task_plan.revised"])
def test_task_plan_append_rejects_inconsistent_snapshot(store, event_type) -> None:
    session_id = store.create_session(initial_agent_id="agent")
    plan = {
        "plan_id": "plan-1",
        "objective": "Ship",
        "steps": [
            {"step_id": "build", "description": "Build"},
            {"step_id": "ship", "description": "Ship", "depends_on": ["build"]},
        ],
    }
    if event_type == "task_plan.revised":
        store.append_event(session_id, "task_plan.declared", {"plan": plan})
    plan["steps"][1]["status"] = "completed"
    with pytest.raises(ValueError, match="depend"):
        store.append_event(session_id, event_type, {"plan": plan})
    assert store.get_events(session_id, types=[event_type]) == []


def test_failed_tool_and_next_turn_preserve_active_plan_steps(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )
    store.append_event(
        session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-closeout",
                "objective": "Finish and validate the change",
                "steps": [
                    {
                        "step_id": "edit",
                        "description": "Apply the edit",
                        "status": "completed",
                    },
                    {
                        "step_id": "validate",
                        "description": "Run validation",
                        "depends_on": ["edit"],
                        "status": "in_progress",
                    },
                ],
            }
        },
    )
    request_event_id = store.append_event(
        session_id,
        event_type="tool.call.requested",
        payload={
            "schema_version": 1,
            "turn_scope_id": "turn-1",
            "call_id": "call-validate",
            "canonical_name": "exec.run",
            "sanitized_normalized_arguments": {"command": "pytest"},
            "batch_index": 0,
            "depends_on": [],
        },
    )
    store.append_event(
        session_id,
        event_type="tool.call.blocked",
        parent_event_id=request_event_id,
        payload={
            "schema_version": 1,
            "turn_scope_id": "turn-1",
            "call_id": "call-validate",
            "status": "error",
            "error": {
                "code": "TOOL_ARG_VALIDATION_FAILED",
                "message": "command must be a string",
                "details": {"validation_path": ["command"]},
            },
        },
    )
    store.append_turn(session_id, role="user", content="Continue the validation.")

    next_decide_slice = store.get_slice(
        session_id,
        purpose="decide",
        limits={"max_turns": 2, "max_tool_events": 2},
    )

    steps = next_decide_slice["active_task_plan"]["steps"]
    assert [(step["step_id"], step["status"]) for step in steps] == [
        ("edit", "completed"),
        ("validate", "in_progress"),
    ]
    assert next_decide_slice["recent_tool_events"][-1]["event_type"] == (
        "tool.call.blocked"
    )
    blocked = next_decide_slice["recent_tool_events"][-1]
    assert blocked["tool_name"] == "exec.run"
    assert blocked["call_id"] == "call-validate"
    assert blocked["status"] == "error"
    assert blocked["error_code"] == "TOOL_ARG_VALIDATION_FAILED"
    assert blocked["excerpt"] == "command must be a string"


def test_ordinary_chat_has_no_active_plan(store: SQLiteSessionStore) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )
    store.append_turn(session_id, role="user", content="Hello")

    next_decide_slice = store.get_slice(
        session_id, purpose="decide", limits={"max_turns": 2}
    )

    assert next_decide_slice["active_task_plan"] is None


def test_recent_tool_events_are_distilled_for_slice_consumers(
    store: SQLiteSessionStore,
) -> None:
    session_id = store.create_session(
        initial_agent_id="agent.main", profile_version="pv1"
    )

    store.append_event(
        session_id,
        event_type="tool.completed",
        payload={
            "tool_name": "web.search",
            "summary": "Web search for iran news returned Reuters and BBC coverage.",
        },
        refs={"artifact_refs": ["artifact:search-1"]},
    )

    recent_tool_events = store.get_recent_tool_events(session_id, 1)
    assert recent_tool_events[0]["tool_name"] == "web.search"
    assert (
        recent_tool_events[0]["excerpt"]
        == "Web search for iran news returned Reuters and BBC coverage."
    )
    assert recent_tool_events[0]["artifact_refs"] == ["artifact:search-1"]

    slice_v15 = store.get_slice(
        session_id,
        purpose="act",
        limits={"max_turns": 2, "max_tool_events": 1},
    )
    assert slice_v15["recent_tool_events"][0]["tool_name"] == "web.search"
    assert (
        slice_v15["recent_tool_events"][0]["excerpt"]
        == "Web search for iran news returned Reuters and BBC coverage."
    )


def test_slice_store_rejects_incomplete_source() -> None:
    with pytest.raises(TypeError, match="missing required callables"):
        SliceStore(
            object(),
            lock=RLock(),
            slice_cache={},
            normalize_limits=lambda limits: {"limits": limits},
            stable_hash=lambda _: "hash",
        )
