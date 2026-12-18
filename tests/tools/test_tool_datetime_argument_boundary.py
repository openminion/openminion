"""A `@tool` parameter typed `datetime`, driven through `Agent.run` (#1220).

The provider is an httpx transport patched in-process: no network, no key.
It asks for `record_due` once with the arguments the test chooses, then
answers in text. Each test goes through the real argument validation, the
session event writes (`tool.call.requested`, then the executor's
`tool.request` with the validated arguments) and handler dispatch, and reads
the events back from the session store.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from openminion import Agent, APIRuntime, tool
from openminion.base.config import OpenMinionConfig, save_config
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore
from tests._csc_fixtures import _csc_install_default_agent

PROBE_HOST = "datetime-tool-probe.invalid"
CALL_ID = "call-due-1"
REPLY_TEXT = "due date recorded"


def _completion(message: dict[str, Any], finish: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "probe",
            "object": "chat.completion",
            "model": "local",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        },
    )


def _call(name: str, call_id: str, arguments: dict[str, Any]) -> httpx.Response:
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return _completion(
        {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
    )


class _Provider:
    """Calls `record_due` once with `arguments`, then replies in text."""

    def __init__(self, arguments: dict[str, Any]) -> None:
        self.arguments = arguments
        self.offered_schema: dict[str, Any] | None = None
        self.sent_call = False

    def __call__(self, _transport: Any, request: httpx.Request) -> httpx.Response:
        assert request.url.host == PROBE_HOST
        body = json.loads(request.read())
        choice = body.get("tool_choice")
        if isinstance(choice, dict) and choice["function"]["name"] == "submit_output":
            submit = next(
                spec
                for spec in body["tools"]
                if spec["function"]["name"] == "submit_output"
            )
            title = submit["function"].get("parameters", {}).get("title")
            if title == "ClosureJudgment":
                return _call(
                    "submit_output",
                    "call-submit",
                    {"satisfied": True, "next_action": "close"},
                )
            if title == "FinalizationStatus":
                return _call(
                    "submit_output",
                    "call-submit",
                    {"status": "final_answer", "reasoning": "answered"},
                )
            return _call("submit_output", "call-submit", {})
        offered = {
            spec["function"]["name"]: spec["function"]
            for spec in body.get("tools", [])
            if "function" in spec
        }
        if "record_due" in offered and not self.sent_call:
            self.sent_call = True
            self.offered_schema = offered["record_due"].get("parameters")
            return _call("record_due", CALL_ID, self.arguments)
        return _completion({"role": "assistant", "content": REPLY_TEXT}, "stop")


def _runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Any) -> Any:
    def handle_request(transport: Any, request: httpx.Request) -> httpx.Response:
        return provider(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setenv("DATETIME_TOOL_PROBE_KEY", "local-fixture")
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="openai")
    config.providers.openai.api_key_env = "DATETIME_TOOL_PROBE_KEY"
    config.providers.openai.base_url = f"https://{PROBE_HOST}/v1"
    config.action_policy.mode = "bypass"
    config.runtime.process_mode = "single-process"
    config.runtime.daemon_auto_start = False
    config.storage.path = str(tmp_path / "state.db")
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    return APIRuntime.from_config_path(
        str(config_path), home_root=tmp_path, data_root=tmp_path / "data"
    )


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_fn: Any,
    arguments: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]], _Provider]:
    """Run one turn; return the result, its events and the replay transcripts."""
    provider = _Provider(arguments)
    runtime = _runtime(tmp_path, monkeypatch, provider)
    try:
        result = Agent(runtime=runtime, tools=[tool_fn]).run(
            "Record that a reply is due on 2026-11-20 at 09:00 UTC."
        )
    finally:
        runtime.close()
    events: list[dict[str, Any]] = []
    transcripts: list[dict[str, Any]] = []
    for db_path in sorted(tmp_path.rglob("*.db")):
        for session_id in _event_sessions(db_path):
            store = SQLiteSessionStore(db_path)
            try:
                events.extend(store.get_events(session_id))
                transcripts.append(store.get_tool_transcript(session_id))
            finally:
                store.close()
    return result, events, transcripts, provider


def _event_sessions(db_path: Path) -> list[str]:
    """Sessions with events in a session-module database; [] for other files."""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE name = 'session_events'"
        ).fetchall()
        if not tables:
            return []
        rows = connection.execute("SELECT session_id FROM session_events").fetchall()
    finally:
        connection.close()
    return sorted({session_id for (session_id,) in rows})


def _requested(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if event["event_type"] == "tool.call.requested"
        and event["payload"].get("canonical_name") == "record_due"
    ]


def _requests(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The executor's own `tool.request` events for `record_due`."""
    return [
        event
        for event in events
        if event["event_type"] == "tool.request"
        and event["payload"].get("tool_name") == "record_due"
    ]


def test_datetime_argument_reaches_the_handler_typed_and_is_stored_as_iso_8601(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[Any] = []

    @tool(name="record_due", min_scope="READ_ONLY", idempotent=True)
    def record_due(due_at: datetime) -> str:
        """Record when a reply is due."""
        received.append(due_at)
        return f"recorded {due_at.isoformat()}"

    result, events, transcripts, provider = _run(
        tmp_path, monkeypatch, record_due, {"due_at": "2026-11-20T09:00:00Z"}
    )

    assert provider.offered_schema is not None
    assert provider.offered_schema["properties"]["due_at"]["type"] == "string"
    assert received == [datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)]
    assert type(received[0]) is datetime
    assert result.run_state == "completed"
    assert result.text.endswith(REPLY_TEXT)

    # The canonical requested event keeps the argument text the model sent.
    [requested] = _requested(events)
    arguments = requested["payload"]["sanitized_normalized_arguments"]
    assert arguments == {"due_at": "2026-11-20T09:00:00Z"}
    # The executor's event holds the validated value; read back, it is ISO 8601.
    [request] = _requests(events)
    assert request["payload"]["args"] == {"due_at": "2026-11-20T09:00:00+00:00"}
    [completed] = [
        event
        for event in events
        if event["event_type"] == "tool.call.completed"
        and event["parent_event_id"] == requested["event_id"]
    ]
    assert completed["payload"]["status"] == "success"
    # Replay reads the same requested event back from the store.
    replayed = [
        event
        for transcript in transcripts
        if transcript["transcript_lane"] == "canonical_events"
        for event in transcript["events"]
        if event["event_id"] == requested["event_id"]
    ]
    assert replayed == [requested]


def test_string_neighbor_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[Any] = []

    @tool(name="record_due", min_scope="READ_ONLY", idempotent=True)
    def record_due(due_at: str) -> str:
        """Record when a reply is due."""
        received.append(due_at)
        return f"recorded {due_at}"

    result, events, _transcripts, _provider = _run(
        tmp_path, monkeypatch, record_due, {"due_at": "2026-11-20T09:00:00Z"}
    )

    assert received == ["2026-11-20T09:00:00Z"]
    assert result.run_state == "completed"
    [requested] = _requested(events)
    assert requested["payload"]["sanitized_normalized_arguments"] == {
        "due_at": "2026-11-20T09:00:00Z"
    }
    [request] = _requests(events)
    assert request["payload"]["args"] == {"due_at": "2026-11-20T09:00:00Z"}


def test_invalid_datetime_is_refused_before_the_handler_with_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[Any] = []

    @tool(name="record_due", min_scope="READ_ONLY", idempotent=True)
    def record_due(due_at: datetime) -> str:
        """Record when a reply is due."""
        received.append(due_at)
        return "recorded"

    _result, events, _transcripts, _provider = _run(
        tmp_path, monkeypatch, record_due, {"due_at": "next tuesday-ish"}
    )

    # The handler never runs; the call closes with a typed argument error.
    assert received == []
    [requested] = _requested(events)
    assert requested["payload"]["sanitized_normalized_arguments"] == {
        "due_at": "next tuesday-ish"
    }
    [blocked] = [
        event
        for event in events
        if event["event_type"] == "tool.call.blocked"
        and event["parent_event_id"] == requested["event_id"]
    ]
    assert blocked["payload"]["status"] == "error"
    assert blocked["payload"]["error"]["code"] == "INVALID_ARGUMENT"
    # The executor records the text as received, never a coerced value.
    [request] = _requests(events)
    assert request["payload"]["args"] == {"due_at": "next tuesday-ish"}
    [completed] = [
        event
        for event in events
        if event["event_type"] == "tool.completed"
        and event["payload"].get("tool_name") == "record_due"
    ]
    assert completed["payload"]["status"] == "failed"
    assert completed["payload"]["error"]["code"] == "INVALID_ARGUMENT"
