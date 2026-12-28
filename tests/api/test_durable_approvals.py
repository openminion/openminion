"""Durable approval records through real API turn paths (Refs #910)."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Barrier, Event, Thread
from typing import Any

import pytest

from openminion import APIRuntime, tool
from openminion.api.core.turn_execution import (
    close_submission,
    collect_sync_turn_payload,
    open_turn_submission,
)
from openminion.api.operations.approve_pending import process_approval_decision
from openminion.api.queries.sessions import (
    list_approval_events,
    list_pending_approvals,
)
from openminion.api.server.streaming import _emit_stream_chunks, _stream_attached_turn
from openminion.base.config import (
    ActionPolicyMatchConfig,
    ActionPolicyRuleConfig,
    OpenMinionConfig,
    load_config,
    save_config,
)
from openminion.modules.session.approval import (
    append_approval_event,
    group_approval_events,
)
from openminion.modules.tool.framework import build_registrar
from tests._csc_fixtures import _csc_install_default_agent


def _send_json(handler: BaseHTTPRequestHandler, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _completion(message: dict[str, Any], finish_reason: str) -> dict[str, Any]:
    return {
        "id": "local-response",
        "object": "chat.completion",
        "model": "local",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return _completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"local-{name}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        },
        "tool_calls",
    )


@dataclass
class ApprovalEnv:
    runtime: APIRuntime
    config: OpenMinionConfig
    config_path: Path
    session_id: str = "durable-approval-session"
    calls: list[str] = field(default_factory=list)


@pytest.fixture
def approval_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    state = {"tool_sent": False}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tool_choice = payload.get("tool_choice")
            forced = (
                tool_choice.get("function", {}).get("name")
                if isinstance(tool_choice, dict)
                else ""
            )
            submit_tool = next(
                (
                    tool
                    for tool in payload.get("tools") or []
                    if tool["function"]["name"] == "submit_output"
                ),
                None,
            )
            if forced == "submit_output" and submit_tool is not None:
                title = submit_tool["function"].get("parameters", {}).get("title")
                if title == "ClosureJudgment":
                    _send_json(
                        self,
                        _tool_call(
                            "submit_output",
                            {
                                "satisfied": True,
                                "next_action": "close",
                                "final_answer": "LOCAL_FINAL_ANSWER",
                            },
                        ),
                    )
                    return
                if title == "FinalizationStatus":
                    _send_json(
                        self,
                        _tool_call(
                            "submit_output",
                            {
                                "status": "final_answer",
                                "reasoning": "answered",
                            },
                        ),
                    )
                    return
            offered = {item["function"]["name"] for item in payload.get("tools", [])}
            tool_seen = any(
                message.get("role") == "tool" for message in payload["messages"]
            )
            if "lookup_order" in offered and not tool_seen and not state["tool_sent"]:
                state["tool_sent"] = True
                _send_json(self, _tool_call("lookup_order", {"order_id": "A-104"}))
                return
            _send_json(
                self,
                _completion(
                    {"role": "assistant", "content": "LOCAL_FINAL_ANSWER"}, "stop"
                ),
            )

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LOCAL_SDK_KEY", "dummy-local")
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="openai")
    config.providers.openai.api_key_env = "LOCAL_SDK_KEY"
    config.providers.openai.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    config.action_policy.rules = [
        ActionPolicyRuleConfig(
            match=ActionPolicyMatchConfig(tool_name="lookup_order"), mode="ask"
        )
    ]
    config.runtime.process_mode = "single-process"
    config.runtime.daemon_auto_start = False
    config.runtime.log_level = "ERROR"
    config.storage.path = str(tmp_path / "state.db")
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    (tmp_path / "lookups").touch()
    try:
        yield config_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextmanager
def _open_approval_env(config_path: Path) -> Iterator[ApprovalEnv]:
    tmp_path = config_path.parent
    runtime = APIRuntime.from_config_path(
        str(config_path), home_root=tmp_path, data_root=tmp_path / "data"
    )
    calls: list[str] = []

    @tool(dangerous=True)
    def lookup_order(order_id: str) -> str:
        with (tmp_path / "lookups").open("a") as witness:
            witness.write(f"{os.getpid()}\n")
        calls.append(order_id)
        return "ready"

    build_registrar(lookup_order.tool_family_spec()).register(runtime.tools)
    runtime.tools.get("lookup_order").prompt_visible_runtime_name = True
    try:
        yield ApprovalEnv(
            runtime=runtime,
            config=runtime.config,
            config_path=config_path,
            calls=calls,
        )
    finally:
        runtime.close()


@pytest.fixture
def approval_env(approval_config: Path) -> Iterator[ApprovalEnv]:
    with _open_approval_env(approval_config) as env:
        yield env


def _turn_body(session_id: str) -> dict[str, Any]:
    return {
        "message": "Check A-104",
        "session_id": session_id,
        "allowed_tools": ["lookup_order"],
        "forced_tools": ["lookup_order"],
        "timeout_seconds": 15,
    }


def _pending(env: ApprovalEnv, session_id: str | None = None) -> dict[str, Any]:
    return list_pending_approvals(
        None,
        session_id=session_id or env.session_id,
        runtime=env.runtime,
    )


def _approval_events(
    env: ApprovalEnv, session_id: str | None = None
) -> tuple[list[dict], bool]:
    return list_approval_events(
        None,
        session_id=session_id or env.session_id,
        runtime=env.runtime,
    )


def _canonical_events(env: ApprovalEnv, session_id: str | None = None) -> list[dict]:
    events, _complete = _approval_events(env, session_id)
    return [event for event in events if event["canonical_event_id"]]


def _resolve_body(
    *, approval_id: str, trace_id: str, session_id: str, decision: str
) -> dict[str, str]:
    return {
        "approval_id": approval_id,
        "trace_id": trace_id,
        "session_id": session_id,
        "decision": decision,
    }


class _StreamRun:
    def __init__(self, env: ApprovalEnv) -> None:
        self.env = env
        self.submission = open_turn_submission(
            config_path=None,
            runtime=env.runtime,
            body=_turn_body(env.session_id),
        )
        self.requested_chunk: Any = None
        self.pending_at_request: dict[str, Any] | None = None
        self.resolution: dict[str, Any] | None = None

    def write_sse_event(
        self, *, event: str, data: Any, event_id: str | None = None
    ) -> bool:
        if event != "chunk" or not isinstance(data, dict):
            return True
        chunk_data = data.get("data") or {}
        if data.get("kind") != "approval" or chunk_data.get("phase") != "requested":
            return True
        self.requested_chunk = data
        self.pending_at_request = _pending(self.env)
        self.resolution = process_approval_decision(
            config_path=None,
            runtime=self.env.runtime,
            body=_resolve_body(
                approval_id=chunk_data["approval_id"],
                trace_id=data["trace_id"],
                session_id=self.env.session_id,
                decision="allow_once",
            ),
        )
        return True


def test_streaming_turn_persists_and_resolves_live_approval(approval_env):
    run = _StreamRun(approval_env)
    try:
        assert _emit_stream_chunks(
            submission=run.submission,
            run_id_for_meta=run.submission.run_id,
            write_sse_event=run.write_sse_event,
        )
        response = run.submission.handle.result(timeout_s=10)
    finally:
        close_submission(run.submission)

    assert "LOCAL_FINAL_ANSWER" in response.final_text
    assert approval_env.calls == ["A-104"]
    assert run.resolution is not None
    assert run.resolution["ok"] is True
    assert run.resolution["live"] is True
    assert run.resolution["durable_only"] is False
    assert run.resolution["outcome"] == "applied"

    assert run.pending_at_request is not None
    assert run.pending_at_request["count"] == 1
    row = run.pending_at_request["approvals"][0]
    assert row["approval_id"] == run.resolution["approval_id"]
    assert row["trace_id"] == run.resolution["trace_id"]
    assert row["tool_name"] == "lookup_order"
    assert row["consent_preview"] == 'lookup_order({"order_id":"A-104"})'
    assert row["status"] == "pending"
    assert row["expired"] is False
    assert row["live"] is True
    assert row["agent_id"] == "openminion"
    assert "source_callback_id" not in row

    events = _canonical_events(approval_env)
    requested = [event for event in events if event["payload"]["phase"] == "requested"]
    resolved = [event for event in events if event["payload"]["phase"] == "resolved"]
    assert len(requested) == 1
    assert len(resolved) == 1
    assert requested[0]["payload"]["approval_id"] == run.resolution["approval_id"]
    assert requested[0]["payload"]["agent_id"] == "openminion"
    assert requested[0]["payload"]["expires_at"]
    assert resolved[0]["payload"]["live"] is True
    assert resolved[0]["payload"]["outcome"] == "applied"
    assert resolved[0]["payload"]["decision"] == "allow_once"
    assert resolved[0]["payload"]["resolved_at"]
    assert "source_callback_id" not in resolved[0]["payload"]
    assert _pending(approval_env)["approvals"] == []


def test_streaming_deny_resolves_live_and_does_not_run_tool(approval_env):
    run = _StreamRun(approval_env)
    try:
        assert _emit_stream_chunks(
            submission=run.submission,
            run_id_for_meta=run.submission.run_id,
            write_sse_event=lambda **kwargs: _resolve_with_decision(
                run, kwargs, decision="deny"
            ),
        )
        run.submission.handle.result(timeout_s=10)
    finally:
        close_submission(run.submission)

    assert approval_env.calls == []
    assert run.resolution is not None
    assert run.resolution["ok"] is True
    assert run.resolution["outcome"] == "denied"
    assert run.resolution["live"] is True
    resolved = [
        event
        for event in _canonical_events(approval_env)
        if event["payload"]["phase"] == "resolved"
    ]
    assert len(resolved) == 1
    assert resolved[0]["payload"]["outcome"] == "denied"
    assert resolved[0]["payload"]["live"] is True
    assert _pending(approval_env)["approvals"] == []


def _resolve_with_decision(
    run: _StreamRun, kwargs: dict[str, Any], *, decision: str
) -> bool:
    if kwargs.get("event") != "chunk":
        return True
    data = kwargs.get("data")
    if not isinstance(data, dict):
        return True
    chunk_data = data.get("data") or {}
    if data.get("kind") != "approval" or chunk_data.get("phase") != "requested":
        return True
    run.requested_chunk = data
    run.pending_at_request = _pending(run.env)
    run.resolution = process_approval_decision(
        config_path=None,
        runtime=run.env.runtime,
        body=_resolve_body(
            approval_id=chunk_data["approval_id"],
            trace_id=data["trace_id"],
            session_id=run.env.session_id,
            decision=decision,
        ),
    )
    return True


def _resolve_on_subscribe(handle: Any) -> None:
    for chunk in handle.subscribe(timeout_s=10):
        if chunk.kind != "approval" or chunk.data["phase"] != "requested":
            continue
        handle.resolve_approval(
            approval_id=chunk.data["approval_id"], decision="allow_once"
        )
        return


def test_cancelled_turn_records_cancelled_resolution(approval_env):
    submission = open_turn_submission(
        config_path=None,
        runtime=approval_env.runtime,
        body=_turn_body(approval_env.session_id),
    )

    def write_sse_event(*, event: str, data: Any, event_id: str | None = None) -> bool:
        if event != "chunk" or not isinstance(data, dict):
            return True
        chunk_data = data.get("data") or {}
        if data.get("kind") == "approval" and chunk_data.get("phase") == "requested":
            assert submission.handle.cancel() is True
        return True

    try:
        assert _emit_stream_chunks(
            submission=submission,
            run_id_for_meta=submission.run_id,
            write_sse_event=write_sse_event,
        )
        response = submission.handle.result(timeout_s=10)
    finally:
        close_submission(submission)

    assert response.errors
    assert response.errors[0].code == "cancelled"
    resolved = [
        event
        for event in _canonical_events(approval_env)
        if event["payload"]["phase"] == "resolved"
    ]
    assert len(resolved) == 1
    assert resolved[0]["payload"]["outcome"] == "cancelled"
    assert resolved[0]["payload"]["live"] is True
    assert _pending(approval_env)["approvals"] == []


def test_sync_collection_without_chunks_uses_request_time_events(approval_env):
    submission = open_turn_submission(
        config_path=None,
        runtime=approval_env.runtime,
        body=_turn_body(approval_env.session_id),
    )
    resolver = Thread(
        target=_resolve_on_subscribe, args=(submission.handle.handle,), daemon=True
    )
    resolver.start()
    try:
        payload = collect_sync_turn_payload(submission, include_chunks=False)
    finally:
        close_submission(submission)
    resolver.join(timeout=10)

    assert "chunks" not in payload
    assert approval_env.calls == ["A-104"]
    events = _canonical_events(approval_env)
    requested = [event for event in events if event["payload"]["phase"] == "requested"]
    resolved = [event for event in events if event["payload"]["phase"] == "resolved"]
    assert len(requested) == 1
    assert len(resolved) == 1
    assert resolved[0]["payload"]["live"] is True
    assert resolved[0]["payload"]["outcome"] == "applied"
    assert _pending(approval_env)["approvals"] == []


def _snapshot_database(source_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(source_path))) as source:
        with closing(sqlite3.connect(str(target_path))) as target:
            source.backup(target)


def test_restarted_runtime_lists_and_resolves_durably(
    approval_env, tmp_path: Path
) -> None:
    submission = open_turn_submission(
        config_path=None,
        runtime=approval_env.runtime,
        body=_turn_body(approval_env.session_id),
    )
    requested_ready = Event()
    snapshot_ready = Event()
    captured: dict[str, Any] = {}
    errors: list[BaseException] = []

    def write_sse_event(*, event: str, data: Any, event_id: str | None = None) -> bool:
        if event != "chunk" or not isinstance(data, dict):
            return True
        chunk_data = data.get("data") or {}
        if data.get("kind") != "approval" or chunk_data.get("phase") != "requested":
            return True
        captured["chunk"] = chunk_data
        captured["pending"] = _pending(approval_env)
        requested_ready.set()
        if not snapshot_ready.wait(timeout=10):
            errors.append(RuntimeError("snapshot was not taken"))
            return True
        captured["resolution"] = process_approval_decision(
            config_path=None,
            runtime=approval_env.runtime,
            body=_resolve_body(
                approval_id=chunk_data["approval_id"],
                trace_id=data["trace_id"],
                session_id=approval_env.session_id,
                decision="allow_once",
            ),
        )
        return True

    def drive() -> None:
        try:
            assert _emit_stream_chunks(
                submission=submission,
                run_id_for_meta=submission.run_id,
                write_sse_event=write_sse_event,
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion
            errors.append(exc)

    stream_thread = Thread(target=drive, daemon=True)
    stream_thread.start()
    try:
        assert requested_ready.wait(timeout=10)
        snapshot_path = tmp_path / "restart" / "state.db"
        _snapshot_database(Path(approval_env.config.storage.path), snapshot_path)
        snapshot_ready.set()
        stream_thread.join(timeout=10)
        submission.handle.result(timeout_s=10)
    finally:
        snapshot_ready.set()
        close_submission(submission)

    assert errors == []
    assert captured["resolution"]["ok"] is True
    assert captured["resolution"]["live"] is True
    assert approval_env.calls == ["A-104"]
    assert captured["pending"]["approvals"][0]["live"] is True

    restart_config = load_config(str(approval_env.config_path))
    restart_config.storage.path = str(snapshot_path)
    restart_config_path = tmp_path / "restart" / "agents.json"
    save_config(restart_config, str(restart_config_path))
    restarted = APIRuntime.from_config_path(
        str(restart_config_path),
        home_root=tmp_path / "restart",
        data_root=tmp_path / "restart" / "data",
    )
    try:
        pending = _pending_for(restarted, approval_env.session_id)
        assert pending["count"] == 1
        row = pending["approvals"][0]
        assert row["approval_id"] == captured["chunk"]["approval_id"]
        assert row["trace_id"] == captured["chunk"]["trace_id"]
        assert row["live"] is False
        assert row["status"] == "pending"

        before = restarted.sessions.list_events(
            session_id=approval_env.session_id, limit=100
        )
        durable = process_approval_decision(
            config_path=None,
            runtime=restarted,
            body=_resolve_body(
                approval_id=row["approval_id"],
                trace_id=row["trace_id"],
                session_id=approval_env.session_id,
                decision="deny",
            ),
        )
        after = restarted.sessions.list_events(
            session_id=approval_env.session_id, limit=100
        )
        new_events = [event for event in after if event.id > before[-1].id]
        pending_after = _pending_for(restarted, approval_env.session_id)
    finally:
        restarted.close()

    assert durable["ok"] is True
    assert durable["live"] is False
    assert durable["durable_only"] is True
    assert durable["decision"] == "deny"
    assert durable["outcome"] == "denied"
    assert durable["durable_recorded"] is True
    assert "not resumed" in durable["message"]
    assert [event.event_type for event in new_events] == ["approval.resolved"]
    assert new_events[0].payload["live"] is False
    assert new_events[0].payload["outcome"] == "denied"
    assert pending_after["count"] == 0


def _pending_for(runtime: APIRuntime, session_id: str) -> dict[str, Any]:
    return list_pending_approvals(None, session_id=session_id, runtime=runtime)


def test_duplicate_chunk_delivery_and_repeated_resolution_settle_once(approval_env):
    run = _StreamRun(approval_env)
    try:
        assert _emit_stream_chunks(
            submission=run.submission,
            run_id_for_meta=run.submission.run_id,
            write_sse_event=run.write_sse_event,
        )
        run.submission.handle.result(timeout_s=10)
    finally:
        close_submission(run.submission)

    assert run.requested_chunk is not None
    events = _canonical_events(approval_env)
    assert (
        len([event for event in events if event["payload"]["phase"] == "requested"])
        == 1
    )
    requested_event = next(
        event for event in events if event["payload"]["phase"] == "requested"
    )
    append_approval_event(
        approval_env.runtime.sessions,
        session_id=approval_env.session_id,
        phase="requested",
        payload=requested_event["payload"],
    )
    events = _canonical_events(approval_env)
    assert (
        len([event for event in events if event["payload"]["phase"] == "requested"])
        == 1
    )
    assert (
        len([event for event in events if event["payload"]["phase"] == "resolved"]) == 1
    )

    repeated = process_approval_decision(
        config_path=None,
        runtime=approval_env.runtime,
        body=_resolve_body(
            approval_id=run.resolution["approval_id"],
            trace_id=run.resolution["trace_id"],
            session_id=approval_env.session_id,
            decision="allow_once",
        ),
    )
    assert repeated["ok"] is False
    assert repeated["error"]["code"] == "APPROVAL_ALREADY_RESOLVED"
    assert (
        len(
            [
                event
                for event in _canonical_events(approval_env)
                if event["payload"]["phase"] == "resolved"
            ]
        )
        == 1
    )


def _wait_for_requested(submission: Any) -> Any:
    for chunk in submission.handle.handle.subscribe(timeout_s=10):
        if chunk.kind == "approval" and chunk.data["phase"] == "requested":
            return chunk
    raise AssertionError("approval request was not emitted")


def test_request_time_visibility_without_chunk_consumption(approval_env):
    submission = open_turn_submission(
        config_path=None,
        runtime=approval_env.runtime,
        body=_turn_body(approval_env.session_id),
    )
    try:
        requested = _wait_for_requested(submission)
        pending = _pending(approval_env)
        assert pending["complete"] is True
        assert pending["count"] == 1
        assert pending["approvals"][0]["approval_id"] == requested.data["approval_id"]
        assert pending["approvals"][0]["live"] is True
        assert submission.handle.cancel() is True
        submission.handle.result(timeout_s=10)
    finally:
        close_submission(submission)

    resolved = [
        event
        for event in _canonical_events(approval_env)
        if event["payload"]["phase"] == "resolved"
    ]
    assert len(resolved) == 1
    assert resolved[0]["payload"]["outcome"] == "cancelled"
    assert resolved[0]["payload"]["live"] is True


def test_disconnect_and_reattach_do_not_rewrite_durable_facts(approval_env):
    submission = open_turn_submission(
        config_path=None,
        runtime=approval_env.runtime,
        body=_turn_body(approval_env.session_id),
    )

    def disconnect(**_kwargs: Any) -> None:
        raise BrokenPipeError("client disconnected")

    try:
        assert (
            _emit_stream_chunks(
                submission=submission,
                run_id_for_meta=submission.run_id,
                write_sse_event=disconnect,
            )
            is False
        )
        requested = _wait_for_requested(submission)
        assert submission.handle.resolve_approval(
            approval_id=requested.data["approval_id"], decision="allow_once"
        )
        submission.handle.result(timeout_s=10)
        before = _canonical_events(approval_env)
        replayed: list[tuple[str, Any]] = []

        def write_sse_event(
            *, event: str, data: Any, event_id: str | None = None
        ) -> bool:
            replayed.append((event, data))
            return True

        status, _payload = _stream_attached_turn(
            handle=submission.handle.handle,
            trace_id=submission.run_id,
            after_sequence=0,
            resolved_request_id="reattach-test",
            start_sse_response=lambda: None,
            write_sse_event=write_sse_event,
        )
    finally:
        close_submission(submission)

    assert status == 200
    assert any(event == "chunk" for event, _data in replayed)
    after = _canonical_events(approval_env)
    assert [event["id"] for event in after] == [event["id"] for event in before]
    assert approval_env.calls == ["A-104"]


@pytest.mark.parametrize(
    ("decision", "outcome", "calls"),
    [("allow_once", "applied", ["A-104"]), ("deny", "denied", [])],
)
def test_reattach_while_approval_pending(
    approval_env, tmp_path, decision, outcome, calls
):
    run = _StreamRun(approval_env)

    def disconnect(*, data, **kwargs):
        if data["kind"] == "approval" and data["data"]["phase"] == "requested":
            raise BrokenPipeError("client disconnected")

    try:
        assert not _emit_stream_chunks(
            submission=run.submission,
            run_id_for_meta=run.submission.run_id,
            write_sse_event=disconnect,
        )
        (pending,) = _pending(approval_env)["approvals"]
        assert pending["live"] is True
        status, _payload = _stream_attached_turn(
            handle=run.submission.handle.handle,
            trace_id=run.submission.run_id,
            after_sequence=0,
            resolved_request_id="pending-reattach",
            start_sse_response=lambda: None,
            write_sse_event=lambda **kwargs: _resolve_with_decision(
                run, kwargs, decision=decision
            ),
        )
    finally:
        close_submission(run.submission)

    assert status == 200
    assert run.resolution["approval_id"] == pending["approval_id"]
    assert run.resolution["live"] is True
    assert run.resolution["decision"] == decision
    requested, resolved = _canonical_events(approval_env)
    assert requested["payload"]["phase"] == "requested"
    assert resolved["payload"]["phase"] == "resolved"
    assert resolved["payload"]["approval_id"] == pending["approval_id"]
    assert resolved["payload"]["outcome"] == outcome
    assert _pending(approval_env)["approvals"] == []
    assert approval_env.calls == calls
    entries = (tmp_path / "lookups").read_text().splitlines()
    assert entries == [str(os.getpid())] * len(calls)


def _hold_approval(config_path: Path, phase: str, barrier: Connection) -> None:
    with _open_approval_env(config_path) as env:
        submission = _StreamRun(env).submission
        requested = _wait_for_requested(submission)
        body = _resolve_body(
            approval_id=requested.data["approval_id"],
            trace_id=requested.trace_id,
            session_id=env.session_id,
            decision="allow_once",
        )
        # The waiter must reacquire this lock before returning consent to dispatch.
        with submission.handle.handle._stream_cv:
            assert _pending(env)["approvals"][0]["live"] is True
            if phase == "resolved":
                result = process_approval_decision(
                    config_path=None, runtime=env.runtime, body=body
                )
                assert result["live"] is True
                assert result["durable_recorded"] is True
            event = _canonical_events(env)[-1]
            assert event["payload"]["phase"] == phase
            barrier.send((body, event["id"]))
            barrier.recv()


@pytest.mark.parametrize("phase", ["requested", "resolved"])
def test_process_death_before_dispatch(
    approval_config, tmp_path, phase, record_property
):
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe()
    original = ctx.Process(target=_hold_approval, args=(approval_config, phase, writer))
    with writer:
        original.start()
    with reader:
        try:
            assert reader.poll(30), f"did not reach {phase} barrier"
            body, event_id = reader.recv()
        finally:
            original.kill()
            original.join(timeout=10)
    assert original.exitcode not in (None, 0)
    record_property("writer_pid", original.pid)
    record_property("reader_pid", os.getpid())

    with _open_approval_env(approval_config) as env:
        runtime = env.runtime
        assert _canonical_events(env)[-1]["id"] == event_id
        if phase == "requested":
            (pending,) = _pending(env)["approvals"]
            assert pending["live"] is False
            result = process_approval_decision(
                config_path=None, runtime=runtime, body=body
            )
            assert result["durable_only"] is True
            assert result["grant_created"] is False
            assert result["turn_resumed"] is False
            assert result["tool_executed"] is False

        repeated = process_approval_decision(
            config_path=None, runtime=runtime, body=body
        )
        assert repeated["error"]["code"] == "APPROVAL_ALREADY_RESOLVED"
        requested, resolved = _canonical_events(env)
        assert requested["payload"]["phase"] == "requested"
        assert resolved["payload"]["phase"] == "resolved"
        assert resolved["payload"]["approval_id"] == body["approval_id"]
        assert resolved["payload"]["decision"] == "allow_once"
        assert resolved["payload"]["outcome"] == "applied"
        assert resolved["payload"]["live"] is (phase == "resolved")
        assert _pending(env)["approvals"] == []
        assert runtime.runtime_manager.get_turn_handle(body["trace_id"]) is None
        assert runtime.action_policy.list_grants() == []
    assert (tmp_path / "lookups").read_text() == ""


def _filler_resolution_payload(index: int, now: str) -> dict[str, Any]:
    return {
        "phase": "resolved",
        "approval_id": f"filler-{index}",
        "trace_id": f"trace-filler-{index}",
        "tool_name": "lookup_order",
        "consent_preview": "lookup_order({})",
        "decision": "deny",
        "outcome": "denied",
        "resolved_at": now,
        "live": True,
    }


def test_real_sqlite_store_reads_resolution_and_later_request_past_2000_events(
    approval_env,
):
    runtime = approval_env.runtime
    session_id = "boundary-approval-session"
    _ensure_session(runtime, session_id)
    now = datetime.now(timezone.utc).isoformat()
    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    target = {
        "approval_id": "boundary-target",
        "trace_id": "trace-boundary-target",
        "agent_id": "openminion",
        "tool_name": "lookup_order",
        "consent_preview": 'lookup_order({"order_id":"A-104"})',
        "requested_at": now,
        "expires_at": expires_at,
    }
    runtime.sessions.append_event(
        session_id=session_id,
        event_type="approval.requested",
        payload={"phase": "requested", **target},
    )
    for index in range(1999):
        runtime.sessions.append_event(
            session_id=session_id,
            event_type="approval.resolved",
            payload=_filler_resolution_payload(index, now),
        )
    runtime.sessions.append_event(
        session_id=session_id,
        event_type="approval.resolved",
        payload={
            "phase": "resolved",
            **target,
            "decision": "deny",
            "outcome": "denied",
            "resolved_at": now,
            "live": False,
        },
    )
    later = {
        "approval_id": "boundary-later",
        "trace_id": "trace-boundary-later",
        "agent_id": "openminion",
        "tool_name": "lookup_order",
        "consent_preview": 'lookup_order({"order_id":"A-105"})',
        "requested_at": now,
        "expires_at": expires_at,
    }
    append_approval_event(
        runtime.sessions, session_id=session_id, phase="requested", payload=later
    )

    events, complete = list_approval_events(
        None, session_id=session_id, runtime=runtime
    )
    assert complete is True
    assert len(events) == 2002
    pending = list_pending_approvals(None, session_id=session_id, runtime=runtime)
    assert pending["complete"] is True
    assert pending["count"] == 1
    assert pending["approvals"][0]["approval_id"] == "boundary-later"
    resolved = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="boundary-target",
            trace_id="trace-boundary-target",
            session_id=session_id,
            decision="allow_once",
        ),
    )
    assert resolved["error"]["code"] == "APPROVAL_ALREADY_RESOLVED"


def test_bounded_approval_history_reports_incomplete_and_refuses_decision(
    approval_env, monkeypatch
):
    runtime = approval_env.runtime
    session_id = "bounded-approval-session"
    _ensure_session(runtime, session_id)
    now = datetime.now(timezone.utc).isoformat()
    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    runtime.sessions.append_event(
        session_id=session_id,
        event_type="approval.requested",
        payload={
            "phase": "requested",
            "approval_id": "bounded-legacy",
            "trace_id": "trace-bounded",
            "agent_id": "openminion",
            "tool_name": "lookup_order",
            "consent_preview": "lookup_order({})",
            "requested_at": now,
            "expires_at": expires_at,
        },
    )
    for index in range(2):
        runtime.sessions.append_event(
            session_id=session_id,
            event_type="approval.resolved",
            payload=_filler_resolution_payload(index, now),
        )
    monkeypatch.setattr(
        "openminion.api.queries.sessions._APPROVAL_EVENT_MAX",
        2,
    )

    pending = list_pending_approvals(None, session_id=session_id, runtime=runtime)
    assert pending["complete"] is False
    result = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="bounded-legacy",
            trace_id="trace-bounded",
            session_id=session_id,
            decision="allow_once",
        ),
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "APPROVAL_HISTORY_INCOMPLETE"


def _ensure_session(runtime: APIRuntime, session_id: str) -> None:
    if runtime.sessions.get_session(session_id) is not None:
        return
    runtime.sessions.resolve_session(
        agent_id="openminion",
        channel="console",
        target=f"target-{session_id}",
        session_id=session_id,
    )


def _record_requested(
    runtime: APIRuntime,
    *,
    session_id: str,
    approval_id: str,
    trace_id: str,
    expires_at: str,
) -> None:
    append_approval_event(
        runtime.sessions,
        session_id=session_id,
        phase="requested",
        payload={
            "approval_id": approval_id,
            "trace_id": trace_id,
            "agent_id": "openminion",
            "tool_name": "lookup_order",
            "consent_preview": 'lookup_order({"order_id":"A-104"})',
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": expires_at,
        },
    )


def test_durable_resolution_typed_errors_and_session_isolation(approval_env):
    runtime = approval_env.runtime
    session_a = "edge-session-a"
    session_b = "edge-session-b"
    _ensure_session(runtime, session_a)
    _ensure_session(runtime, session_b)
    future = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    _record_requested(
        runtime,
        session_id=session_a,
        approval_id="ap-trace",
        trace_id="trace-stored",
        expires_at=future,
    )
    mismatch = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-trace",
            trace_id="trace-other",
            session_id=session_a,
            decision="allow_once",
        ),
    )
    assert mismatch["error"]["code"] == "APPROVAL_IDENTITY_MISMATCH"
    unknown = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-unknown",
            trace_id="trace-stored",
            session_id=session_a,
            decision="allow_once",
        ),
    )
    assert unknown["error"]["code"] == "APPROVAL_NOT_ACTIVE"
    cross_session = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-trace",
            trace_id="trace-stored",
            session_id=session_b,
            decision="allow_once",
        ),
    )
    assert cross_session["error"]["code"] == "APPROVAL_NOT_ACTIVE"

    _record_requested(
        runtime,
        session_id=session_a,
        approval_id="ap-expired",
        trace_id="trace-expired",
        expires_at=(datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
    )
    expired = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-expired",
            trace_id="trace-expired",
            session_id=session_a,
            decision="allow_once",
        ),
    )
    assert expired["error"]["code"] == "APPROVAL_EXPIRED"
    assert _pending_for(runtime, session_a)["count"] == 1
    events, _complete = list_approval_events(
        None, session_id=session_a, runtime=runtime
    )
    expired_record = group_approval_events(events)["ap-expired"]
    assert expired_record["resolved"] is not None
    assert expired_record["resolved"]["payload"]["outcome"] == "expired"

    allowed = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-trace",
            trace_id="trace-stored",
            session_id=session_a,
            decision="allow_once",
        ),
    )
    assert allowed["ok"] is True
    assert allowed["live"] is False
    repeated = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-trace",
            trace_id="trace-stored",
            session_id=session_a,
            decision="deny",
        ),
    )
    assert repeated["error"]["code"] == "APPROVAL_ALREADY_RESOLVED"

    _record_requested(
        runtime,
        session_id=session_b,
        approval_id="ap-b",
        trace_id="trace-b",
        expires_at=future,
    )
    assert _pending_for(runtime, session_a)["approvals"] == []
    assert _pending_for(runtime, session_b)["count"] == 1
    assert _pending_for(runtime, session_b)["approvals"][0]["approval_id"] == "ap-b"


def test_durable_resolution_accepts_legacy_requested_event(approval_env):
    runtime = approval_env.runtime
    session_id = "legacy-request-session"
    _ensure_session(runtime, session_id)
    runtime.sessions.append_event(
        session_id=session_id,
        event_type="approval.requested",
        payload={
            "phase": "requested",
            "approval_id": "ap-legacy",
            "session_id": session_id,
            "trace_id": "trace-legacy",
            "tool_name": "lookup_order",
            "consent_preview": 'lookup_order({"order_id":"A-104"})',
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": (
                datetime.now(timezone.utc) + timedelta(minutes=10)
            ).isoformat(),
        },
    )

    pending = _pending_for(runtime, session_id)
    assert pending["count"] == 1
    assert pending["approvals"][0]["live"] is False
    result = process_approval_decision(
        config_path=None,
        runtime=runtime,
        body=_resolve_body(
            approval_id="ap-legacy",
            trace_id="trace-legacy",
            session_id=session_id,
            decision="deny",
        ),
    )
    assert result["ok"] is True
    assert result["live"] is False
    assert result["outcome"] == "denied"
    assert _pending_for(runtime, session_id)["approvals"] == []


def test_concurrent_durable_resolution_settles_once(approval_env):
    runtime = approval_env.runtime
    session_id = "edge-session-race"
    _ensure_session(runtime, session_id)
    _record_requested(
        runtime,
        session_id=session_id,
        approval_id="ap-race",
        trace_id="trace-race",
        expires_at=(datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
    )
    barrier = Barrier(3)
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def resolve(decision: str) -> None:
        try:
            barrier.wait(timeout=10)
            results.append(
                process_approval_decision(
                    config_path=None,
                    runtime=runtime,
                    body=_resolve_body(
                        approval_id="ap-race",
                        trace_id="trace-race",
                        session_id=session_id,
                        decision=decision,
                    ),
                )
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion
            errors.append(exc)

    threads = [
        Thread(target=resolve, args=("allow_once",), daemon=True),
        Thread(target=resolve, args=("deny",), daemon=True),
    ]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert len(results) == 2
    assert sorted(result["ok"] for result in results) == [False, True]
    loser = next(result for result in results if not result["ok"])
    assert loser["error"]["code"] == "APPROVAL_ALREADY_RESOLVED"
    assert _pending_for(runtime, session_id)["approvals"] == []
    events, _complete = list_approval_events(
        None, session_id=session_id, runtime=runtime
    )
    record = group_approval_events(events)["ap-race"]
    assert record["resolved"] is not None
    assert record["resolved"]["payload"]["outcome"] in {"applied", "denied"}
