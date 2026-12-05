"""Scripted-provider runtime turns pause, resume, redirect and cancel live."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from openminion import APIRuntime, tool
from openminion.base.config import OpenMinionConfig, save_config
from openminion.api.core.turn_execution import close_submission, open_turn_submission
from openminion.api.routes.contracts import APIRouteContext
from openminion.api.routes.turn_control import handle_request
from openminion.api.routes.turns import handle_request as turns_request
from openminion.modules.runtime.live_turn_control import control_for_handle
from openminion.services.runtime.turn_input import (
    TurnInputIntent,
    TurnInputQueueStatus,
)
from openminion.modules.tool.framework import derive_tool_specs
from tests._csc_fixtures import _csc_install_default_agent
from tests.api.test_text_answer_freshness import NOT_TIME_SENSITIVE, Script

PROVIDER_KEY_ENV = "LIVE_TURN_CONTROL_PROVIDER_KEY"
CODE = "ZEBRA-42"


@pytest.fixture
def scripted_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[APIRuntime, Script, list[dict], threading.Event, threading.Event]]:
    script = Script(classifier=NOT_TIME_SENSITIVE, first_entry="tool")
    requests: list[dict] = []
    tool_entered = threading.Event()
    release_tool = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            payload = json.dumps(script.respond(body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(PROVIDER_KEY_ENV, "local-dummy-key")
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="openai")
    config.providers.openai.api_key_env = PROVIDER_KEY_ENV
    config.providers.openai.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    config.runtime.process_mode = "single-process"
    config.runtime.daemon_auto_start = False
    config.storage.path = str(tmp_path / "state.db")
    save_config(config, str(tmp_path / "agents.json"))

    @tool(name="lookup_order", min_scope="READ_ONLY")
    def lookup_order(order_id: str) -> str:
        tool_entered.set()
        release_tool.wait(10)
        return f"order {order_id}: ready for pickup, pickup code {CODE}"

    runtime = APIRuntime.from_config_path(
        str(tmp_path / "agents.json"), home_root=tmp_path, data_root=tmp_path / "data"
    )
    family = lookup_order.tool_family_spec()
    runtime.tools.exposure_service.register_profiles(family.exposure_profiles)
    for spec in derive_tool_specs(family):
        spec.prompt_visible_runtime_name = True
        runtime.tools.add(spec)
    try:
        yield runtime, script, requests, tool_entered, release_tool
    finally:
        release_tool.set()
        runtime.close()
        server.shutdown()
        server.server_close()
        thread.join()


def _ctx(runtime: APIRuntime) -> APIRouteContext:
    return APIRouteContext(
        config_path=None,
        runtime=runtime,
        runtime_bootstrap_error=None,
        request_headers=None,
        request_id="req-live-control",
    )


def _call(runtime: APIRuntime, method: str, path: str, body=None):  # noqa: ANN001
    return handle_request(
        _ctx(runtime),
        method_name=method,
        path=path,
        body=body,
        query=None,
    )


def _submit(
    runtime: APIRuntime,
    *,
    message: str,
    session_id: str,
    timeout_seconds: float = 30,
):
    return runtime.submit_turn(
        payload={
            "message": message,
            "session_id": session_id,
            "channel": "console",
            "target": "api-user",
            "deliver": False,
            "allowed_tools": ["lookup_order"],
            "timeout_seconds": timeout_seconds,
        }
    )


def _wait_for_paused(handle, timeout_s: float = 20.0) -> None:  # noqa: ANN001
    control = control_for_handle(handle)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if control.snapshot()["state"] == "paused":
            return
        time.sleep(0.01)
    raise AssertionError(f"turn did not pause: {control.snapshot()}")


def _messages_with(content: str, requests: list[dict]) -> list[list[str]]:
    found: list[list[str]] = []
    for request in requests:
        texts = [str(message.get("content") or "") for message in request["messages"]]
        if any(content in text for text in texts):
            found.append(texts)
    return found


def test_pause_resume_and_redirect_at_the_next_model_call(scripted_runtime) -> None:
    runtime, _script, requests, tool_entered, release_tool = scripted_runtime
    submitted = _submit(
        runtime, message="Check order A-104", session_id="turn-control-runtime"
    )
    try:
        assert tool_entered.wait(timeout=20)
        paused = _call(runtime, "POST", f"/v1/turns/{submitted.trace_id}/pause")
        assert paused is not None and paused.status == 200
        assert paused.payload["control"]["state"] == "pause_requested"
        release_tool.set()
        _wait_for_paused(submitted.handle)

        paused_requests = len(requests)
        assert paused_requests > 0
        time.sleep(0.3)
        assert len(requests) == paused_requests

        first = _call(
            runtime,
            "POST",
            f"/v1/turns/{submitted.trace_id}/redirect",
            {"instruction": "Report only the pickup code."},
        )
        assert first is not None and first.status == 202
        second = _call(
            runtime,
            "POST",
            f"/v1/turns/{submitted.trace_id}/redirect",
            {"instruction": "Keep it to one line."},
        )
        assert second is not None and second.status == 202
        assert len(requests) == paused_requests

        resumed = _call(runtime, "POST", f"/v1/turns/{submitted.trace_id}/resume")
        assert resumed is not None and resumed.status == 200
        assert resumed.payload["control"]["state"] == "running"

        result = submitted.result(timeout_s=30)
        assert CODE in result.final_text
        assert len(requests) > paused_requests
        applied = _messages_with(
            "Report only the pickup code.", requests[paused_requests:]
        )
        assert applied, "redirect was not applied at the next model call"
        flat = applied[0]
        assert flat.index("Report only the pickup code.") < flat.index(
            "Keep it to one line."
        )
    finally:
        release_tool.set()


def test_cancel_wakes_a_paused_turn_and_stops_model_calls(scripted_runtime) -> None:
    runtime, _script, requests, tool_entered, release_tool = scripted_runtime
    submitted = _submit(
        runtime, message="Check order A-104", session_id="turn-control-cancel"
    )
    try:
        assert tool_entered.wait(timeout=20)
        _call(runtime, "POST", f"/v1/turns/{submitted.trace_id}/pause")
        release_tool.set()
        _wait_for_paused(submitted.handle)
        redirected = _call(
            runtime,
            "POST",
            f"/v1/turns/{submitted.trace_id}/redirect",
            {"instruction": "This must not run after cancel."},
        )
        assert redirected is not None and redirected.status == 202
        paused_requests = len(requests)

        cancelled = turns_request(
            _ctx(runtime),
            method_name="POST",
            path=f"/v1/turn/{submitted.trace_id}/cancel",
            body=None,
            query=None,
        )
        assert cancelled is not None and cancelled.status == 200
        result = submitted.result(timeout_s=15)
        assert result.errors and result.errors[0].code == "cancelled"
        time.sleep(0.2)
        assert len(requests) == paused_requests
        pending = runtime.turn_input_queue.list_entries(
            session_id="turn-control-cancel"
        )
        assert [(entry.intent, entry.status) for entry in pending] == [
            (TurnInputIntent.STEER_CURRENT, TurnInputQueueStatus.QUEUED)
        ]
    finally:
        release_tool.set()


def test_queued_pause_blocks_before_the_first_model_call(scripted_runtime) -> None:
    runtime, _script, requests, tool_entered, release_tool = scripted_runtime
    first = _submit(runtime, message="Check order A-104", session_id="turn-control-q1")
    second = _submit(runtime, message="Check order B-205", session_id="turn-control-q2")
    try:
        assert tool_entered.wait(timeout=20)
        queued = _call(runtime, "POST", f"/v1/turns/{second.trace_id}/pause")
        assert queued is not None and queued.status == 200
        state = _call(runtime, "GET", f"/v1/turns/{second.trace_id}")
        assert state is not None
        assert state.payload["admission"] == "queued"

        release_tool.set()
        first.result(timeout_s=30)
        kinds_before_second = len(_script.kinds)
        _wait_for_paused(second.handle)
        assert "act_loop" not in _script.kinds[kinds_before_second:]
        paused_calls = len(_messages_with("Check order B-205", requests))
        time.sleep(0.2)
        assert len(_messages_with("Check order B-205", requests)) == paused_calls

        resumed = _call(runtime, "POST", f"/v1/turns/{second.trace_id}/resume")
        assert resumed is not None and resumed.status == 200
        result = second.result(timeout_s=30)
        assert CODE in result.final_text
        assert len(_messages_with("Check order B-205", requests)) > paused_calls
        assert "act_loop" in _script.kinds[kinds_before_second:]
    finally:
        release_tool.set()


def test_terminal_resume_is_rejected_without_a_new_attempt(scripted_runtime) -> None:
    runtime, _script, _requests, _tool_entered, release_tool = scripted_runtime
    release_tool.set()
    submission = open_turn_submission(
        config_path=None,
        runtime=runtime,
        body={
            "message": "Check order A-104",
            "session_id": "turn-control-terminal",
            "channel": "console",
            "target": "api-user",
            "deliver": False,
            "allowed_tools": ["lookup_order"],
            "timeout_seconds": 30,
        },
    )
    try:
        result = submission.handle.result(timeout_s=30)
        trace_id = submission.run_id
    finally:
        close_submission(submission)
    assert CODE in result.final_text
    state = _call(runtime, "GET", f"/v1/turns/{trace_id}")
    assert state is not None and state.status == 409
    assert state.payload["error"]["code"] == "turn_terminal"

    resumed = _call(runtime, "POST", f"/v1/turns/{trace_id}/resume")
    assert resumed is not None and resumed.status == 409
    assert resumed.payload["error"]["code"] == "turn_terminal"
    assert "new_trace_id" not in resumed.payload
    assert runtime.runtime_manager.get_turn_handle(trace_id) is None


def test_api_turn_deadline_releases_paused_worker(
    scripted_runtime, monkeypatch
) -> None:
    from openminion.modules.runtime.live_turn_control import LiveTurnControl

    runtime, _script, requests, tool_entered, release_tool = scripted_runtime
    exited = threading.Event()
    original_wait = LiveTurnControl.wait_at_boundary

    def tracked_wait(self) -> None:
        try:
            original_wait(self)
        finally:
            exited.set()

    monkeypatch.setattr(LiveTurnControl, "wait_at_boundary", tracked_wait)
    submitted = _submit(
        runtime,
        message="Check order A-104",
        session_id="turn-control-deadline",
        timeout_seconds=1.0,
    )
    try:
        assert tool_entered.wait(timeout=20)
        paused = _call(runtime, "POST", f"/v1/turns/{submitted.trace_id}/pause")
        assert paused is not None and paused.status == 200
        release_tool.set()
        _wait_for_paused(submitted.handle)
        paused_requests = len(requests)

        result = submitted.result(timeout_s=10)
        assert result.errors and result.errors[0].code == "turn_timeout"
        assert exited.wait(timeout=5)
        assert len(requests) == paused_requests
        assert runtime.runtime_manager.get_turn_handle(submitted.trace_id) is None
        state = _call(runtime, "GET", f"/v1/turns/{submitted.trace_id}")
        assert state is not None and state.status == 409
        assert state.payload["error"]["code"] == "turn_terminal"
    finally:
        release_tool.set()
