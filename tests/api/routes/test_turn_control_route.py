"""Live turn-control routes: admission, typed state errors and strict inputs."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from threading import Event, RLock
from types import SimpleNamespace
from typing import Any

from openminion.api.operations import turn_control as turn_control_operations
from openminion.api.routes.contracts import APIRouteContext
from openminion.api.routes.turn_control import handle_request
from openminion.modules.runtime.live_turn_control import is_terminal_trace
from openminion.services.runtime import (
    AgentRuntimeManager,
    TurnRequest,
    TurnResponse,
)
from openminion.services.runtime.turn_input import (
    TurnInputIntent,
    TurnInputQueue,
    TurnInputQueueStatus,
)


@dataclass
class _Handle:
    trace_id: str
    session_id: str = "session-1"
    agent_id: str = "agent-1"
    cancel_event: Event = field(default_factory=Event)
    terminal: Event = field(default_factory=Event)
    phase: dict[str, Any] | None = None
    request_meta: dict[str, Any] = field(default_factory=dict)

    def current_phase_status(self) -> dict[str, Any] | None:
        return dict(self.phase) if self.phase is not None else None

    def result(self, timeout_s: float | None = None) -> object:
        del timeout_s
        if self.terminal.is_set():
            return object()
        raise TimeoutError


class _Sessions:
    def get_session(self, session_id: str):
        return SimpleNamespace(id=session_id, channel="console", target="api-user")

    def append_event(self, **_kwargs: Any) -> None:
        return None


class _Manager:
    def __init__(self) -> None:
        self.handles: dict[str, _Handle] = {}
        self._terminal_traces: OrderedDict[str, None] = OrderedDict()
        self._lock = RLock()
        self.active = True

    def get_turn_handle(self, trace_id: str) -> _Handle | None:
        return self.handles.get(trace_id)

    def get_active_turn_handle(
        self, *, trace_id: str, session_id: str, agent_id: str
    ) -> _Handle | None:
        handle = self.handles.get(trace_id)
        if (
            not self.active
            or handle is None
            or handle.session_id != session_id
            or handle.agent_id != agent_id
        ):
            return None
        return handle


class _Runtime:
    def __init__(self) -> None:
        self.runtime_manager = _Manager()
        self.turn_input_queue = TurnInputQueue()
        self.sessions = _Sessions()
        self.config = SimpleNamespace(
            gateway=SimpleNamespace(api_turn_timeout_seconds=1)
        )
        self.closed = False
        self.close_calls = 0

    def resolve_agent_service(self, agent_id: str, overrides=None):  # noqa: ANN001
        del agent_id, overrides
        return object()

    def get_agent_runtime_info(self, agent_id: str, overrides=None):  # noqa: ANN001
        del agent_id, overrides
        return {"brain_bridge_active": True}

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1


def _ctx(runtime: _Runtime) -> APIRouteContext:
    return APIRouteContext(
        config_path=None,
        runtime=runtime,  # type: ignore[arg-type]
        runtime_bootstrap_error=None,
        request_headers=None,
        request_id="req-control",
    )


def _call(
    runtime: _Runtime,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
):
    return handle_request(
        _ctx(runtime),
        method_name=method,
        path=path,
        body=body,
        query=None,
    )


def _finish(runtime: _Runtime, handle: _Handle) -> None:
    handle.terminal.set()
    runtime.runtime_manager.handles.pop(handle.trace_id)
    runtime.runtime_manager._terminal_traces[handle.trace_id] = None


def test_state_reports_queued_and_running_admission_and_pause_resume() -> None:
    runtime = _Runtime()
    handle = _Handle(trace_id="live-trace")
    runtime.runtime_manager.handles[handle.trace_id] = handle

    state = _call(runtime, "GET", "/v1/turns/live-trace")
    assert state is not None and state.status == HTTPStatus.OK
    assert state.payload["admission"] == "queued"
    assert state.payload["control"]["state"] == "running"
    assert state.payload["scope"] == "live"

    paused = _call(runtime, "POST", "/v1/turns/live-trace/pause")
    assert paused is not None and paused.status == HTTPStatus.OK
    assert paused.payload["control"]["state"] == "pause_requested"

    handle.phase = {"status_key": "act"}
    state = _call(runtime, "GET", "/v1/turns/live-trace")
    assert state is not None
    assert state.payload["admission"] == "running"
    assert state.payload["control"]["state"] == "pause_requested"

    resumed = _call(runtime, "POST", "/v1/turns/live-trace/resume")
    assert resumed is not None and resumed.status == HTTPStatus.OK
    assert resumed.payload["control"]["state"] == "running"

    duplicate = _call(runtime, "POST", "/v1/turns/live-trace/resume")
    assert duplicate is not None and duplicate.status == HTTPStatus.CONFLICT
    assert duplicate.payload["error"]["code"] == "turn_not_paused"


def test_terminal_and_unknown_traces_return_typed_errors_without_resume() -> None:
    runtime = _Runtime()
    handle = _Handle(trace_id="terminal-trace")
    runtime.runtime_manager.handles[handle.trace_id] = handle
    assert _call(runtime, "POST", "/v1/turns/terminal-trace/pause") is not None

    _finish(runtime, handle)

    for action in ("pause", "resume"):
        response = _call(runtime, "POST", f"/v1/turns/terminal-trace/{action}")
        assert response is not None and response.status == HTTPStatus.CONFLICT
        assert response.payload["error"]["code"] == "turn_terminal"
        assert "new_trace_id" not in response.payload
        assert "resumed" not in response.payload

    state = _call(runtime, "GET", "/v1/turns/terminal-trace")
    assert state is not None and state.status == HTTPStatus.CONFLICT
    assert state.payload["error"]["code"] == "turn_terminal"

    unknown = _call(runtime, "GET", "/v1/turns/missing")
    assert unknown is not None and unknown.status == HTTPStatus.NOT_FOUND
    assert unknown.payload["error"]["code"] == "trace_not_found"
    unknown_pause = _call(runtime, "POST", "/v1/turns/missing/pause")
    assert unknown_pause is not None
    assert unknown_pause.status == HTTPStatus.NOT_FOUND


def test_control_bodies_are_strict() -> None:
    runtime = _Runtime()
    handle = _Handle(trace_id="strict-trace")
    runtime.runtime_manager.handles[handle.trace_id] = handle

    for body in (
        {"budget": 4},
        {"session_id": "other"},
        {"thread_id": "other"},
    ):
        response = _call(runtime, "POST", "/v1/turns/strict-trace/resume", body)
        assert response is not None and response.status == HTTPStatus.BAD_REQUEST
        assert response.payload["error"]["code"] == "invalid_request"
        response = _call(runtime, "POST", "/v1/turns/strict-trace/pause", body)
        assert response is not None and response.status == HTTPStatus.BAD_REQUEST

    for body in (
        None,
        {},
        {"instruction": ""},
        {"instruction": "   "},
        {"instruction": 1},
        {"instruction": True},
        {"instruction": "tighten", "budget": 5},
        {"instruction": "tighten", "session_id": "other"},
    ):
        response = _call(runtime, "POST", "/v1/turns/strict-trace/redirect", body)
        assert response is not None and response.status == HTTPStatus.BAD_REQUEST
        assert response.payload["error"]["code"] == "invalid_request"


def test_redirect_uses_steering_queue_order_and_active_scope() -> None:
    runtime = _Runtime()
    handle = _Handle(trace_id="queue-trace")
    runtime.runtime_manager.handles[handle.trace_id] = handle

    first = _call(
        runtime,
        "POST",
        "/v1/turns/queue-trace/redirect",
        {"instruction": "  Use EU only.  "},
    )
    assert first is not None and first.status == HTTPStatus.ACCEPTED
    assert first.payload["entry"]["intent"] == TurnInputIntent.STEER_CURRENT.value
    assert first.payload["entry"]["target_trace_id"] == "queue-trace"
    assert first.payload["entry"]["text"] == "Use EU only."
    assert first.payload["entry"]["status"] == TurnInputQueueStatus.QUEUED.value

    second = _call(
        runtime,
        "POST",
        "/v1/turns/queue-trace/redirect",
        {"instruction": "Count only."},
    )
    assert second is not None and second.status == HTTPStatus.ACCEPTED
    entries = runtime.turn_input_queue.list_entries(session_id="session-1")
    assert [entry.text for entry in entries] == ["Use EU only.", "Count only."]
    assert all(entry.intent == TurnInputIntent.STEER_CURRENT for entry in entries)

    runtime.runtime_manager.active = False
    not_active = _call(
        runtime,
        "POST",
        "/v1/turns/queue-trace/redirect",
        {"instruction": "late"},
    )
    assert not_active is not None and not_active.status == HTTPStatus.CONFLICT
    assert not_active.payload["error"]["code"] == "turn_not_active"

    assert _call(runtime, "GET", "/v1/turns/queue-trace") is not None
    _finish(runtime, handle)
    runtime.runtime_manager.active = True
    control = _call(runtime, "GET", "/v1/turns/queue-trace")
    assert control is not None and control.status == HTTPStatus.CONFLICT
    assert control.payload["error"]["code"] == "turn_terminal"


def test_terminal_identity_is_scoped_to_the_owning_runtime() -> None:
    runtime_a = _Runtime()
    handle = _Handle(trace_id="scoped-trace")
    runtime_a.runtime_manager.handles[handle.trace_id] = handle
    assert _call(runtime_a, "POST", "/v1/turns/scoped-trace/pause") is not None
    _finish(runtime_a, handle)

    runtime_b = _Runtime()
    unknown = _call(runtime_b, "GET", "/v1/turns/scoped-trace")
    assert unknown is not None and unknown.status == HTTPStatus.NOT_FOUND
    assert unknown.payload["error"]["code"] == "trace_not_found"
    own = _call(runtime_a, "GET", "/v1/turns/scoped-trace")
    assert own is not None and own.status == HTTPStatus.CONFLICT
    assert own.payload["error"]["code"] == "turn_terminal"


def test_terminal_identity_is_bounded_membership_not_handle_history() -> None:
    def execute(request, _emit, _cancel_event):  # noqa: ANN001
        return TurnResponse(final_text=request.input_text)

    manager = AgentRuntimeManager(turn_executor=execute)
    try:
        for index in range(70):
            handle = manager.submit_turn(
                TurnRequest(
                    trace_id=f"bounded-{index}",
                    agent_id="agent-1",
                    session_id="session-1",
                    input_text="work",
                )
            )
            handle.result(timeout_s=3)
        assert is_terminal_trace(manager, "bounded-69") is True
        assert is_terminal_trace(manager, "bounded-0") is False
        assert manager.get_turn_handle("bounded-69") is None
    finally:
        manager.shutdown()

    disposed = AgentRuntimeManager(turn_executor=execute)
    try:
        assert is_terminal_trace(disposed, "bounded-69") is False
    finally:
        disposed.shutdown()


def test_disposed_runtime_loses_terminal_identity() -> None:
    runtime_a = _Runtime()
    handle = _Handle(trace_id="disposed-trace")
    runtime_a.runtime_manager.handles[handle.trace_id] = handle
    assert _call(runtime_a, "GET", "/v1/turns/disposed-trace") is not None
    _finish(runtime_a, handle)
    assert (
        _call(runtime_a, "GET", "/v1/turns/disposed-trace").status
        == HTTPStatus.CONFLICT
    )

    runtime_b = _Runtime()
    assert (
        _call(runtime_b, "GET", "/v1/turns/disposed-trace").status
        == HTTPStatus.NOT_FOUND
    )
    del runtime_a


def test_redirect_keeps_the_resolved_runtime_open_through_enqueue(monkeypatch) -> None:
    runtime = _Runtime()
    handle = _Handle(trace_id="lifetime-trace")
    runtime.runtime_manager.handles[handle.trace_id] = handle
    observed_closed: list[bool] = []
    enqueue = runtime.turn_input_queue.enqueue

    def recording_enqueue(**kwargs):  # noqa: ANN003
        observed_closed.append(runtime.closed)
        return enqueue(**kwargs)

    monkeypatch.setattr(runtime.turn_input_queue, "enqueue", recording_enqueue)
    monkeypatch.setattr(
        turn_control_operations,
        "_resolve",
        lambda *_args, **_kwargs: (
            runtime.runtime_manager,
            runtime,
            True,
        ),
    )
    response = _call(
        runtime,
        "POST",
        "/v1/turns/lifetime-trace/redirect",
        {"instruction": "keep this runtime alive"},
    )
    assert response is not None and response.status == HTTPStatus.ACCEPTED
    assert observed_closed == [False]
    assert runtime.close_calls == 1


def test_redirect_rejects_cancelled_turn() -> None:
    runtime = _Runtime()
    handle = _Handle(trace_id="redirect-cancelled")
    handle.cancel_event.set()
    runtime.runtime_manager.handles[handle.trace_id] = handle
    response = _call(
        runtime,
        "POST",
        "/v1/turns/redirect-cancelled/redirect",
        {"instruction": "too late"},
    )
    assert response is not None and response.status == HTTPStatus.CONFLICT
    assert response.payload["error"]["code"] == "turn_cancelled"
