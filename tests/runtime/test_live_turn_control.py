"""Live-only pause control attached to a runtime turn handle."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from openminion.modules.runtime.live_turn_control import (
    LiveTurnControlError,
    control_for_handle,
)
from openminion.services.runtime import (
    AgentRuntimeManager,
    TurnError,
    TurnRequest,
    TurnResponse,
)


def _wait_for(predicate, timeout_s: float = 3.0) -> bool:
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        if predicate():
            return True
        sleep(0.01)
    return predicate()


def _submit(manager: AgentRuntimeManager, trace_id: str) -> None:
    manager.submit_turn(
        TurnRequest(
            trace_id=trace_id,
            agent_id="agent-1",
            session_id="session-1",
            input_text="work",
        )
    )


def test_pause_blocks_at_boundary_and_resume_releases_it() -> None:
    go = Event()
    control_holder: list = []
    finished = Event()

    def execute(request, _emit, _cancel_event):
        assert go.wait(timeout=5)
        control = control_holder[0]
        control.wait_at_boundary()
        finished.set()
        return TurnResponse(final_text=request.input_text)

    manager = AgentRuntimeManager(turn_executor=execute)
    try:
        _submit(manager, "trace-pause")
        handle = manager.get_turn_handle("trace-pause")
        assert handle is not None
        control = control_for_handle(handle)
        control_holder.append(control)
        assert control.pause()["state"] == "pause_requested"
        assert control.pause()["state"] == "pause_requested"
        go.set()
        assert _wait_for(lambda: control.snapshot()["state"] == "paused")
        assert not finished.is_set()

        assert control.resume()["state"] == "running"
        assert finished.wait(timeout=3)
        assert handle.result(timeout_s=3).final_text == "work"
    finally:
        manager.shutdown()


def test_cancel_wakes_a_paused_turn_and_keeps_precedence() -> None:
    go = Event()
    control_holder: list = []

    def execute(_request, _emit, _cancel_event):
        assert go.wait(timeout=5)
        control = control_holder[0]
        try:
            control.wait_at_boundary()
        except asyncio.CancelledError:
            return TurnResponse(
                final_text="",
                errors=[TurnError(code="cancelled", message="turn cancelled")],
            )
        return TurnResponse(final_text="should not finish")

    manager = AgentRuntimeManager(turn_executor=execute)
    try:
        _submit(manager, "trace-cancel")
        handle = manager.get_turn_handle("trace-cancel")
        assert handle is not None
        control = control_for_handle(handle)
        control_holder.append(control)
        control.pause()
        go.set()
        assert _wait_for(lambda: control.snapshot()["state"] == "paused")

        assert manager.cancel_turn("trace-cancel") is True
        response = handle.result(timeout_s=3)
        assert [error.code for error in response.errors] == ["cancelled"]
        with pytest.raises(LiveTurnControlError) as excinfo:
            control.resume()
        assert excinfo.value.code == "turn_cancelled"
    finally:
        manager.shutdown()


def test_resume_requires_a_paused_live_turn() -> None:
    def execute(request, _emit, _cancel_event):
        return TurnResponse(final_text=request.input_text)

    manager = AgentRuntimeManager(turn_executor=execute)
    try:
        _submit(manager, "trace-never-paused")
        handle = manager.get_turn_handle("trace-never-paused")
        assert handle is not None
        control = control_for_handle(handle)
        with pytest.raises(LiveTurnControlError) as excinfo:
            control.resume()
        assert excinfo.value.code == "turn_not_paused"
        handle.result(timeout_s=3)

        with pytest.raises(LiveTurnControlError) as terminal_exc:
            control.resume()
        assert terminal_exc.value.code == "turn_terminal"
        with pytest.raises(LiveTurnControlError) as pause_exc:
            control.pause()
        assert pause_exc.value.code == "turn_terminal"
        assert control.snapshot()["terminal"] is True
    finally:
        manager.shutdown()


def test_cancelled_error_is_the_boundary_signal() -> None:
    event = Event()

    class _Handle:
        trace_id = "loop-trace"
        session_id = "session-1"
        agent_id = "agent-1"

        def __init__(self) -> None:
            self.cancel_event = event

        def current_phase_status(self):
            return None

        def result(self, timeout_s=None):
            del timeout_s
            raise TimeoutError

    control = control_for_handle(_Handle())
    control.pause()
    event.set()
    with pytest.raises(asyncio.CancelledError):
        control.wait_at_boundary()


def test_pause_keeps_pending_approval_resolution_unchanged() -> None:
    from openminion.services.runtime.turn_handle import TurnHandle

    handle = TurnHandle(
        trace_id="trace-approval",
        on_cancel=lambda _trace: True,
        agent_id="agent-1",
        session_id="session-1",
    )
    control = control_for_handle(handle)
    events: list[dict] = []
    approved: list[bool] = []

    def request() -> None:
        approved.append(
            handle.request_approval(
                tool_name="file.write",
                consent_preview="write demo.txt",
                source_callback_id="callback-1",
                timeout_s=5,
                on_event=lambda payload: events.append(payload),
            )
        )

    thread = Thread(target=request, daemon=True)
    thread.start()
    assert _wait_for(lambda: bool(events))
    control.pause()
    assert (
        handle.resolve_approval(
            approval_id=str(events[0]["approval_id"]),
            decision="allow_once",
        )
        is True
    )
    thread.join(timeout=3)
    assert approved == [True]
    assert control.snapshot()["state"] == "pause_requested"


def test_cancel_settles_a_pending_approval() -> None:
    from openminion.services.runtime.turn_handle import TurnHandle

    handle = TurnHandle(
        trace_id="trace-approval-cancel",
        on_cancel=lambda _trace: True,
        agent_id="agent-1",
        session_id="session-1",
    )
    control_for_handle(handle)
    events: list[dict] = []
    approved: list[bool] = []

    def request() -> None:
        approved.append(
            handle.request_approval(
                tool_name="file.write",
                consent_preview="write demo.txt",
                source_callback_id="callback-1",
                timeout_s=5,
                on_event=lambda payload: events.append(payload),
            )
        )

    thread = Thread(target=request, daemon=True)
    thread.start()
    assert _wait_for(lambda: bool(events))
    assert handle.cancel() is True
    thread.join(timeout=3)
    assert approved == [False]
    assert events[-1]["phase"] == "resolved"
    assert events[-1]["outcome"] == "cancelled"


@dataclass
class _BoundaryHandle:
    cancel_event: Event = field(default_factory=Event)
    trace_id: str = "boundary-trace"
    session_id: str = "session-1"
    agent_id: str = "agent-1"

    def current_phase_status(self) -> dict | None:
        return None

    def result(self, timeout_s: float | None = None) -> object:
        del timeout_s
        raise TimeoutError


def _paused_worker_control() -> tuple[_BoundaryHandle, object]:
    handle = _BoundaryHandle()
    control = control_for_handle(handle)
    control.pause()
    return handle, control


def test_inherited_deadline_releases_paused_worker() -> None:
    from openminion.modules.runtime.sync import await_with_cancel

    handle, control = _paused_worker_control()
    started = Event()
    exited = Event()

    def worker() -> None:
        started.set()
        try:
            control.wait_at_boundary()
        except asyncio.CancelledError:
            exited.set()

    async def run() -> None:
        with pytest.raises(TimeoutError):
            await await_with_cancel(
                asyncio.to_thread(worker),
                timeout_s=0.2,
                cancel_event=handle.cancel_event,
            )

    asyncio.run(run())
    assert started.is_set()
    assert exited.wait(2)


def test_parent_cancellation_releases_paused_worker() -> None:
    from openminion.modules.runtime.sync import await_with_cancel

    handle, control = _paused_worker_control()
    parent_cancel = Event()
    started = Event()
    exited = Event()

    def worker() -> None:
        started.set()
        try:
            control.wait_at_boundary()
        except asyncio.CancelledError:
            exited.set()

    async def run() -> None:
        async def inner() -> None:
            await await_with_cancel(
                asyncio.to_thread(worker),
                timeout_s=10,
                cancel_event=handle.cancel_event,
            )

        try:
            await await_with_cancel(
                inner(),
                timeout_s=10,
                cancel_event=parent_cancel,
            )
        except (RuntimeError, asyncio.CancelledError):
            pass

    thread = Thread(target=lambda: asyncio.run(run()), daemon=True)
    thread.start()
    assert started.wait(2)
    parent_cancel.set()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert exited.wait(2)


def test_manager_deadline_releases_paused_worker_and_cleans_up() -> None:
    from openminion.modules.runtime.sync import await_with_cancel

    ready = Event()
    started = Event()
    exited = Event()
    control_holder: list = []

    def worker() -> None:
        assert ready.wait(3)
        started.set()
        try:
            control_holder[0].wait_at_boundary()
        except asyncio.CancelledError:
            exited.set()

    def execute(_request, _emit, cancel_event):  # noqa: ANN001
        return asyncio.run(
            await_with_cancel(
                asyncio.to_thread(worker),
                timeout_s=0.2,
                cancel_event=cancel_event,
            )
        )

    manager = AgentRuntimeManager(turn_executor=execute)
    try:
        _submit(manager, "manager-deadline")
        handle = manager.get_turn_handle("manager-deadline")
        assert handle is not None
        control_holder.append(control_for_handle(handle))
        control_holder[0].pause()
        ready.set()
        response = handle.result(timeout_s=3)
        assert response.errors
        assert exited.wait(2)
        assert _wait_for(lambda: manager.get_turn_handle("manager-deadline") is None)
    finally:
        manager.shutdown()
