"""The adaptive-loop model boundary is the only cooperative pause point."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Event, Thread
from time import monotonic, sleep
from typing import Any, Iterator

from openminion.modules.runtime import sync as runtime_sync
from openminion.modules.runtime.live_turn_control import (
    control_for_handle,
)
from tests.brain.tool_loops.test_budget_steering import (
    ORIGINAL,
    _SteeringContext,
    _answer,
    _read,
    _run,
)
from tests.brain.tool_loops.test_engine import _FakeRuntime


@dataclass
class _BoundaryHandle:
    cancel_event: Event = field(default_factory=Event)
    trace_id: str = "loop-trace"
    session_id: str = "session-1"
    agent_id: str = "agent-1"

    def current_phase_status(self) -> dict[str, Any] | None:
        return None

    def result(self, timeout_s: float | None = None) -> object:
        del timeout_s
        raise TimeoutError


@contextmanager
def _turn_cancellation(event: Event) -> Iterator[None]:
    token = runtime_sync._turn_cancellations.set((event,))
    try:
        yield
    finally:
        runtime_sync._turn_cancellations.reset(token)


class _PausedAfterFirstStep(_SteeringContext):
    def __init__(self, control: Any, redirects: tuple[str, ...] = ()) -> None:
        super().__init__(goal=ORIGINAL)
        self.control = control
        self.redirects = redirects

    def execute_command(self, *, command, include_reflect=False):
        result = super().execute_command(
            command=command, include_reflect=include_reflect
        )
        if len(self.commands) == 1:
            session_id, agent_id, trace_id = self.control.steering_scope()
            self.applied_ids.extend(
                self.enqueue(
                    text,
                    session_id=session_id,
                    agent_id=agent_id,
                    trace_id=trace_id,
                ).queue_id
                for text in self.redirects
            )
            self.control.pause()
        return result


def _wait_for(predicate, timeout_s: float = 3.0) -> bool:
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        if predicate():
            return True
        sleep(0.01)
    return predicate()


def test_pause_stops_the_next_model_call_until_resume() -> None:
    handle = _BoundaryHandle()
    control = control_for_handle(handle)
    context = _PausedAfterFirstStep(control)
    runtime = _FakeRuntime(responses=[_read(), _answer("Count: 3\nTotal: 175")])
    errors: list[BaseException] = []

    def run() -> None:
        try:
            with _turn_cancellation(handle.cancel_event):
                _run(context, runtime, cap=5)
        except BaseException as exc:  # noqa: BLE001 - surface thread failure
            errors.append(exc)

    thread = Thread(target=run, daemon=True)
    thread.start()
    try:
        assert _wait_for(lambda: control.snapshot()["state"] == "paused")
        assert len(runtime.calls) == 1
        assert len(context.commands) == 1
        sleep(0.1)
        assert len(runtime.calls) == 1

        control.resume()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert not errors
        assert len(runtime.calls) == 2
        assert control.snapshot()["state"] == "running"
    finally:
        thread.join(timeout=5)


def test_paused_redirects_apply_in_enqueue_order_on_resume() -> None:
    handle = _BoundaryHandle()
    control = control_for_handle(handle)
    context = _PausedAfterFirstStep(control, redirects=("Use EU only.", "Count only."))
    runtime = _FakeRuntime(responses=[_read(), _answer("Count: 175")])

    def run() -> None:
        with _turn_cancellation(handle.cancel_event):
            _run(context, runtime, cap=5)

    thread = Thread(target=run, daemon=True)
    thread.start()
    try:
        assert _wait_for(lambda: control.snapshot()["state"] == "paused")
        assert len(runtime.calls) == 1
        control.resume()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(runtime.calls) == 2
        applied = [
            str(message.content)
            for message in runtime.calls[1]["messages"]
            if message.role == "user"
        ]
        assert applied.index("Use EU only.") < applied.index("Count only.")
    finally:
        thread.join(timeout=5)


def test_cancel_while_paused_raises_before_the_next_model_call() -> None:
    handle = _BoundaryHandle()
    control = control_for_handle(handle)
    context = _PausedAfterFirstStep(control)
    runtime = _FakeRuntime(responses=[_read(), _answer("Count: 3\nTotal: 175")])
    errors: list[BaseException] = []

    def run() -> None:
        try:
            with _turn_cancellation(handle.cancel_event):
                _run(context, runtime, cap=5)
        except BaseException as exc:  # noqa: BLE001 - surface thread failure
            errors.append(exc)

    thread = Thread(target=run, daemon=True)
    thread.start()
    try:
        assert _wait_for(lambda: control.snapshot()["state"] == "paused")
        handle.cancel_event.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(runtime.calls) == 1
        assert errors and isinstance(errors[0], BaseException)
        assert errors[0].__class__.__name__ == "CancelledError"
    finally:
        thread.join(timeout=5)
