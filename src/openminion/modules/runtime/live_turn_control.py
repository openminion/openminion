"""Live-only cooperative pause control for one running turn.

The control is attached to the existing turn handle's cancellation event, so
the adaptive loop can find it from the inherited cancellation context without a
second queue or a durable record. Resume applies only while this process still
owns the handle; a finished turn is reported terminal and never resumed, and a
restart or unknown trace has no control. The boundary wait also ends when the
inherited turn deadline or parent cancellation stops the caller.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from enum import StrEnum
from threading import Event, RLock
from typing import Any, Protocol

from openminion.modules.runtime.constants import TURN_TERMINAL_TRACE_LIMIT
from openminion.modules.runtime.sync import (
    current_turn_cancel_events,
    raise_if_cancelled,
    remaining_turn_timeout,
)

__all__ = [
    "CONTROL_ATTRIBUTE",
    "LiveTurnControl",
    "LiveTurnControlError",
    "LiveTurnControlState",
    "control_for_handle",
    "is_terminal_trace",
    "live_steering_scope",
    "record_terminal_trace",
    "wait_at_live_turn_boundary",
]

CONTROL_ATTRIBUTE = "live_turn_control"


class LiveTurnControlState(StrEnum):
    RUNNING = "running"
    PAUSE_REQUESTED = "pause_requested"
    PAUSED = "paused"


class LiveTurnControlError(RuntimeError):
    """Typed rejection for an invalid live control transition."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class LiveTurnHandle(Protocol):
    trace_id: str
    session_id: str
    agent_id: str

    @property
    def cancel_event(self) -> Event: ...

    def current_phase_status(self) -> dict[str, Any] | None: ...

    def result(self, timeout_s: float | None = None) -> object: ...


class LiveTurnControl:
    """Pause state that blocks only at the adaptive-loop model boundary."""

    def __init__(self, handle: LiveTurnHandle) -> None:
        self._handle = handle
        self._lock = RLock()
        self._wake = Event()
        self._state = LiveTurnControlState.RUNNING

    @property
    def trace_id(self) -> str:
        return self._handle.trace_id

    def is_terminal(self) -> bool:
        try:
            self._handle.result(timeout_s=0)
        except TimeoutError:
            return False
        except RuntimeError:
            return True
        return True

    def pause(self) -> dict[str, Any]:
        """Request a pause at the next supported boundary; idempotent."""
        self._raise_if_uncontrollable("pause")
        with self._lock:
            if self._state is not LiveTurnControlState.RUNNING:
                return self._snapshot_locked()
            self._state = LiveTurnControlState.PAUSE_REQUESTED
            return self._snapshot_locked()

    def resume(self) -> dict[str, Any]:
        """Release a pause_requested or paused live turn."""
        self._raise_if_uncontrollable("resume")
        with self._lock:
            if self._state is LiveTurnControlState.RUNNING:
                raise LiveTurnControlError(
                    "turn_not_paused",
                    f"resume requires a paused live turn: {self.trace_id}",
                )
            self._state = LiveTurnControlState.RUNNING
        self._wake.set()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def steering_scope(self) -> tuple[str, str, str]:
        return (
            str(self._handle.session_id or "").strip(),
            str(self._handle.agent_id or "").strip(),
            str(self._handle.trace_id or "").strip(),
        )

    def wait_at_boundary(self) -> None:
        """Block until resume while the inherited turn context can still stop."""
        while True:
            raise_if_cancelled()
            if self._handle.cancel_event.is_set():
                raise asyncio.CancelledError("Turn cancelled.")
            with self._lock:
                if self._state is LiveTurnControlState.PAUSE_REQUESTED:
                    self._state = LiveTurnControlState.PAUSED
                if self._state is not LiveTurnControlState.PAUSED:
                    return
            self._wake.wait(timeout=remaining_turn_timeout(0.05))
            self._wake.clear()

    def _raise_if_uncontrollable(self, action: str) -> None:
        if self._handle.cancel_event.is_set():
            raise LiveTurnControlError(
                "turn_cancelled", f"cannot {action} a cancelled turn: {self.trace_id}"
            )
        if self.is_terminal():
            raise LiveTurnControlError(
                "turn_terminal", f"cannot {action} a terminal turn: {self.trace_id}"
            )

    def _snapshot_locked(self) -> dict[str, Any]:
        terminal = self.is_terminal()
        return {
            "state": "terminal" if terminal else self._state.value,
            "terminal": terminal,
            "paused": self._state
            in (LiveTurnControlState.PAUSE_REQUESTED, LiveTurnControlState.PAUSED),
            "cancel_requested": self._handle.cancel_event.is_set(),
            "trace_id": self.trace_id,
            "session_id": self._handle.session_id,
            "agent_id": self._handle.agent_id,
        }


_attach_lock = RLock()


def control_for_handle(handle: LiveTurnHandle) -> LiveTurnControl:
    """Return the control attached to this handle's cancellation event."""
    with _attach_lock:
        existing = getattr(handle.cancel_event, CONTROL_ATTRIBUTE, None)
        if isinstance(existing, LiveTurnControl):
            return existing
        control = LiveTurnControl(handle)
        setattr(handle.cancel_event, CONTROL_ATTRIBUTE, control)
        return control


def record_terminal_trace(manager: Any, trace_id: str) -> None:
    """Record bounded terminal membership on the owning runtime manager."""
    normalized = str(trace_id or "").strip()
    if not normalized:
        return
    with manager._lock:
        manager._traces.pop(normalized, None)
        terminal = manager.__dict__.get("_terminal_traces")
        if not isinstance(terminal, OrderedDict):
            terminal = OrderedDict()
            manager._terminal_traces = terminal
        terminal[normalized] = None
        terminal.move_to_end(normalized)
        while len(terminal) > TURN_TERMINAL_TRACE_LIMIT:
            terminal.popitem(last=False)


def is_terminal_trace(manager: Any, trace_id: str) -> bool:
    """Return whether the manager owns a terminated trace identity."""
    normalized = str(trace_id or "").strip()
    if not normalized:
        return False
    with manager._lock:
        terminal = manager.__dict__.get("_terminal_traces", {})
        return normalized in terminal


def live_steering_scope() -> tuple[str, str, str] | None:
    """Return the scope the existing steering queue uses for this turn."""
    for event in reversed(current_turn_cancel_events()):
        control = getattr(event, CONTROL_ATTRIBUTE, None)
        if not isinstance(control, LiveTurnControl):
            continue
        scope = control.steering_scope()
        if all(scope):
            return scope
    return None


def wait_at_live_turn_boundary() -> None:
    """Pause the inherited turn immediately before a model request.

    The adaptive loop calls this only at its supported model boundary, never
    inside a tool or a generic cancellation check.
    """
    for event in reversed(current_turn_cancel_events()):
        control = getattr(event, CONTROL_ATTRIBUTE, None)
        if isinstance(control, LiveTurnControl):
            control.wait_at_boundary()
            return
