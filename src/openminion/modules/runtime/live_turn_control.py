"""Live-only cooperative pause control for one running turn.

The control is attached to the existing turn handle's cancellation event, so
the adaptive loop can find it from the inherited cancellation context without a
second queue or a durable record. Resume applies only while this process still
owns the handle; a finished turn is reported terminal and never resumed, and a
restart or unknown trace has no control.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from enum import StrEnum
from threading import Condition, Event, RLock
from typing import Any, Protocol

from openminion.modules.runtime.constants import LIVE_TURN_CONTROL_RECENT_LIMIT
from openminion.modules.runtime.sync import current_turn_cancel_events

__all__ = [
    "CONTROL_ATTRIBUTE",
    "LiveTurnControl",
    "LiveTurnControlError",
    "LiveTurnControlState",
    "control_for_handle",
    "live_steering_scope",
    "recent_live_control",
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
        self._condition = Condition(RLock())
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
        with self._condition:
            if self._state is not LiveTurnControlState.RUNNING:
                return self._snapshot_locked()
            self._state = LiveTurnControlState.PAUSE_REQUESTED
            return self._snapshot_locked()

    def resume(self) -> dict[str, Any]:
        """Release a pause_requested or paused live turn."""
        self._raise_if_uncontrollable("resume")
        with self._condition:
            if self._state is LiveTurnControlState.RUNNING:
                raise LiveTurnControlError(
                    "turn_not_paused",
                    f"resume requires a paused live turn: {self.trace_id}",
                )
            self._state = LiveTurnControlState.RUNNING
            self._condition.notify_all()
            return self._snapshot_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return self._snapshot_locked()

    def steering_scope(self) -> tuple[str, str, str]:
        return (
            str(self._handle.session_id or "").strip(),
            str(self._handle.agent_id or "").strip(),
            str(self._handle.trace_id or "").strip(),
        )

    def wait_at_boundary(self) -> None:
        """Block a pause_requested turn and raise when cancellation wins."""
        while True:
            if self._handle.cancel_event.is_set():
                raise asyncio.CancelledError("Turn cancelled.")
            with self._condition:
                if self._state is LiveTurnControlState.PAUSE_REQUESTED:
                    self._state = LiveTurnControlState.PAUSED
                if self._state is not LiveTurnControlState.PAUSED:
                    return
                self._condition.wait(timeout=0.05)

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


_recent_lock = RLock()
_recent_controls: OrderedDict[str, LiveTurnControl] = OrderedDict()


def control_for_handle(handle: LiveTurnHandle) -> LiveTurnControl:
    """Return the control attached to this handle's cancellation event."""
    with _recent_lock:
        existing = getattr(handle.cancel_event, CONTROL_ATTRIBUTE, None)
        if isinstance(existing, LiveTurnControl):
            return existing
        control = LiveTurnControl(handle)
        setattr(handle.cancel_event, CONTROL_ATTRIBUTE, control)
        _recent_controls[handle.trace_id] = control
        _recent_controls.move_to_end(handle.trace_id)
        while len(_recent_controls) > LIVE_TURN_CONTROL_RECENT_LIMIT:
            _recent_controls.popitem(last=False)
        return control


def recent_live_control(trace_id: str) -> LiveTurnControl | None:
    """Return a bounded in-memory control that the manager already released."""
    normalized = str(trace_id or "").strip()
    if not normalized:
        return None
    with _recent_lock:
        return _recent_controls.get(normalized)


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
