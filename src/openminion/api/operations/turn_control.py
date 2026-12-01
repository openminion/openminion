"""Live-only turn control operations for state, pause, resume and redirect."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from http import HTTPStatus
from threading import RLock
from typing import Any, cast

from openminion.api.core.deps import resolve_runtime_manager
from openminion.api.operations.turn_inputs import redirect_turn_input
from openminion.api.routes.contracts import (
    APIRouteContext,
    RouteResult,
    error_route_result,
    runtime_unavailable_route_result,
)
from openminion.api.runtime import APIRuntime
from openminion.modules.runtime.constants import LIVE_TURN_TERMINAL_IDENTITY_LIMIT
from openminion.modules.runtime.live_turn_control import (
    LiveTurnControl,
    LiveTurnControlError,
    control_for_handle,
)

_TERMINAL_INDEX_ATTRIBUTE = "_live_turn_terminal_index"
_terminal_index_lock = RLock()

_ERROR_STATUS = {
    "turn_terminal": HTTPStatus.CONFLICT,
    "turn_cancelled": HTTPStatus.CONFLICT,
    "turn_not_paused": HTTPStatus.CONFLICT,
}


def _resolve(
    ctx: APIRouteContext, *, path: str
) -> tuple[Any, APIRuntime, bool] | RouteResult:
    try:
        return resolve_runtime_manager(
            config_path=ctx.config_path,
            runtime=ctx.runtime,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return runtime_unavailable_route_result(path=path, exc=exc)


def _terminal_index(manager: Any) -> OrderedDict[str, tuple[str, str]]:
    index = getattr(manager, _TERMINAL_INDEX_ATTRIBUTE, None)
    if not isinstance(index, OrderedDict):
        index = OrderedDict()
        setattr(manager, _TERMINAL_INDEX_ATTRIBUTE, index)
    return index


def remember_turn_identity(manager: Any, handle: Any) -> None:
    """Keep bounded terminal identity with the manager that owns the trace."""
    trace_id = str(handle.trace_id or "").strip()
    if not trace_id:
        return
    with _terminal_index_lock:
        index = _terminal_index(manager)
        index[trace_id] = (
            str(handle.session_id or "").strip(),
            str(handle.agent_id or "").strip(),
        )
        index.move_to_end(trace_id)
        while len(index) > LIVE_TURN_TERMINAL_IDENTITY_LIMIT:
            index.popitem(last=False)


def _released_control_result(*, manager: Any, path: str, trace_id: str) -> RouteResult:
    with _terminal_index_lock:
        known = str(trace_id or "").strip() in _terminal_index(manager)
    if known:
        return error_route_result(
            HTTPStatus.CONFLICT,
            code="turn_terminal",
            message=f"Turn is no longer live: {trace_id}",
            details={"path": path, "trace_id": trace_id},
            retryable=False,
        )
    return error_route_result(
        HTTPStatus.NOT_FOUND,
        code="trace_not_found",
        message=f"Live trace not found: {trace_id}",
        details={"path": path, "trace_id": trace_id},
        retryable=False,
    )


def _control_error_result(
    exc: LiveTurnControlError, *, path: str, trace_id: str
) -> RouteResult:
    status = _ERROR_STATUS.get(exc.code)
    if status is None:
        return error_route_result(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            code="turn_control_failed",
            message=str(exc),
            details={"path": path, "trace_id": trace_id},
            retryable=False,
        )
    return error_route_result(
        status,
        code=exc.code,
        message=str(exc),
        details={"path": path, "trace_id": trace_id},
        retryable=False,
    )


def _admission(handle: Any) -> str:
    return "queued" if handle.current_phase_status() is None else "running"


def _state_payload(
    trace_id: str, handle: Any, control: LiveTurnControl
) -> dict[str, Any]:
    return {
        "ok": True,
        "scope": "live",
        "trace_id": trace_id,
        "session_id": handle.session_id,
        "agent_id": handle.agent_id,
        "admission": _admission(handle),
        "live": True,
        "control": control.snapshot(),
    }


def _empty_body(body: dict[str, Any] | None, *, action: str) -> None:
    if body:
        raise ValueError(f"{action} accepts no request fields.")


def _redirect_instruction(body: dict[str, Any] | None) -> str:
    if not isinstance(body, dict) or set(body) != {"instruction"}:
        raise ValueError(
            "redirect requires exactly one non-empty instruction string field."
        )
    instruction = body.get("instruction")
    if not isinstance(instruction, str):
        raise ValueError("instruction must be a string.")
    normalized = instruction.strip()
    if not normalized:
        raise ValueError("instruction must be non-empty.")
    return normalized


def _invalid_control_request(
    *, path: str, trace_id: str, exc: ValueError
) -> RouteResult:
    return error_route_result(
        HTTPStatus.BAD_REQUEST,
        code="invalid_request",
        message=str(exc),
        details={"path": path, "trace_id": trace_id},
        retryable=False,
    )


def turn_state(ctx: APIRouteContext, *, path: str, trace_id: str) -> RouteResult:
    """Return queued or running admission plus the live control state."""
    resolved = _resolve(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    manager, runtime, own_runtime = resolved
    try:
        handle = cast(Any, manager).get_turn_handle(trace_id)
        if handle is None:
            return _released_control_result(
                manager=manager, path=path, trace_id=trace_id
            )
        remember_turn_identity(manager, handle)
        control = control_for_handle(handle)
        return RouteResult(
            status=HTTPStatus.OK,
            payload=_state_payload(trace_id, handle, control),
            session_id=handle.session_id,
            run_id=trace_id,
        )
    finally:
        if own_runtime:
            runtime.close()


def pause_turn(
    ctx: APIRouteContext,
    *,
    path: str,
    trace_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    """Request a pause at the next supported adaptive-loop boundary."""
    try:
        _empty_body(body, action="pause")
    except ValueError as exc:
        return _invalid_control_request(path=path, trace_id=trace_id, exc=exc)
    return _control_action(
        ctx,
        path=path,
        trace_id=trace_id,
        action="pause",
        transition=lambda control: control.pause(),
    )


def resume_turn(
    ctx: APIRouteContext,
    *,
    path: str,
    trace_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    """Release a pause_requested or paused live turn."""
    try:
        _empty_body(body, action="resume")
    except ValueError as exc:
        return _invalid_control_request(path=path, trace_id=trace_id, exc=exc)
    return _control_action(
        ctx,
        path=path,
        trace_id=trace_id,
        action="resume",
        transition=lambda control: control.resume(),
    )


def _control_action(
    ctx: APIRouteContext,
    *,
    path: str,
    trace_id: str,
    action: str,
    transition: Callable[[LiveTurnControl], dict[str, Any]],
) -> RouteResult:
    resolved = _resolve(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    manager, runtime, own_runtime = resolved
    try:
        handle = cast(Any, manager).get_turn_handle(trace_id)
        if handle is None:
            return _released_control_result(
                manager=manager, path=path, trace_id=trace_id
            )
        remember_turn_identity(manager, handle)
        control = control_for_handle(handle)
        try:
            snapshot = transition(control)
        except LiveTurnControlError as exc:
            return _control_error_result(exc, path=path, trace_id=trace_id)
        return RouteResult(
            status=HTTPStatus.OK,
            payload={
                "ok": True,
                "scope": "live",
                "trace_id": trace_id,
                "action": action,
                "control": snapshot,
            },
            session_id=handle.session_id,
            run_id=trace_id,
        )
    finally:
        if own_runtime:
            runtime.close()


def redirect_turn(
    ctx: APIRouteContext,
    *,
    path: str,
    trace_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    """Enqueue one steering instruction for the active trace."""
    try:
        instruction = _redirect_instruction(body)
    except ValueError as exc:
        return _invalid_control_request(path=path, trace_id=trace_id, exc=exc)
    resolved = _resolve(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    manager, runtime, own_runtime = resolved
    try:
        handle = cast(Any, manager).get_turn_handle(trace_id)
        if handle is None:
            return _released_control_result(
                manager=manager, path=path, trace_id=trace_id
            )
        remember_turn_identity(manager, handle)
        snapshot = control_for_handle(handle).snapshot()
        if snapshot["cancel_requested"]:
            return error_route_result(
                HTTPStatus.CONFLICT,
                code="turn_cancelled",
                message=f"Cannot redirect a cancelled turn: {trace_id}",
                details={"path": path, "trace_id": trace_id},
                retryable=False,
            )
        if snapshot["terminal"]:
            return error_route_result(
                HTTPStatus.CONFLICT,
                code="turn_terminal",
                message=f"Cannot redirect a terminal turn: {trace_id}",
                details={"path": path, "trace_id": trace_id},
                retryable=False,
            )
        return redirect_turn_input(
            ctx,
            path=path,
            trace_id=trace_id,
            instruction=instruction,
            runtime=runtime,
        )
    finally:
        if own_runtime:
            runtime.close()


__all__ = [
    "pause_turn",
    "redirect_turn",
    "remember_turn_identity",
    "resume_turn",
    "turn_state",
]
