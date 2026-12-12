"""Turn-input queue API operations."""

from http import HTTPStatus
from typing import Any, cast
from urllib.parse import parse_qs
from uuid import uuid4

from openminion.base.config import run_profile_overrides_from_mapping
from openminion.api.config import close_api_runtime_if_owned, resolve_api_runtime
from openminion.api.core.deps import resolve_runtime_manager
from openminion.api.queries.sessions import append_session_event
from openminion.api.runtime import APIRuntime
from openminion.services.runtime.turn_input import (
    QUEUE_EVENT_CANCEL_ACKNOWLEDGED,
    QUEUE_EVENT_CANCEL_FAILED,
    QUEUE_EVENT_CANCEL_REQUESTED,
    QUEUE_EVENT_DROPPED,
    QUEUE_EVENT_ENQUEUED,
    QUEUE_EVENT_MOVED,
    QUEUE_EVENT_REQUEUED,
    QUEUE_EVENT_RUNNING,
    QUEUE_EVENT_STEER_DEFERRED,
    TurnInputIntent,
    TurnInputQueue,
    TurnInputQueueEntry,
    TurnInputQueueError,
    TurnInputQueueStatus,
)

from openminion.api.routes.contracts import (
    APIRouteContext,
    RouteResult,
    error_route_result,
    json_body_required_route_result,
    runtime_unavailable_route_result,
)


def _entry_payload(entry: TurnInputQueueEntry) -> dict[str, Any]:
    return cast(dict[str, Any], entry.to_dict(include_text=True))


def _turn_input_queue(runtime: APIRuntime) -> TurnInputQueue:
    return runtime.turn_input_queue


def _queue_error_result(exc: TurnInputQueueError) -> RouteResult:
    status = HTTPStatus.BAD_REQUEST
    if exc.code == "QUEUE_FULL":
        status = HTTPStatus.TOO_MANY_REQUESTS
    elif exc.code == "QUEUE_ENTRY_NOT_FOUND":
        status = HTTPStatus.NOT_FOUND
    elif exc.code == "QUEUE_CONFLICT":
        status = HTTPStatus.CONFLICT
    return error_route_result(
        status,
        code=exc.code,
        message=str(exc),
        details=exc.details,
        retryable=False,
    )


def _optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    return _required_int(value, field_name)


def _required_int(value: Any, field_name: str) -> int:
    if value is None:
        raise ValueError(f"{field_name} is required.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer.") from exc


def _append_turn_input_event(
    *,
    ctx: APIRouteContext,
    runtime: APIRuntime,
    session_id: str,
    event_type: str,
    entry: TurnInputQueueEntry | None = None,
    payload: dict[str, Any] | None = None,
) -> None:
    event_payload = dict(payload or {})
    if entry is not None:
        event_payload.update(entry.event_payload())
    try:
        append_session_event(
            config_path=ctx.config_path,
            session_id=session_id,
            event_type=event_type,
            payload=event_payload,
            runtime=runtime,
        )
    except Exception:
        pass


def _resolve_runtime_for_queue(
    ctx: APIRouteContext,
    *,
    path: str,
) -> tuple[APIRuntime, bool] | RouteResult:
    try:
        return resolve_api_runtime(
            config_path=ctx.config_path,
            runtime=ctx.runtime,
        )
    except Exception as exc:  # noqa: BLE001
        return runtime_unavailable_route_result(path=path, exc=exc)


def enqueue_turn_input(
    ctx: APIRouteContext,
    *,
    path: str,
    session_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    if body is None:
        return json_body_required_route_result(path=path, session_id=session_id)
    resolved = _resolve_runtime_for_queue(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    runtime, own_runtime = resolved
    try:
        return _enqueue_turn_input_on_runtime(
            ctx=ctx,
            runtime=runtime,
            path=path,
            session_id=session_id,
            body=body,
        )
    finally:
        close_api_runtime_if_owned(runtime, own_runtime=own_runtime)


def _enqueue_turn_input_on_runtime(
    *,
    ctx: APIRouteContext,
    runtime: APIRuntime,
    path: str,
    session_id: str,
    body: dict[str, Any],
) -> RouteResult:
    try:
        requested_intent = str(body.get("intent", TurnInputIntent.QUEUE_NEXT.value))
        metadata = dict(body.get("metadata") or {})
        intent = TurnInputIntent(requested_intent)
        target_trace_id: str | None = None
        steer_supported = False
        if intent == TurnInputIntent.STEER_CURRENT:
            target_trace_id = str(body.get("trace_id", "")).strip()
            if not target_trace_id:
                raise ValueError("trace_id is required for steer_current.")
            manager = runtime.runtime_manager
            active = _resolve_active_steering_scope(
                manager=manager,
                runtime=runtime,
                trace_id=target_trace_id,
                session_id=session_id,
                agent_id=str(body.get("agent_id", "")).strip(),
            )
            if isinstance(active, RouteResult):
                return active
            steer_supported = active
            if not steer_supported:
                metadata.setdefault("requested_intent", intent.value)
                metadata.setdefault("steer_status", "steer_deferred")
                intent = TurnInputIntent.QUEUE_NEXT
        entry = _turn_input_queue(runtime).enqueue(
            session_id=session_id,
            agent_id=str(body.get("agent_id", "")).strip(),
            text=str(body.get("text", "")),
            intent=intent,
            source_client=str(body.get("source_client", "api")),
            idempotency_key=body.get("idempotency_key"),
            priority=int(body.get("priority", 0) or 0),
            metadata=metadata,
            steer_supported=steer_supported,
            target_trace_id=target_trace_id if steer_supported else None,
        )
        if (
            requested_intent == TurnInputIntent.STEER_CURRENT.value
            and not steer_supported
        ):
            _append_turn_input_event(
                ctx=ctx,
                runtime=runtime,
                session_id=session_id,
                event_type=QUEUE_EVENT_STEER_DEFERRED,
                entry=entry,
            )
        _append_turn_input_event(
            ctx=ctx,
            runtime=runtime,
            session_id=session_id,
            event_type=QUEUE_EVENT_ENQUEUED,
            entry=entry,
        )
        return RouteResult(
            status=HTTPStatus.ACCEPTED,
            payload={"ok": True, "entry": _entry_payload(entry)},
            session_id=session_id,
        )
    except TurnInputQueueError as exc:
        return _queue_error_result(exc)
    except ValueError as exc:
        return _invalid_request(path=path, exc=exc)


def redirect_turn_input(
    ctx: APIRouteContext,
    *,
    path: str,
    trace_id: str,
    instruction: str,
    runtime: APIRuntime | None = None,
) -> RouteResult:
    """Enqueue one live-turn redirect through the steering admission path."""
    if runtime is None:
        resolved = _resolve_runtime_for_queue(ctx, path=path)
        if isinstance(resolved, RouteResult):
            return resolved
        runtime, own_runtime = resolved
    else:
        own_runtime = False
    try:
        handle = runtime.runtime_manager.get_turn_handle(trace_id)
        if handle is None:
            return error_route_result(
                HTTPStatus.NOT_FOUND,
                code="trace_not_found",
                message=f"Trace not found: {trace_id}",
                details={"trace_id": trace_id},
                retryable=False,
            )
        return _enqueue_turn_input_on_runtime(
            ctx=ctx,
            runtime=runtime,
            path=path,
            session_id=handle.session_id,
            body={
                "intent": TurnInputIntent.STEER_CURRENT.value,
                "trace_id": trace_id,
                "text": instruction,
                "agent_id": handle.agent_id,
                "source_client": "api",
            },
        )
    finally:
        close_api_runtime_if_owned(runtime, own_runtime=own_runtime)


def list_turn_inputs(
    ctx: APIRouteContext,
    *,
    path: str,
    session_id: str,
    query: str | None,
) -> RouteResult:
    resolved = _resolve_runtime_for_queue(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    runtime, own_runtime = resolved
    try:
        params = parse_qs(query or "")
        agent_id = (params.get("agent_id") or [""])[0].strip() or None
        statuses = {
            TurnInputQueueStatus(value)
            for value in params.get("status", [])
            if str(value or "").strip()
        }
        entries = _turn_input_queue(runtime).list_entries(
            session_id=session_id,
            agent_id=agent_id,
            statuses=statuses or None,
        )
        return RouteResult(
            status=HTTPStatus.OK,
            payload={
                "ok": True,
                "entries": [_entry_payload(entry) for entry in entries],
            },
            session_id=session_id,
        )
    except TurnInputQueueError as exc:
        return _queue_error_result(exc)
    except ValueError as exc:
        return _invalid_request(path=path, exc=exc)
    finally:
        close_api_runtime_if_owned(runtime, own_runtime=own_runtime)


def drop_turn_input(
    ctx: APIRouteContext,
    *,
    path: str,
    session_id: str,
    queue_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    resolved = _resolve_runtime_for_queue(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    runtime, own_runtime = resolved
    try:
        entry = _turn_input_queue(runtime).drop(
            session_id=session_id,
            queue_id=queue_id,
            status_version=_optional_int(
                None if body is None else body.get("status_version"),
                "status_version",
            ),
        )
        _append_turn_input_event(
            ctx=ctx,
            runtime=runtime,
            session_id=session_id,
            event_type=QUEUE_EVENT_DROPPED,
            entry=entry,
        )
        return RouteResult(
            status=HTTPStatus.OK,
            payload={"ok": True, "entry": _entry_payload(entry)},
            session_id=session_id,
        )
    except ValueError as exc:
        return _invalid_request(path=path, exc=exc)
    except TurnInputQueueError as exc:
        return _queue_error_result(exc)
    finally:
        close_api_runtime_if_owned(runtime, own_runtime=own_runtime)


def move_turn_input(
    ctx: APIRouteContext,
    *,
    path: str,
    session_id: str,
    queue_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    if body is None:
        return json_body_required_route_result(path=path, session_id=session_id)
    resolved = _resolve_runtime_for_queue(ctx, path=path)
    if isinstance(resolved, RouteResult):
        return resolved
    runtime, own_runtime = resolved
    try:
        entry = _turn_input_queue(runtime).move(
            session_id=session_id,
            queue_id=queue_id,
            status_version=_required_int(body.get("status_version"), "status_version"),
            before_queue_id=str(body.get("before_queue_id", "")).strip() or None,
            after_queue_id=str(body.get("after_queue_id", "")).strip() or None,
        )
        _append_turn_input_event(
            ctx=ctx,
            runtime=runtime,
            session_id=session_id,
            event_type=QUEUE_EVENT_MOVED,
            entry=entry,
            payload={
                "before_queue_id": str(body.get("before_queue_id", "")).strip(),
                "after_queue_id": str(body.get("after_queue_id", "")).strip(),
            },
        )
        return RouteResult(
            status=HTTPStatus.OK,
            payload={"ok": True, "entry": _entry_payload(entry)},
            session_id=session_id,
        )
    except ValueError as exc:
        return _invalid_request(path=path, exc=exc)
    except TurnInputQueueError as exc:
        return _queue_error_result(exc)
    finally:
        close_api_runtime_if_owned(runtime, own_runtime=own_runtime)


def _resolve_active_queue_scope(
    *,
    manager: Any,
    runtime: APIRuntime,
    trace_id: str,
    session_id: str,
    agent_id: str,
) -> tuple[Any, Any] | RouteResult:
    handle = manager.get_turn_handle(trace_id)
    if handle is None:
        return error_route_result(
            HTTPStatus.NOT_FOUND,
            code="trace_not_found",
            message=f"Trace not found: {trace_id}",
            details={"trace_id": trace_id},
            retryable=False,
        )
    if handle.session_id != session_id or handle.agent_id != agent_id:
        return error_route_result(
            HTTPStatus.CONFLICT,
            code="QUEUE_CONFLICT",
            message="The active turn does not match the requested queue scope.",
            details={"trace_id": trace_id},
            retryable=False,
        )
    session = runtime.sessions.get_session(session_id)
    if session is None:
        return error_route_result(
            HTTPStatus.NOT_FOUND,
            code="session_not_found",
            message=f"Session not found: {session_id}",
            details={"session_id": session_id},
            retryable=False,
        )
    return handle, session


def _resolve_active_steering_scope(
    *,
    manager: Any,
    runtime: APIRuntime,
    trace_id: str,
    session_id: str,
    agent_id: str,
) -> bool | RouteResult:
    handle = manager.get_turn_handle(trace_id)
    if handle is None:
        return error_route_result(
            HTTPStatus.NOT_FOUND,
            code="trace_not_found",
            message=f"Trace not found: {trace_id}",
            details={"trace_id": trace_id},
            retryable=False,
        )
    if handle.session_id != session_id or handle.agent_id != agent_id:
        return error_route_result(
            HTTPStatus.CONFLICT,
            code="QUEUE_CONFLICT",
            message="The active turn does not match the requested queue scope.",
            details={"trace_id": trace_id},
            retryable=False,
        )
    active_handle = manager.get_active_turn_handle(
        trace_id=trace_id,
        session_id=session_id,
        agent_id=agent_id,
    )
    if active_handle is None:
        return error_route_result(
            HTTPStatus.CONFLICT,
            code="turn_not_active",
            message="The requested turn is not actively executing.",
            details={"trace_id": trace_id},
            retryable=False,
        )
    overrides = run_profile_overrides_from_mapping(active_handle.request_meta)
    runtime.resolve_agent_service(agent_id, overrides=overrides)
    runtime_info = runtime.get_agent_runtime_info(agent_id, overrides=overrides)
    if (
        manager.get_active_turn_handle(
            trace_id=trace_id,
            session_id=session_id,
            agent_id=agent_id,
        )
        is None
    ):
        return error_route_result(
            HTTPStatus.CONFLICT,
            code="turn_not_active",
            message="The requested turn is not actively executing.",
            details={"trace_id": trace_id},
            retryable=False,
        )
    return bool(runtime_info.get("brain_bridge_active"))


def _requeue_reserved_entry(
    *,
    ctx: APIRouteContext,
    runtime: APIRuntime,
    entry: TurnInputQueueEntry,
    trace_id: str,
) -> None:
    released = _turn_input_queue(runtime).requeue(queue_id=entry.queue_id)
    _append_turn_input_event(
        ctx=ctx,
        runtime=runtime,
        session_id=entry.session_id,
        event_type=QUEUE_EVENT_REQUEUED,
        entry=released,
        payload={"trace_id": trace_id},
    )


def _cancel_and_settle_turn(
    *,
    ctx: APIRouteContext,
    runtime: APIRuntime,
    manager: Any,
    handle: Any,
    trace_id: str,
    reserved: TurnInputQueueEntry,
) -> RouteResult | None:
    _append_turn_input_event(
        ctx=ctx,
        runtime=runtime,
        session_id=reserved.session_id,
        event_type=QUEUE_EVENT_CANCEL_REQUESTED,
        entry=reserved,
        payload={"trace_id": trace_id},
    )
    cancelled = bool(manager.cancel_turn(trace_id))
    _append_turn_input_event(
        ctx=ctx,
        runtime=runtime,
        session_id=reserved.session_id,
        event_type=(
            QUEUE_EVENT_CANCEL_ACKNOWLEDGED if cancelled else QUEUE_EVENT_CANCEL_FAILED
        ),
        entry=reserved,
        payload={"trace_id": trace_id},
    )
    if not cancelled:
        _requeue_reserved_entry(
            ctx=ctx, runtime=runtime, entry=reserved, trace_id=trace_id
        )
        return error_route_result(
            HTTPStatus.NOT_FOUND,
            code="trace_not_found",
            message=f"Trace not found: {trace_id}",
            details={"trace_id": trace_id},
            retryable=False,
        )
    try:
        handle.result(timeout_s=float(runtime.config.gateway.api_turn_timeout_seconds))
    except (RuntimeError, TimeoutError) as exc:
        _requeue_reserved_entry(
            ctx=ctx, runtime=runtime, entry=reserved, trace_id=trace_id
        )
        return error_route_result(
            HTTPStatus.GATEWAY_TIMEOUT,
            code="QUEUE_CANCEL_SETTLEMENT_TIMEOUT",
            message=str(exc),
            details={"trace_id": trace_id},
            retryable=True,
            retry_after_ms=1000,
        )
    return None


def _dispatch_reserved_entry(
    *,
    ctx: APIRouteContext,
    runtime: APIRuntime,
    session: Any,
    cancelled_trace_id: str,
    reserved: TurnInputQueueEntry,
) -> tuple[str, TurnInputQueueEntry] | RouteResult:
    next_trace_id = uuid4().hex
    running = _turn_input_queue(runtime).mark_running(
        queue_id=reserved.queue_id,
        trace_id=next_trace_id,
    )
    _append_turn_input_event(
        ctx=ctx,
        runtime=runtime,
        session_id=reserved.session_id,
        event_type=QUEUE_EVENT_RUNNING,
        entry=running,
        payload={"cancelled_trace_id": cancelled_trace_id},
    )
    try:
        runtime.submit_turn(
            payload={
                "trace_id": next_trace_id,
                "input_text": reserved.text,
                "agent_id": reserved.agent_id,
                "session_id": reserved.session_id,
                "channel": session.channel,
                "user": session.target,
            }
        )
    except (RuntimeError, ValueError) as exc:
        _requeue_reserved_entry(
            ctx=ctx,
            runtime=runtime,
            entry=reserved,
            trace_id=cancelled_trace_id,
        )
        return error_route_result(
            HTTPStatus.CONFLICT,
            code="QUEUE_DISPATCH_FAILED",
            message=str(exc),
            details={"queue_id": reserved.queue_id},
            retryable=False,
        )
    return next_trace_id, running


def cancel_and_run_next(
    ctx: APIRouteContext,
    *,
    path: str,
    trace_id: str,
    body: dict[str, Any] | None,
) -> RouteResult:
    if body is None:
        return json_body_required_route_result(path=path)
    try:
        manager, active_runtime, own_runtime = resolve_runtime_manager(
            config_path=ctx.config_path,
            runtime=ctx.runtime,
        )
    except Exception as exc:  # noqa: BLE001
        return runtime_unavailable_route_result(path=path, exc=exc)
    session_id = str(body.get("session_id", "")).strip()
    agent_id = str(body.get("agent_id", "")).strip()
    manager_api = cast(Any, manager)
    try:
        scope = _resolve_active_queue_scope(
            manager=manager_api,
            runtime=active_runtime,
            trace_id=trace_id,
            session_id=session_id,
            agent_id=agent_id,
        )
        if isinstance(scope, RouteResult):
            return scope
        current_handle, session = scope
        queue = _turn_input_queue(active_runtime)
        reserved = queue.reserve_next(
            session_id=session_id,
            agent_id=agent_id,
            expected_queue_id=str(body.get("expected_queue_id", "")).strip() or None,
        )
        if reserved is None:
            return error_route_result(
                HTTPStatus.CONFLICT,
                code="QUEUE_CONFLICT",
                message="No queued entry is available to reserve.",
                details={"session_id": session_id, "agent_id": agent_id},
                retryable=False,
            )
        settlement_error = _cancel_and_settle_turn(
            ctx=ctx,
            runtime=active_runtime,
            manager=manager_api,
            handle=current_handle,
            trace_id=trace_id,
            reserved=reserved,
        )
        if settlement_error is not None:
            return settlement_error
        dispatched = _dispatch_reserved_entry(
            ctx=ctx,
            runtime=active_runtime,
            session=session,
            cancelled_trace_id=trace_id,
            reserved=reserved,
        )
        if isinstance(dispatched, RouteResult):
            return dispatched
        next_trace_id, running = dispatched
        return RouteResult(
            status=HTTPStatus.ACCEPTED,
            payload={
                "ok": True,
                "trace_id": trace_id,
                "cancelled": True,
                "next_trace_id": next_trace_id,
                "entry": _entry_payload(running),
            },
            session_id=session_id,
        )
    except TurnInputQueueError as exc:
        return _queue_error_result(exc)
    finally:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)


def _invalid_request(*, path: str, exc: ValueError) -> RouteResult:
    return error_route_result(
        HTTPStatus.BAD_REQUEST,
        code="invalid_request",
        message=str(exc),
        details={"path": path},
        retryable=False,
    )


__all__ = [
    "cancel_and_run_next",
    "drop_turn_input",
    "enqueue_turn_input",
    "list_turn_inputs",
    "move_turn_input",
    "redirect_turn_input",
]
