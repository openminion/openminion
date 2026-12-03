"""Synchronous compatibility entrypoint for running coroutines."""

import asyncio
import concurrent.futures
from collections.abc import Awaitable, Coroutine
from contextvars import ContextVar, copy_context
from threading import Event
from time import monotonic
from typing import Any, Self, TypeVar

_T = TypeVar("_T")


class TurnIdentityMixin:
    """Carries the gateway-resolved identity of the admitted turn.

    ``session_id`` and ``thread_id`` are the identity the gateway routing
    owner resolved for this admission, or ``None`` when the error was raised
    before routing. Session history is never consulted for them.
    """

    def __init__(
        self,
        message: str = "",
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        # The mixin only ever sits on Exception subclasses; object.__init__
        # is what the type checker sees here.
        super().__init__(message)  # type: ignore[call-arg]
        self.session_id = session_id
        self.thread_id = thread_id

    @classmethod
    def for_timeout(cls, exc: BaseException, timeout_seconds: float) -> Self:
        """Build a timeout error carrying the identity recorded on ``exc``."""
        return cls(
            f"Turn execution timed out after {timeout_seconds:.2f} seconds.",
            session_id=getattr(exc, "session_id", None),
            thread_id=getattr(exc, "thread_id", None),
        )


class TurnCancelledError(TurnIdentityMixin, RuntimeError):
    """A turn was cancelled through its cancel_event."""


class TurnDeadlineError(TurnIdentityMixin, TimeoutError):
    """A turn exceeded its deadline inside ``await_with_cancel``."""


_turn_cancellations: ContextVar[tuple[Event, ...]] = ContextVar(
    "turn_cancellations", default=()
)

_turn_deadline: ContextVar[float | None] = ContextVar("turn_deadline", default=None)

_turn_identity: ContextVar[dict[str, str | None] | None] = ContextVar(
    "turn_identity", default=None
)


def bind_turn_identity(session: object, thread_id: str) -> str:
    """Publish the gateway-resolved session and thread of the turn being admitted."""
    identity = _turn_identity.get()
    if identity is not None:
        identity.update(session_id=getattr(session, "id", None), thread_id=thread_id)
    return thread_id


def remaining_turn_timeout(timeout_s: float) -> float:
    """Limit blocking provider I/O to the inherited turn deadline."""
    raise_if_cancelled()
    deadline = _turn_deadline.get()
    if deadline is None:
        return timeout_s
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise asyncio.CancelledError("Turn deadline elapsed.")
    return min(timeout_s, remaining)


def is_turn_deadline_elapsed() -> bool:
    deadline = _turn_deadline.get()
    return deadline is not None and monotonic() >= deadline


def raise_if_cancelled() -> None:
    """Stop work inherited from a cancelled turn, including nested SDK calls."""
    if (
        any(event.is_set() for event in _turn_cancellations.get())
        or is_turn_deadline_elapsed()
    ):
        raise asyncio.CancelledError("Turn cancelled.")


async def _await_cancellable(
    awaitable: Awaitable[_T], cancel_event: Any | None = None
) -> _T:
    task = asyncio.ensure_future(awaitable)
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                identity = _turn_identity.get() or {}
                raise TurnCancelledError(
                    "Turn cancelled.",
                    session_id=identity.get("session_id"),
                    thread_id=identity.get("thread_id"),
                )
            raise_if_cancelled()
            if task.done():
                return task.result()
            await asyncio.wait({task}, timeout=0.05)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def await_with_cancel(
    awaitable: Awaitable[_T], *, timeout_s: float, cancel_event: Any | None = None
) -> _T:
    """Bound a turn and propagate its cancellation into synchronous workers."""
    stopped = Event()
    deadline = monotonic() + timeout_s
    parent_deadline = _turn_deadline.get()
    deadline_token = _turn_deadline.set(
        min(deadline, parent_deadline) if parent_deadline is not None else deadline
    )
    events = (stopped,) if cancel_event is None else (stopped, cancel_event)
    token = _turn_cancellations.set((*_turn_cancellations.get(), *events))
    identity_token = _turn_identity.set({})
    try:
        async with asyncio.timeout(timeout_s):
            return await _await_cancellable(awaitable, cancel_event)
    except TimeoutError as exc:
        if isinstance(exc, TurnDeadlineError):
            raise
        identity = _turn_identity.get() or {}
        raise TurnDeadlineError(
            str(exc) or "Turn deadline elapsed.",
            session_id=identity.get("session_id"),
            thread_id=identity.get("thread_id"),
        ) from exc
    except asyncio.CancelledError:
        if monotonic() >= deadline:
            identity = _turn_identity.get() or {}
            raise TurnDeadlineError(
                "Turn deadline elapsed.",
                session_id=identity.get("session_id"),
                thread_id=identity.get("thread_id"),
            ) from None
        raise
    finally:
        stopped.set()
        _turn_cancellations.reset(token)
        _turn_identity.reset(identity_token)
        _turn_deadline.reset(deadline_token)


def run_async_compat(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run a coroutine from either a synchronous or already-async caller."""
    if _turn_cancellations.get():
        coro = _await_cancellable(coro)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    def run_in_new_loop() -> _T:
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        try:
            return new_loop.run_until_complete(coro)
        finally:
            new_loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(copy_context().run, run_in_new_loop).result()


__all__ = [
    "TurnCancelledError",
    "TurnDeadlineError",
    "TurnIdentityMixin",
    "await_with_cancel",
    "is_turn_deadline_elapsed",
    "raise_if_cancelled",
    "bind_turn_identity",
    "remaining_turn_timeout",
    "run_async_compat",
]
