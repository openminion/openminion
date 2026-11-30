"""Shared turn-submission helpers for API sync and streaming flows."""

import logging
import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from openminion.api.config import close_api_runtime_if_owned, resolve_api_runtime
from openminion.api.queries.sessions import record_approval_event
from openminion.api.runtime import APIRuntime
from openminion.services.runtime.daemon import turn_chunk_to_dict, turn_response_to_dict

_LOGGER = logging.getLogger(__name__)


@dataclass
class TurnSubmission:
    active_runtime: APIRuntime
    own_runtime: bool
    request: Any
    handle: Any
    timeout_s: float

    @property
    def session_id(self) -> str | None:
        return getattr(self.request, "session_id", None)

    @property
    def run_id(self) -> str:
        trace_id = getattr(self.request, "trace_id", None)
        return str(trace_id or getattr(self.handle, "trace_id", "")).strip()


def open_turn_submission(
    *,
    config_path: str | None,
    runtime: APIRuntime | None,
    body: dict[str, Any],
) -> TurnSubmission:
    active_runtime, own_runtime = resolve_api_runtime(
        config_path=config_path,
        runtime=runtime,
    )
    try:
        runtime_handle = active_runtime.submit_turn(payload=body)
        return TurnSubmission(
            active_runtime=active_runtime,
            own_runtime=own_runtime,
            request=runtime_handle.request,
            handle=runtime_handle,
            timeout_s=runtime_handle.timeout_s,
        )
    except Exception:
        close_api_runtime_if_owned(active_runtime, own_runtime=own_runtime)
        raise


def collect_sync_turn_payload(
    submission: TurnSubmission,
    *,
    include_chunks: bool,
    chunk_timeout_s: float = 0.1,
) -> dict[str, Any]:
    turn_response = submission.handle.result(timeout_s=submission.timeout_s)
    payload: dict[str, Any] = {
        "trace_id": submission.run_id,
        "turn": {
            "trace_id": submission.run_id,
            **turn_response_to_dict(turn_response),
        },
    }
    if include_chunks:
        chunks: list[dict[str, Any]] = []
        for item in submission.handle.stream(timeout_s=chunk_timeout_s):
            persist_approval_chunk(
                config_path=None,
                runtime=submission.active_runtime,
                session_id=submission.session_id or "",
                agent_id=str(
                    getattr(submission.request, "agent_id", "")
                    or getattr(submission.handle, "agent_id", "")
                    or ""
                ),
                trace_id=submission.run_id,
                chunk=item,
            )
            chunks.append(turn_chunk_to_dict(item))
        payload["chunks"] = chunks
    return payload


def persist_approval_chunk(
    *,
    config_path: str | None,
    runtime: APIRuntime,
    session_id: str,
    agent_id: str,
    trace_id: str,
    chunk: Any,
) -> None:
    """Persist an approval chunk as a bounded, idempotent session event."""
    data = getattr(chunk, "data", None)
    if getattr(chunk, "kind", "") != "approval" or not isinstance(data, Mapping):
        return
    phase = str(data.get("phase", "") or "").strip().lower()
    if phase not in {"requested", "resolved"}:
        return
    normalized_session_id = str(session_id or data.get("session_id") or "").strip()
    if not normalized_session_id:
        return
    event_payload = dict(data)
    event_payload["session_id"] = normalized_session_id
    event_payload["trace_id"] = trace_id or str(data.get("trace_id", "") or "").strip()
    event_payload["agent_id"] = str(agent_id or data.get("agent_id", "") or "")
    try:
        record_approval_event(
            config_path,
            session_id=normalized_session_id,
            phase=phase,
            payload=event_payload,
            live=True if phase == "resolved" else None,
            runtime=runtime,
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        _LOGGER.warning("approval session event persistence failed: %s", exc)


def close_submission(submission: TurnSubmission) -> None:
    close_api_runtime_if_owned(
        submission.active_runtime,
        own_runtime=submission.own_runtime,
    )
