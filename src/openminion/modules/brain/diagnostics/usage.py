"""Bind LLM response facts to the active runner step's durable event stream."""

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

from openminion.modules.brain.interfaces import SessionAPI
from openminion.modules.llm.schemas import LLMResponse
from openminion.modules.llm.client_call import (
    response_cost_payload,
    turn_receipts,
    usage_recorder,
    usage_payload_from_response_usage,
)


@contextmanager
def llm_usage_scope(
    session_api: SessionAPI, session_id: str, trace_id: str, run_id: str
) -> Iterator[None]:
    def record(purpose: str, response: LLMResponse, call_id: str, ok: bool) -> None:
        session_api.emit_canonical_event(
            session_id,
            "llm.call.completed" if ok else "llm.call.failed",
            {
                "llm_call_id": call_id or str(uuid4()),
                "purpose": purpose,
                "run_id": run_id,
                "provider": response.provider,
                "model": response.model,
                "usage": usage_payload_from_response_usage(response.usage),
                **response_cost_payload(response),
            },
            trace_id=trace_id,
        )

    with turn_receipts():
        token = usage_recorder.set(record)
        try:
            yield
        finally:
            usage_recorder.reset(token)


def record_llm_response(
    *, purpose: str, response: LLMResponse, call_id: str = ""
) -> None:
    record = usage_recorder.get()
    # Entry owns its completion event, including manifest and routing metrics.
    if record is not None and purpose != "entry":
        record(purpose, response, call_id, response.ok)
