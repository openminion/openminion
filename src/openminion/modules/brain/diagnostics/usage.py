"""Bind LLM response facts to the active runner step's durable event stream."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from uuid import uuid4

from openminion.modules.brain.interfaces import SessionAPI
from openminion.modules.llm.schemas import LLMResponse
from openminion.modules.llm.client_call import (
    response_cost_payload,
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

    with ExitStack() as pending:
        token = usage_recorder.set((record, pending))
        try:
            yield
        finally:
            usage_recorder.reset(token)


def record_llm_response(*, purpose: str, response: LLMResponse) -> None:
    scope = usage_recorder.get()
    # Entry owns its completion event, including manifest and routing metrics.
    if scope is not None and purpose != "entry":
        record, _ = scope
        record(purpose, response, "", response.ok)
