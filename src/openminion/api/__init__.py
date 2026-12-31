"""Public API re-exports for ``openminion.api``."""

from typing import Any

from openminion.api.agent import (
    Agent,
    AgentOutputValidationError,
    AgentRunResult,
    ToolExecutionRecord,
)
from openminion.api.handoff import Handoff, subagent
from openminion.api.runtime import APIRuntime
from openminion.api.turns import TurnTimeoutError
from openminion.modules.llm import ProviderError
from openminion.modules.runtime.contracts import (
    ToolCallSummary,
    TurnChunk,
    TurnError,
    TurnResponse,
    TurnTelemetry,
)
from openminion.services.runtime.ingress.types import RuntimeTurnHandle


def __getattr__(name: str) -> Any:
    if name == "dispatch_request":
        from openminion.api.server import dispatch_request

        return dispatch_request
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "APIRuntime",
    "Agent",
    "AgentOutputValidationError",
    "AgentRunResult",
    "ToolExecutionRecord",
    "Handoff",
    "ProviderError",
    "RuntimeTurnHandle",
    "ToolCallSummary",
    "TurnChunk",
    "TurnError",
    "TurnResponse",
    "TurnTelemetry",
    "TurnTimeoutError",
    "dispatch_request",
    "subagent",
]
