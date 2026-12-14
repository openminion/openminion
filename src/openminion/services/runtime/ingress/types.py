"""Typed request/result contracts for runtime ingress."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast
from collections.abc import Iterator, Mapping

from openminion.base.config import RunProfileOverrides
from openminion.modules.runtime.contracts import TurnChunk, TurnResponse
from openminion.modules.runtime.sync import TurnIdentityMixin
from openminion.services.runtime.manager import TurnRequest
from openminion.services.runtime.manager import TurnHandle as ManagerTurnHandle
from openminion.modules.telemetry.usage import RunStats


class TurnRequestError(RuntimeError):
    """Raised when a turn request is invalid."""


# The ratchet config follows no imports, so the mixin base resolves to Any.
class TurnTimeoutError(TurnIdentityMixin, RuntimeError):  # type: ignore[misc]
    """Raised when a turn exceeds its deadline, carrying the admitted identity."""


@dataclass(frozen=True)
class RuntimeTurnRequest:
    agent_id: str
    profile_agent_id: str
    message: str
    channel: str
    target: str
    timeout_seconds: float
    session_id: str | None = None
    request_id: str | None = None
    idempotency_key: str | None = None
    inbound_metadata: Mapping[str, str] | None = None
    deliver: bool = True
    forced_tools: tuple[str, ...] = ()
    capability_category: str | None = None
    run_profile_overrides: RunProfileOverrides = field(
        default_factory=RunProfileOverrides
    )
    trusted_subagent_context: Any | None = None
    explicit_agent: bool = False
    trusted_task_context: Mapping[str, str] | None = None
    trusted_security_scan_context: Mapping[str, str] | None = None
    image_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuntimeTurnResult:
    id: str
    channel: str
    target: str
    body: str
    metadata: Mapping[str, Any]
    agent_id: str
    stats: RunStats | None = None

    def as_payload(self) -> dict[str, Any]:
        metadata = dict(self.metadata)
        payload: dict[str, Any] = {
            "id": self.id,
            "channel": self.channel,
            "target": self.target,
            "body": self.body,
            "metadata": metadata,
            "session_id": metadata.get("session_id", ""),
            "agent_id": self.agent_id,
        }
        if self.stats is not None and self.stats.has_any_data:
            payload["stats"] = self.stats.as_payload()
        run_id = str(metadata.get("run_id", "")).strip()
        if run_id:
            payload["run_id"] = run_id
        run_state = str(metadata.get("run_state", "")).strip()
        if run_state:
            payload["run_state"] = run_state
        return payload


@dataclass(frozen=True)
class RuntimeTurnHandle:
    request: TurnRequest
    handle: ManagerTurnHandle
    timeout_s: float

    @property
    def trace_id(self) -> str:
        return str(self.handle.trace_id)

    def result(self, timeout_s: float | None = None) -> TurnResponse:
        effective_timeout = self.timeout_s if timeout_s is None else timeout_s
        return self.handle.result(timeout_s=effective_timeout)

    def stream(self, timeout_s: float | None = None) -> Iterator[TurnChunk]:
        return cast(Iterator[TurnChunk], self.handle.stream(timeout_s=timeout_s))

    def cancel(self) -> bool:
        return bool(self.handle.cancel())

    def resolve_approval(self, *, approval_id: str, decision: str) -> bool:
        """Apply allow_once or deny; invalid decisions raise ValueError.

        False means the approval ID is stale or unknown.
        """
        return bool(
            self.handle.resolve_approval(
                approval_id=approval_id,
                decision=decision,
            )
        )


@dataclass(frozen=True)
class TurnContext:
    message: str
    forced_tools: tuple[str, ...]
    inbound_metadata: Mapping[str, str] | None
    image_refs: tuple[str, ...] = ()


def freeze_metadata(metadata: dict[str, str] | None) -> Mapping[str, str] | None:
    return MappingProxyType(dict(metadata)) if metadata is not None else None
