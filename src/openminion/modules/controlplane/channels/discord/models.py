"""Typed Discord wire models used by the text adapter."""

from __future__ import annotations

from dataclasses import dataclass, field

from openminion.modules.controlplane.contracts.delivery import DeliveryOutcome


@dataclass(frozen=True)
class DiscordInboundEnvelope:
    message_id: str
    channel_id: str
    user_id: str
    text: str
    guild_id: str | None = None
    thread_id: str | None = None
    referenced_message_id: str | None = None
    is_dm: bool = False
    mentioned_bot: bool = False
    raw: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DiscordReplyTarget:
    channel_id: str
    message_id: str | None = None
    thread_id: str | None = None


@dataclass(frozen=True)
class DiscordDeliveryResult(DeliveryOutcome):  # type: ignore[misc]
    message_id: str | None = None
    chunks_sent: int = 0
    outbox_id: str = ""
    retry_after: float | None = None


@dataclass(frozen=True)
class DiscordHealth:
    connected: bool
    latency_ms: float | None = None
    reconnects: int = 0
    guild_count: int = 0
    last_event_at: str | None = None
    queue_depth: int = 0
    unknown_sends: int = 0
