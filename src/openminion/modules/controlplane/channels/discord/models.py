"""Typed Discord wire models used by the controlplane adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class DiscordAttachment:
    attachment_id: str
    filename: str
    content_type: str
    size: int
    url: str


@dataclass(frozen=True)
class DiscordInboundEnvelope:
    gateway_event: str
    message_id: str
    channel_id: str
    user_id: str
    text: str
    guild_id: str | None = None
    thread_id: str | None = None
    referenced_message_id: str | None = None
    attachments: tuple[DiscordAttachment, ...] = ()
    is_dm: bool = False
    mentioned_bot: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiscordReplyTarget:
    channel_id: str
    message_id: str | None = None
    thread_id: str | None = None


@dataclass(frozen=True)
class DiscordDeliveryResult:
    ok: bool
    message_id: str | None = None
    chunks_sent: int = 0
    outbox_id: str = ""
    unknown: bool = False
    retry_after: float | None = None


@dataclass(frozen=True)
class DiscordEvent:
    kind: str
    message_id: str = ""
    channel_id: str = ""
    user_id: str = ""
    guild_id: str = ""
    text: str = ""
    custom_id: str = ""
    emoji: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class DiscordApproval:
    approval_id: str
    channel_id: str
    message_id: str
    user_id: str
    timeout_seconds: int = 300


@dataclass(frozen=True)
class DiscordHealth:
    connected: bool
    latency_ms: float | None = None
    reconnects: int = 0
    guild_count: int = 0
    last_event_at: str | None = None
    queue_depth: int = 0
