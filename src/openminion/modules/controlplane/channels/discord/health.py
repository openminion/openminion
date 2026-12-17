"""Discord adapter health payload."""

from __future__ import annotations

from typing import Any

from openminion.modules.controlplane.channels.discord.models import DiscordHealth


def health_payload(
    *, connected: bool, client: Any, state: Any | None = None, queue_depth: int = 0
) -> dict[str, Any]:
    health = DiscordHealth(
        connected=connected,
        latency_ms=getattr(client, "latency_ms", None),
        reconnects=state.reconnect_count() if state is not None else 0,
        guild_count=int(getattr(client, "guild_count", 0) or 0),
        queue_depth=queue_depth,
    )
    return {
        "ok": health.connected,
        "connected": health.connected,
        "latency_ms": health.latency_ms,
        "reconnects": health.reconnects,
        "guild_count": health.guild_count,
        "last_event_at": health.last_event_at,
        "queue_depth": health.queue_depth,
    }
