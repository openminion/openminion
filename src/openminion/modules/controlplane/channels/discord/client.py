"""Discord client protocol used by the sync runner and tests."""

from __future__ import annotations

from typing import Any, Protocol


class DiscordClientAPI(Protocol):
    message_content_intent: bool
    bot_user_id: str | None
    guild_count: int
    latency_ms: float | None

    def connect(self) -> None: ...

    def recv(self, timeout: float = 1.0) -> dict[str, Any] | None: ...

    def send_message(
        self,
        channel_id: str,
        text: str,
        *,
        reply_to: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        components: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


class MissingDiscordDependencyError(RuntimeError):
    """Raised when discord.py is not installed."""


class DiscordContentIntentMissingError(RuntimeError):
    """Raised when the bot cannot read message content."""


class DiscordStartupError(RuntimeError):
    """Raised when the Discord gateway never becomes ready."""
