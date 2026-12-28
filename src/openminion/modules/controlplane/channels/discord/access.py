"""Discord guild/channel/mention access policy."""

from __future__ import annotations

from dataclasses import dataclass

from openminion.modules.controlplane.channels.discord.config import (
    DiscordChannelConfig,
)
from openminion.modules.controlplane.channels.discord.models import (
    DiscordInboundEnvelope,
)


@dataclass(frozen=True)
class DiscordAccessDecision:
    allowed: bool
    reason: str = ""


class DiscordAccessPolicy:
    def __init__(self, config: DiscordChannelConfig) -> None:
        self._config = config

    def evaluate(self, envelope: DiscordInboundEnvelope) -> DiscordAccessDecision:
        if envelope.guild_id is None:
            if not self._config.dm_pairing_enabled:
                return DiscordAccessDecision(False, "dm_pairing_disabled")
            return DiscordAccessDecision(True)
        if not self._config.guild_ids:
            return DiscordAccessDecision(False, "guild_allowlist_missing")
        if envelope.guild_id not in self._config.guild_ids:
            return DiscordAccessDecision(False, "guild_not_allowed")
        if (
            self._config.channel_ids
            and envelope.channel_id not in self._config.channel_ids
        ):
            return DiscordAccessDecision(False, "channel_not_allowed")
        if self._config.mention_only and not envelope.mentioned_bot:
            return DiscordAccessDecision(False, "mention_required")
        return DiscordAccessDecision(True)

    def evaluate_slash(
        self, *, guild_id: str, channel_id: str
    ) -> DiscordAccessDecision:
        if guild_id:
            if not self._config.guild_ids:
                return DiscordAccessDecision(False, "guild_allowlist_missing")
            if guild_id not in self._config.guild_ids:
                return DiscordAccessDecision(False, "guild_not_allowed")
        if self._config.channel_ids and channel_id not in self._config.channel_ids:
            return DiscordAccessDecision(False, "channel_not_allowed")
        if not guild_id and not self._config.dm_pairing_enabled:
            return DiscordAccessDecision(False, "dm_pairing_disabled")
        return DiscordAccessDecision(True)
