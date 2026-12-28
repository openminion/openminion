"""Discord channel constants."""

from __future__ import annotations

CHANNEL_ID = "discord"
MAX_MESSAGE_CHARS = 2000
DEFAULT_TOKEN_TTL_SECONDS = 600
DEFAULT_STATE_DB_NAME = "discord_state.db"
MISSING_CONTENT_INTENT_MESSAGE = (
    "Discord Message Content Intent is not enabled for this bot. Enable it in "
    "the Discord Developer Portal (Bot > Privileged Gateway Intents) and restart "
    "the adapter; without it message text is empty and the bot cannot work."
)
