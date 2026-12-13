"""Discord channel constants."""

from __future__ import annotations

CHANNEL_ID = "discord"
MAX_MESSAGE_CHARS = 2000
MAX_EMBEDS = 10
MAX_BUTTONS_PER_ROW = 5
DEFAULT_TOKEN_TTL_SECONDS = 600
DEFAULT_STATE_DB_NAME = "discord_state.db"
DEFAULT_MAX_ATTACHMENT_BYTES = 16 * 1024 * 1024
DEFAULT_ALLOWED_MIME = (
    "image/png",
    "image/jpeg",
    "application/pdf",
    "text/plain",
)
REQUIRED_INTENTS = (
    "guilds",
    "guild_messages",
    "dm_messages",
    "message_content",
    "reactions",
)
MISSING_CONTENT_INTENT_MESSAGE = (
    "Discord Message Content Intent is not enabled for this bot. Enable it in "
    "the Discord Developer Portal (Bot > Privileged Gateway Intents) and restart "
    "the adapter; without it message text is empty and the bot cannot work."
)
NOT_IMPORTED = "not imported"
PAIRING_COMMAND = "openminion"
