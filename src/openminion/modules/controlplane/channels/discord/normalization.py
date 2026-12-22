"""Discord Gateway message events -> controlplane inbound contracts."""

from __future__ import annotations

from datetime import UTC, datetime

from openminion.modules.controlplane.channels.discord.constants import CHANNEL_ID
from openminion.modules.controlplane.channels.discord.models import (
    DiscordInboundEnvelope,
)
from openminion.modules.controlplane.contracts.inbound import (
    canonicalize_inbound_message,
)
from openminion.modules.controlplane.contracts.models import InboundMessage


def user_key(user_id: str) -> str:
    return f"discord:{user_id}"


def chat_key(
    guild_id: str | None, channel_id: str, thread_id: str | None = None
) -> str:
    base = f"discord:{guild_id}:{channel_id}" if guild_id else f"discord:{channel_id}"
    if thread_id:
        return f"{base}:thread:{thread_id}"
    return base


def _thread_id(message: dict[str, object]) -> str | None:
    thread = message.get("thread")
    if isinstance(thread, dict) and thread.get("id"):
        return str(thread["id"])
    return str(message.get("thread_id") or "").strip() or None


def normalize_message(
    event: dict[str, object],
    *,
    bot_user_id: str | None = None,
) -> DiscordInboundEnvelope | None:
    author = event.get("author")
    if not isinstance(author, dict):
        return None
    author_id = str(author.get("id") or "").strip()
    if not author_id or author.get("bot") or author_id == bot_user_id:
        return None
    message_id = str(event.get("id") or "").strip()
    channel_id = str(event.get("channel_id") or "").strip()
    if not message_id or not channel_id:
        return None
    guild_id = str(event.get("guild_id") or "").strip() or None
    text = str(event.get("content") or "")
    mentioned = bool(
        bot_user_id and (f"<@{bot_user_id}>" in text or f"<@!{bot_user_id}>" in text)
    )
    if bot_user_id:
        text = (
            text.replace(f"<@{bot_user_id}>", "")
            .replace(f"<@!{bot_user_id}>", "")
            .strip()
        )
    if not text.strip():
        return None
    referenced = event.get("referenced_message")
    referenced_id = (
        str(referenced.get("id") or "").strip()
        if isinstance(referenced, dict)
        else None
    )
    return DiscordInboundEnvelope(
        message_id=message_id,
        channel_id=channel_id,
        user_id=author_id,
        text=text.strip(),
        guild_id=guild_id,
        thread_id=_thread_id(event),
        referenced_message_id=referenced_id,
        is_dm=guild_id is None,
        mentioned_bot=mentioned,
        raw=dict(event),
    )


def inbound_from_envelope(
    envelope: DiscordInboundEnvelope,
    *,
    paired_user_key: str | None = None,
) -> InboundMessage:
    metadata = {
        "guild_id": envelope.guild_id,
        "channel_id": envelope.channel_id,
        "message_id": envelope.message_id,
        "thread_id": envelope.thread_id,
        "referenced_message_id": envelope.referenced_message_id,
        "is_dm": envelope.is_dm,
    }
    inbound = InboundMessage(
        user_key=paired_user_key or user_key(envelope.user_id),
        chat_key=chat_key(envelope.guild_id, envelope.channel_id, envelope.thread_id),
        text=envelope.text,
        channel=CHANNEL_ID,
        thread_key=envelope.thread_id,
        inbound_id=f"discord:{envelope.message_id}",
        channel_message_id=envelope.message_id,
        chat_id=envelope.channel_id,
        user_id=envelope.user_id,
        thread_id=envelope.thread_id,
        reply_to=envelope.message_id,
        timestamp=datetime.now(UTC),
        metadata=metadata,
        meta=metadata,
    )
    return canonicalize_inbound_message(inbound)
