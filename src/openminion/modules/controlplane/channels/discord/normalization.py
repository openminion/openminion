"""Discord gateway events -> controlplane inbound contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from openminion.modules.controlplane.channels.discord.constants import CHANNEL_ID
from openminion.modules.controlplane.channels.discord.models import (
    DiscordAttachment,
    DiscordEvent,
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


def _attachments(raw: list[Any]) -> tuple[DiscordAttachment, ...]:
    result: list[DiscordAttachment] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        attachment_id = str(item.get("id") or "").strip()
        filename = str(item.get("filename") or "").strip()
        if not attachment_id or not filename:
            continue
        result.append(
            DiscordAttachment(
                attachment_id=attachment_id,
                filename=filename,
                content_type=str(item.get("content_type") or "").strip(),
                size=int(item.get("size") or 0),
                url=str(item.get("url") or "").strip(),
            )
        )
    return tuple(result)


def _thread_id(message: dict[str, Any]) -> str | None:
    thread = message.get("thread")
    if isinstance(thread, dict) and thread.get("id"):
        return str(thread["id"])
    return str(message.get("thread_id") or "").strip() or None


def normalize_message(
    event: dict[str, Any],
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
    attachments = _attachments(list(event.get("attachments") or []))
    mentioned = bool(
        bot_user_id and (f"<@{bot_user_id}>" in text or f"<@!{bot_user_id}>" in text)
    )
    if bot_user_id:
        text = (
            text.replace(f"<@{bot_user_id}>", "")
            .replace(f"<@!{bot_user_id}>", "")
            .strip()
        )
    if not text.strip() and not attachments:
        return None
    referenced = event.get("referenced_message")
    referenced_id = (
        str(referenced.get("id") or "").strip()
        if isinstance(referenced, dict)
        else None
    )
    return DiscordInboundEnvelope(
        gateway_event="MESSAGE_CREATE",
        message_id=message_id,
        channel_id=channel_id,
        user_id=author_id,
        text=text.strip(),
        guild_id=guild_id,
        thread_id=_thread_id(event),
        referenced_message_id=referenced_id,
        attachments=attachments,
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
        "attachments": [
            {
                "id": item.attachment_id,
                "filename": item.filename,
                "content_type": item.content_type,
                "size": item.size,
            }
            for item in envelope.attachments
        ],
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


def emotion_event(event: dict[str, Any]) -> DiscordEvent | None:
    user_id = str(event.get("user_id") or "").strip()
    message_id = str(event.get("message_id") or "").strip()
    channel_id = str(event.get("channel_id") or "").strip()
    if not user_id or not message_id or not channel_id:
        return None
    emoji = event.get("emoji") if isinstance(event.get("emoji"), dict) else {}
    return DiscordEvent(
        kind="reaction",
        message_id=message_id,
        channel_id=channel_id,
        user_id=user_id,
        guild_id=str(event.get("guild_id") or "").strip(),
        emoji=str((emoji or {}).get("name") or ""),
        raw=dict(event),
    )


def interaction_event(event: dict[str, Any]) -> DiscordEvent | None:
    interaction_type = int(event.get("type") or 0)
    if interaction_type not in {2, 3}:
        return None
    data = event.get("data")
    if not isinstance(data, dict):
        return None
    member = event.get("member")
    user = event.get("user")
    actor = member.get("user") if isinstance(member, dict) else user
    actor_id = str((actor or {}).get("id") or "").strip()
    if not actor_id:
        return None
    if interaction_type == 2:
        options = data.get("options") if isinstance(data.get("options"), list) else []
        text = str(data.get("name") or "")
        if options:
            text += " " + " ".join(str(option.get("value") or "") for option in options)
        return DiscordEvent(
            kind="slash",
            user_id=actor_id,
            guild_id=str(event.get("guild_id") or "").strip(),
            text=text,
            raw=dict(event),
        )
    return DiscordEvent(
        kind="button",
        user_id=actor_id,
        channel_id=str(event.get("channel_id") or "").strip(),
        custom_id=str(data.get("custom_id") or ""),
        raw=dict(event),
    )
