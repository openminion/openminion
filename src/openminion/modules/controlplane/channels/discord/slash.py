"""Discord application-command interactions to controlplane messages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from openminion.modules.controlplane.channels.discord.constants import CHANNEL_ID
from openminion.modules.controlplane.contracts.inbound import (
    canonicalize_inbound_message,
)
from openminion.modules.controlplane.contracts.models import InboundMessage

_COMMAND_MAP = {
    "help": "/help",
    "status": "/status",
    "new": "/new",
    "stop": "/profile stop",
}


@dataclass(frozen=True)
class DiscordSlashEnvelope:
    interaction_id: str
    interaction_token: str
    user_id: str
    channel_id: str
    guild_id: str
    command: str
    argument: str = ""


def slash_from_event(event: dict[str, Any]) -> DiscordSlashEnvelope | None:
    if int(event.get("type") or 0) != 2:
        return None
    data = event.get("data")
    if not isinstance(data, dict):
        return None
    interaction_id = str(event.get("id") or "").strip()
    interaction_token = str(event.get("token") or "").strip()
    member = event.get("member")
    user = event.get("user")
    actor = member.get("user") if isinstance(member, dict) else user
    actor_id = str((actor or {}).get("id") or "").strip()
    channel_id = str(event.get("channel_id") or "").strip()
    if not interaction_id or not actor_id or not channel_id:
        return None
    options = data.get("options") if isinstance(data.get("options"), list) else []
    root = str(data.get("name") or "").strip().lower()
    if root != "openminion":
        return None
    command = "help"
    argument = ""
    if options:
        first = options[0] if isinstance(options[0], dict) else {}
        command = str(first.get("name") or "help").strip().lower()
        nested = first.get("options") if isinstance(first.get("options"), list) else []
        if nested and isinstance(nested[0], dict):
            argument = str(nested[0].get("value") or "")
    if command not in {"help", "status", "new", "stop", "pair"}:
        return None
    return DiscordSlashEnvelope(
        interaction_id=interaction_id,
        interaction_token=interaction_token,
        user_id=actor_id,
        channel_id=channel_id,
        guild_id=str(event.get("guild_id") or "").strip(),
        command=command,
        argument=argument,
    )


def inbound_from_slash(envelope: DiscordSlashEnvelope) -> InboundMessage:
    text = (
        f"/openminion pair {envelope.argument}"
        if envelope.command == "pair"
        else _COMMAND_MAP[envelope.command]
    )
    metadata = {
        "guild_id": envelope.guild_id or None,
        "channel_id": envelope.channel_id,
        "interaction_id": envelope.interaction_id,
        "event_type": "INTERACTION_CREATE",
        "slash_command": envelope.command,
        "is_dm": not envelope.guild_id,
    }
    inbound = InboundMessage(
        user_key=f"discord:{envelope.user_id}",
        chat_key=(
            f"discord:{envelope.guild_id}:{envelope.channel_id}"
            if envelope.guild_id
            else f"discord:{envelope.channel_id}"
        ),
        text=text,
        channel=CHANNEL_ID,
        inbound_id=f"discord:interaction:{envelope.interaction_id}",
        channel_message_id=f"interaction:{envelope.interaction_id}",
        chat_id=envelope.channel_id,
        user_id=envelope.user_id,
        timestamp=datetime.now(UTC),
        metadata=metadata,
        meta=metadata,
    )
    return canonicalize_inbound_message(inbound)
