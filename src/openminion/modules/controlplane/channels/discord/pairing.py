"""Discord pairing through the shared controlplane pairing owner."""

from __future__ import annotations

from typing import Any

from openminion.modules.controlplane.channels.discord.constants import CHANNEL_ID
from openminion.modules.controlplane.constants import PRINCIPAL_BINDING_STATUS_ACTIVE
from openminion.modules.controlplane.contracts.models import InboundMessage
from openminion.modules.controlplane.pairing.adapter import PairingAttempt


class DiscordPairingAdapter:
    @property
    def channel_id(self) -> str:
        channel_id: str = CHANNEL_ID
        return channel_id

    @property
    def account_namespace(self) -> str:
        return "discord"

    def extract_pairing_attempt(
        self,
        inbound: InboundMessage,
        *,
        channel_context: dict[str, object] | None = None,
    ) -> PairingAttempt | None:
        del channel_context
        token = extract_pair_code(inbound.text)
        if token is None:
            return None
        user_id = str(inbound.user_id or "").strip()
        channel_id = str(inbound.chat_id or "").strip()
        if not user_id or not channel_id:
            return None
        metadata = dict(inbound.metadata or inbound.meta or {})
        guild_id = str(metadata.get("guild_id") or "").strip()
        session_chat_key = (
            f"discord:{guild_id}:{channel_id}" if guild_id else f"discord:{channel_id}"
        )
        return PairingAttempt(
            channel=CHANNEL_ID,
            token=token,
            account_id=f"discord:{user_id}",
            chat_key=session_chat_key,
            chat_type="private" if not guild_id else "channel",
            extra={
                "guild_id": guild_id,
                "channel_id": channel_id,
                "subject_id": channel_id,
                "user_id": user_id,
                "session_user_key": f"discord:{user_id}",
                "session_chat_key": session_chat_key,
            },
        )

    def format_pairing_hint(self, token: str, *, ttl_seconds: int) -> str:
        minutes = max(1, int(ttl_seconds) // 60)
        return f"Send /openminion pair {token} within {minutes} minutes."

    def format_success_reply(self) -> str:
        return "Paired."

    def format_failure_reply(self, reason: str) -> str:
        return "Pairing failed or expired. Generate a new token."


class ControlPlaneDiscordPairing:
    """Pairing boundary backed by the existing controlplane pairing store."""

    def __init__(self, *, service: Any, store: Any) -> None:
        self._service = service
        self._store = store

    def is_paired(self, *, user_id: str, channel_id: str) -> bool:
        del user_id
        resolve_principal = getattr(self._store, "resolve_principal", None)
        get_channel_subject = getattr(self._store, "get_channel_subject", None)
        if not callable(resolve_principal) or not callable(get_channel_subject):
            return False
        principal_id = resolve_principal(channel=CHANNEL_ID, subject_id=str(channel_id))
        if not principal_id:
            return False
        binding = get_channel_subject(channel=CHANNEL_ID, subject_id=str(channel_id))
        if not isinstance(binding, dict):
            return False
        status = (
            str(binding.get("status") or PRINCIPAL_BINDING_STATUS_ACTIVE)
            .strip()
            .lower()
        )
        active_status: str = PRINCIPAL_BINDING_STATUS_ACTIVE
        return status == active_status

    def handle_attempt(self, inbound: InboundMessage) -> str | None:
        result = self._service.handle_pairing_attempt(inbound)
        if not bool(getattr(result, "handled", False)):
            return None
        return str(getattr(result, "reply_text", "") or "")


def extract_pair_code(text: str) -> str | None:
    parts = str(text or "").strip().split()
    if len(parts) == 2 and parts[0].lower() in {"/pair", "pair"}:
        return parts[1]
    if (
        len(parts) == 3
        and parts[0].lower() == "/openminion"
        and parts[1].lower() == "pair"
    ):
        return parts[2]
    return None
