"""Discord pairing token extraction and state-backed one-time codes."""

from __future__ import annotations

from dataclasses import dataclass

from openminion.modules.controlplane.channels.discord.constants import CHANNEL_ID
from openminion.modules.controlplane.channels.discord.state import DiscordStateStore
from openminion.modules.controlplane.contracts.models import InboundMessage


@dataclass(frozen=True)
class DiscordPairingAttempt:
    code: str
    user_id: str
    chat_id: str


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


def pairing_attempt(inbound: InboundMessage) -> DiscordPairingAttempt | None:
    code = extract_pair_code(inbound.text)
    user_id = str(inbound.user_id or "").strip()
    chat_id = str(inbound.chat_id or "").strip()
    if not code or not user_id or not chat_id:
        return None
    return DiscordPairingAttempt(code=code, user_id=user_id, chat_id=chat_id)


class DiscordPairingService:
    def __init__(
        self,
        *,
        state: DiscordStateStore,
        token_ttl_seconds: int = 600,
        allow_in_groups: bool = False,
    ) -> None:
        self._state = state
        self._ttl = token_ttl_seconds
        self._allow_in_groups = allow_in_groups

    def issue(self, code: str) -> str:
        self._state.issue_pair_code(code, ttl_seconds=self._ttl)
        return code

    def is_paired(self, user_key: str) -> bool:
        return bool(self._state.is_paired(user_key))

    def handle_attempt(self, inbound: InboundMessage) -> str | None:
        attempt = pairing_attempt(inbound)
        if attempt is None:
            return None
        if ":guild:" in inbound.chat_key and not self._allow_in_groups:
            return "Pairing is only allowed in direct messages."
        if not bool(self._state.consume_pair_code(attempt.code)):
            return "Pairing failed or expired. Generate a new token."
        self._state.mark_paired(f"discord:{attempt.user_id}")
        return "Paired."

    @property
    def channel_id(self) -> str:
        channel_id: str = CHANNEL_ID
        return channel_id
