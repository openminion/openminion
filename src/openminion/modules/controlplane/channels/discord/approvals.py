"""Discord approval buttons and reaction fallback state."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

APPROVAL_ALLOW = "allow"
APPROVAL_DENY = "deny"
APPROVAL_EXPIRED = "expired"


@dataclass
class _ApprovalRecord:
    approval_id: str
    channel_id: str
    message_id: str
    owner_user_id: str
    expires_at: float
    allowed_user_ids: frozenset[str]


class ApprovalRegistry:
    def __init__(self, *, timeout_seconds: int = 300) -> None:
        self._timeout = timeout_seconds
        self._records: dict[str, _ApprovalRecord] = {}

    def create(
        self,
        *,
        approval_id: str,
        channel_id: str,
        message_id: str,
        owner_user_id: str,
        allowed_user_ids: set[str] | None = None,
    ) -> list[dict[str, str]]:
        self._records[approval_id] = _ApprovalRecord(
            approval_id=approval_id,
            channel_id=channel_id,
            message_id=message_id,
            owner_user_id=owner_user_id,
            expires_at=monotonic() + self._timeout,
            allowed_user_ids=frozenset(allowed_user_ids or {owner_user_id}),
        )
        return [
            {"text": "Allow", "custom_id": f"approval:{approval_id}:allow"},
            {"text": "Deny", "custom_id": f"approval:{approval_id}:deny"},
        ]

    def resolve(self, custom_id: str, *, user_id: str) -> str:
        parts = str(custom_id or "").split(":")
        if len(parts) != 3 or parts[0] != "approval":
            return "invalid"
        approval_id, decision = parts[1], parts[2]
        record = self._records.get(approval_id)
        if record is None:
            return "unknown"
        if user_id not in record.allowed_user_ids:
            return "unauthorized"
        if monotonic() > record.expires_at:
            return APPROVAL_EXPIRED
        if decision not in {APPROVAL_ALLOW, APPROVAL_DENY}:
            return "invalid"
        del self._records[approval_id]
        return decision

    def reaction_decision(self, emoji: str) -> str | None:
        if emoji in {"✅", "✔️", "👍"}:
            return APPROVAL_ALLOW
        if emoji in {"❌", "✖️", "👎"}:
            return APPROVAL_DENY
        return None
