"""Synchronous text-only Discord Gateway runner with an injectable client."""

from __future__ import annotations

import logging
import threading
from typing import Any

from openminion.modules.controlplane.channels.discord.access import DiscordAccessPolicy
from openminion.modules.controlplane.channels.discord.client import (
    DiscordContentIntentMissingError,
)
from openminion.modules.controlplane.channels.discord.config import DiscordChannelConfig
from openminion.modules.controlplane.channels.discord.constants import (
    CHANNEL_ID,
    MISSING_CONTENT_INTENT_MESSAGE,
)
from openminion.modules.controlplane.channels.discord.delivery import (
    DiscordDeliveryService,
)
from openminion.modules.controlplane.channels.discord.health import health_payload
from openminion.modules.controlplane.channels.discord.models import (
    DiscordInboundEnvelope,
)
from openminion.modules.controlplane.channels.discord.normalization import (
    inbound_from_envelope,
    normalize_message,
    user_key,
)
from openminion.modules.controlplane.channels.discord.pairing import (
    DiscordPairingService,
)
from openminion.modules.controlplane.channels.discord.state import DiscordStateStore
from openminion.modules.controlplane.contracts.models import DeliveryContext
from openminion.modules.controlplane.interfaces import CONTROLPLANE_INTERFACE_VERSION


class DiscordRunner:
    contract_version = CONTROLPLANE_INTERFACE_VERSION
    channel_id = CHANNEL_ID

    def __init__(
        self,
        *,
        config: DiscordChannelConfig,
        runtime: Any,
        client: Any,
        state: DiscordStateStore | None = None,
        pairing: DiscordPairingService | None = None,
        delivery: DiscordDeliveryService | None = None,
        audit_logger: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._runtime = runtime
        self._client = client
        self._state = state or DiscordStateStore(config.state_sqlite_path)
        self._pairing = pairing or DiscordPairingService(
            state=self._state,
            token_ttl_seconds=config.pairing.token_ttl_seconds,
            allow_in_groups=config.pairing.allow_in_groups,
        )
        self._delivery = delivery or DiscordDeliveryService(
            client=client, delivery_config=config.delivery, state_store=self._state
        )
        self._audit = audit_logger
        self._log = logger or logging.getLogger(__name__)
        self._connected = False
        self._last_event: str | None = None

    def start(self, stop_event: Any | None = None) -> None:
        if not bool(getattr(self._client, "message_content_intent", False)):
            raise DiscordContentIntentMissingError(MISSING_CONTENT_INTENT_MESSAGE)
        event = stop_event if stop_event is not None else threading.Event()
        self._client.connect()
        self._connected = True
        try:
            while not event.is_set():
                payload = self._client.recv(timeout=1.0)
                if payload is not None:
                    self._handle(payload)
        finally:
            self._client.close()
            self._connected = False

    def stop(self) -> None:
        self._client.close()
        self._connected = False
        self._state.close()

    def deliver(self, payload: dict[str, Any], ctx: DeliveryContext) -> Any:
        return self._delivery.deliver(payload, ctx)

    def health(self) -> dict[str, Any]:
        payload: dict[str, Any] = health_payload(
            connected=self._connected,
            client=self._client,
            state=self._state,
            queue_depth=int(getattr(self._client, "queue_depth", 0) or 0),
        )
        payload["unknown_sends"] = len(self._state.unknown_sends())
        return payload

    def _handle(self, payload: dict[str, Any]) -> None:
        event_type = str(payload.get("t") or payload.get("type") or "")
        raw_data = payload.get("d")
        data = raw_data if isinstance(raw_data, dict) else payload
        if event_type in {"READY", "RESUMED", "RECONNECT"}:
            self._connected = True
            if event_type in {"RESUMED", "RECONNECT"}:
                self._state.mark_reconnect()
                self._reconcile_unknown_sends()
            return
        if event_type != "MESSAGE_CREATE":
            self._audit_event(f"cp.discord.event.{event_type.lower()}", data=data)
            return
        envelope = normalize_message(
            data, bot_user_id=getattr(self._client, "bot_user_id", None)
        )
        if envelope is None:
            return
        if not self._state.mark_message_seen(envelope.message_id):
            return
        self._last_event = envelope.message_id
        access = DiscordAccessPolicy(self._config).evaluate(envelope)
        if not access.allowed:
            self._audit_event("cp.access.deny", data=data, reason=access.reason)
            return
        if envelope.is_dm and not self._pairing.is_paired(user_key(envelope.user_id)):
            self._handle_pairing(envelope)
            return
        if not envelope.is_dm and not self._pairing.is_paired(
            user_key(envelope.user_id)
        ):
            return
        self._dispatch(inbound_from_envelope(envelope), envelope)

    def _handle_pairing(self, envelope: DiscordInboundEnvelope) -> None:
        reply = self._pairing.handle_attempt(inbound_from_envelope(envelope))
        if reply is None:
            reply = (
                "Pair this account before talking to OpenMinion. "
                "Use /openminion pair <code>."
            )
        self._send_text(envelope.channel_id, reply, reply_to=envelope.message_id)

    def _dispatch(self, inbound: Any, envelope: DiscordInboundEnvelope) -> None:
        try:
            payload = self._runtime.handle_inbound(inbound)
        except (OSError, RuntimeError, ValueError) as exc:
            self._log.warning("discord runtime dispatch failed: %s", exc)
            self._audit_event("cp.discord.dispatch.failed")
            return
        if isinstance(payload, dict):
            self._delivery.deliver(
                payload,
                DeliveryContext(
                    channel=CHANNEL_ID,
                    chat_id=envelope.channel_id,
                    thread_id=envelope.thread_id,
                    reply_to=envelope.message_id,
                ),
            )

    def _reconcile_unknown_sends(self) -> None:
        fetch = getattr(self._client, "fetch_message", None)
        if not callable(fetch):
            return
        for row in self._state.unknown_sends():
            outbox_id = str(row["outbox_id"])
            message_id = str(row.get("message_id") or "")
            try:
                found = fetch(message_id) if message_id else None
            except (OSError, RuntimeError, TimeoutError):
                continue
            if isinstance(found, dict) and found.get("id"):
                self._state.reconcile_sent(outbox_id, str(found["id"]))

    def _send_text(
        self, channel_id: str, text: str, *, reply_to: str | None = None
    ) -> None:
        if not channel_id:
            return
        try:
            self._client.send_message(channel_id, text, reply_to=reply_to)
        except (OSError, RuntimeError) as exc:
            self._log.warning("discord send failed: %s", exc)

    def _audit_event(
        self, event_type: str, *, data: dict[str, Any] | None = None, **details: Any
    ) -> None:
        if self._audit is None:
            return
        payload = dict(details)
        if data is not None:
            payload["message_id"] = str(data.get("id") or "")
        if hasattr(self._audit, "emit"):
            self._audit.emit(event_type, outcome="ok", severity="info", details=payload)
