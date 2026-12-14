"""Synchronous text-only Discord Gateway runner with an injectable client."""

from __future__ import annotations

import logging
import threading
from typing import Any

from openminion.modules.controlplane.channels.discord.access import DiscordAccessPolicy
from openminion.modules.controlplane.channels.discord.client import (
    DiscordContentIntentMissingError,
    DiscordStartupError,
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
)
from openminion.modules.controlplane.channels.discord.slash import (
    inbound_from_slash,
    slash_from_event,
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
        store: Any | None = None,
        pairing: Any | None = None,
        delivery: DiscordDeliveryService | None = None,
        audit_logger: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._runtime = runtime
        self._client = client
        self._state = state or DiscordStateStore(config.state_sqlite_path)
        self._store = store
        self._pairing = pairing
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
                    if str(payload.get("t") or "") == "CONNECTION_ERROR":
                        error = str(
                            (payload.get("d") or {}).get("error")
                            or "discord gateway connection failed"
                        )
                        raise DiscordStartupError(error)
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
            return
        if event_type == "INTERACTION_CREATE":
            self._handle_slash(data)
            return
        if event_type != "MESSAGE_CREATE":
            self._audit_event(f"cp.discord.event.{event_type.lower()}", data=data)
            return
        envelope = normalize_message(
            data, bot_user_id=getattr(self._client, "bot_user_id", None)
        )
        if envelope is None:
            return
        self._last_event = envelope.message_id
        access = DiscordAccessPolicy(self._config).evaluate(envelope)
        if not access.allowed:
            self._audit_event("cp.access.deny", data=data, reason=access.reason)
            return
        if self._pairing is None:
            return
        paired = self._pairing.is_paired(
            user_id=envelope.user_id, channel_id=envelope.channel_id
        )
        if not paired:
            if envelope.is_dm:
                self._handle_pairing(envelope)
            return
        self._process_inbound(inbound_from_envelope(envelope), envelope)

    def _handle_slash(self, data: dict[str, Any]) -> None:
        envelope = slash_from_event(data)
        if envelope is None:
            self._discard_interaction(str(data.get("id") or ""))
            return
        access = DiscordAccessPolicy(self._config).evaluate_slash(
            guild_id=envelope.guild_id, channel_id=envelope.channel_id
        )
        if not access.allowed:
            self._audit_event("cp.access.deny", data=data, reason=access.reason)
            self._discard_interaction(envelope.interaction_id)
            return
        inbound = inbound_from_slash(envelope)
        paired = bool(
            self._pairing is not None
            and self._pairing.is_paired(
                user_id=envelope.user_id, channel_id=envelope.channel_id
            )
        )
        if envelope.command not in {"pair", "help"} and not paired:
            if not envelope.guild_id:
                if self._defer_interaction(envelope):
                    self._respond_interaction(
                        envelope,
                        "Pair this account before using OpenMinion commands.",
                    )
            else:
                self._discard_interaction(envelope.interaction_id)
            return
        if not self._defer_interaction(envelope):
            return
        if envelope.command == "pair":
            if self._pairing is None:
                self._respond_interaction(envelope, "Pairing is unavailable.")
                return
            try:
                reply = self._pairing.handle_attempt(inbound)
            except (OSError, RuntimeError, ValueError) as exc:
                self._log.warning("discord slash pairing failed: %s", exc)
                self._respond_interaction(envelope, "Pairing failed. Try again.")
                return
            self._respond_interaction(
                envelope, reply or "Pairing attempt was not handled."
            )
            return
        try:
            payload = self._runtime.handle_inbound(inbound)
            reply_text = (
                str((payload or {}).get("text", "") or "")
                if isinstance(payload, dict)
                else ""
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._log.warning("discord slash dispatch failed: %s", exc)
            self._respond_interaction(
                envelope, "The command failed. Check the local runner log."
            )
            return
        self._respond_interaction(envelope, reply_text or "Command completed.")

    def _defer_interaction(self, envelope: Any) -> bool:
        defer = getattr(self._client, "defer_interaction", None)
        if not callable(defer):
            self._audit_event(
                "cp.discord.interaction.failed",
                data={"id": envelope.interaction_id},
                interaction_id=envelope.interaction_id,
                reason="defer_unavailable",
                outcome="error",
                severity="error",
            )
            self._discard_interaction(envelope.interaction_id)
            return False
        try:
            defer(envelope.interaction_id, envelope.interaction_token)
        except (OSError, RuntimeError, ValueError) as exc:
            self._log.warning("discord interaction defer failed: %s", exc)
            self._audit_event(
                "cp.discord.interaction.failed",
                data={"id": envelope.interaction_id},
                interaction_id=envelope.interaction_id,
                reason="defer_failed",
                outcome="error",
                severity="error",
            )
            self._discard_interaction(envelope.interaction_id)
            return False
        return True

    def _respond_interaction(self, envelope: Any, text: str) -> None:
        responder = getattr(self._client, "send_interaction_followup", None)
        if not callable(responder):
            self._audit_event(
                "cp.discord.interaction.failed",
                data={"id": envelope.interaction_id},
                interaction_id=envelope.interaction_id,
                reason="followup_unavailable",
                outcome="error",
                severity="error",
            )
            return
        try:
            responder(envelope.interaction_id, envelope.interaction_token, text)
        except (OSError, RuntimeError, ValueError) as exc:
            self._log.warning("discord interaction follow-up failed: %s", exc)
            self._audit_event(
                "cp.discord.interaction.failed",
                data={"id": envelope.interaction_id},
                interaction_id=envelope.interaction_id,
                reason="followup_failed",
                outcome="error",
                severity="error",
            )

    def _discard_interaction(self, interaction_id: str) -> None:
        discard = getattr(self._client, "discard_interaction", None)
        if callable(discard) and interaction_id:
            discard(interaction_id)

    def _handle_pairing(self, envelope: DiscordInboundEnvelope) -> None:
        if self._pairing is None:
            return
        reply = self._pairing.handle_attempt(inbound_from_envelope(envelope))
        if reply is None:
            reply = (
                "Pair this account before talking to OpenMinion. "
                "Use /openminion pair <code>."
            )
        self._send_text(envelope.channel_id, reply, reply_to=envelope.message_id)

    def _process_inbound(self, inbound: Any, envelope: DiscordInboundEnvelope) -> None:
        if self._store is not None and hasattr(self._store, "enqueue_inbox"):
            inbox_id, inserted = self._store.enqueue_inbox(
                channel=CHANNEL_ID,
                chat_id=envelope.channel_id,
                channel_message_id=envelope.message_id,
                user_id=envelope.user_id,
                thread_id=envelope.thread_id,
                inbound_id=f"{CHANNEL_ID}:{envelope.message_id}",
                payload={
                    "text": inbound.text,
                    "user_key": inbound.user_key,
                    "chat_key": inbound.chat_key,
                    "metadata": dict(inbound.metadata or {}),
                },
            )
            del inserted, inbox_id
            return
        self._dispatch(inbound, envelope)

    def _dispatch(self, inbound: Any, envelope: DiscordInboundEnvelope) -> bool:
        try:
            payload = self._runtime.handle_inbound(inbound)
        except (OSError, RuntimeError, ValueError) as exc:
            self._log.warning("discord runtime dispatch failed: %s", exc)
            self._audit_event("cp.discord.dispatch.failed")
            return False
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
        return True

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
        self,
        event_type: str,
        *,
        data: dict[str, Any] | None = None,
        outcome: str = "ok",
        severity: str = "info",
        **details: Any,
    ) -> None:
        if self._audit is None:
            return
        payload = dict(details)
        if data is not None:
            payload["message_id"] = str(
                data.get("id") or data.get("interaction_id") or ""
            )
        if hasattr(self._audit, "emit"):
            self._audit.emit(
                event_type, outcome=outcome, severity=severity, details=payload
            )
