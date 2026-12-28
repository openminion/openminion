"""Discord text delivery: split, mention safety and unknown-send accounting."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openminion.modules.controlplane.channels.discord.config import (
    DiscordDeliveryConfig,
)
from openminion.modules.controlplane.channels.discord.models import (
    DiscordDeliveryResult,
    DiscordReplyTarget,
)
from openminion.modules.controlplane.contracts.models import DeliveryContext
from openminion.modules.controlplane.interfaces import CONTROLPLANE_INTERFACE_VERSION


@dataclass(frozen=True)
class DiscordTransportError(RuntimeError):
    status: int
    retry_after: float | None = None
    message: str = "discord transport failed"
    unknown: bool = False


def split_text(text: str, limit: int = 2000) -> list[str]:
    """Split text into chunks no longer than *limit* characters."""

    value = str(text or "")
    if not value:
        return [""]
    chunks: list[str] = []
    current = ""
    for line in value.splitlines(keepends=True):
        if len(current) + len(line) <= limit:
            current += line
            continue
        if current:
            chunks.append(current)
            current = ""
        while len(line) > limit:
            chunks.append(line[:limit])
            line = line[limit:]
        current = line
    if current:
        chunks.append(current)
    return chunks or [""]


def sanitize_mentions(text: str) -> str:
    return (
        str(text or "")
        .replace("@everyone", "@\u200beveryone")
        .replace("@here", "@\u200bhere")
    )


class DiscordDeliveryService:
    contract_version = CONTROLPLANE_INTERFACE_VERSION

    def __init__(
        self,
        *,
        client: Any,
        delivery_config: DiscordDeliveryConfig | None = None,
        state_store: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._config = delivery_config or DiscordDeliveryConfig()
        self._state = state_store
        self._sleep = sleep_fn

    def deliver(
        self,
        payload: Any,
        ctx: DeliveryContext | DiscordReplyTarget | dict[str, Any],
    ) -> DiscordDeliveryResult:
        target = _resolve_target(ctx)
        text = str(
            payload.get("text", "")
            if isinstance(payload, dict)
            else getattr(payload, "text", "")
        )
        outbox_id = _outbox_id(ctx)
        chunks = split_text(sanitize_mentions(text), self._config.max_message_chars)
        last_id: str | None = None
        for index, chunk in enumerate(chunks):
            result = self._send(
                target,
                chunk or " ",
                reply_to=target.message_id if index == 0 else None,
            )
            if result.get("unknown"):
                if self._state is not None:
                    self._state.remember_sent(outbox_id, None, unknown=True)
                return DiscordDeliveryResult(
                    ok=False,
                    outbox_id=outbox_id,
                    chunks_sent=index,
                    completed_chunks=index,
                    unknown=True,
                    error_code=(
                        f"partial_after_{index}_chunks:"
                        f"{result.get('error_code') or 'delivery_unknown'}"
                        if index
                        else str(result.get("error_code") or "delivery_unknown")
                    ),
                )
            if result.get("ok") is False:
                code = str(result.get("error_code") or "delivery_rejected")
                if index > 0:
                    if self._state is not None:
                        self._state.remember_sent(outbox_id, None, unknown=True)
                    return DiscordDeliveryResult(
                        ok=False,
                        outbox_id=outbox_id,
                        chunks_sent=index,
                        completed_chunks=index,
                        unknown=True,
                        error_code=f"partial_after_{index}_chunks:{code}",
                    )
                return DiscordDeliveryResult(
                    ok=False,
                    outbox_id=outbox_id,
                    chunks_sent=0,
                    completed_chunks=0,
                    retryable=bool(result.get("retryable")),
                    error_code=code,
                )
            last_id = str(result.get("message_id") or "") or last_id
        if self._state is not None:
            self._state.remember_sent(outbox_id, last_id)
        return DiscordDeliveryResult(
            ok=True,
            message_id=last_id,
            chunks_sent=len(chunks),
            completed_chunks=len(chunks),
            outbox_id=outbox_id,
        )

    def _send(
        self,
        target: DiscordReplyTarget,
        text: str,
        *,
        reply_to: str | None,
    ) -> dict[str, Any]:
        attempts = 3
        for attempt in range(1, attempts + 1):
            try:
                result = self._client.send_message(
                    target.channel_id,
                    text,
                    reply_to=reply_to,
                )
                return dict(result)
            except DiscordTransportError as exc:
                if exc.unknown or exc.status == 0:
                    return {"unknown": True, "error_code": "transport"}
                if exc.status == 429:
                    if attempt >= attempts:
                        return {
                            "ok": False,
                            "retryable": True,
                            "error_code": "rate_limited",
                        }
                    self._sleep(float(exc.retry_after or min(2.0, 0.25 * (2**attempt))))
                    continue
                if exc.status >= 500:
                    return {
                        "unknown": True,
                        "error_code": f"http_{exc.status}",
                    }
                return {
                    "ok": False,
                    "retryable": False,
                    "error_code": f"http_{exc.status}" if exc.status else "transport",
                }
            except (OSError, RuntimeError, TimeoutError):
                return {"unknown": True, "error_code": "transport"}
        return {"unknown": True}


def _outbox_id(ctx: DeliveryContext | DiscordReplyTarget | dict[str, Any]) -> str:
    if isinstance(ctx, DeliveryContext) and ctx.outbox_id:
        return str(ctx.outbox_id)
    if isinstance(ctx, dict) and ctx.get("outbox_id"):
        return str(ctx["outbox_id"])
    return f"discord:{uuid.uuid4().hex[:16]}"


def _resolve_target(
    ctx: DeliveryContext | DiscordReplyTarget | dict[str, Any],
) -> DiscordReplyTarget:
    if isinstance(ctx, DiscordReplyTarget):
        return ctx
    if isinstance(ctx, DeliveryContext):
        return DiscordReplyTarget(
            channel_id=ctx.chat_id, message_id=ctx.reply_to, thread_id=ctx.thread_id
        )
    return DiscordReplyTarget(
        channel_id=str(ctx.get("channel_id") or ctx.get("chat_id") or ""),
        message_id=str(ctx.get("message_id") or ctx.get("reply_to") or "") or None,
        thread_id=str(ctx.get("thread_id") or "") or None,
    )
