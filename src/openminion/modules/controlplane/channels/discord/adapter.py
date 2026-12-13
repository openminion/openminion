"""Discord runner construction helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from openminion.modules.controlplane.channels.discord.approvals import ApprovalRegistry
from openminion.modules.controlplane.channels.discord.client import (
    DiscordClientAPI,
)
from openminion.modules.controlplane.channels.discord.config import DiscordChannelConfig
from openminion.modules.controlplane.channels.discord.delivery import (
    DiscordDeliveryService,
)
from openminion.modules.controlplane.channels.discord.pairing import (
    DiscordPairingService,
)
from openminion.modules.controlplane.channels.discord.runner import DiscordRunner
from openminion.modules.controlplane.channels.discord.sdk_client import DiscordSdkClient
from openminion.modules.controlplane.channels.discord.state import DiscordStateStore


def build_discord_runner(
    *,
    config: DiscordChannelConfig,
    runtime: Any,
    client: DiscordClientAPI | None = None,
    state: DiscordStateStore | None = None,
    pairing: DiscordPairingService | None = None,
    approvals: ApprovalRegistry | None = None,
    delivery: DiscordDeliveryService | None = None,
    audit_logger: Any | None = None,
    logger: logging.Logger | None = None,
) -> DiscordRunner:
    if client is None:
        raise ValueError(
            "Discord runner requires a DiscordClientAPI; install openminion[discord] "
            "or inject a client."
        )
    return DiscordRunner(
        config=config,
        runtime=runtime,
        client=client,
        state=state,
        pairing=pairing,
        approvals=approvals,
        delivery=delivery,
        audit_logger=audit_logger,
        logger=logger,
    )


def build_discord_sdk_client(
    *,
    config: DiscordChannelConfig,
    secret_resolver: Callable[[str], str],
) -> DiscordSdkClient:
    token = config.resolve_bot_token(secret_resolver)
    return DiscordSdkClient(
        token=token,
        application_id=config.application_id,
        request_members=config.request_members_intent,
    )
