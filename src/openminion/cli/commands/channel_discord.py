"""Discord foreground channel runtime construction for the CLI."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from openminion.cli.config import load_cli_config, resolve_cli_roots
from openminion.services.runtime.channel_supervisor import ChannelRuntimeSupervisor
from openminion.services.runtime.controlplane import (
    build_controlplane_runtime_components,
)


class DiscordForegroundRuntime:
    def __init__(self, *, supervisor: ChannelRuntimeSupervisor) -> None:
        self._supervisor = supervisor

    def start(self, stop_event: threading.Event | None = None) -> None:
        event = stop_event or threading.Event()
        self._supervisor.start()
        while not event.is_set():
            status = self._supervisor.status()
            if status.state in {"failed", "degraded"} and status.last_error:
                raise RuntimeError(f"discord supervisor failed: {status.last_error}")
            event.wait(0.2)

    def stop(self) -> None:
        self._supervisor.stop()


def _build_runner(
    *,
    config: Any,
    home_root: Path,
    data_root: Path,
    components: Any,
    logger: logging.Logger,
) -> Any:
    from openminion.modules.controlplane.channels.discord.config import (
        from_base_config as discord_from_base_config,
    )
    from openminion.modules.controlplane.channels.discord.delivery import (
        DiscordDeliveryService,
    )
    from openminion.modules.controlplane.channels.discord.pairing import (
        ControlPlaneDiscordPairing,
        DiscordPairingAdapter,
    )
    from openminion.modules.controlplane.channels.discord.runner import DiscordRunner
    from openminion.modules.controlplane.channels.discord.sdk_client import (
        DiscordSdkClient,
    )
    from openminion.modules.controlplane.channels.discord.state import (
        DiscordStateStore,
    )
    from openminion.modules.controlplane.pairing import (
        ControlPlanePairingService,
        ControlPlanePairingStore,
        PairingPolicy,
    )
    from openminion.modules.secret.service import SecretService

    discord_cfg = discord_from_base_config(
        base_config=config, home_root=home_root, data_root=data_root
    ).discord
    secret = SecretService()
    try:
        token = discord_cfg.resolve_bot_token(secret.get_secret_sync)
    finally:
        secret.close_sync()
    client = DiscordSdkClient(
        token=token,
        application_id=discord_cfg.application_id,
        request_members=discord_cfg.request_members_intent,
        guild_ids=discord_cfg.guild_ids,
    )
    state = DiscordStateStore(discord_cfg.state_sqlite_path)
    pairing_service = ControlPlanePairingService(
        policy=PairingPolicy.from_config(discord_cfg.pairing),
        store=ControlPlanePairingStore(components.store),
        adapter=DiscordPairingAdapter(),
        bridge_store=components.store,
        audit_logger=components.audit_logger,
        logger=logger,
    )
    runner = DiscordRunner(
        config=discord_cfg,
        runtime=components.dispatcher,
        client=client,
        state=state,
        store=components.store,
        pairing=ControlPlaneDiscordPairing(
            service=pairing_service, store=components.store
        ),
        delivery=DiscordDeliveryService(
            client=client,
            delivery_config=discord_cfg.delivery,
            state_store=state,
        ),
        audit_logger=components.audit_logger,
        logger=logger,
    )
    components.delivery_registry.register(runner)
    return runner


def build_unified_discord_runner(config_path: str | None) -> DiscordForegroundRuntime:
    base = load_cli_config(config_path)
    roots = resolve_cli_roots(config_path=config_path)
    logger = logging.getLogger("openminion.cli.channel.discord")
    components = build_controlplane_runtime_components(
        config=base, home_root=roots.home_root, data_root=roots.data_root, logger=logger
    )
    _build_runner(
        config=base,
        home_root=roots.home_root,
        data_root=roots.data_root,
        components=components,
        logger=logger,
    )
    return DiscordForegroundRuntime(
        supervisor=ChannelRuntimeSupervisor(
            channels=components.delivery_registry,
            inbox_worker=components.inbox_worker,
            outbox_worker=components.outbox_worker,
            close_runtime=components.close,
            logger=logger,
            channel_ids=["discord"],
        )
    )
