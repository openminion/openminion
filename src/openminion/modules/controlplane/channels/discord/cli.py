"""CLI helpers for the Discord channel."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openminion.base.config import OpenMinionConfig, resolve_config_path, save_config
from openminion.cli.config import load_cli_config, resolve_cli_roots
from openminion.modules.controlplane.channels.discord.config import (
    DiscordConfigError,
    load_config,
)
from openminion.modules.controlplane.channels.discord.pairing import (
    DiscordPairingAdapter,
)
from openminion.modules.controlplane.channels.discord.state import DiscordStateStore
from openminion.modules.controlplane.config import (
    from_base_config as controlplane_from_base_config,
)
from openminion.modules.controlplane.pairing import (
    ControlPlanePairingService,
    ControlPlanePairingStore,
    PairingPolicy,
)
from openminion.modules.controlplane.storage.sqlite import SQLiteControlPlaneStore


def run_discord_channel(
    args: argparse.Namespace,
    *,
    runner_builder: Callable[[str | None], Any] | None = None,
) -> int:
    action = str(getattr(args, "discord_command", "") or "").strip()
    if action == "run":
        return discord_run(args, runner_builder=runner_builder)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "setup": discord_setup,
        "status": discord_status,
        "test": discord_test,
        "pair": discord_pair,
    }
    handler = handlers.get(action)
    if handler is None:
        print(f"openminion: unknown discord command {action!r}", file=sys.stderr)
        return 2
    return handler(args)


def _config_path(args: argparse.Namespace) -> str | None:
    value = getattr(args, "config", None)
    return str(value) if value else None


def _load_base(args: argparse.Namespace) -> tuple[OpenMinionConfig, Path]:
    config_path = _config_path(args)
    base = load_cli_config(config_path)
    return base, resolve_config_path(config_path)


def discord_setup(args: argparse.Namespace) -> int:
    base, path = _load_base(args)
    raw = dict((base.channels or {}).get("discord") or {})
    token_ref = str(getattr(args, "bot_token_ref", "") or "").strip()
    if token_ref and not token_ref.startswith(("$SECRET:", "secret://")):
        print(
            "openminion: --bot-token-ref must be $SECRET:<key> or secret://<key>; "
            "raw tokens are refused.",
            file=sys.stderr,
        )
        return 2
    if token_ref:
        raw["bot_token_ref"] = token_ref
    if getattr(args, "application_id", ""):
        raw["application_id"] = args.application_id
    for flag, key in (
        ("guild_id", "guild_ids"),
        ("channel_id", "channel_ids"),
    ):
        values = list(getattr(args, flag, None) or [])
        if values:
            raw[key] = values
    if getattr(args, "enable", False):
        raw["enabled"] = True
        enabled = list(base.enabled_channels or [])
        if "discord" not in enabled:
            enabled.append("discord")
            base.enabled_channels = enabled
    if getattr(args, "disable", False):
        raw["enabled"] = False
    if getattr(args, "mention_only", None) is not None:
        raw["mention_only"] = bool(args.mention_only)
    base.channels = dict(base.channels or {})
    base.channels["discord"] = raw
    save_config(base, str(path), home_root=None)
    print(f"Discord configuration written to {path}")
    print(
        "Store the bot token in the secret store; no token was written to the config."
    )
    return 0


def _token_ref_state(ref: str) -> str:
    value = str(ref or "").strip()
    if value.startswith(("$SECRET:", "secret://")) and value.split(":", 1)[-1].strip():
        return "configured"
    return "invalid"


def discord_status(args: argparse.Namespace) -> int:
    cfg = load_config(_config_path(args)).discord
    state_path = Path(cfg.state_sqlite_path).expanduser()
    state = DiscordStateStore(state_path)
    try:
        payload = {
            "enabled": cfg.enabled,
            "application_id": cfg.application_id,
            "token_ref": _token_ref_state(cfg.bot_token_ref),
            "connected": False,
            "reconnects": state.reconnect_count(),
            "state_path": str(state_path),
            "mention_only": cfg.mention_only,
        }
    finally:
        state.close()
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


def discord_test(args: argparse.Namespace) -> int:
    cfg = load_config(_config_path(args)).discord
    problems: list[str] = []
    if not cfg.application_id:
        problems.append("application_id is missing")
    if not cfg.bot_token_ref:
        problems.append("bot_token_ref is missing")
    try:
        from openminion.modules.secret.service import SecretService

        service = SecretService()
        try:
            token = cfg.resolve_bot_token(service.get_secret_sync)
            if not token:
                problems.append("bot token resolved empty")
        finally:
            service.close_sync()
    except DiscordConfigError as exc:
        problems.append(str(exc))
    except (OSError, RuntimeError, ValueError, KeyError):
        problems.append("bot token could not be resolved from the secret store")
    try:
        import discord  # noqa: F401
    except ModuleNotFoundError:
        problems.append("discord.py is not installed; install openminion[discord]")
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1
    print("OK: configuration, token reference and discord.py are present.")
    print(
        "Manual check: enable the Message Content Intent in the Developer Portal; "
        "the adapter refuses to start without it."
    )
    return 0


def discord_pair(args: argparse.Namespace) -> int:
    config_path = _config_path(args)
    cfg = load_config(config_path).discord
    base = load_cli_config(config_path)
    roots = resolve_cli_roots(config_path=config_path)
    cp_cfg = controlplane_from_base_config(
        base_config=base,
        home_root=roots.home_root,
        data_root=roots.data_root,
    )
    store = SQLiteControlPlaneStore(cp_cfg.sqlite_path, wal=cp_cfg.wal)
    try:
        service = ControlPlanePairingService(
            policy=PairingPolicy.from_config(cfg.pairing),
            store=ControlPlanePairingStore(store),
            adapter=DiscordPairingAdapter(),
            bridge_store=store,
        )
        user_id = str(getattr(args, "user_id", "") or "").strip()
        channel_id = str(getattr(args, "channel_id", "") or "").strip()
        guild_id = str(getattr(args, "guild_id", "") or "").strip()
        expected_account_id = f"discord:{user_id}" if user_id else None
        expected_chat_key = (
            f"discord:{guild_id}:{channel_id}"
            if channel_id and guild_id
            else (f"discord:{channel_id}" if channel_id else None)
        )
        result = service.issue_token(
            expected_account_id=expected_account_id,
            expected_chat_key=expected_chat_key,
            token_ttl_seconds=int(getattr(args, "ttl_seconds", 0) or 0)
            or cfg.pairing.token_ttl_seconds,
            scopes=_parse_scopes(getattr(args, "scopes", None)),
        )
    finally:
        store.close()
    print(f"Pairing token: {result.token}")
    print(f"Hint: {result.token_hint}")
    print("Send it with: /openminion pair <token>")
    return 0


def discord_run(
    args: argparse.Namespace,
    *,
    runner_builder: Callable[[str | None], Any] | None = None,
) -> int:
    if runner_builder is None:
        print("openminion: Discord runner builder is not available.", file=sys.stderr)
        return 2
    runner = runner_builder(_config_path(args))
    stop = threading.Event()
    try:
        runner.start(stop_event=stop)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        stop_runner = getattr(runner, "stop", None)
        if callable(stop_runner):
            stop_runner()
    return 0


def _parse_scopes(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    scopes = [part.strip() for part in str(raw).split(",") if part.strip()]
    return scopes or None


def register_discord_subcommands(
    channel_subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    handler: Any,
) -> None:
    discord = channel_subcommands.add_parser(
        "discord", help="Discord setup, status, pairing and commands"
    )
    sub = discord.add_subparsers(dest="discord_command", required=True)
    for name, help_text in {
        "setup": "Configure the Discord channel",
        "status": "Show Discord adapter state",
        "test": "Check token, intent and optional dependency",
        "pair": "Create a one-time pairing token",
        "run": "Run the Discord text adapter",
    }.items():
        parser = sub.add_parser(name, help=help_text)
        parser.add_argument(
            "--config", default=argparse.SUPPRESS, help="Config file path"
        )
        parser.set_defaults(handler=handler, needs_app=False)
        if name == "setup":
            parser.add_argument("--application-id", default="")
            parser.add_argument("--bot-token-ref", default="")
            parser.add_argument("--guild-id", action="append", default=[])
            parser.add_argument("--channel-id", action="append", default=[])
            parser.add_argument("--enable", action="store_true")
            parser.add_argument("--disable", action="store_true")
            parser.add_argument(
                "--mention-only", dest="mention_only", action="store_true", default=None
            )
        if name in {"status", "test"}:
            parser.add_argument("--json", action="store_true")
        if name == "pair":
            parser.add_argument("--user-id", default="")
            parser.add_argument("--channel-id", default="")
            parser.add_argument("--guild-id", default="")
            parser.add_argument("--ttl-seconds", type=int, default=0)
            parser.add_argument("--scopes", default=None)
