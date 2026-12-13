"""CLI helpers for the Discord channel."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openminion.base.config import OpenMinionConfig, resolve_config_path, save_config
from openminion.cli.config import load_cli_config
from openminion.modules.controlplane.channels.discord.commands import (
    command_definitions,
)
from openminion.modules.controlplane.channels.discord.config import (
    DiscordConfigError,
    load_config,
)
from openminion.modules.controlplane.channels.discord.state import DiscordStateStore


def run_discord_channel(args: argparse.Namespace) -> int:
    action = str(getattr(args, "discord_command", "") or "").strip()
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "setup": discord_setup,
        "status": discord_status,
        "test": discord_test,
        "pair": discord_pair,
        "sync-commands": discord_sync_commands,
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


def _write_config(path: Path, base: OpenMinionConfig) -> None:
    save_config(base, str(path), home_root=None)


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
    _write_config(path, base)
    print(f"Discord configuration written to {path}")
    print(
        "Store the bot token in the secret store; no token was written to the config."
    )
    return 0


def discord_status(args: argparse.Namespace) -> int:
    cfg = load_config(_config_path(args)).discord
    state_path = Path(cfg.state_sqlite_path).expanduser()
    state = DiscordStateStore(state_path)
    try:
        payload = {
            "enabled": cfg.enabled,
            "application_id": cfg.application_id,
            "token_ref": cfg.bot_token_ref,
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
    cfg = load_config(_config_path(args)).discord
    state = DiscordStateStore(cfg.state_sqlite_path)
    try:
        code = secrets.token_hex(4).upper()
        state.issue_pair_code(code, ttl_seconds=cfg.pairing.token_ttl_seconds)
    finally:
        state.close()
    print(f"Pairing code: {code}")
    print(f"Expires in {cfg.pairing.token_ttl_seconds // 60} minutes.")
    print("Send it with: /openminion pair <code>")
    return 0


def discord_sync_commands(args: argparse.Namespace) -> int:
    del args
    print(json.dumps({"commands": command_definitions()}, indent=2))
    return 0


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
        "pair": "Create a one-time pairing code",
        "sync-commands": "Print the slash command definitions",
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
