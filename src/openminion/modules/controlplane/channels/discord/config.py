"""Discord channel configuration parsing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openminion.base.config import OpenMinionConfig
from openminion.base.config.env import resolve_environment_config
from openminion.base.config.parse import _as_bool, _as_int, split_comma_tokens
from openminion.modules.controlplane.channels.discord.constants import (
    DEFAULT_ALLOWED_MIME,
    DEFAULT_MAX_ATTACHMENT_BYTES,
    DEFAULT_STATE_DB_NAME,
    DEFAULT_TOKEN_TTL_SECONDS,
    MAX_BUTTONS_PER_ROW,
    MAX_EMBEDS,
    MAX_MESSAGE_CHARS,
)


class DiscordConfigError(ValueError):
    """Raised when Discord channel configuration is invalid."""


@dataclass(frozen=True)
class DiscordAttachmentConfig:
    max_bytes: int = DEFAULT_MAX_ATTACHMENT_BYTES
    allowed_mime: tuple[str, ...] = DEFAULT_ALLOWED_MIME


@dataclass(frozen=True)
class DiscordPairingConfig:
    enabled: bool = True
    token_ttl_seconds: int = DEFAULT_TOKEN_TTL_SECONDS
    allow_in_groups: bool = False


@dataclass(frozen=True)
class DiscordDeliveryConfig:
    max_message_chars: int = MAX_MESSAGE_CHARS
    max_embeds: int = MAX_EMBEDS
    max_buttons_per_row: int = MAX_BUTTONS_PER_ROW


@dataclass(frozen=True)
class DiscordChannelConfig:
    enabled: bool = False
    application_id: str = ""
    bot_token_ref: str = ""
    guild_ids: tuple[str, ...] = ()
    channel_ids: tuple[str, ...] = ()
    dm_pairing_enabled: bool = True
    mention_only: bool = True
    command_scope: str = "guild"
    request_members_intent: bool = False
    state_sqlite_path: str = ""
    attachments: DiscordAttachmentConfig = field(
        default_factory=DiscordAttachmentConfig
    )
    pairing: DiscordPairingConfig = field(default_factory=DiscordPairingConfig)
    delivery: DiscordDeliveryConfig = field(default_factory=DiscordDeliveryConfig)

    def resolve_bot_token(self, secret_resolver: Callable[[str], str]) -> str:
        """Resolve the configured secret reference without logging its value."""

        ref = str(self.bot_token_ref or "").strip()
        if not ref:
            raise DiscordConfigError("channels.discord.bot_token_ref is not set.")
        key = _secret_key(ref)
        if key is None:
            raise DiscordConfigError(
                "channels.discord.bot_token_ref must be a secret reference "
                "($SECRET:key or secret://key); raw tokens are refused."
            )
        try:
            token = str(secret_resolver(key) or "").strip()
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            raise DiscordConfigError(
                f"Discord bot token reference could not be resolved: {exc}"
            ) from exc
        if not token:
            raise DiscordConfigError(
                "Discord bot token reference resolved to an empty value."
            )
        return token


@dataclass(frozen=True)
class ControlplaneDiscordConfig:
    discord: DiscordChannelConfig = field(default_factory=DiscordChannelConfig)


def from_base_config(
    *,
    base_config: OpenMinionConfig,
    home_root: Path,
    data_root: Path,
    env: Mapping[str, str] | None = None,
) -> ControlplaneDiscordConfig:
    raw_channels = dict(getattr(base_config, "channels", {}) or {})
    raw = dict(raw_channels.get("discord") or {})
    enabled_channels = {
        str(item).strip().lower()
        for item in getattr(base_config, "enabled_channels", []) or []
        if str(item).strip()
    }
    if "discord" in enabled_channels:
        raw["enabled"] = True
    env_map = dict(env or resolve_environment_config().snapshot())
    return ControlplaneDiscordConfig(
        discord=_from_dict(raw, data_root=data_root, env=env_map)
    )


def load_config(
    config_path: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ControlplaneDiscordConfig:
    from openminion.cli.config import load_cli_config, resolve_cli_roots

    base = load_cli_config(config_path)
    roots = resolve_cli_roots(config_path=config_path)
    return from_base_config(
        base_config=base,
        home_root=roots.home_root,
        data_root=roots.data_root,
        env=env,
    )


def _from_dict(
    raw: Mapping[str, Any], *, data_root: Path, env: Mapping[str, str]
) -> DiscordChannelConfig:
    scope = str(raw.get("command_scope") or raw.get("commandScope") or "guild")
    if scope not in {"guild", "global"}:
        raise DiscordConfigError(
            "channels.discord.command_scope must be guild or global"
        )
    state_path = str(
        raw.get("stateSqlitePath")
        or raw.get("state_sqlite_path")
        or data_root / "controlplane" / DEFAULT_STATE_DB_NAME
    )
    return DiscordChannelConfig(
        enabled=_as_bool(raw.get("enabled"), default=False),
        application_id=str(
            raw.get("application_id") or raw.get("applicationId") or ""
        ).strip(),
        bot_token_ref=str(
            raw.get("bot_token_ref") or raw.get("botTokenRef") or ""
        ).strip(),
        guild_ids=_tuple(raw.get("guild_ids") or raw.get("guildIds")),
        channel_ids=_tuple(raw.get("channel_ids") or raw.get("channelIds")),
        dm_pairing_enabled=_as_bool(
            raw.get("dm_pairing_enabled", raw.get("dmPairingEnabled")), default=True
        ),
        mention_only=_as_bool(
            raw.get("mention_only", raw.get("mentionOnly")), default=True
        ),
        command_scope=scope,
        request_members_intent=_as_bool(
            raw.get("request_members_intent", raw.get("requestMembersIntent")),
            default=False,
        ),
        state_sqlite_path=state_path,
        attachments=_attachments_from_dict(raw.get("attachments") or {}),
        pairing=_pairing_from_dict(raw.get("pairing") or {}),
        delivery=_delivery_from_dict(raw.get("delivery") or {}),
    )


def _secret_key(ref: str) -> str | None:
    if ref.startswith("$SECRET:") and len(ref) > len("$SECRET:"):
        return ref[len("$SECRET:") :]
    if ref.startswith("secret://") and len(ref) > len("secret://"):
        return ref[len("secret://") :]
    return None


def _tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(split_comma_tokens(raw))
    return tuple(str(item).strip() for item in raw if str(item).strip())


def _attachments_from_dict(raw: Mapping[str, Any]) -> DiscordAttachmentConfig:
    allowed = _tuple(raw.get("allowedMime") or raw.get("allowed_mime"))
    return DiscordAttachmentConfig(
        max_bytes=max(
            1,
            _as_int(
                raw.get("maxBytes") or raw.get("max_bytes"),
                default=DEFAULT_MAX_ATTACHMENT_BYTES,
            ),
        ),
        allowed_mime=allowed or DEFAULT_ALLOWED_MIME,
    )


def _pairing_from_dict(raw: Mapping[str, Any]) -> DiscordPairingConfig:
    return DiscordPairingConfig(
        enabled=_as_bool(raw.get("enabled"), default=True),
        token_ttl_seconds=max(
            1,
            _as_int(
                raw.get("tokenTtlSeconds") or raw.get("token_ttl_seconds"),
                default=DEFAULT_TOKEN_TTL_SECONDS,
            ),
        ),
        allow_in_groups=_as_bool(
            raw.get("allowInGroups") or raw.get("allow_in_groups"), default=False
        ),
    )


def _delivery_from_dict(raw: Mapping[str, Any]) -> DiscordDeliveryConfig:
    return DiscordDeliveryConfig(
        max_message_chars=max(
            1,
            _as_int(
                raw.get("maxMessageChars") or raw.get("max_message_chars"),
                default=MAX_MESSAGE_CHARS,
            ),
        ),
        max_embeds=max(
            1,
            _as_int(raw.get("maxEmbeds") or raw.get("max_embeds"), default=MAX_EMBEDS),
        ),
        max_buttons_per_row=max(
            1,
            _as_int(
                raw.get("maxButtonsPerRow") or raw.get("max_buttons_per_row"),
                default=MAX_BUTTONS_PER_ROW,
            ),
        ),
    )
