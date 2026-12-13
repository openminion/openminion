# ruff: noqa: S101 - pytest assertions are the test contract
"""Discord adapter tests with a fake gateway client and no network."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.cli.main import main
from openminion.modules.controlplane.channels.discord.access import DiscordAccessPolicy
from openminion.modules.controlplane.channels.discord.approvals import ApprovalRegistry
from openminion.modules.controlplane.channels.discord.client import (
    DiscordContentIntentMissingError,
)
from openminion.modules.controlplane.channels.discord.config import (
    DiscordChannelConfig,
    from_base_config,
)
from openminion.modules.controlplane.channels.discord.delivery import (
    DiscordDeliveryService,
    DiscordTransportError,
    split_text,
)
from openminion.modules.controlplane.channels.discord.models import (
    DiscordInboundEnvelope,
    DiscordReplyTarget,
)
from openminion.modules.controlplane.channels.discord.normalization import (
    chat_key,
    interaction_event,
    normalize_message,
)
from openminion.modules.controlplane.channels.discord.runner import DiscordRunner
from openminion.modules.controlplane.channels.discord.state import DiscordStateStore


class FakeClient:
    def __init__(self, *, content_intent: bool = True) -> None:
        self.message_content_intent = content_intent
        self.bot_user_id = "bot-1"
        self.guild_count = 1
        self.latency_ms = 12.0
        self.queue_depth = 0
        self.events: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    def connect(self) -> None:
        return None

    def recv(self, timeout: float = 1.0) -> dict[str, Any] | None:
        del timeout
        if not self.events:
            return None
        self.queue_depth = max(0, len(self.events) - 1)
        return self.events.pop(0)

    def send_message(
        self,
        channel_id: str,
        text: str,
        *,
        reply_to: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        components: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.sent.append(
            {
                "channel_id": channel_id,
                "text": text,
                "reply_to": reply_to,
                "embeds": embeds,
                "components": components,
                "files": files,
            }
        )
        return {"message_id": f"sent-{len(self.sent)}"}

    def close(self) -> None:
        self.closed = True


class FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def handle_inbound(self, inbound: Any) -> dict[str, Any]:
        self.calls.append(inbound)
        return {"text": f"reply to {inbound.text}"}


def _message(
    message_id: str,
    *,
    user_id: str = "user-1",
    channel_id: str = "dm-1",
    guild_id: str | None = None,
    text: str = "hello",
    bot: bool = False,
    attachments: list[dict[str, Any]] | None = None,
    referenced: str | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": message_id,
        "channel_id": channel_id,
        "guild_id": guild_id,
        "author": {"id": user_id, "bot": bot},
        "content": text,
        "attachments": attachments or [],
    }
    if referenced:
        data["referenced_message"] = {"id": referenced}
    return {"t": "MESSAGE_CREATE", "d": data}


def _config(tmp_path: Path, **overrides: Any) -> DiscordChannelConfig:
    defaults = {
        "enabled": True,
        "bot_token_ref": "$SECRET:discord/bot_token",
        "guild_ids": ("guild-1",),
        "channel_ids": (),
        "state_sqlite_path": str(tmp_path / "discord.db"),
        "mention_only": True,
        "dm_pairing_enabled": True,
    }
    defaults.update(overrides)
    return DiscordChannelConfig(**defaults)


def test_config_resolves_secret_ref_and_refuses_raw_tokens(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert config.resolve_bot_token(lambda key: "token-value") == "token-value"

    raw = _config(tmp_path, bot_token_ref="raw-token")  # noqa: S106 - fake refusal fixture
    with pytest.raises(ValueError, match="secret reference"):
        raw.resolve_bot_token(lambda key: "unused")


def test_from_base_config_reads_channels_dict(tmp_path: Path) -> None:
    base = OpenMinionConfig()
    base.channels = {
        "discord": {
            "enabled": True,
            "application_id": "app",
            "bot_token_ref": "secret://discord/bot_token",
            "guild_ids": ["guild-1"],
            "mention_only": False,
        }
    }
    cfg = from_base_config(
        base_config=base,
        home_root=tmp_path,
        data_root=tmp_path,
    ).discord
    assert cfg.enabled is True
    assert cfg.application_id == "app"
    assert cfg.guild_ids == ("guild-1",)
    assert cfg.mention_only is False


def test_normalize_dm_reply_thread_and_attachment() -> None:
    event = _message(
        "m1",
        text="hello",
        referenced="m0",
        attachments=[
            {
                "id": "a1",
                "filename": "image.png",
                "content_type": "image/png",
                "size": 10,
                "url": "u",
            }
        ],
    )
    event["d"]["thread"] = {"id": "t1"}
    envelope = normalize_message(event["d"], bot_user_id="bot-1")
    assert envelope is not None
    assert envelope.is_dm is True
    assert envelope.referenced_message_id == "m0"
    assert envelope.thread_id == "t1"
    assert envelope.attachments[0].attachment_id == "a1"
    assert chat_key(None, "dm-1", "t1") == "discord:dm-1:thread:t1"


def test_normalize_guild_mention_strips_bot_and_ignores_bot() -> None:
    envelope = normalize_message(
        _message("m1", guild_id="g1", text="<@bot-1> run it")["d"],
        bot_user_id="bot-1",
    )
    assert envelope is not None
    assert envelope.mentioned_bot is True
    assert envelope.text == "run it"
    assert normalize_message(_message("m2", bot=True)["d"], bot_user_id="bot-1") is None


def test_access_requires_allowlist_and_mention(tmp_path: Path) -> None:
    config = _config(tmp_path)
    policy = DiscordAccessPolicy(config)
    allowed = DiscordInboundEnvelope(
        gateway_event="MESSAGE_CREATE",
        message_id="1",
        channel_id="c1",
        user_id="u1",
        text="x",
        guild_id="guild-1",
        mentioned_bot=True,
    )
    denied = DiscordInboundEnvelope(
        gateway_event="MESSAGE_CREATE",
        message_id="2",
        channel_id="c1",
        user_id="u1",
        text="x",
        guild_id="guild-1",
        mentioned_bot=False,
    )
    other_guild = DiscordInboundEnvelope(
        gateway_event="MESSAGE_CREATE",
        message_id="3",
        channel_id="c1",
        user_id="u1",
        text="x",
        guild_id="guild-2",
        mentioned_bot=True,
    )
    assert policy.evaluate(allowed).allowed is True
    assert policy.evaluate(denied).reason == "mention_required"
    assert policy.evaluate(other_guild).reason == "guild_not_allowed"


def test_dedupe_and_pairing_state(tmp_path: Path) -> None:
    state = DiscordStateStore(tmp_path / "state.db")
    try:
        assert state.mark_message_seen("m1") is True
        assert state.mark_message_seen("m1") is False
        state.issue_pair_code("ABC", ttl_seconds=600)
        assert state.consume_pair_code("ABC") is True
        assert state.consume_pair_code("ABC") is False
        state.mark_paired("discord:u1")
        assert state.is_paired("discord:u1") is True
        assert state.is_paired("discord:u2") is False
    finally:
        state.close()


def test_split_text_keeps_fence_closed() -> None:
    text = "before\n```python\n" + ("x\n" * 400) + "```\nafter"
    chunks = split_text(text, limit=60)
    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)
    assert "```" in chunks[0]


def test_delivery_splits_sanitizes_and_limits() -> None:
    client = FakeClient()
    service = DiscordDeliveryService(
        client=client,
        state_store=None,
    )
    result = service.deliver(
        {
            "text": "@everyone " + ("a" * 4500),
            "metadata": {
                "discord": {
                    "embeds": [{"title": str(index)} for index in range(12)],
                    "buttons": [
                        {"text": str(index), "id": str(index)} for index in range(6)
                    ],
                }
            },
        },
        DiscordReplyTarget(channel_id="c1", message_id="m1"),
    )
    assert result.ok is True
    assert len(client.sent) == 3
    assert "@\u200beveryone" in client.sent[0]["text"]
    assert len(client.sent[0]["embeds"]) == 10
    assert len(client.sent[0]["components"]) == 2


def test_delivery_retries_429_and_marks_unknown() -> None:
    client = FakeClient()
    attempts = {"count": 0}
    original = client.send_message

    def flaky(*args: Any, **kwargs: Any) -> dict[str, Any]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise DiscordTransportError(429, retry_after=0.0)
        return original(*args, **kwargs)

    client.send_message = flaky  # type: ignore[method-assign]
    service = DiscordDeliveryService(client=client, sleep_fn=lambda _: None)
    assert service.deliver({"text": "x"}, {"channel_id": "c1"}).ok is True
    assert attempts["count"] == 2


def test_approvals_allow_deny_timeout_and_unauthorized() -> None:
    registry = ApprovalRegistry(timeout_seconds=300)
    expired_registry = ApprovalRegistry(timeout_seconds=0)
    expired_registry.create(
        approval_id="a1",
        channel_id="c1",
        message_id="m1",
        owner_user_id="u1",
    )
    registry.create(
        approval_id="a1",
        channel_id="c1",
        message_id="m1",
        owner_user_id="u1",
    )
    assert registry.resolve("approval:a1:allow", user_id="u2") == "unauthorized"
    assert expired_registry.resolve("approval:a1:allow", user_id="u1") == "expired"
    registry.create(
        approval_id="a2",
        channel_id="c1",
        message_id="m2",
        owner_user_id="u1",
    )
    assert registry.resolve("approval:a2:deny", user_id="u1") == "deny"
    assert registry.reaction_decision("✅") == "allow"


def test_runner_dm_pairing_then_dispatch_and_dedupe(tmp_path: Path) -> None:
    client = FakeClient()
    runtime = FakeRuntime()
    state = DiscordStateStore(tmp_path / "state.db")
    config = _config(tmp_path)
    runner = DiscordRunner(
        config=config,
        runtime=runtime,
        client=client,
        state=state,
    )
    state.issue_pair_code("CODE")
    client.events = [
        _message("m1", text="pair CODE"),
        _message("m2", text="hello"),
        _message("m2", text="hello"),
        _message("m3", guild_id="guild-1", channel_id="c1", text="<@bot-1> hi"),
    ]
    stop = _StopAfter(client)
    runner.start(stop)
    assert len(client.sent) >= 1
    assert client.sent[0]["text"] == "Paired."
    assert [call.text for call in runtime.calls] == ["hello", "hi"]
    assert client.closed is True


class _StopAfter(threading.Event):
    def __init__(self, client: FakeClient) -> None:
        super().__init__()
        self._client = client

    def is_set(self) -> bool:
        return not self._client.events


def test_runner_missing_content_intent_fails_startup(tmp_path: Path) -> None:
    client = FakeClient(content_intent=False)
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=DiscordStateStore(tmp_path / "state.db"),
    )
    with pytest.raises(
        DiscordContentIntentMissingError, match="Message Content Intent"
    ):
        runner.start(threading.Event())


def test_runner_ignores_unmentioned_guild_message(tmp_path: Path) -> None:
    client = FakeClient()
    runtime = FakeRuntime()
    state = DiscordStateStore(tmp_path / "state.db")
    state.mark_paired("discord:user-1")
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=runtime,
        client=client,
        state=state,
    )
    client.events = [_message("m1", guild_id="guild-1", channel_id="c1", text="hello")]
    runner.start(_StopAfter(client))
    assert runtime.calls == []
    assert client.sent == []


def test_runner_health_payload(tmp_path: Path) -> None:
    client = FakeClient()
    state = DiscordStateStore(tmp_path / "state.db")
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=state,
    )
    payload = runner.health()
    assert payload["connected"] is False
    assert payload["guild_count"] == 1


def test_interaction_parser_handles_buttons_and_slash() -> None:
    button = interaction_event(
        {
            "type": 3,
            "channel_id": "c1",
            "data": {"custom_id": "approval:a1:allow"},
            "member": {"user": {"id": "u1"}},
        }
    )
    assert button is not None and button.kind == "button"
    slash = interaction_event(
        {
            "type": 2,
            "guild_id": "g1",
            "data": {"name": "openminion", "options": [{"value": "status"}]},
            "member": {"user": {"id": "u1"}},
        }
    )
    assert slash is not None and slash.kind == "slash"
    assert slash.text == "openminion status"


def test_cli_status_pair_and_setup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "config.json"
    base = OpenMinionConfig()
    base.channels = {
        "discord": {
            "enabled": False,
            "application_id": "app",
            "bot_token_ref": "$SECRET:discord/bot_token",
            "state_sqlite_path": str(tmp_path / "state.db"),
        }
    }
    from openminion.base.config import save_config

    save_config(base, str(config_path))

    assert main(["--config", str(config_path), "channel", "discord", "status"]) == 0
    status = capsys.readouterr().out
    assert "application_id: app" in status

    assert main(["--config", str(config_path), "channel", "discord", "pair"]) == 0
    paired = capsys.readouterr().out
    assert "Pairing code:" in paired
    assert "$SECRET:" not in paired


def test_resume_counts_reconnect_and_contract_surface(tmp_path: Path) -> None:
    client = FakeClient()
    state = DiscordStateStore(tmp_path / "state.db")
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=state,
    )
    client.events = [{"t": "RESUMED", "d": {}}]
    runner.start(_StopAfter(client))
    assert state.reconnect_count() == 1
    assert runner.contract_version
    assert runner.channel_id == "discord"


def test_token_never_appears_in_resolution_error(tmp_path: Path) -> None:
    config = _config(tmp_path, bot_token_ref="$SECRET:discord/bot_token")  # noqa: S106 - fake reference fixture
    with pytest.raises(ValueError) as raised:
        config.resolve_bot_token(
            lambda key: (_ for _ in ()).throw(RuntimeError("missing"))
        )
    assert "token-value" not in str(raised.value)
    assert "$SECRET:discord/bot_token" in str(
        raised.value
    ) or "Discord bot token" in str(raised.value)
