# ruff: noqa: S101 - pytest assertions are the test contract
"""Text-only Discord adapter tests with a fake gateway client and no network."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from openminion.base.config import OpenMinionConfig, save_config
from openminion.cli.main import main
from openminion.modules.controlplane.channels.discord.access import DiscordAccessPolicy
from openminion.modules.controlplane.channels.discord.client import (
    DiscordContentIntentMissingError,
    DiscordStartupError,
)
from openminion.modules.controlplane.channels.discord.config import (
    DiscordChannelConfig,
    from_base_config,
)
from openminion.modules.controlplane.channels.discord.delivery import (
    DiscordDeliveryService,
    DiscordTransportError,
    sanitize_mentions,
    split_text,
)
from openminion.modules.controlplane.channels.discord.models import (
    DiscordInboundEnvelope,
)
from openminion.modules.controlplane.channels.discord.normalization import (
    chat_key,
    normalize_message,
)
from openminion.modules.controlplane.channels.discord.runner import DiscordRunner
from openminion.modules.controlplane.channels.discord.sdk_client import DiscordSdkClient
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
    ) -> dict[str, Any]:
        self.sent.append({"channel_id": channel_id, "text": text, "reply_to": reply_to})
        return {"message_id": f"sent-{len(self.sent)}"}

    def close(self) -> None:
        self.closed = True


class FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def handle_inbound(self, inbound: Any) -> dict[str, Any]:
        self.calls.append(inbound)
        return {"text": f"reply to {inbound.text}"}


class FakeStore:
    def __init__(self) -> None:
        self.inbox: dict[tuple[str, str, str], dict[str, str]] = {}

    def enqueue_inbox(
        self,
        *,
        channel: str,
        chat_id: str,
        channel_message_id: str,
        user_id: str,
        payload: dict[str, Any],
        thread_id: str | None = None,
        inbound_id: str | None = None,
    ) -> tuple[str, bool]:
        del user_id, payload, thread_id
        key = (channel, chat_id, channel_message_id)
        inbox_id = inbound_id or channel_message_id
        if key in self.inbox:
            return inbox_id, False
        self.inbox[key] = {"inbox_id": inbox_id, "status": "new", "error": ""}
        return inbox_id, True


class FakePairing:
    def __init__(self) -> None:
        self.paired = False
        self.attempts: list[str] = []

    def is_paired(self, *, user_id: str, channel_id: str) -> bool:
        del user_id, channel_id
        return self.paired

    def handle_attempt(self, inbound: Any) -> str | None:
        self.attempts.append(inbound.text)
        if "pair CODE" in inbound.text:
            self.paired = True
            return "Paired."
        return None


def _message(
    message_id: str,
    *,
    user_id: str = "user-1",
    channel_id: str = "dm-1",
    guild_id: str | None = None,
    text: str = "hello",
    bot: bool = False,
    referenced: str | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": message_id,
        "channel_id": channel_id,
        "guild_id": guild_id,
        "author": {"id": user_id, "bot": bot},
        "content": text,
    }
    if referenced:
        data["referenced_message"] = {"id": referenced}
    if thread_id:
        data["thread"] = {"id": thread_id}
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


class _StopAfter(threading.Event):
    def __init__(self, client: FakeClient) -> None:
        super().__init__()
        self._client = client

    def is_set(self) -> bool:
        return not self._client.events


def test_config_resolves_secret_ref_and_refuses_raw_tokens(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert config.resolve_bot_token(lambda key: "token-value") == "token-value"
    raw = _config(tmp_path, bot_token_ref="raw-token")  # noqa: S106 - refusal fixture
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
        base_config=base, home_root=tmp_path, data_root=tmp_path
    ).discord
    assert cfg.enabled is True
    assert cfg.guild_ids == ("guild-1",)
    assert cfg.mention_only is False


def test_normalize_dm_reply_and_thread() -> None:
    envelope = normalize_message(
        _message("m1", referenced="m0", thread_id="t1")["d"],
        bot_user_id="bot-1",
    )
    assert envelope is not None
    assert envelope.is_dm is True
    assert envelope.referenced_message_id == "m0"
    assert envelope.thread_id == "t1"
    assert chat_key(None, "dm-1", "t1") == "discord:dm-1:thread:t1"


def test_normalize_guild_mention_and_bot_ignore() -> None:
    envelope = normalize_message(
        _message("m1", guild_id="g1", text="<@bot-1> run it")["d"],
        bot_user_id="bot-1",
    )
    assert envelope is not None
    assert envelope.mentioned_bot is True
    assert envelope.text == "run it"
    assert normalize_message(_message("m2", bot=True)["d"], bot_user_id="bot-1") is None


def test_access_allows_only_allowlisted_mentioned_guild_messages(
    tmp_path: Path,
) -> None:
    policy = DiscordAccessPolicy(_config(tmp_path))
    allowed = DiscordInboundEnvelope(
        message_id="1",
        channel_id="c1",
        user_id="u1",
        text="x",
        guild_id="guild-1",
        mentioned_bot=True,
    )
    denied = DiscordInboundEnvelope(
        message_id="2",
        channel_id="c1",
        user_id="u1",
        text="x",
        guild_id="guild-1",
        mentioned_bot=False,
    )
    other = DiscordInboundEnvelope(
        message_id="3",
        channel_id="c1",
        user_id="u1",
        text="x",
        guild_id="guild-2",
        mentioned_bot=True,
    )
    empty_policy = DiscordAccessPolicy(_config(tmp_path, guild_ids=()))
    assert policy.evaluate(allowed).allowed is True
    assert policy.evaluate(denied).reason == "mention_required"
    assert policy.evaluate(other).reason == "guild_not_allowed"
    assert empty_policy.evaluate(allowed).reason == "guild_allowlist_missing"


def test_durable_dedupe_and_pairing_state(tmp_path: Path) -> None:
    state = DiscordStateStore(tmp_path / "state.db")
    try:
        state.remember_sent("o1", None, unknown=True)
        assert state.unknown_sends() == [{"outbox_id": "o1", "message_id": None}]
        state.reconcile_sent("o1", "m9")
        assert state.unknown_sends() == []
    finally:
        state.close()


def test_split_text_and_mentions() -> None:
    chunks = split_text("@everyone " + ("a" * 4500), limit=2000)
    assert len(chunks) == 3
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert sanitize_mentions("@here @everyone") == "@\u200bhere @\u200beveryone"


def test_delivery_retries_429_but_marks_5xx_unknown() -> None:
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

    client2 = FakeClient()

    def five_hundred(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise DiscordTransportError(503)

    client2.send_message = five_hundred  # type: ignore[method-assign]
    service2 = DiscordDeliveryService(client=client2, sleep_fn=lambda _: None)
    result = service2.deliver({"text": "x"}, {"channel_id": "c1"})
    assert result.unknown is True
    assert attempts["count"] == 2


def test_runner_dm_pairing_dispatch_and_durable_dedupe(tmp_path: Path) -> None:
    client = FakeClient()
    runtime = FakeRuntime()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    store = FakeStore()
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=runtime,
        client=client,
        state=state,
        store=store,
        pairing=pairing,
    )
    client.events = [
        _message("m1", text="pair CODE"),
        _message("m2", text="hello"),
        _message("m2", text="hello"),
        _message("m3", guild_id="guild-1", channel_id="c1", text="<@bot-1> hi"),
    ]
    runner.start(_StopAfter(client))
    assert client.sent[0]["text"] == "Paired."
    assert runtime.calls == []
    assert len(store.inbox) == 2
    assert client.closed is True


def test_runner_missing_content_intent_fails_startup(tmp_path: Path) -> None:
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=FakeClient(content_intent=False),
        state=DiscordStateStore(tmp_path / "state.db"),
    )
    with pytest.raises(
        DiscordContentIntentMissingError, match="Message Content Intent"
    ):
        runner.start(threading.Event())


def test_runner_ignores_unmentioned_guild_and_counts_reconnect(tmp_path: Path) -> None:
    client = FakeClient()
    runtime = FakeRuntime()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    pairing.paired = True
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=runtime,
        client=client,
        state=state,
        pairing=pairing,
    )
    client.events = [
        _message("m1", guild_id="guild-1", channel_id="c1", text="hello"),
        {"t": "RESUMED", "d": {}},
    ]
    runner.start(_StopAfter(client))
    assert runtime.calls == []
    assert state.reconnect_count() == 1
    assert runner.health()["unknown_sends"] == 0


def test_cli_status_and_pair(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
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
    save_config(base, str(config_path))
    assert main(["--config", str(config_path), "channel", "discord", "status"]) == 0
    status = capsys.readouterr().out
    assert "application_id: app" in status
    assert main(["--config", str(config_path), "channel", "discord", "pair"]) == 0
    assert "Pairing token:" in capsys.readouterr().out


def test_runner_leaves_new_inbox_for_worker_when_store_is_wired(tmp_path: Path) -> None:
    client = FakeClient()
    runtime = FakeRuntime()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    pairing.paired = True
    store = FakeStore()
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=runtime,
        client=client,
        state=state,
        store=store,
        pairing=pairing,
    )
    client.events = [_message("m1", text="hello")]
    runner.start(_StopAfter(client))
    assert runtime.calls == []
    assert next(iter(store.inbox.values()))["status"] == "new"


def test_status_redacts_raw_token_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "config.json"
    base = OpenMinionConfig()
    base.channels = {
        "discord": {
            "enabled": False,
            "application_id": "app",
            "bot_token_ref": "not-a-secret-reference",
            "state_sqlite_path": str(tmp_path / "state.db"),
        }
    }
    save_config(base, str(config_path))
    assert main(["--config", str(config_path), "channel", "discord", "status"]) == 0
    output = capsys.readouterr().out
    assert "not-a-secret-reference" not in output
    assert "token_ref: invalid" in output


def test_sdk_readiness_failure_raises() -> None:
    client = object.__new__(DiscordSdkClient)
    client._ready = threading.Event()
    client._loop = None
    client._client = None
    with pytest.raises(DiscordStartupError, match="did not become ready"):
        client._await_ready(timeout=0)


class FakePairingStore:
    def __init__(self, *, status: str = "active") -> None:
        self.status = status

    def resolve_principal(self, *, channel: str, subject_id: str) -> str | None:
        del channel, subject_id
        return "principal-1"

    def get_channel_subject(
        self, *, channel: str, subject_id: str
    ) -> dict[str, str] | None:
        del channel, subject_id
        return {"status": self.status}


def test_shared_pairing_adapter_and_binding_contract() -> None:
    from openminion.modules.controlplane.channels.discord.pairing import (
        ControlPlaneDiscordPairing,
        DiscordPairingAdapter,
    )
    from openminion.modules.controlplane.contracts.models import InboundMessage

    adapter = DiscordPairingAdapter()
    inbound = InboundMessage(
        user_key="discord:u1",
        chat_key="discord:g1:c1",
        text="/openminion pair TOKEN",
        channel="discord",
        user_id="u1",
        chat_id="c1",
        metadata={"guild_id": "g1"},
    )
    attempt = adapter.extract_pairing_attempt(inbound)
    assert attempt is not None
    assert attempt.token == "TOKEN"  # noqa: S105 - one-time code fixture
    assert attempt.account_id == "discord:u1"
    assert attempt.chat_type == "channel"

    pairing = ControlPlaneDiscordPairing(service=object(), store=FakePairingStore())
    assert pairing.is_paired(user_id="u1", channel_id="c1") is True
    denied = ControlPlaneDiscordPairing(
        service=object(), store=FakePairingStore(status="inactive")
    )
    assert denied.is_paired(user_id="u1", channel_id="c1") is False


def test_state_supports_cross_thread_supervisor_access(tmp_path: Path) -> None:
    state = DiscordStateStore(tmp_path / "state.db")
    errors: list[Exception] = []

    def worker() -> None:
        try:
            state.remember_sent("o1", "m1")
            assert state.reconnect_count() == 0
        except Exception as exc:  # pragma: no cover - assertion path captured
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert errors == []
    state.close()


def test_delivery_preserves_canonical_outbox_identity(tmp_path: Path) -> None:
    from openminion.modules.controlplane.contracts.models import DeliveryContext

    client = FakeClient()
    state = DiscordStateStore(tmp_path / "state.db")
    service = DiscordDeliveryService(client=client, state_store=state)
    result = service.deliver(
        {"text": "hello"},
        DeliveryContext(
            channel="discord", chat_id="c1", reply_to="m1", outbox_id="canonical-1"
        ),
    )
    assert result.outbox_id == "canonical-1"
    state.close()


class _UnknownChannel:
    contract_version = "1"
    channel_id = "discord"

    def deliver(self, payload: object, ctx: object) -> object:
        del payload, ctx
        from openminion.modules.controlplane.channels.discord.models import (
            DiscordDeliveryResult,
        )

        return DiscordDeliveryResult(ok=False, unknown=True)


class _OutboxStore:
    def __init__(self) -> None:
        self.retried: list[str] = []
        self.sent: list[str] = []

    def claim_outbox(self, *, lock_owner: str) -> dict[str, object]:
        del lock_owner
        return {
            "outbox_id": "canonical-1",
            "channel": "discord",
            "chat_id": "c1",
            "thread_id": None,
            "reply_to": None,
            "payload_json": '{"text": "hello"}',
        }

    def mark_outbox_retry(
        self, outbox_id: str, *, error: str, max_attempts: int, max_backoff_s: int
    ) -> str:
        del error, max_attempts, max_backoff_s
        self.retried.append(outbox_id)
        return "dead"

    def mark_outbox_sent(self, outbox_id: str) -> None:
        self.sent.append(outbox_id)


class _Registry:
    contract_version = "v1"

    def register(self, adapter: object) -> None:
        del adapter

    def get(self, channel_id: str) -> object:
        del channel_id
        return _UnknownChannel()

    def start_all(self) -> dict[str, object]:
        return {}

    def stop_all(self) -> dict[str, object]:
        return {}

    def health(self) -> dict[str, object]:
        return {}

    def list(self) -> list[str]:
        return ["discord"]


def test_outbox_worker_does_not_mark_unknown_delivery_sent() -> None:
    from openminion.modules.controlplane.runtime.worker.outbox import OutboxWorker

    store = _OutboxStore()
    worker = OutboxWorker(store=store, registry=_Registry(), max_attempts=1)
    result = worker.run_once()
    assert result is not None
    assert result["status"] == "dead"
    assert store.retried == ["canonical-1"]
    assert store.sent == []


def test_real_outbox_store_persists_unknown_and_healthy_neighbor(
    tmp_path: Path,
) -> None:
    from openminion.modules.controlplane.interfaces import (
        CONTROLPLANE_INTERFACE_VERSION,
    )
    from openminion.modules.controlplane.runtime.channels import ChannelRegistry
    from openminion.modules.controlplane.runtime.worker.outbox import OutboxWorker
    from openminion.modules.controlplane.storage.sqlite import SQLiteControlPlaneStore

    class OutcomeChannel:
        contract_version = CONTROLPLANE_INTERFACE_VERSION
        channel_id = "discord"

        def __init__(self) -> None:
            self.outcome: Any = None

        def start(self, stop_event: Any | None = None) -> None:
            del stop_event

        def stop(self) -> None:
            return None

        def deliver(self, payload: dict[str, Any], ctx: Any) -> Any:
            del payload, ctx
            return self.outcome

        def health(self) -> dict[str, Any]:
            return {"ok": True}

    store = SQLiteControlPlaneStore(str(tmp_path / "controlplane.db"))
    channel = OutcomeChannel()
    registry = ChannelRegistry()
    registry.register(channel)
    unknown_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "a"}
    )
    channel.outcome = __import__(
        "openminion.modules.controlplane.channels.discord.models",
        fromlist=["DiscordDeliveryResult"],
    ).DiscordDeliveryResult(ok=False, unknown=True, error_code="http_503")
    worker = OutboxWorker(store=store, registry=registry)
    result = worker.run_once()
    assert result is not None and result["status"] == "unknown"
    row = store.get_outbox(unknown_id)
    assert row is not None
    assert row["status"] == "unknown"
    assert "http_503" in str(row["last_error"])

    healthy_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "b"}
    )
    channel.outcome = __import__(
        "openminion.modules.controlplane.channels.discord.models",
        fromlist=["DiscordDeliveryResult"],
    ).DiscordDeliveryResult(ok=True, message_id="m2")
    result = worker.run_once()
    assert result is not None and result["status"] == "sent"
    healthy = store.get_outbox(healthy_id)
    assert healthy is not None
    assert healthy["status"] == "sent"
    store.close()


def test_delivery_distinguishes_rejection_rate_limit_and_unknown() -> None:
    rejection = FakeClient()

    def forbidden(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise DiscordTransportError(403)

    rejection.send_message = forbidden  # type: ignore[method-assign]
    rejected = DiscordDeliveryService(client=rejection).deliver(
        {"text": "x"}, {"channel_id": "c1"}
    )
    assert rejected.ok is False
    assert rejected.unknown is False
    assert rejected.retryable is False
    assert rejected.error_code == "http_403"

    limited = FakeClient()

    def rate_limited(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise DiscordTransportError(429, retry_after=0.0)

    limited.send_message = rate_limited  # type: ignore[method-assign]
    rate = DiscordDeliveryService(client=limited, sleep_fn=lambda _: None).deliver(
        {"text": "x"}, {"channel_id": "c1"}
    )
    assert rate.ok is False
    assert rate.unknown is False
    assert rate.retryable is True
    assert rate.error_code == "rate_limited"
