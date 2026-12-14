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
    DiscordDeliveryResult,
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
        self.followups: list[dict[str, Any]] = []
        self.discarded: list[str] = []
        self.fail_followup = False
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

    def send_interaction_followup(
        self, interaction_id: str, token: str, text: str
    ) -> None:
        if self.fail_followup:
            raise DiscordTransportError(0, unknown=True)
        self.followups.append({"id": interaction_id, "token": token, "text": text})

    def discard_interaction(self, interaction_id: str) -> None:
        self.discarded.append(interaction_id)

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
    client._connection_error = None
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

    class _Audit:
        def __init__(self) -> None:
            self.events: list[str] = []

        def log(self, event: str, **payload: Any) -> None:
            del payload
            self.events.append(event)

    audit = _Audit()
    store = SQLiteControlPlaneStore(str(tmp_path / "controlplane.db"))
    channel = OutcomeChannel()
    registry = ChannelRegistry()
    registry.register(channel)
    unknown_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "a"}
    )
    channel.outcome = DiscordDeliveryResult(
        ok=False, unknown=True, error_code="http_503"
    )
    worker = OutboxWorker(store=store, registry=registry, audit_logger=audit)
    result = worker.run_once()
    assert result is not None and result["status"] == "unknown"
    assert "cp.delivery.unknown" in audit.events
    row = store.get_outbox(unknown_id)
    assert row is not None
    assert row["status"] == "unknown"
    assert "http_503" in str(row["last_error"])

    healthy_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "b"}
    )
    channel.outcome = DiscordDeliveryResult(ok=True, message_id="m2")
    result = worker.run_once()
    assert result is not None and result["status"] == "sent"
    healthy = store.get_outbox(healthy_id)
    assert healthy is not None
    assert healthy["status"] == "sent"
    dead_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "c"}
    )
    channel.outcome = DiscordDeliveryResult(
        ok=False, retryable=False, error_code="http_403"
    )
    result = worker.run_once()
    assert result is not None and result["status"] == "dead"
    dead = store.get_outbox(dead_id)
    assert dead is not None
    assert dead["status"] == "dead"
    assert "cp.delivery.failed" in audit.events
    assert "cp.outbox.deadletter" in audit.events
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


def test_delivery_treats_timeout_as_unknown_not_rejection() -> None:
    client = FakeClient()

    def timed_out(
        channel_id: str, text: str, *, reply_to: str | None = None
    ) -> dict[str, Any]:
        del channel_id, text, reply_to
        raise TimeoutError("gateway future timed out")

    client.send_message = timed_out  # type: ignore[method-assign]
    result = DiscordDeliveryService(client=client).deliver(
        {"text": "hello"}, {"channel_id": "c1"}
    )
    assert result.ok is False
    assert result.unknown is True
    assert result.error_code == "transport"


def test_partial_two_chunk_rate_limit_is_not_replayed(tmp_path: Path) -> None:
    from openminion.modules.controlplane.interfaces import (
        CONTROLPLANE_INTERFACE_VERSION,
    )
    from openminion.modules.controlplane.runtime.channels import ChannelRegistry
    from openminion.modules.controlplane.runtime.worker.outbox import OutboxWorker
    from openminion.modules.controlplane.storage.sqlite import SQLiteControlPlaneStore

    calls: list[str] = []
    client = FakeClient()

    def send(
        channel_id: str, text: str, *, reply_to: str | None = None
    ) -> dict[str, Any]:
        del channel_id, reply_to
        calls.append(text)
        if text == "b" * 10:
            raise DiscordTransportError(429, retry_after=0.0)
        return {"message_id": "m-first"}

    client.send_message = send  # type: ignore[method-assign]
    service = DiscordDeliveryService(client=client, sleep_fn=lambda _: None)

    class DeliveryChannel:
        contract_version = CONTROLPLANE_INTERFACE_VERSION
        channel_id = "discord"

        def start(self, stop_event: Any | None = None) -> None:
            del stop_event

        def stop(self) -> None:
            return None

        def deliver(self, payload: dict[str, Any], ctx: Any) -> Any:
            return service.deliver(payload, ctx)

        def health(self) -> dict[str, Any]:
            return {"ok": True}

    class _Audit:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, Any]]] = []

        def log(self, event: str, **payload: Any) -> None:
            self.events.append((event, payload))

    audit = _Audit()
    store = SQLiteControlPlaneStore(str(tmp_path / "partial.db"))
    registry = ChannelRegistry()
    registry.register(DeliveryChannel())
    outbox_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "a" * 2000 + "b" * 10}
    )
    worker = OutboxWorker(
        store=store, registry=registry, max_attempts=3, audit_logger=audit
    )
    result = worker.run_once()
    assert result is not None and result["status"] == "unknown"
    row = store.get_outbox(outbox_id)
    assert row is not None
    assert row["status"] == "unknown"
    assert "partial_after_1_chunks:rate_limited" in str(row["last_error"])
    assert calls == ["a" * 2000, "b" * 10, "b" * 10, "b" * 10]
    unknown_events = [e for e in audit.events if e[0] == "cp.delivery.unknown"]
    assert unknown_events
    assert unknown_events[0][1]["completed_chunks"] == 1
    assert unknown_events[0][1]["reason"] == "partial_after_1_chunks:rate_limited"
    assert worker.run_once() is None
    store.close()


def test_sdk_future_timeout_is_ambiguous_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openminion.modules.controlplane.channels.discord import sdk_client
    from openminion.modules.controlplane.channels.discord.sdk_client import (
        DiscordSdkClient,
    )

    class _Future:
        def result(self, timeout: int) -> dict[str, Any]:
            del timeout
            raise TimeoutError("future timed out")

    def fake_run(coro: Any, loop: Any) -> _Future:
        del loop
        coro.close()
        return _Future()

    class _Discord:
        HTTPException = RuntimeError

    monkeypatch.setattr(sdk_client.asyncio, "run_coroutine_threadsafe", fake_run)
    client = object.__new__(DiscordSdkClient)
    client._loop = object()
    client._discord = _Discord()
    with pytest.raises(DiscordTransportError) as captured:
        client.send_message("1", "hello")
    assert captured.value.status == 0
    assert captured.value.unknown is True


def test_foreground_runtime_surfaces_listener_failure_and_stops() -> None:
    from openminion.cli.commands.channel_discord import DiscordForegroundRuntime
    from openminion.services.runtime.channel_supervisor import (
        ChannelRuntimeSupervisor,
    )

    class FailingAdapter:
        stopped = False

        def start(self, stop_event: Any | None = None) -> None:
            del stop_event
            raise RuntimeError("listener failed")

        def stop(self) -> None:
            self.stopped = True

    class Channels:
        def __init__(self) -> None:
            self.adapter = FailingAdapter()

        def names(self) -> list[str]:
            return ["discord"]

        def get(self, channel_id: str) -> Any:
            del channel_id
            return self.adapter

    channels = Channels()
    supervisor = ChannelRuntimeSupervisor(channels=channels, channel_ids=["discord"])
    runtime = DiscordForegroundRuntime(supervisor=supervisor)
    with pytest.raises(RuntimeError, match="listener failed"):
        runtime.start()
    runtime.stop()
    assert channels.adapter.stopped is True


def _fake_discord_module(*, start_error: BaseException | None) -> Any:
    from types import SimpleNamespace

    class DiscordException(Exception):  # noqa: N818 - mirrors discord.py name
        pass

    class Client:
        def __init__(self, *, intents: Any, application_id: Any) -> None:
            del application_id
            self.intents = intents
            self.user = SimpleNamespace(id=1)
            self.guilds: list[Any] = []
            self.closed = False

        def event(self, fn: Any) -> Any:
            return fn

        async def start(self, token: str) -> None:
            del token
            if start_error is not None:
                raise start_error

        async def close(self) -> None:
            self.closed = True

    class Intents:
        @staticmethod
        def default() -> Any:
            return SimpleNamespace(message_content=True, members=False)

    class _Group:
        def __init__(self, *, name: str, description: str) -> None:
            del name, description
            self.commands: list[Any] = []

        def add_command(self, command: Any) -> None:
            self.commands.append(command)

    class _Command:
        def __init__(self, *, name: str, description: str, callback: Any) -> None:
            del name, description, callback

    class _Tree:
        def __init__(self, client: Any) -> None:
            del client
            self.synced: list[Any] = []
            self.added: list[Any] = []

        def add_command(self, command: Any, *, guild: Any = None) -> None:
            self.added.append((command, guild))

        async def sync(self, *, guild: Any = None) -> None:
            self.synced.append(guild)

    return SimpleNamespace(
        Intents=Intents,
        Client=Client,
        DiscordException=DiscordException,
        HTTPException=DiscordException,
        MessageReference=SimpleNamespace,
        Object=lambda *, id: SimpleNamespace(id=id),
        app_commands=SimpleNamespace(CommandTree=_Tree, Group=_Group, Command=_Command),
    )


def test_sdk_connect_propagates_worker_thread_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    fake = _fake_discord_module(start_error=RuntimeError("bad gateway token"))
    monkeypatch.setitem(sys.modules, "discord", fake)
    client = DiscordSdkClient(token="not-a-token")  # noqa: S106
    with pytest.raises(DiscordStartupError, match="bad gateway token"):
        client.connect()
    assert client._client.closed is True
    assert client._loop.is_closed() is False
    client.close()
    assert client._loop.is_closed() is True
    client.close()


def test_runner_propagates_connection_error_and_closes(tmp_path: Path) -> None:
    client = FakeClient()
    client.events = [{"t": "CONNECTION_ERROR", "d": {"error": "gateway closed"}}]
    state = DiscordStateStore(tmp_path / "state.db")
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=state,
        pairing=FakePairing(),
    )
    with pytest.raises(DiscordStartupError, match="gateway closed"):
        runner.start(threading.Event())
    assert client.closed is True


def test_foreground_cli_cleans_up_failed_sdk_runner(tmp_path: Path) -> None:
    from openminion.cli.commands.channel_discord import DiscordForegroundRuntime
    from openminion.services.runtime.channel_supervisor import (
        ChannelRuntimeSupervisor,
    )

    client = FakeClient()
    client.events = [{"t": "CONNECTION_ERROR", "d": {"error": "gateway closed"}}]
    state = DiscordStateStore(tmp_path / "state.db")
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=state,
        pairing=FakePairing(),
    )

    class Channels:
        def names(self) -> list[str]:
            return ["discord"]

        def get(self, channel_id: str) -> Any:
            del channel_id
            return runner

    supervisor = ChannelRuntimeSupervisor(channels=Channels(), channel_ids=["discord"])
    foreground = DiscordForegroundRuntime(supervisor=supervisor)
    with pytest.raises(RuntimeError, match="gateway closed"):
        foreground.start()
    foreground.stop()
    assert client.closed is True


def test_legacy_dict_success_and_inmemory_unknown_outcomes(tmp_path: Path) -> None:
    from openminion.modules.controlplane.interfaces import (
        CONTROLPLANE_INTERFACE_VERSION,
    )
    from openminion.modules.controlplane.runtime.channels import ChannelRegistry
    from openminion.modules.controlplane.runtime.store import InMemoryControlPlaneStore
    from openminion.modules.controlplane.runtime.worker.outbox import OutboxWorker
    from openminion.modules.controlplane.storage.sqlite import SQLiteControlPlaneStore

    class LegacyChannel:
        contract_version = CONTROLPLANE_INTERFACE_VERSION
        channel_id = "discord"

        def start(self, stop_event: Any | None = None) -> None:
            del stop_event

        def stop(self) -> None:
            return None

        def deliver(self, payload: dict[str, Any], ctx: Any) -> Any:
            del payload, ctx
            return {"message_id": "legacy-1"}

        def health(self) -> dict[str, Any]:
            return {"ok": True}

    store = SQLiteControlPlaneStore(str(tmp_path / "legacy.db"))
    registry = ChannelRegistry()
    registry.register(LegacyChannel())
    legacy_id = store.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "x"}
    )
    worker = OutboxWorker(store=store, registry=registry)
    result = worker.run_once()
    assert result is not None and result["status"] == "sent"
    assert store.get_outbox(legacy_id)["status"] == "sent"
    store.close()

    memory = InMemoryControlPlaneStore()
    memory_id = memory.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "x"}
    )
    memory.mark_outbox_unknown(memory_id, error="http_503")
    assert memory.get_outbox(memory_id)["status"] == "unknown"
    dead_id = memory.enqueue_outbox(
        channel="discord", chat_id="c1", payload={"text": "y"}
    )
    memory.mark_outbox_dead(dead_id, error="http_403")
    assert memory.get_outbox(dead_id)["status"] == "dead"


def test_sdk_healthy_close_stops_loop_and_is_repeatable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import sys
    from types import SimpleNamespace

    class Client:
        def __init__(self, *, intents: Any, application_id: Any) -> None:
            del intents, application_id
            self.user = SimpleNamespace(id=1)
            self.guilds: list[Any] = []
            self.closed = False
            self._close_event: asyncio.Event | None = None
            self._ready_handlers: list[Any] = []

        def event(self, fn: Any) -> Any:
            self._ready_handlers.append(fn)
            return fn

        async def start(self, token: str) -> None:
            del token
            self._close_event = asyncio.Event()
            for handler in self._ready_handlers:
                if handler.__name__ == "on_ready":
                    await handler()
            await self._close_event.wait()

        async def close(self) -> None:
            self.closed = True
            if self._close_event is not None:
                self._close_event.set()

    class Intents:
        @staticmethod
        def default() -> Any:
            return SimpleNamespace(message_content=True, members=False)

    class DiscordException(Exception):  # noqa: N818 - mirrors discord.py name
        pass

    class _Group:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def add_command(self, command: Any) -> None:
            del command

    class _Command:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

    class _Tree:
        def __init__(self, client: Any) -> None:
            del client

        def add_command(self, command: Any, *, guild: Any = None) -> None:
            del command, guild

        async def sync(self, *, guild: Any = None) -> None:
            del guild

    fake = SimpleNamespace(
        Intents=Intents,
        Client=Client,
        DiscordException=DiscordException,
        HTTPException=DiscordException,
        MessageReference=SimpleNamespace,
        Object=lambda *, id: SimpleNamespace(id=id),
        app_commands=SimpleNamespace(CommandTree=_Tree, Group=_Group, Command=_Command),
    )
    monkeypatch.setitem(sys.modules, "discord", fake)
    client = DiscordSdkClient(token="test")  # noqa: S106
    client.connect()
    assert client._client.closed is False
    client.close()
    assert client._client.closed is True
    assert client._loop.is_closed() is True
    assert client._thread is not None and not client._thread.is_alive()
    client.close()


class SlashClient(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.deferred: list[tuple[str, str]] = []

    def defer_interaction(self, interaction_id: str, token: str) -> None:
        self.deferred.append((interaction_id, token))


def _slash_event(
    interaction_id: str = "i1",
    *,
    command: str = "status",
    guild_id: str | None = "guild-1",
    channel_id: str = "c1",
    user_id: str = "user-1",
    option: str = "",
) -> dict[str, Any]:
    options = [{"name": command, "type": 1}]
    if option:
        options[0]["options"] = [{"name": "code", "type": 3, "value": option}]
    return {
        "t": "INTERACTION_CREATE",
        "d": {
            "id": interaction_id,
            "token": "interaction-token",
            "type": 2,
            "guild_id": guild_id,
            "channel_id": channel_id,
            "member": {"user": {"id": user_id}},
            "data": {"name": "openminion", "options": options},
        },
    }


def test_slash_normalization_and_handling(tmp_path: Path) -> None:
    client = SlashClient()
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
    client.events = [_slash_event("i1", command="status")]
    runner.start(_StopAfter(client))
    assert client.deferred == [("i1", "interaction-token")]
    assert len(runtime.calls) == 1
    assert client.followups[-1]["text"] == "reply to /status"


def test_slash_rejects_empty_guild_allowlist(tmp_path: Path) -> None:
    client = SlashClient()
    runtime = FakeRuntime()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    pairing.paired = True
    runner = DiscordRunner(
        config=_config(tmp_path, guild_ids=()),
        runtime=runtime,
        client=client,
        state=state,
        pairing=pairing,
    )
    client.events = [_slash_event("i1", guild_id="guild-1")]
    runner.start(_StopAfter(client))
    assert client.deferred == []
    assert runtime.calls == []


def test_slash_pair_uses_shared_pairing_adapter(tmp_path: Path) -> None:
    client = SlashClient()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=state,
        pairing=pairing,
    )
    client.events = [
        _slash_event(
            "i1", command="pair", option="CODE", guild_id=None, channel_id="dm-1"
        )
    ]
    runner.start(_StopAfter(client))
    assert pairing.paired is True
    assert pairing.attempts
    assert client.followups[-1]["text"] == "Paired."


def test_slash_requires_shared_pairing_for_non_pair_commands(tmp_path: Path) -> None:
    client = SlashClient()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    store = FakeStore()
    runtime = FakeRuntime()
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=runtime,
        client=client,
        state=state,
        store=store,
        pairing=pairing,
    )
    client.events = [_slash_event("i1", command="status")]
    runner.start(_StopAfter(client))
    assert store.inbox == {}
    assert runtime.calls == []
    assert client.discarded == ["i1"]


def test_slash_dm_pairing_disabled_is_refused(tmp_path: Path) -> None:
    client = SlashClient()
    state = DiscordStateStore(tmp_path / "state.db")
    pairing = FakePairing()
    pairing.paired = True
    store = FakeStore()
    runner = DiscordRunner(
        config=_config(tmp_path, dm_pairing_enabled=False),
        runtime=FakeRuntime(),
        client=client,
        state=state,
        store=store,
        pairing=pairing,
    )
    client.events = [
        _slash_event("i1", command="status", guild_id=None, channel_id="dm-1")
    ]
    runner.start(_StopAfter(client))
    assert store.inbox == {}
    assert client.deferred == []
    assert client.discarded == ["i1"]


def test_unrecognized_interaction_is_discarded(tmp_path: Path) -> None:
    client = SlashClient()
    pairing = FakePairing()
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=DiscordStateStore(tmp_path / "state.db"),
        store=FakeStore(),
        pairing=pairing,
    )
    event = _slash_event("i9")
    event["d"]["data"] = {"name": "other", "options": []}
    client.events = [event]
    runner.start(_StopAfter(client))
    assert client.discarded == ["i9"]
    assert client.followups == []


def test_slash_pair_handler_failure_responds_without_crash(tmp_path: Path) -> None:
    client = SlashClient()
    pairing = FakePairing()
    pairing.paired = True

    class _FailingPair(FakePairing):
        def handle_attempt(self, inbound: Any) -> str | None:
            raise RuntimeError("pair store unavailable")

    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=DiscordStateStore(tmp_path / "state.db"),
        store=FakeStore(),
        pairing=_FailingPair(),
    )
    client.events = [
        _slash_event(
            "i2", command="pair", option="CODE", guild_id=None, channel_id="dm-1"
        )
    ]
    runner.start(_StopAfter(client))
    assert client.followups[-1]["text"] == "Pairing failed. Try again."


def test_slash_followup_failure_is_reported_not_retried(tmp_path: Path) -> None:
    client = SlashClient()
    client.fail_followup = True
    pairing = FakePairing()
    pairing.paired = True
    runtime = FakeRuntime()
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=runtime,
        client=client,
        state=DiscordStateStore(tmp_path / "state.db"),
        store=FakeStore(),
        pairing=pairing,
    )
    client.events = [_slash_event("i3", command="status")]
    runner.start(_StopAfter(client))
    assert len(runtime.calls) == 1
    assert client.followups == []


def _sdk_with_interaction(monkeypatch: pytest.MonkeyPatch, interaction: Any) -> Any:
    import asyncio
    from types import SimpleNamespace

    from openminion.modules.controlplane.channels.discord import sdk_client
    from openminion.modules.controlplane.channels.discord.sdk_client import (
        DiscordSdkClient,
    )

    class HTTPException(Exception):  # noqa: N818 - mirrors discord.py name
        pass

    class _Done:
        def __init__(self, error: BaseException | None) -> None:
            self._error = error

        def result(self, timeout: int) -> None:
            del timeout
            if self._error is not None:
                raise self._error

    def fake_run(coro: Any, loop: Any) -> _Done:
        del loop
        try:
            asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - captures SDK coroutine result
            return _Done(exc)
        return _Done(None)

    monkeypatch.setattr(sdk_client.asyncio, "run_coroutine_threadsafe", fake_run)
    client = object.__new__(DiscordSdkClient)
    client._discord = SimpleNamespace(HTTPException=HTTPException)
    client._loop = object()
    client._interactions = {"i1": interaction}
    return client


def test_sdk_interaction_http_failures_raise_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    client = _sdk_with_interaction(monkeypatch, None)
    http_error = client._discord.HTTPException

    class _Response:
        async def defer(self, **kwargs: Any) -> None:
            del kwargs
            raise http_error("defer rejected")

    class _Followup:
        async def send(self, **kwargs: Any) -> None:
            del kwargs
            raise http_error("followup rejected")

    interaction = SimpleNamespace(response=_Response(), followup=_Followup())
    client._interactions["i1"] = interaction
    with pytest.raises(DiscordTransportError):
        client.defer_interaction("i1", "token")
    assert "i1" not in client._interactions

    client._interactions["i1"] = interaction
    with pytest.raises(DiscordTransportError):
        client.send_interaction_followup("i1", "token", "reply")
    assert "i1" not in client._interactions


def test_interaction_failure_audit_preserves_identity_and_outcome(
    tmp_path: Path,
) -> None:
    class _Audit:
        def __init__(self) -> None:
            self.events: list[dict[str, Any]] = []

        def emit(self, event: str, **payload: Any) -> None:
            self.events.append({"event": event, **payload})

    audit = _Audit()
    client = SlashClient()
    client.fail_followup = True
    pairing = FakePairing()
    pairing.paired = True
    runner = DiscordRunner(
        config=_config(tmp_path),
        runtime=FakeRuntime(),
        client=client,
        state=DiscordStateStore(tmp_path / "state.db"),
        store=FakeStore(),
        pairing=pairing,
        audit_logger=audit,
    )
    client.events = [_slash_event("i7", command="status")]
    runner.start(_StopAfter(client))
    failures = [
        event
        for event in audit.events
        if event["event"] == "cp.discord.interaction.failed"
    ]
    assert failures
    assert failures[-1]["outcome"] == "error"
    assert failures[-1]["severity"] == "error"
    assert failures[-1]["details"]["message_id"] == "i7"
    assert failures[-1]["details"]["interaction_id"] == "i7"
