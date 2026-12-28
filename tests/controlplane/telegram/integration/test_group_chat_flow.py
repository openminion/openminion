from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.modules.controlplane.adapters.client import OpenMinionBrainClient
from openminion.modules.controlplane.channels.telegram import bot_api
from openminion.modules.controlplane.constants import DEFAULT_MINIMAL_SCOPES
from openminion.modules.controlplane.contracts.models import BrainClient
from openminion.modules.controlplane.runtime.dispatcher import ControlPlaneDispatcher
from openminion.modules.controlplane.runtime.router import Router
from openminion.modules.controlplane.runtime import EchoBrain
from openminion.modules.controlplane.runtime.worker.inbox import InboxWorker
from openminion.modules.controlplane.runtime.worker.outbox import OutboxWorker
from openminion.modules.controlplane.storage.sqlite import SQLiteControlPlaneStore
from openminion.modules.controlplane.channels.telegram.config import (
    AccessConfig,
    ActionsConfig,
    PairingConfig,
    PollingConfig,
    TelegramChannelConfig,
)
from openminion.modules.controlplane.channels.telegram.delivery import (
    TelegramDeliveryService,
)
from openminion.modules.controlplane.channels.telegram.polling import (
    TelegramPollingRunner,
)
from openminion.modules.runtime.sync import is_turn_cancelled
from openminion.services.runtime.composition import OpenMinionRuntime
from openminion.services.runtime.lifecycle import build_channel_registry

from tests.controlplane.telegram.integration.fixtures import (
    CapturingOutboundSender,
    MockCommandParser,
    MockCommandRegistry,
    attach_inbox_worker,
    attach_outbox_worker,
    drain_inbox,
    drain_outbox,
)
from tests.controlplane.telegram.integration.transports import (
    DeterministicTelegramTransport,
)
from tests.e2e import dependent_reads


ALLOWED_GROUP_ID = -100123
DENIED_GROUP_ID = -100999
GROUP_USER_ID = 777


class CapturingAuditLogger:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(
        self,
        event_type: str,
        *,
        outcome: str = "ok",
        severity: str = "info",
        details: dict[str, Any] | None = None,
        **extra_details: Any,
    ) -> None:
        event_details = dict(details or {})
        event_details.update(extra_details)
        self.events.append(
            {
                "event_type": event_type,
                "outcome": outcome,
                "severity": severity,
                "details": event_details,
            }
        )


def _inject_group_message(
    transport: DeterministicTelegramTransport,
    *,
    chat_id: int,
    user_id: int,
    text: str,
    message_id: int,
    topic: int | None = None,
) -> int:
    update = {
        "update_id": 0,
        "message": {
            "message_id": message_id,
            "from": {"id": user_id, "is_bot": False, "first_name": "Grp"},
            "chat": {"id": chat_id, "type": "supergroup", "title": "Test Group"},
            "date": int(time.time()),
            "text": text,
        },
    }
    if topic is not None:
        update["message"]["message_thread_id"] = topic
    return transport.api.enqueue_update(update)


def _build_runner(
    *,
    tmp_path,
    config: TelegramChannelConfig,
    transport: DeterministicTelegramTransport,
    audit: CapturingAuditLogger,
    brain_client: BrainClient,
) -> tuple[
    TelegramPollingRunner,
    CapturingOutboundSender,
    SQLiteControlPlaneStore,
    InboxWorker,
    OutboxWorker,
]:
    sqlite_store = SQLiteControlPlaneStore(str(tmp_path / "cp.db"))
    outbound = CapturingOutboundSender()
    router = Router(sqlite_store)
    runtime = ControlPlaneDispatcher(
        store=sqlite_store,
        router=router,
        parser=MockCommandParser(),
        command_registry=MockCommandRegistry(),
        brain_client=brain_client,
        outbound_sender=outbound,
        audit_logger=audit,
    )
    delivery = TelegramDeliveryService(
        api=transport.api,
        delivery_config=config.delivery,
        reply_config=config.reply,
    )
    runner = TelegramPollingRunner(
        config=config,
        api=transport.api,
        runtime=runtime,
        delivery=delivery,
        state_store=None,
        pairing_service=None,
        audit_logger=audit,
    )
    runner._api = transport.api
    runner._delivery._api = transport.api
    runner._initialized = True
    runner._bot_username = "testbot"
    runner._account_id = "telegram-bot:123456789"
    inbox_worker = attach_inbox_worker(runner, store=sqlite_store, audit_logger=audit)
    outbox_worker = attach_outbox_worker(runner, store=sqlite_store, audit_logger=audit)
    return runner, outbound, sqlite_store, inbox_worker, outbox_worker


def _group_config() -> TelegramChannelConfig:
    return TelegramChannelConfig(
        enabled=True,
        bot_token="test-token",
        mode="polling",
        polling=PollingConfig(
            timeout_seconds=1,
            limit=100,
            persist_offset=False,
            drop_pending_on_start=False,
        ),
        access=AccessConfig(
            # Spec uses these names; real AccessConfig fields:
            #   group_policy, allow_group_chat_ids, dm_policy
            dm_policy="deny",
            group_policy="allowlist",
            allow_group_chat_ids=[ALLOWED_GROUP_ID],
            # Happy-path text is plain (no command / no @mention); disable
            # mention gate so the message can reach the runtime dispatch.
            mention_only_in_groups=False,
        ),
        pairing=PairingConfig(enabled=False, mode="off"),
        actions=ActionsConfig(
            send_message=True,
            edit_message=False,
            reactions=False,
            inline_buttons=False,
        ),
    )


def test_group_chat_allowlisted_dispatches_and_denied_short_circuits(tmp_path) -> None:
    transport = DeterministicTelegramTransport(bot_token="test-token")
    audit = CapturingAuditLogger()
    runner, outbound, sqlite_store, inbox_worker, outbox_worker = _build_runner(
        tmp_path=tmp_path,
        config=_group_config(),
        transport=transport,
        audit=audit,
        brain_client=EchoBrain(),
    )

    try:
        _inject_group_message(
            transport,
            chat_id=ALLOWED_GROUP_ID,
            user_id=GROUP_USER_ID,
            text="hello group",
            message_id=1,
        )
        _inject_group_message(
            transport,
            chat_id=DENIED_GROUP_ID,
            user_id=GROUP_USER_ID,
            text="go away",
            message_id=2,
        )

        processed = runner.run_once()
        assert processed == 2
        drain_inbox(inbox_worker)
        drain_outbox(outbox_worker)

        outbound_texts = transport.get_outbound_texts()
        assert any("hello group" in t for t in outbound_texts), outbound_texts
        assert not any("go away" in t for t in outbound_texts), outbound_texts

        deny_events = [e for e in audit.events if e["event_type"] == "cp.access.deny"]
        assert len(deny_events) == 1, audit.events
        deny = deny_events[0]
        assert deny["outcome"] == "denied"
        assert deny["severity"] == "warning"
        deny_details = deny["details"]
        assert str(deny_details.get("reason")) == "group_allowlist_miss"
        assert str(deny_details.get("chat_id")) == str(DENIED_GROUP_ID)

        allow_events = [
            e
            for e in audit.events
            if e["event_type"] == "cp.access.allow"
            and str(e["details"].get("chat_id")) == str(ALLOWED_GROUP_ID)
        ]
        assert len(allow_events) == 1, audit.events

        assert outbound.get_all() == []
    finally:
        sqlite_store.close()


@pytest.mark.parametrize("missing", [False, True], ids=["success", "missing"])
def test_group_chat_dependent_reads(tmp_path, missing: bool) -> None:
    from openminion.services.runtime.controlplane import _runtime_factory

    config_path = dependent_reads.configure(tmp_path)
    if missing:
        (tmp_path / "workspace/a.txt").unlink()
    transport = DeterministicTelegramTransport(bot_token="test-token")
    with dependent_reads.observe_reads(tmp_path):
        brain = OpenMinionBrainClient(
            config_path=str(config_path),
            runtime_factory=_runtime_factory(
                home_root=tmp_path / "workspace", data_root=tmp_path / "data"
            ),
            deliver=False,
        )
        runner, outbound, store, inbox, outbox = _build_runner(
            tmp_path=tmp_path,
            config=_group_config(),
            transport=transport,
            audit=CapturingAuditLogger(),
            brain_client=brain,
        )
        try:
            _inject_group_message(
                transport,
                chat_id=ALLOWED_GROUP_ID,
                user_id=GROUP_USER_ID,
                text=dependent_reads.PROMPT,
                message_id=1,
            )
            assert runner.run_once() == 1
            drain_inbox(inbox)
            drain_outbox(outbox)
            replies = transport.get_outbound_texts()
            assert outbound.get_all() == []
        finally:
            store.close()
            brain.close()

    expected = dependent_reads.FAILURE if missing else dependent_reads.SUCCESS
    assert replies == [f"agent:default: {expected}"]
    dependent_reads.assert_reads(tmp_path, missing=missing)


def _build_cancel_runner(
    tmp_path, monkeypatch, mode, transport, run_once, *, send_message=True
):
    gateway = SimpleNamespace(run_once=run_once)
    runtime = SimpleNamespace(runtime_manager=SimpleNamespace(gateway=gateway))
    monkeypatch.setattr(
        OpenMinionRuntime, "from_config_path", lambda path, **kwargs: runtime
    )
    monkeypatch.setattr(bot_api, "TelegramBotAPI", lambda token: transport.api)
    config = OpenMinionConfig()
    config.enabled_channels = ["telegram"]
    config.channels = {
        "controlplane": {"openminion_enabled": True, "openminion_deliver": False},
        "telegram": {
            "enabled": True,
            "botToken": "test-token",
            "mode": mode,
            "actions": {"reactions": False, "sendMessage": send_message},
            "webhook": {"enabled": mode == "webhook", "secret": "test-secret"},
            "access": {
                "groupPolicy": "allowlist",
                "allowGroupChatIds": [ALLOWED_GROUP_ID],
                "mentionOnlyInGroups": False,
            },
        },
    }
    registry, components = build_channel_registry(
        config=config,
        home_root=tmp_path,
        data_root=tmp_path / "data",
        logger=logging.getLogger(__name__),
    )
    assert components is not None
    return registry.get("telegram"), components


def test_disabled_messages_stay_disabled_through_inbox(tmp_path, monkeypatch):
    transport = DeterministicTelegramTransport()

    async def run_once(**kwargs):
        return SimpleNamespace(body="no delivery")

    runner, components = _build_cancel_runner(
        tmp_path, monkeypatch, "polling", transport, run_once, send_message=False
    )
    try:
        components.identity_api.bind(
            principal_id=components.store.upsert_principal(),
            channel="telegram",
            subject_id=str(ALLOWED_GROUP_ID),
            scopes=DEFAULT_MINIMAL_SCOPES,
        )
        _inject_group_message(
            transport,
            chat_id=ALLOWED_GROUP_ID,
            user_id=GROUP_USER_ID,
            text="hello",
            message_id=1,
        )
        assert runner.run_once() == 1
        assert components.inbox_worker.run_once()["status"] == "done"
        drain_outbox(components.outbox_worker)
        assert transport.get_outbound_texts() == []
    finally:
        runner.stop()
        components.close()


@pytest.mark.parametrize(
    "mode,failure",
    [("polling", None), ("webhook", None), ("polling", "notice"), ("polling", "ack")],
)
def test_cancel_current_interrupts_only_the_active_sender_turn(
    tmp_path, monkeypatch, mode, failure
) -> None:
    started: Future[str] = Future()
    calls = []

    async def run_once(*, message, request_id, deliver, **kwargs):
        assert not deliver
        calls.append(message)
        if message == "first":
            started.set_result(request_id)
            async with asyncio.timeout(10):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    assert is_turn_cancelled()
                    calls.append("cancelled")
                    raise
        return SimpleNamespace(body="next reply")

    transport = DeterministicTelegramTransport()
    runner, components = _build_cancel_runner(
        tmp_path, monkeypatch, mode, transport, run_once
    )
    inbox = components.inbox_worker

    def bind(*extra_scopes):
        components.identity_api.bind(
            principal_id=principal,
            channel="telegram",
            subject_id=str(ALLOWED_GROUP_ID),
            scopes=(*DEFAULT_MINIMAL_SCOPES, *extra_scopes),
        )

    def send(message_id, text, sender=GROUP_USER_ID, topic=None):
        update_id = _inject_group_message(
            transport,
            chat_id=ALLOWED_GROUP_ID,
            user_id=sender,
            text=text,
            message_id=message_id,
            topic=topic,
        )
        if mode == "polling":
            assert runner.run_once() == 1
        else:
            (update,) = transport.api.get_updates(offset=update_id)
            result = runner.handle_webhook_update(update, secret_token="test-secret")
            assert result["success"], result

    try:
        assert isinstance(components.brain_client, OpenMinionBrainClient)
        principal = components.store.upsert_principal()
        bind("run.cancel")
        if failure == "notice":
            enqueue = components.store.enqueue_outbox

            def fail_notice(**kwargs):
                if kwargs["payload"].get("status") == "cancelled":
                    raise OSError("notice not delivered")
                return enqueue(**kwargs)

            monkeypatch.setattr(components.store, "enqueue_outbox", fail_notice)
        if mode == "webhook":
            _inject_group_message(
                transport,
                chat_id=ALLOWED_GROUP_ID,
                user_id=GROUP_USER_ID,
                text="/cancel current",
                message_id=0,
            )
            (stale,) = transport.api.get_updates()
        send(1, "first")
        with ThreadPoolExecutor(max_workers=1) as worker:
            turn = worker.submit(inbox.run_once)
            request_id = started.result(timeout=3)
            assert request_id
            send(2, f"/cancel {request_id}")
            send(3, "/cancel current", GROUP_USER_ID + 1)
            send(4, "/cancel current", topic=42)
            if mode == "webhook":
                assert runner.handle_webhook_update(stale, secret_token="test-secret")[
                    "success"
                ]
            bind()
            send(5, "/cancel current")
            assert "run.cancel" in transport.get_outbound_texts()[-1]
            bind("run.cancel")
            drain_outbox(components.outbox_worker)
            assert transport.get_outbound_texts().count(
                "No matching active turn."
            ) == 2 + (mode == "webhook")
            assert not turn.done()
            if failure == "ack":
                ack = components.store.ack_inbox

                def fail_ack(inbox_id):
                    raise OSError("ack failed")

                monkeypatch.setattr(components.store, "ack_inbox", fail_ack)
            send(6, "/cancel current")
            result = turn.result(timeout=3)
            if failure == "ack":
                monkeypatch.setattr(components.store, "ack_inbox", ack)
                assert (
                    components.store.get_inbox(result["inbox_id"])["status"] == "dead"
                )
            else:
                assert result["status"] == "done"
            assert calls == ["first", "cancelled"]
            session = components.store.resolve_session(
                f"telegram:{GROUP_USER_ID}", f"telegram:{ALLOWED_GROUP_ID}"
            )
            components.store.set_pending_clarify(session, {"clarify_id": "pending"})
            send(7, "/cancel current")
            assert (
                components.store.get_pending_clarify(session)["clarify_id"] == "pending"
            )
            send(8, "next")
            worker.submit(drain_inbox, inbox).result(timeout=3)
        drain_outbox(components.outbox_worker)
        assert calls == ["first", "cancelled", "next"]
        replies = transport.get_outbound_texts()
        assert replies.count("No matching active turn.") == 3 + (mode == "webhook")
        assert replies.count("Turn cancelled.") == (0 if failure else 1)
        assert replies.count("Cancellation requested for the current turn.") == 1
        assert replies.count("next reply") == 1
    finally:
        runner.stop()
        components.close()
