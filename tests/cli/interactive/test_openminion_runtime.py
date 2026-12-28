from __future__ import annotations

import asyncio
import contextlib
import io
import itertools
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from openminion.base.constants import (
    REPLY_BODY_FORM_CANONICAL,
    REPLY_BODY_FORM_KEY,
    REPLY_SENDER_KEY,
)
from openminion.base.channel.console import ConsoleChannel
from openminion.base.types import Message
from openminion.cli.parser.contracts import ensure_cli_component_compatibility
from openminion.cli.interactive.project_context import ProjectContextInfo
from openminion.cli.interactive.runtime import OpenMinionRuntime
from openminion.cli.interactive.runtime.messages import room_result_chat_messages
from openminion.cli.interactive.runtime.token_usage import RuntimeTokenUsageMixin
from openminion.cli.interactive.terminal import shell as terminal_shell
from openminion.cli.interactive.terminal.transcript import TerminalTranscript
from openminion.cli.presentation.models import MessageKind
from openminion.base.config.core import OpenMinionConfig
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore
from openminion.services.gateway.service import GatewayService


@dataclass
class _SessionRecord:
    id: str
    channel: str
    target: str
    status: str = "active"
    updated_at: str = "2026-03-21T00:00:00Z"
    session_key: str = ""
    metadata: dict[str, object] | None = None
    active_agent_id: str = ""
    owner_agent_id: str = ""


@dataclass
class _MessageRecord:
    id: str
    role: str
    body: str
    metadata: dict
    created_at: str


class _FakeSessions:
    def __init__(self) -> None:
        self._by_id: dict[str, _SessionRecord] = {}
        self._by_key: dict[tuple[str, str, str], str] = {}
        self._messages: dict[str, list[_MessageRecord]] = {}
        self._metadata: dict[str, dict[str, object]] = {}
        self._counter = 0
        self._events: dict[str, list[SimpleNamespace]] = {}
        self._participants: dict[tuple[str, str, str], SimpleNamespace] = {}

    def resolve_session(
        self,
        *,
        agent_id: str,
        channel: str,
        target: str,
        session_id: str | None = None,
        metadata: dict | None = None,
    ) -> _SessionRecord:
        if session_id:
            record = self._by_id.get(session_id)
            if record is None:
                record = _SessionRecord(
                    id=session_id,
                    channel=channel,
                    target=target,
                    active_agent_id=agent_id,
                    owner_agent_id=agent_id,
                )
                self._by_id[session_id] = record
                self._messages.setdefault(session_id, [])
                self._metadata.setdefault(session_id, dict(metadata or {}))
            return record

        key = (agent_id, channel, target)
        existing_id = self._by_key.get(key)
        if existing_id:
            return self._by_id[existing_id]

        self._counter += 1
        sid = f"sess-{self._counter:03d}"
        record = _SessionRecord(
            id=sid,
            channel=channel,
            target=target,
            active_agent_id=agent_id,
            owner_agent_id=agent_id,
        )
        self._by_id[sid] = record
        self._by_key[key] = sid
        self._messages.setdefault(sid, [])
        self._metadata.setdefault(sid, dict(metadata or {}))
        return record

    def create_room(
        self,
        *,
        channel: str,
        target: str,
        metadata: dict[str, object] | None = None,
    ) -> _SessionRecord:
        self._counter += 1
        session_id = f"room-{self._counter:03d}"
        record = _SessionRecord(
            id=session_id,
            channel=channel,
            target=target,
            session_key=f"room:{session_id}",
            metadata=dict(metadata or {}),
        )
        self._by_id[session_id] = record
        self._messages[session_id] = []
        self._metadata[session_id] = dict(metadata or {})
        return record

    def update_session_metadata(
        self, *, session_id: str, patch: dict[str, object]
    ) -> _SessionRecord:
        self._metadata.setdefault(session_id, {}).update(dict(patch))
        record = self._by_id[session_id]
        record.metadata = {**dict(record.metadata or {}), **dict(patch)}
        return record

    def get_session(self, session_id: str) -> _SessionRecord | None:
        return self._by_id.get(session_id)

    def add_participant(
        self,
        *,
        session_id: str,
        participant_type: str,
        participant_id: str,
        channel: str,
        role: str,
        display_name: str,
    ) -> SimpleNamespace:
        participant = SimpleNamespace(
            participant_type=participant_type,
            participant_id=participant_id,
            channel=channel,
            role=role,
            display_name=display_name,
            left_at=None,
        )
        self._participants[(session_id, participant_type, participant_id)] = participant
        return participant

    def get_participant(
        self, session_id: str, participant_type: str, participant_id: str
    ) -> SimpleNamespace | None:
        participant = self._participants.get(
            (session_id, participant_type, participant_id)
        )
        if participant is not None and participant.left_at is None:
            return participant
        return None

    def list_participants(self, session_id: str) -> list[SimpleNamespace]:
        return [
            participant
            for (
                stored_session_id,
                _type,
                _id,
            ), participant in self._participants.items()
            if stored_session_id == session_id and participant.left_at is None
        ]

    def remove_participant(
        self, *, session_id: str, participant_type: str, participant_id: str
    ) -> bool:
        participant = self.get_participant(session_id, participant_type, participant_id)
        if participant is None:
            return False
        participant.left_at = "left"
        return True

    def set_active_agent(self, *, session_id: str, agent_id: str) -> _SessionRecord:
        if self.get_participant(session_id, "agent", agent_id) is None:
            raise ValueError(f"Agent {agent_id!r} is not an active participant")
        record = self._by_id[session_id]
        record.active_agent_id = agent_id
        return record

    def list_sessions(
        self,
        *,
        limit: int = 100,
        newest_first: bool = True,
        agent_id: str | None = None,
        channel: str | None = None,
        target: str | None = None,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[_SessionRecord]:
        del newest_first, agent_id
        items = list(self._by_id.values())
        if channel:
            items = [item for item in items if item.channel == channel]
        if target:
            items = [item for item in items if item.target == target]
        if metadata_filter:
            items = [
                item
                for item in items
                if all(
                    (item.metadata or {}).get(key) == value
                    for key, value in metadata_filter.items()
                )
            ]
        return items[:limit]

    def list_messages(
        self, *, session_id: str, limit: int = 100, **_: object
    ) -> list[_MessageRecord]:
        return list(self._messages.get(session_id, []))[:limit]

    def add_message(
        self, session_id: str, *, role: str, body: str, metadata: dict | None = None
    ) -> None:
        entries = self._messages.setdefault(session_id, [])
        mid = f"m-{len(entries) + 1}"
        entries.append(
            _MessageRecord(
                id=mid,
                role=role,
                body=body,
                metadata=dict(metadata or {}),
                created_at="2026-03-21T10:21:00Z",
            )
        )

    def add_event(self, session_id: str, event_type: str, payload: dict) -> None:
        self._events.setdefault(session_id, []).insert(
            0,
            SimpleNamespace(event_type=event_type, payload=dict(payload)),
        )

    def list_events(self, *, session_id: str, **_: object) -> list[SimpleNamespace]:
        return list(self._events.get(session_id, []))

    def close_session(self, *, session_id: str, reason: str) -> None:
        del reason
        self._by_id[session_id].status = "closed"


class _FakeContextTraceStore:
    def __init__(self) -> None:
        self._events: dict[str, list[SimpleNamespace]] = {}
        self.requests: list[str] = []

    def add_event(self, session_id: str, event_type: str, payload: dict) -> None:
        self._events.setdefault(session_id, []).insert(
            0,
            SimpleNamespace(event_type=event_type, payload=dict(payload)),
        )

    def list_events(
        self,
        session_id: str,
        *,
        event_type: str | None = None,
        limit: int = 100,
        **_: object,
    ) -> list[SimpleNamespace]:
        self.requests.append(session_id)
        events = self._events.get(session_id, [])
        if event_type:
            events = [event for event in events if event.event_type == event_type]
        return list(events[:limit])


class _FakeGateway:
    def __init__(self, name: str, sessions: _FakeSessions) -> None:
        self._name = name
        self._sessions = sessions
        self.calls: list[dict[str, object]] = []
        self.metadata: dict[str, str] = {}
        self.progress_events: list[dict[str, object]] = []
        self.closed_sessions: list[tuple[str, str]] = []
        self.released_sessions: list[str] = []

    @property
    def agent_id(self) -> str:
        return self._name

    def close_session(self, session_id: str, *, reason: str) -> None:
        self.closed_sessions.append((session_id, reason))
        self._sessions.close_session(session_id=session_id, reason=reason)

    def release_session(self, session_id: str) -> None:
        self.released_sessions.append(session_id)

    async def handle_message(
        self,
        *,
        channel: str,
        target: str,
        body: str,
        session_id: str,
        inbound_metadata=None,
        progress_callback=None,
    ) -> Message:
        self.calls.append(
            {
                "channel": channel,
                "target": target,
                "body": body,
                "session_id": session_id,
                "inbound_metadata": dict(inbound_metadata or {}),
            }
        )
        if progress_callback is not None:
            for payload in self.progress_events:
                progress_callback(dict(payload))
        return Message(
            channel=channel,
            target=target,
            body=f"{self._name}:{body}",
            metadata=dict(self.metadata),
        )


class _FakeRuntime:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            default_agent="alpha",
            runtime=SimpleNamespace(session_context_token_budget=200000),
            agents={
                "alpha": SimpleNamespace(
                    name="alpha",
                    provider="openai",
                    default_channel="cli",
                ),
                "beta": SimpleNamespace(
                    name="beta",
                    provider="anthropic",
                    default_channel="cli",
                ),
            },
        )
        self.sessions = _FakeSessions()
        self.context_trace_store = _FakeContextTraceStore()
        self.tools = SimpleNamespace(
            list=lambda: {
                "weather": SimpleNamespace(enabled=True),
                "exec.run": SimpleNamespace(enabled=False),
            }
        )
        self._gateways = {
            "alpha": _FakeGateway("alpha", self.sessions),
            "beta": _FakeGateway("beta", self.sessions),
        }

    def list_registered_agents(self) -> list[str]:
        return ["alpha", "beta"]

    def tool_exposure_status(self, **_kwargs: object) -> dict[str, object]:
        return {
            "profiles": [
                {"profile_id": "ops_minimal", "active": True},
            ]
        }

    def agent_discovery_snapshot(self) -> list[dict[str, object]]:
        return [
            {
                "agent_id": "alpha",
                "display_name": "Alpha Prime",
                "configured": True,
                "registry_present": False,
                "hot": True,
                "heartbeat_active": False,
                "available": True,
                "running": True,
                "stopped": False,
                "unknown": False,
                "state": "running",
            },
            {
                "agent_id": "beta",
                "display_name": "Beta",
                "configured": True,
                "registry_present": False,
                "hot": False,
                "heartbeat_active": False,
                "available": True,
                "running": False,
                "stopped": True,
                "unknown": False,
                "state": "configured",
            },
        ]

    def resolve_agent_profile(self, agent_id: str | None = None) -> SimpleNamespace:
        name = str(agent_id or "").strip() or "alpha"
        if name not in {"alpha", "beta"}:
            raise ValueError(name)
        return SimpleNamespace(name=name)

    def resolve_gateway(
        self,
        agent_id: str | None = None,
        *,
        overrides: object | None = None,
    ) -> _FakeGateway:
        name = str(agent_id or "").strip() or "alpha"
        return self._gateways[name]


def test_close_current_session_uses_runtime_lifecycle_and_unbinds() -> None:
    rt = _FakeRuntime()
    session = rt.sessions.resolve_session(
        agent_id="alpha", channel="cli", target="focus"
    )
    focus_rt = OpenMinionRuntime(rt, target="focus", session_id=session.id)

    closed_id = focus_rt.close_current_session()

    assert closed_id == session.id
    assert rt._gateways["alpha"].closed_sessions == [(session.id, "focus_user_close")]
    assert rt._gateways["beta"].released_sessions == [session.id]
    assert session.status == "closed"
    assert focus_rt.is_bound is False


class _FakeRuntimeNoConfigAgent(_FakeRuntime):
    def __init__(self) -> None:
        super().__init__()
        self.config = OpenMinionConfig(
            agents={
                "alpha": SimpleNamespace(
                    name="alpha",
                    provider="openai",
                    default_channel="console",
                ),
                "beta": SimpleNamespace(
                    name="beta",
                    provider="anthropic",
                    default_channel="console",
                ),
            },
            default_agent="alpha",
        )


def _make_bound_room_runtime(
    *, role: str = "owner"
) -> tuple[_FakeRuntime, OpenMinionRuntime, SimpleNamespace]:
    rt = _FakeRuntime()
    room = rt.sessions.resolve_session(
        agent_id="alpha",
        channel="cli",
        target="focus",
        session_id=f"room-{role}",
    )
    room.session_key = f"room:{role}"
    room.metadata = {"local_human_id": "local-human"}
    actor = rt.sessions.add_participant(
        session_id=room.id,
        participant_type="human",
        participant_id="local-human",
        channel="cli",
        role=role,
        display_name="local-human",
    )
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        session_id=room.id,
    )
    return rt, focus_rt, actor


@pytest.mark.asyncio
async def test_openminion_runtime_chat_contract_and_send_message() -> None:
    rt = _FakeRuntime()
    first = rt.sessions.resolve_session(agent_id="alpha", channel="cli", target="tui")
    rt.sessions.add_message(first.id, role="user", body="hello")
    rt.sessions.add_message(first.id, role="assistant", body="hi")

    tui_rt = OpenMinionRuntime(rt)

    ensure_cli_component_compatibility(tui_rt, component_type="chat_runtime")
    history = tui_rt.get_current_history()
    assert [m.kind for m in history] == [MessageKind.USER, MessageKind.AGENT]

    chunks = [chunk async for chunk in tui_rt.send_message("ping")]
    assert chunks == ["ping"]  # sender prefix stripped by _strip_sender_prefix
    assert rt.resolve_gateway("alpha").calls[-1]["session_id"] == tui_rt.session_id
    assert tui_rt.transport == "gateway"


@pytest.mark.asyncio
async def test_focus_interrupt_stops_gateway_waiting_for_approval(monkeypatch) -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    transcript = TerminalTranscript(Console(file=io.StringIO(), force_terminal=False))
    waiting = asyncio.Event()
    release = asyncio.Event()
    dismissed = asyncio.Event()
    stopped = threading.Event()
    steps = []

    async def handle_message(*, approval_callback, **_kwargs):
        steps.append("started")
        try:
            if await approval_callback("file.write", {"path": "b.txt"}, "call-b"):
                steps.append("dispatched")
        except asyncio.CancelledError:
            stopped.set()
            raise

    async def approve(_tool_name, _args, call_id):
        steps.append(call_id)
        waiting.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            dismissed.set()
            raise
        return True

    def watcher(turn_task):
        async def interrupt():
            await waiting.wait()
            turn_task.cancel()

        task = asyncio.create_task(interrupt())
        return terminal_shell._EscapeInterruptWatcher(
            stop=task.cancel, interrupted=waiting.is_set
        )

    monkeypatch.setattr(terminal_shell, "_start_escape_interrupt_watcher", watcher)
    monkeypatch.setattr(
        _FakeGateway,
        "handle_message_streaming",
        GatewayService.handle_message_streaming,
        raising=False,
    )
    monkeypatch.setattr(gateway, "handle_message", handle_message)
    try:
        async with asyncio.timeout(5):
            await terminal_shell._run_interruptible_agent_turn(
                text="write",
                runtime=OpenMinionRuntime(rt, target="focus"),
                transcript=transcript,
                status_line=None,
                approval_callback=approve,
            )
        assert stopped.is_set()
        await asyncio.wait_for(dismissed.wait(), timeout=2)
        assert transcript._messages[-1].body == "Interrupted current turn."
    finally:
        release.set()
    assert steps == ["started", "call-b"]


@pytest.mark.asyncio
async def test_openminion_runtime_room_turn_uses_canonical_off_loop_payload() -> None:
    rt = _FakeRuntime()
    room = rt.sessions.resolve_session(
        agent_id="alpha",
        channel="cli",
        target="focus",
        session_id="custom-room-id",
    )
    room.session_key = "room:custom-room-id"
    room.metadata = {"local_human_id": "owner-local"}
    rt.sessions.add_participant(
        session_id=room.id,
        participant_type="human",
        participant_id="owner-local",
        channel="cli",
        role="owner",
        display_name="owner-local",
    )
    expected = {
        "agent_id": "beta",
        "body": "reviewed",
        "metadata": {"persisted_outbound_message_id": "out-2"},
    }
    calls: list[dict[str, object]] = []
    worker_threads: list[int] = []
    progress_threads: list[int] = []
    approval_threads: list[int] = []
    ui_thread = threading.get_ident()

    def run_turn(**kwargs):  # noqa: ANN003, ANN202
        calls.append(dict(kwargs))
        worker_threads.append(threading.get_ident())
        kwargs["progress_callback"]({"kind": "status", "label": "routing"})
        assert kwargs["approval_callback"]("file.write", {"path": "a"}, "call-1")
        return expected

    rt.run_turn = run_turn
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        working_dir="/tmp/focus-room",
        session_id=room.id,
    )

    async def approve(_tool: str, _args: dict, _call_id: object) -> bool:
        approval_threads.append(threading.get_ident())
        return True

    result = await focus_rt.run_room_turn(
        "review this",
        progress_callback=lambda _payload: progress_threads.append(
            threading.get_ident()
        ),
        approval_callback=approve,
        cancel_event=threading.Event(),
        request_id="queue-trace-1",
    )
    await asyncio.sleep(0)

    assert result is expected
    assert len(worker_threads) == 1
    assert worker_threads[0] != ui_thread
    assert progress_threads == [ui_thread]
    assert approval_threads == [ui_thread]
    payload = calls[0]["payload"]
    assert payload["session_id"] == room.id
    assert payload["deliver"] is False
    assert calls[0]["request_id"] == "queue-trace-1"
    assert payload["inbound_metadata"]["participant_id"] == "owner-local"
    assert payload["inbound_metadata"]["caller_handles_delivery"] == "true"
    assert "conversation_id" not in payload["inbound_metadata"]


_MARKED = {REPLY_BODY_FORM_KEY: REPLY_BODY_FORM_CANONICAL, REPLY_SENDER_KEY: "alpha"}
_LITERAL_REPLIES = [
    (_MARKED, "Note: keep this literal", "Note: keep this literal"),
    ({}, "alpha: keep this literal", "keep this literal"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["final", "stream"])
@pytest.mark.parametrize(
    ("metadata", "reply", "shown"), _LITERAL_REPLIES, ids=["marked", "legacy"]
)
async def test_send_message_keeps_marked_body_and_strips_unmarked_label(
    stream: bool, metadata: dict[str, str], reply: str, shown: str
) -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")

    async def _handle_message(*, channel: str, target: str, body: str, **_kw):
        gateway.calls.append({"body": body})
        return Message(channel=channel, target=target, body=reply, metadata=metadata)

    async def _handle_message_streaming(**kwargs):
        response = await _handle_message(**kwargs)
        final = {"body": response.body, "metadata": dict(response.metadata)}
        yield SimpleNamespace(kind="final_message", final_message=final)

    if stream:
        gateway.handle_message_streaming = _handle_message_streaming
    else:
        gateway.handle_message = _handle_message
    tui_rt = OpenMinionRuntime(rt)

    chunks = [chunk async for chunk in tui_rt.send_message("ping")]

    assert chunks == [shown]
    assert gateway.calls == [{"body": "ping"}]


def test_history_console_and_mixed_room_children_keep_intended_bodies() -> None:
    rt = _FakeRuntime()
    session = rt.sessions.resolve_session(agent_id="alpha", channel="cli", target="tui")
    for metadata, reply, _shown in _LITERAL_REPLIES:
        rt.sessions.add_message(
            session.id, role="assistant", body=reply, metadata=metadata
        )
    history = OpenMinionRuntime(rt).get_current_history()
    assert [item.body for item in history] == [shown for *_, shown in _LITERAL_REPLIES]

    children = [
        {"agent_id": "alpha", "body": "Note: keep this literal", **_MARKED},
        {"agent_id": "beta", "body": "beta: keep this literal"},
    ]
    room = room_result_chat_messages({"metadata": {"room_responses": children}})
    assert [(item.sender, item.body) for item in room] == [
        ("alpha", "Note: keep this literal"),
        ("beta", "keep this literal"),
    ]

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for metadata, reply, _shown in _LITERAL_REPLIES:
            ConsoleChannel().send(
                Message(channel="console", target="u", body=reply, metadata=metadata)
            )
    lines = [line.split("] ", 1)[1] for line in output.getvalue().splitlines()]
    assert lines == ["alpha: Note: keep this literal", "alpha: keep this literal"]


def test_room_result_uses_top_level_addressed_agent_and_persisted_id() -> None:
    messages = room_result_chat_messages(
        {
            "agent_id": "beta",
            "body": "Note: keep this exact text",
            "metadata": {"persisted_outbound_message_id": "out-beta"},
        }
    )

    assert [(item.sender, item.body, item.msg_id) for item in messages] == [
        ("beta", "Note: keep this exact text", "out-beta")
    ]


def test_room_result_removes_repeated_agent_prefix() -> None:
    messages = room_result_chat_messages(
        {
            "metadata": {
                "room_responses": [
                    {
                        "agent_id": "beta",
                        "body": "beta: reviewed",
                        "persisted_outbound_message_id": "out-beta",
                    }
                ]
            }
        }
    )

    assert [(item.sender, item.body, item.msg_id) for item in messages] == [
        ("beta", "reviewed", "out-beta")
    ]


def test_room_history_reloads_persisted_agent_attribution() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    rt.sessions.add_message(
        focus_rt.session_id,
        role="outbound",
        body="reviewed",
        metadata={"participant_id": "beta", "display_name": "Beta Reviewer"},
    )

    history = focus_rt.get_current_history()

    assert [(item.sender, item.body, item.show_header) for item in history] == [
        ("Beta Reviewer", "reviewed", True)
    ]
    output = io.StringIO()
    TerminalTranscript(
        Console(file=output, force_terminal=False, width=80)
    ).set_messages(history)
    assert "Beta Reviewer" in output.getvalue()


def test_room_session_lists_by_exact_agent_membership_and_exposes_facts() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    session = rt.sessions.get_session(focus_rt.session_id)
    assert session is not None
    session.metadata = {
        "local_human_id": "local-human",
        "name": "Review room",
        "room_routing_mode": "sequential",
        "working_dir": "/tmp/room-work",
    }
    session.active_agent_id = "alpha"
    rt.sessions.add_participant(
        session_id=session.id,
        participant_type="agent",
        participant_id="alpha",
        channel="cli",
        role="participant",
        display_name="alpha",
    )
    focus_rt._working_dir = "/tmp/room-work"

    listed = focus_rt.list_sessions(scope="current_agent")
    directory = focus_rt.list_directory_sessions()

    assert [item.id for item in listed] == [session.id]
    assert listed[0].label == "Review room"
    assert listed[0].meta["room_routing_mode"] == "sequential"
    assert listed[0].meta["local_human_id"] == "local-human"
    assert listed[0].meta["participant_count"] == 2
    assert listed[0].meta["active_agent_id"] == "alpha"
    assert [item.id for item in directory] == [session.id]
    assert focus_rt.room_participants_report().startswith("Room: Review room\n")


def test_room_session_is_hidden_from_uninvited_agent_surface() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt._agent_id = "beta"

    assert focus_rt.list_sessions(scope="current_agent") == []


def test_focus_creates_and_reopens_room_through_session_owner() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.create_new_session()

    room_id = focus_rt.create_room_session(
        name="Review room",
        local_human_id="local-human",
        agent_ids=["alpha", "beta"],
    )

    room = rt.sessions.get_session(room_id)
    assert room is not None
    assert room.metadata["name"] == "Review room"
    assert room.metadata["local_human_id"] == "local-human"
    assert room.active_agent_id == "alpha"
    assert [item.id for item in focus_rt.list_room_sessions()] == [room_id]
    assert focus_rt.open_room_session(room_id) == room_id
    assert focus_rt.session_id == room_id


def test_focus_room_creation_rejects_unknown_agent_before_write() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    before = [item.id for item in rt.sessions.list_sessions(limit=100)]

    with pytest.raises(ValueError, match="Unknown configured agent"):
        focus_rt.create_room_session(
            name="Review room",
            local_human_id="local-human",
            agent_ids=["missing"],
        )

    assert [item.id for item in rt.sessions.list_sessions(limit=100)] == before


def test_focus_room_handoff_previews_without_write_then_applies(tmp_path) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")
    store.put_working_state(
        focus_rt.session_id,
        state_inline={"session_work_summary": "Review the bounded change."},
    )
    store.append_event(
        focus_rt.session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Review the bounded change.",
                "steps": [
                    {
                        "step_id": "step-1",
                        "description": "Review the change.",
                        "status": "pending",
                    }
                ],
            }
        },
    )

    preview = focus_rt.preview_room_handoff(
        target_agent_id="beta",
        task_step_id="step-1",
    )
    target_session_id = preview["binding"]["target_session_id"]

    assert store.get_session(target_session_id) is None
    assert (
        store.get_events(
            focus_rt.session_id,
            types=["session.continuation.packet_created"],
        )
        == []
    )

    result = focus_rt.apply_room_handoff(preview)

    assert result["status"] == "applied"
    assert store.get_session(target_session_id) is not None
    assigned_step = store.get_active_task_plan(focus_rt.session_id)["steps"][0]
    assert assigned_step["assigned_participant_id"] == "beta"
    assert assigned_step["worker_session_id"] == target_session_id
    assert assigned_step["continuation_packet_id"] == result["packet_id"]


def test_focus_room_handoff_rejects_stale_authority_before_write(tmp_path) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")
    store.put_working_state(
        focus_rt.session_id,
        state_inline={"permission_refs": ["approval-ref-1"]},
    )
    store.append_event(
        focus_rt.session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Review the bounded change.",
                "steps": [
                    {
                        "step_id": "step-1",
                        "description": "Review the change.",
                        "status": "pending",
                    }
                ],
            }
        },
    )
    preview = focus_rt.preview_room_handoff(
        target_agent_id="beta",
        task_step_id="step-1",
    )
    target_session_id = preview["binding"]["target_session_id"]
    focus_rt.room_kick("agent", "beta")

    with pytest.raises(ValueError, match="target is no longer active"):
        focus_rt.apply_room_handoff(preview)

    assert store.get_session(target_session_id) is None
    assert (
        store.get_events(
            focus_rt.session_id,
            types=["session.continuation.packet_created"],
        )
        == []
    )


def test_focus_room_handoff_rejects_permission_drift_before_write(tmp_path) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")
    store.put_working_state(
        focus_rt.session_id,
        state_inline={"permission_refs": ["approval-ref-1"]},
    )
    store.append_event(
        focus_rt.session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Review the bounded change.",
                "steps": [
                    {
                        "step_id": "step-1",
                        "description": "Review the change.",
                        "status": "pending",
                    }
                ],
            }
        },
    )
    preview = focus_rt.preview_room_handoff(
        target_agent_id="beta",
        task_step_id="step-1",
    )
    target_session_id = preview["binding"]["target_session_id"]
    store.put_working_state(
        focus_rt.session_id,
        state_inline={"permission_refs": ["approval-ref-2"]},
    )

    with pytest.raises(ValueError, match="permissions changed after preview"):
        focus_rt.apply_room_handoff(preview)

    assert store.get_session(target_session_id) is None
    assert (
        store.get_events(
            focus_rt.session_id,
            types=["session.continuation.packet_created"],
        )
        == []
    )


def test_focus_room_peer_note_is_redacted_and_does_not_invoke_agent(tmp_path) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")
    store.create_session(session_id="worker-beta", initial_agent_id="beta")
    store.append_event(
        focus_rt.session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Review the bounded change.",
                "steps": [
                    {
                        "step_id": "step-1",
                        "description": "Review the change.",
                        "status": "pending",
                        "assigned_participant_id": "beta",
                        "worker_session_id": "worker-beta",
                    }
                ],
            }
        },
    )

    note_id = focus_rt.create_room_peer_note(
        "beta",
        "Please review. token=super-secret-value",
    )

    turns = store.get_recent_turns("worker-beta", 10)
    assert [turn["turn_id"] for turn in turns] == [note_id]
    assert turns[0]["role"] == "system"
    assert turns[0]["text"] == (
        "[PEER NOTE from local-human]\nPlease review. token=[REDACTED]"
    )
    assert rt.resolve_gateway("beta").calls == []


def test_focus_room_peer_note_requires_one_active_handoff(tmp_path) -> None:
    _rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    focus_rt._rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")

    with pytest.raises(ValueError, match="exactly one active handoff"):
        focus_rt.create_room_peer_note("beta", "Review this")

    assert store.get_recent_turns(focus_rt.session_id, 10) == []


def test_focus_room_task_starts_exact_worker_and_records_typed_handback(
    tmp_path,
) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")
    store.put_working_state(
        focus_rt.session_id,
        state_inline={"permission_refs": ["approval-ref-1"]},
    )
    store.append_event(
        focus_rt.session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Review the bounded change.",
                "steps": [
                    {
                        "step_id": "step-1",
                        "description": "Review the change.",
                        "status": "pending",
                    }
                ],
            }
        },
    )
    rt.tool_exposure_status = lambda **_kwargs: {  # type: ignore[attr-defined]
        "profiles": [{"profile_id": "profile-a", "active": True}]
    }
    applied = focus_rt.apply_room_handoff(
        focus_rt.preview_room_handoff(
            target_agent_id="beta",
            task_step_id="step-1",
        )
    )
    calls: list[dict[str, object]] = []

    def run_turn(**kwargs):  # noqa: ANN003, ANN202
        calls.append(dict(kwargs))
        return {
            "body": "Review passed.",
            "metadata": {
                "delegation_result_summary": json.dumps(
                    {
                        "summary": "Review passed.",
                        "artifacts_produced": ["artifact-1"],
                        "status": "complete",
                    }
                )
            },
        }

    rt.run_turn = run_turn  # type: ignore[attr-defined]
    result = asyncio.run(
        focus_rt.start_room_task("step-1", cancel_event=threading.Event())
    )

    assert len(calls) == 1
    payload = calls[0]["payload"]
    assert payload["agent_id"] == "beta"
    assert payload["session_id"] == applied["target_session_id"]
    assert payload["message"] == "Review the change."
    assert result["room_handback"]["status"] == "accepted"
    assert result["room_handback"]["result"]["status"] == "completed"
    events = store.get_events(
        focus_rt.session_id,
        types=["room.handoff.result"],
    )
    assert len(events) == 1
    assert events[0]["payload"]["artifact_refs"] == ["artifact-1"]
    report = focus_rt.room_tasks_report()
    assert "step-1 [in_progress] Review the change." in report
    assert "owner: beta" in report
    assert f"worker: {applied['target_session_id']}" in report
    assert "handback: completed" in report

    with pytest.raises(ValueError, match="room task is not active"):
        asyncio.run(focus_rt.start_room_task("step-1", cancel_event=threading.Event()))
    assert len(calls) == 1


def test_focus_room_task_revalidates_tool_profiles_before_execution(
    tmp_path,
) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()
    focus_rt.room_invite_agent("beta")
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    rt.session_continuation_store = store
    store.create_session(session_id=focus_rt.session_id, initial_agent_id="alpha")
    store.put_working_state(
        focus_rt.session_id,
        state_inline={"permission_refs": ["approval-ref-1"]},
    )
    store.append_event(
        focus_rt.session_id,
        event_type="task_plan.declared",
        payload={
            "plan": {
                "plan_id": "plan-1",
                "objective": "Review the bounded change.",
                "steps": [
                    {
                        "step_id": "step-1",
                        "description": "Review the change.",
                        "status": "pending",
                    }
                ],
            }
        },
    )
    preview = focus_rt.preview_room_handoff(
        target_agent_id="beta",
        task_step_id="step-1",
    )
    rt.tool_exposure_status = lambda **_kwargs: {  # type: ignore[attr-defined]
        "profiles": [{"profile_id": "profile-b", "active": True}]
    }

    with pytest.raises(ValueError, match="tool profiles changed after preview"):
        focus_rt.apply_room_handoff(preview)

    assert store.get_active_task_plan(focus_rt.session_id)["steps"][0]["status"] == (
        "pending"
    )

    rt.tool_exposure_status = lambda **kwargs: {  # type: ignore[attr-defined]
        "profiles": [
            {"profile_id": "ops_minimal", "active": True},
            *(
                [{"profile_id": "profile-b", "active": True}]
                if kwargs.get("target_id") == "beta"
                else []
            ),
        ]
    }
    with pytest.raises(ValueError, match="target has wider tool profiles"):
        focus_rt.apply_room_handoff(preview)

    assert store.get_active_task_plan(focus_rt.session_id)["steps"][0]["status"] == (
        "pending"
    )


def test_room_owner_mutations_use_configured_agents_and_bounded_roles() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime()

    invited = focus_rt.room_invite_agent("beta")
    assert invited.role == "participant"
    assert invited.channel == "cli"
    focus_rt.room_activate("beta")
    assert rt.sessions.get_session(focus_rt.session_id).active_agent_id == "beta"

    before = list(rt.sessions.list_participants(focus_rt.session_id))
    with pytest.raises(ValueError, match="Unknown configured agent"):
        focus_rt.room_invite_agent("missing")
    with pytest.raises(ValueError, match="Invalid participant role"):
        focus_rt.room_invite_human("reviewer", role="admin")
    assert rt.sessions.list_participants(focus_rt.session_id) == before


@pytest.mark.asyncio
async def test_room_participant_can_post_but_cannot_mutate() -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime(role="participant")
    calls: list[dict[str, object]] = []

    def run_turn(**kwargs):  # noqa: ANN003, ANN202
        calls.append(dict(kwargs))
        return {"agent_id": "alpha", "body": "ok", "metadata": {}}

    rt.run_turn = run_turn

    result = await focus_rt.run_room_turn(
        "hello",
        cancel_event=threading.Event(),
    )
    assert result["body"] == "ok"
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="require.*owner"):
        focus_rt.room_invite_agent("beta")


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["observer", "legacy-admin"])
async def test_room_non_posting_roles_stop_before_runtime_call(role: str) -> None:
    rt, focus_rt, _actor = _make_bound_room_runtime(role=role)
    calls: list[dict[str, object]] = []
    rt.run_turn = lambda **kwargs: calls.append(kwargs)

    with pytest.raises(RuntimeError):
        await focus_rt.run_room_turn("hello", cancel_event=threading.Event())

    assert calls == []


@pytest.mark.asyncio
async def test_departed_local_human_stops_before_runtime_call() -> None:
    rt, focus_rt, actor = _make_bound_room_runtime()
    actor.left_at = "left"
    calls: list[dict[str, object]] = []
    rt.run_turn = lambda **kwargs: calls.append(kwargs)

    with pytest.raises(RuntimeError, match="not an active room participant"):
        await focus_rt.run_room_turn("hello", cancel_event=threading.Event())

    assert calls == []


@pytest.mark.asyncio
async def test_openminion_runtime_strips_timestamped_console_prefix_and_duplicate_line() -> (
    None
):
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    deliver_values: list[bool] = []

    async def _timestamped_handle_message(
        *,
        channel: str,
        target: str,
        body: str,
        session_id: str,
        deliver: bool = True,
        progress_callback=None,
    ) -> Message:
        del progress_callback
        deliver_values.append(deliver)
        gateway.calls.append(
            {
                "channel": channel,
                "target": target,
                "body": body,
                "session_id": session_id,
            }
        )
        return Message(
            channel=channel,
            target=target,
            body="[02:53:56Z] alpha: Hello there!\nHello there!",
            metadata={},
        )

    gateway.handle_message = _timestamped_handle_message
    tui_rt = OpenMinionRuntime(rt)

    chunks = [chunk async for chunk in tui_rt.send_message("ping")]
    assert chunks == ["Hello there!"]
    assert deliver_values == [False]


@pytest.mark.asyncio
async def test_openminion_runtime_marks_focus_returns_as_caller_delivered() -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    captured_metadata: list[dict[str, str]] = []

    async def _capture_handle_message(
        *,
        channel: str,
        target: str,
        body: str,
        session_id: str,
        inbound_metadata=None,
        deliver: bool = True,
        progress_callback=None,
    ) -> Message:
        del progress_callback
        gateway.calls.append(
            {
                "channel": channel,
                "target": target,
                "body": body,
                "session_id": session_id,
            }
        )
        captured_metadata.append(dict(inbound_metadata or {}))
        return Message(
            channel=channel,
            target=target,
            body=f"alpha:{body}",
            metadata={},
        )

    gateway.handle_message = _capture_handle_message
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        working_dir="/tmp/focus-ws",
    )

    chunks = [chunk async for chunk in focus_rt.send_message("ping")]
    assert chunks == ["ping"]
    assert captured_metadata == [
        {
            "workspace_root": str(Path("/tmp/focus-ws").resolve(strict=False)),
            "cwd": str(Path("/tmp/focus-ws").resolve(strict=False)),
            "caller_handles_delivery": "true",
            "conversation_id": "focus-sess-001",
            "resume": "true",
        }
    ]


@pytest.mark.asyncio
async def test_openminion_runtime_injects_project_context_once_per_session() -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    captured_metadata: list[dict[str, str]] = []

    async def _capture_handle_message(
        *,
        channel: str,
        target: str,
        body: str,
        session_id: str,
        inbound_metadata=None,
        deliver: bool = True,
        progress_callback=None,
    ) -> Message:
        del progress_callback, deliver
        gateway.calls.append(
            {
                "channel": channel,
                "target": target,
                "body": body,
                "session_id": session_id,
            }
        )
        captured_metadata.append(dict(inbound_metadata or {}))
        return Message(
            channel=channel,
            target=target,
            body=f"alpha:{body}",
            metadata={},
        )

    gateway.handle_message = _capture_handle_message
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        working_dir="/tmp/focus-ws",
    )
    focus_rt.set_project_context(
        ProjectContextInfo(
            path=Path("/tmp/focus-ws/OPENMINION.md"),
            source_name="OPENMINION.md",
            size_bytes=12,
            content="Follow repo rules.",
        )
    )

    _ = [chunk async for chunk in focus_rt.send_message("first")]
    _ = [chunk async for chunk in focus_rt.send_message("second")]
    assert captured_metadata[0]["project_context_name"] == "OPENMINION.md"
    assert captured_metadata[0]["project_context_body"] == "Follow repo rules."
    assert "project_context_name" not in captured_metadata[1]
    assert "project_context_body" not in captured_metadata[1]


@pytest.mark.asyncio
async def test_openminion_focus_runtime_reuses_stable_conversation_id() -> None:
    rt = _FakeRuntime()
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        working_dir="/tmp/focus-ws",
    )

    first_session_id = focus_rt.session_id
    _ = [chunk async for chunk in focus_rt.send_message("first")]
    _ = [chunk async for chunk in focus_rt.send_message("second")]
    _ = [
        chunk
        async for chunk in focus_rt.send_message(
            "third",
            inbound_metadata={"conversation_id": "caller-supplied"},
        )
    ]

    calls = rt.resolve_gateway("alpha").calls
    first_metadata = calls[0]["inbound_metadata"]
    second_metadata = calls[1]["inbound_metadata"]
    third_metadata = calls[2]["inbound_metadata"]

    assert isinstance(first_metadata, dict)
    assert isinstance(second_metadata, dict)
    assert first_metadata["conversation_id"] == f"focus-{first_session_id}"
    assert second_metadata["conversation_id"] == f"focus-{first_session_id}"
    assert third_metadata["conversation_id"] == f"focus-{first_session_id}"
    assert first_metadata["caller_handles_delivery"] == "true"
    assert second_metadata["caller_handles_delivery"] == "true"
    assert first_metadata["resume"] == "true"
    assert second_metadata["resume"] == "true"


def test_openminion_focus_runtime_scopes_tool_profiles_to_turn_session() -> None:
    rt = _FakeRuntime()
    calls: list[tuple[str, str]] = []
    rt.tool_exposure_status = lambda *, session_id: (
        calls.append(("status", session_id)) or {"profiles": []}
    )
    rt.activate_tool_profile = lambda profile_id, **kwargs: (
        calls.append(("activate", kwargs["session_id"]))
        or {"profile_id": profile_id, "audit_id": "audit-1"}
    )
    rt.deactivate_tool_profile = lambda profile_id, **kwargs: (
        calls.append(("deactivate", kwargs["session_id"])) or True
    )
    focus_rt = OpenMinionRuntime(rt, target="focus")
    expected = focus_rt._turn_session_id()

    focus_rt.tool_exposure_status()
    focus_rt.activate_tool_profile("security_readonly")
    focus_rt.deactivate_tool_profile("security_readonly")

    assert calls == [
        ("status", expected),
        ("activate", expected),
        ("deactivate", expected),
    ]


@pytest.mark.asyncio
async def test_openminion_focus_runtime_preserves_explicit_reset_metadata() -> None:
    rt = _FakeRuntime()
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        working_dir="/tmp/focus-ws",
    )

    _ = [
        chunk
        async for chunk in focus_rt.send_message(
            "start over",
            inbound_metadata={"reset_session": "true"},
        )
    ]

    metadata = rt.resolve_gateway("alpha").calls[0]["inbound_metadata"]
    assert isinstance(metadata, dict)
    assert metadata["reset_session"] == "true"
    assert "resume" not in metadata


@pytest.mark.asyncio
async def test_openminion_runtime_rearms_project_context_on_new_session() -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    captured_metadata: list[dict[str, str]] = []

    async def _capture_handle_message(
        *,
        channel: str,
        target: str,
        body: str,
        session_id: str,
        inbound_metadata=None,
        deliver: bool = True,
        progress_callback=None,
    ) -> Message:
        del progress_callback, deliver
        gateway.calls.append(
            {
                "channel": channel,
                "target": target,
                "body": body,
                "session_id": session_id,
            }
        )
        captured_metadata.append(dict(inbound_metadata or {}))
        return Message(
            channel=channel,
            target=target,
            body=f"alpha:{body}",
            metadata={},
        )

    gateway.handle_message = _capture_handle_message
    focus_rt = OpenMinionRuntime(
        rt,
        target="focus",
        working_dir="/tmp/focus-ws",
    )
    focus_rt.set_project_context(
        ProjectContextInfo(
            path=Path("/tmp/focus-ws/OPENMINION.md"),
            source_name="OPENMINION.md",
            size_bytes=12,
            content="Follow repo rules.",
        )
    )

    first_session_id = focus_rt.session_id
    _ = [chunk async for chunk in focus_rt.send_message("first")]
    new_session_id = focus_rt.create_new_session()
    _ = [chunk async for chunk in focus_rt.send_message("second")]

    assert new_session_id != first_session_id
    assert captured_metadata[0]["project_context_name"] == "OPENMINION.md"
    assert captured_metadata[1]["project_context_name"] == "OPENMINION.md"
    assert captured_metadata[0]["conversation_id"] == f"focus-{first_session_id}"
    assert captured_metadata[1]["conversation_id"] == f"focus-{new_session_id}"
    assert gateway.calls[0]["session_id"] == first_session_id
    assert gateway.calls[1]["session_id"] == new_session_id


def _mcp_status_manager(
    *,
    tools: tuple[str, ...] = ("echo-text",),
    prompts: tuple[str, ...] = (),
    failure: object | None = None,
    metrics: dict[str, int] | None = None,
) -> SimpleNamespace:
    snapshot = {
        "fixture": {
            "tool_names": tools,
            "prompt_names": prompts,
            "resource_uris": (),
            "resource_template_uris": (),
            "failure": failure,
            "recent_log": None,
            "metrics": metrics or {},
        }
    }
    return SimpleNamespace(server_status_snapshot=lambda: snapshot)


def test_openminion_runtime_reports_mcp_status_from_existing_subsystem() -> None:

    rt = _FakeRuntime()
    rt.config.runtime.mcp_servers = [SimpleNamespace(name="fixture", transport="stdio")]
    rt.tools = SimpleNamespace(
        list=lambda: {
            "mcp.fixture.echo_text": SimpleNamespace(enabled=True),
            "mcp.fixture.prompt.greet_user": SimpleNamespace(enabled=True),
        },
        mcp_manager=_mcp_status_manager(
            prompts=("greet-user",),
            metrics={
                "call_total": 2,
                "call_error_total": 1,
                "restart_total": 0,
            },
        ),
    )
    tui_rt = OpenMinionRuntime(rt)

    body = tui_rt.mcp_status_report()

    assert "MCP servers:" in body
    assert "fixture" in body
    assert "[ready]" in body
    assert "tools=1" in body
    assert "prompts=1" in body
    assert "activity: calls=2 errors=1 restarts=0" in body


def test_openminion_runtime_reports_mcp_errors_without_hiding_registered_tools() -> (
    None
):
    rt = _FakeRuntime()
    rt.config.runtime.mcp_servers = [SimpleNamespace(name="fixture", transport="stdio")]
    rt.tools = SimpleNamespace(
        list=lambda: {
            "mcp.fixture.echo_text": SimpleNamespace(enabled=True),
        },
        mcp_manager=_mcp_status_manager(
            failure=SimpleNamespace(message="server unavailable")
        ),
    )
    tui_rt = OpenMinionRuntime(rt)

    body = tui_rt.mcp_status_report()

    assert "[error]" in body
    assert "server unavailable" in body
    assert "echo-text" in body


def test_openminion_runtime_keeps_tool_only_mcp_server_ready() -> None:
    rt = _FakeRuntime()
    rt.config.runtime.mcp_servers = [SimpleNamespace(name="fixture", transport="stdio")]
    rt.tools = SimpleNamespace(
        list=lambda: {"mcp.fixture.echo_text": SimpleNamespace(enabled=True)},
        mcp_manager=_mcp_status_manager(),
    )
    tui_rt = OpenMinionRuntime(rt)

    body = tui_rt.mcp_status_report()

    assert "[ready]" in body
    assert "tools=1" in body
    assert "Method not found" not in body


@pytest.mark.parametrize(
    "failure_message",
    ["malformed prompts payload", "authorization failed"],
)
def test_openminion_runtime_reports_optional_mcp_failures(
    failure_message: str,
) -> None:
    rt = _FakeRuntime()
    rt.config.runtime.mcp_servers = [SimpleNamespace(name="fixture", transport="stdio")]
    rt.tools = SimpleNamespace(
        list=lambda: {"mcp.fixture.echo_text": SimpleNamespace(enabled=True)},
        mcp_manager=_mcp_status_manager(
            failure=SimpleNamespace(message=failure_message)
        ),
    )

    body = OpenMinionRuntime(rt).mcp_status_report()

    assert "[error]" in body
    assert failure_message in body


@pytest.mark.asyncio
async def test_openminion_runtime_preserves_model_failure_facts_without_retry() -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    failure_text = (
        "General act work ended without the required typed "
        "finalization_status contract."
    )

    async def _fail_handle_message(
        *,
        channel: str,
        target: str,
        body: str,
        session_id: str,
        progress_callback=None,
        deliver: bool = True,
    ) -> Message:
        del progress_callback, deliver
        gateway.calls.append(
            {
                "channel": channel,
                "target": target,
                "body": body,
                "session_id": session_id,
            }
        )
        return Message(
            channel=channel,
            target=target,
            body=failure_text,
            metadata={},
        )

    gateway.handle_message = _fail_handle_message
    tui_rt = OpenMinionRuntime(rt)

    chunks = [chunk async for chunk in tui_rt.send_message("ping")]
    assert chunks == [failure_text]
    assert len(gateway.calls) == 1


@pytest.mark.asyncio
async def test_openminion_runtime_switch_agent_and_new_session() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt)

    other = rt.sessions.resolve_session(
        agent_id="alpha",
        channel="cli",
        target="tui",
        session_id="sess-manual",
    )
    switched = tui_rt.switch_session(other.id)
    assert tui_rt.session_id == other.id
    assert switched == []

    tui_rt.switch_agent("beta")
    assert tui_rt.agent_id == "beta"
    chunks = [chunk async for chunk in tui_rt.send_message("hello")]
    assert chunks == ["hello"]  # sender prefix stripped by _strip_sender_prefix

    new_id = tui_rt.new_session()
    assert new_id.startswith("sess-")
    assert tui_rt.session_id == new_id
    assert rt.sessions.get_session(new_id) is not None

    tools = tui_rt.list_tools()
    assert tools == [("exec.run", False), ("weather", True)]


def test_openminion_runtime_agent_sidebar_uses_discovery_truth() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt)

    agents = tui_rt.list_agents()

    assert [agent.id for agent in agents] == ["alpha", "beta"]
    assert agents[0].label == "Alpha Prime"
    assert agents[0].active is True
    assert agents[0].meta["configured"] is True
    assert agents[0].meta["running"] is True
    assert agents[1].meta["running"] is False


def test_openminion_runtime_preserves_created_at_for_header_formatting() -> None:
    rt = _FakeRuntime()
    first = rt.sessions.resolve_session(agent_id="alpha", channel="cli", target="tui")
    rt.sessions.add_message(first.id, role="assistant", body="hello")

    tui_rt = OpenMinionRuntime(rt)
    history = tui_rt.get_current_history()

    assert history[0].created_at == "2026-03-21T10:21:00Z"
    assert history[0].timestamp == ""


@pytest.mark.asyncio
async def test_openminion_runtime_supports_openminion_config_shape() -> None:
    rt = _FakeRuntimeNoConfigAgent()

    tui_rt = OpenMinionRuntime(rt, agent_id="beta")

    assert tui_rt.agent_id == "beta"
    chunks = [chunk async for chunk in tui_rt.send_message("hello")]
    assert chunks == ["hello"]
    assert rt.resolve_gateway("beta").calls[-1]["channel"] == "console"


@pytest.mark.asyncio
async def test_openminion_runtime_tracks_turn_and_session_token_usage() -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    gateway.metadata = {
        "total_input_tokens_used": "1200",
        "total_output_tokens_used": "300",
        "total_tokens_used": "1500",
    }
    tui_rt = OpenMinionRuntime(rt)

    before = tui_rt.token_usage_snapshot()
    assert before.turn_total_tokens is None
    assert before.session_total_tokens is None

    _ = [chunk async for chunk in tui_rt.send_message("ping")]
    first = tui_rt.token_usage_snapshot()
    assert first.turn_total_tokens == 1500
    assert first.session_total_tokens == 1500
    assert first.context_used_tokens is None
    assert first.context_limit_tokens == 200000
    assert first.turn_elapsed_seconds is not None

    _ = [chunk async for chunk in tui_rt.send_message("pong")]
    second = tui_rt.token_usage_snapshot()
    assert second.turn_total_tokens == 1500
    assert second.session_total_tokens == 3000
    assert second.context_used_tokens is None

    gateway.metadata = {}
    _ = [chunk async for chunk in tui_rt.send_message("no usage")]
    third = tui_rt.token_usage_snapshot()
    assert third.turn_total_tokens is None
    assert third.session_total_tokens == 3000


def test_openminion_runtime_reports_latest_context_budget_and_compaction() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt)
    rt.sessions.add_event(
        tui_rt.session_id,
        "session.context.budget",
        {
            "max_tokens": 8000,
            "budget_source": "runtime_cap",
            "selected_recent_count": 10,
        },
    )
    rt.sessions.add_event(
        tui_rt.session_id,
        "session.context.compaction",
        {"compacted_count": 3, "reason": "token_pressure"},
    )

    snapshot = tui_rt.context_budget_snapshot()

    assert snapshot["max_tokens"] == 8000
    assert snapshot["selected_recent_count"] == 10
    assert snapshot["compacted_count"] == 3
    assert snapshot["compaction_reason"] == "token_pressure"


def test_openminion_runtime_context_trace_payload_uses_session_store() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt, target="focus")
    trace_session_id = f"{tui_rt.session_id}::conv:focus-{tui_rt.session_id}"
    rt.context_trace_store.add_event(
        trace_session_id,
        "context.manifest.created",
        {"decision_trace": {"turn_id": "turn-1"}},
    )

    payload = tui_rt.context_trace_payload(session_id=tui_rt.session_id)

    assert payload["count"] == 1
    assert rt.context_trace_store.requests == [trace_session_id, trace_session_id]
    assert payload["traces"] == [
        {
            "event_id": "",
            "event_type": "context.manifest.created",
            "created_at": "",
            "decision_trace": {"turn_id": "turn-1"},
        }
    ]


def test_openminion_runtime_context_trace_payload_reports_lookup_error() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt, target="focus")
    trace_session_id = f"{tui_rt.session_id}::conv:focus-{tui_rt.session_id}"

    payload = tui_rt.context_trace_payload(session_id=tui_rt.session_id)

    assert payload == {
        "session_id": trace_session_id,
        "traces": [],
        "count": 0,
        "degraded": "CONTEXT_TRACE_NOT_FOUND",
    }


def test_openminion_runtime_renders_durable_token_usage() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt)
    rt.context_trace_store.add_event(
        tui_rt.session_id,
        "llm.call.completed",
        {
            "provider": "openai",
            "model": "gpt-test",
            "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
            "cost_usd": 0.001,
            "cost_source": "provider",
        },
    )

    report = tui_rt.token_usage_report()

    assert "10 total" in report
    assert "$0.001 provider" in report


def test_openminion_runtime_renders_durable_cost_report() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt)
    rt.context_trace_store.add_event(
        tui_rt.session_id,
        "llm.call.completed",
        {
            "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
            "cost_usd": 0.001,
            "cost_source": "provider",
        },
    )

    report = tui_rt.token_cost_report()

    assert "Amount: $0.001 provider" in report
    assert "Usage: 10 tokens" in report


def test_openminion_focus_runtime_reads_conversation_token_usage() -> None:
    rt = _FakeRuntime()
    tui_rt = OpenMinionRuntime(rt, target="focus")
    event_session_id = f"{tui_rt.session_id}::conv:focus-{tui_rt.session_id}"
    rt.context_trace_store.add_event(
        event_session_id,
        "llm.call.completed",
        {
            "provider": "openai",
            "model": "gpt-test",
            "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
        },
    )

    current = tui_rt.token_usage_report()
    history = tui_rt.token_usage_report(recent=10)

    assert "10 total" in current
    assert "10 model" in history
    assert rt.context_trace_store.requests == [
        event_session_id,
        event_session_id,
        event_session_id,
    ]


def test_openminion_runtime_opens_durable_brain_token_store(tmp_path: Path) -> None:
    from openminion.modules.brain.paths import resolve_brain_sessions_db_path
    from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore

    rt = _FakeRuntime()
    del rt.context_trace_store
    rt.storage_path = tmp_path / "state" / "openminion.db"
    rt.storage_path.parent.mkdir(parents=True)
    rt.config.storage = OpenMinionConfig().storage
    rt.config_manager = SimpleNamespace(
        env={
            "OPENMINION_HOME": str(tmp_path),
            "OPENMINION_DATA_ROOT": str(tmp_path),
        }
    )
    tui_rt = OpenMinionRuntime(rt, target="focus")
    event_session_id = f"{tui_rt.session_id}::conv:focus-{tui_rt.session_id}"
    db_path = resolve_brain_sessions_db_path(storage_path=rt.storage_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteSessionStore(db_path)
    try:
        store.create_session(session_id=event_session_id)
        store.append_event(
            event_session_id,
            event_type="llm.call.completed",
            payload={
                "provider": "openai",
                "model": "gpt-test",
                "usage": {
                    "input_tokens": 8,
                    "output_tokens": 2,
                    "total_tokens": 10,
                },
            },
        )
    finally:
        store.close()

    report = tui_rt.token_usage_report()

    assert "10 total" in report
    assert "openai/gpt-test" in report


@pytest.mark.asyncio
async def test_openminion_runtime_resets_session_usage_on_new_session_and_bind() -> (
    None
):
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    gateway.metadata = {
        "total_input_tokens_used": "40",
        "total_output_tokens_used": "2",
        "total_tokens_used": "42",
    }
    tui_rt = OpenMinionRuntime(rt)

    _ = [chunk async for chunk in tui_rt.send_message("hello")]
    assert tui_rt.token_usage_snapshot().session_total_tokens == 42

    new_id = tui_rt.create_new_session()
    reset_after_new = tui_rt.token_usage_snapshot()
    assert new_id.startswith("sess-")
    assert reset_after_new.turn_total_tokens is None
    assert reset_after_new.session_total_tokens is None
    assert reset_after_new.turn_elapsed_seconds is None

    other = rt.sessions.resolve_session(
        agent_id="alpha",
        channel="cli",
        target="tui",
        session_id="sess-existing",
    )
    rt.context_trace_store.add_event(
        other.id,
        "llm.call.completed",
        {
            "provider": "openai",
            "model": "gpt-test",
            "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
        },
    )
    tui_rt.bind_session(other.id)
    restored_after_bind = tui_rt.token_usage_snapshot()
    assert restored_after_bind.turn_total_tokens is None
    assert restored_after_bind.session_total_tokens == 10

    gateway.metadata = {
        "total_input_tokens_used": "4",
        "total_output_tokens_used": "1",
        "total_tokens_used": "5",
    }
    _ = [chunk async for chunk in tui_rt.send_message("continue")]
    assert tui_rt.token_usage_snapshot().session_total_tokens == 15

    rt.context_trace_store.add_event(
        other.id,
        "llm.call.completed",
        {
            "provider": "openai",
            "model": "gpt-test",
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        },
    )
    tui_rt.bind_session(other.id)
    assert tui_rt.token_usage_snapshot().session_total_tokens == 15


@pytest.mark.parametrize("failure_stage", ["open", "read", "close"])
def test_openminion_runtime_usage_restore_is_nonfatal(
    failure_stage: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _FakeRuntime()

    def unavailable(*_args: object, **_kwargs: object) -> list[object]:
        raise OSError("telemetry unavailable")

    if failure_stage == "open":
        monkeypatch.setattr(
            RuntimeTokenUsageMixin,
            "_token_usage_store",
            lambda _self: unavailable(),
        )
    elif failure_stage == "read":
        rt.context_trace_store.list_events = unavailable
    else:
        store = SimpleNamespace(
            list_events=lambda *_args, **_kwargs: [],
            close=unavailable,
        )
        monkeypatch.setattr(
            RuntimeTokenUsageMixin,
            "_token_usage_store",
            lambda _self: (store, True),
        )

    tui_rt = OpenMinionRuntime(rt)

    assert tui_rt.token_usage_snapshot().session_total_tokens is None


@pytest.mark.asyncio
async def test_openminion_runtime_throttles_live_usage_updates() -> None:
    rt = _FakeRuntime()
    gateway = rt.resolve_gateway("alpha")
    gateway.progress_events = [
        {"total_input_tokens_used": 100, "total_output_tokens_used": 20},
        {"total_input_tokens_used": 200, "total_output_tokens_used": 30},
        {"total_input_tokens_used": 500, "total_output_tokens_used": 50},
    ]
    gateway.metadata = {
        "total_input_tokens_used": "800",
        "total_output_tokens_used": "200",
        "total_tokens_used": "1000",
    }
    tui_rt = OpenMinionRuntime(rt)
    observed_turn_totals: list[int | None] = []
    ticks = itertools.chain([1.0, 1.1, 1.2, 1.3, 1.8, 2.0, 2.0], itertools.repeat(2.0))

    from openminion.cli.interactive.runtime import token_usage as token_usage_module

    original_monotonic = token_usage_module.time.monotonic
    token_usage_module.time.monotonic = lambda: next(ticks)
    try:
        _ = [
            chunk
            async for chunk in tui_rt.send_message(
                "stream",
                progress_callback=lambda _payload: observed_turn_totals.append(
                    tui_rt.token_usage_snapshot().turn_total_tokens
                ),
            )
        ]
    finally:
        token_usage_module.time.monotonic = original_monotonic

    assert observed_turn_totals == [120, 120, 550]
    snapshot = tui_rt.token_usage_snapshot()
    assert snapshot.turn_total_tokens == 1000
    assert snapshot.session_total_tokens == 1000
    assert snapshot.has_live_deltas is False
    assert snapshot.turn_elapsed_seconds is not None
