"""Python SDK ``resume=True`` parity with CLI ``run --resume``."""

from __future__ import annotations

import json
from typing import Any

import pytest

from openminion import Agent, APIRuntime
from openminion.base.config import OpenMinionConfig, save_config
from tests._csc_fixtures import _csc_install_default_agent
from tests.runtime.test_agent_explicit_thread import (
    ARGS,
    MESSAGE,
    _ArmedProvider,
    _model_args,
    _waiting,
)
from tests.runtime.test_turn_capture_authorization import (
    REPLY,
    _Provider,
    _runtime,
)
from tests.runtime.test_turn_denied_call_outcome import (
    DENIED_REPLY,
    _callback,
    _record_handler,
)


@pytest.fixture
def echo_runtime(tmp_path):
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    config.runtime.log_level = "ERROR"
    config.storage.path = str(tmp_path / "state.db")
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    runtime = APIRuntime.from_config_path(
        str(config_path), home_root=tmp_path, data_root=tmp_path / "data"
    )
    try:
        yield runtime
    finally:
        runtime.close()


def _thread_bodies(runtime, session_id: str, thread_id: str) -> list[str]:
    return [
        message.body
        for message in runtime.sessions.list_recent_messages(
            session_id=session_id, thread_id=thread_id, limit=20
        )
    ]


def test_build_payload_sets_resume_metadata(echo_runtime):
    with Agent(runtime=echo_runtime, session_id="sdk-resume") as agent:
        payload = agent._build_payload("hi", resume=True)
        assert payload["inbound_metadata"]["resume"] == "true"
        default_payload = agent._build_payload("hi")
        assert "resume" not in default_payload["inbound_metadata"]


def test_resume_continues_latest_thread_across_agent_instances(echo_runtime):
    with Agent(runtime=echo_runtime, session_id="sdk-resume") as first_agent:
        first = first_agent.run("first message")
    with Agent(runtime=echo_runtime, session_id="sdk-resume") as second_agent:
        resumed = second_agent.run("second message", resume=True)
        fresh = second_agent.run("third message")
    assert resumed.thread_id == first.thread_id
    assert fresh.thread_id != first.thread_id
    # Continuation is pinned in the persisted history, not only in the id.
    bodies = _thread_bodies(echo_runtime, "sdk-resume", first.thread_id)
    assert "first message" in bodies
    assert "second message" in bodies
    assert "third message" not in bodies


def test_explicit_thread_id_wins_over_resume(echo_runtime):
    with Agent(runtime=echo_runtime, session_id="sdk-resume") as agent:
        first = agent.run("first message")
        second = agent.run("second message")
        chosen = agent.run("third message", thread_id=first.thread_id, resume=True)
    assert chosen.thread_id == first.thread_id
    assert chosen.thread_id != second.thread_id
    assert "third message" in _thread_bodies(
        echo_runtime, "sdk-resume", first.thread_id
    )


def test_run_stream_resume_continues_latest_thread(echo_runtime):
    with Agent(runtime=echo_runtime, session_id="sdk-resume-stream") as first_agent:
        first = first_agent.run("first message")
    with Agent(runtime=echo_runtime, session_id="sdk-resume-stream") as second_agent:
        resumed = second_agent.run_stream(
            "second message", on_delta=lambda _event: None, resume=True
        )
        fresh = second_agent.run_stream("third message", on_delta=lambda _event: None)
    assert resumed.thread_id == first.thread_id
    assert fresh.thread_id != first.thread_id
    assert "second message" in _thread_bodies(
        echo_runtime, "sdk-resume-stream", first.thread_id
    )


class _RecordingProvider(_Provider):
    """Scripted provider that also records the request bodies."""

    def __init__(self) -> None:
        super().__init__()
        self.bodies: list[dict[str, Any]] = []

    def respond(self, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        return super().respond(body)


def test_resume_sends_the_persisted_history_to_the_model(tmp_path, monkeypatch):
    provider = _RecordingProvider()
    try:
        runtime = _runtime(tmp_path, monkeypatch, provider, constraint=None)
        try:
            with Agent(runtime=runtime, session_id="sdk-resume-history") as agent:
                agent.run("first message")
            with Agent(runtime=runtime, session_id="sdk-resume-history") as agent:
                agent.run("second message", resume=True)
                agent.run("third message")
        finally:
            runtime.close()
    finally:
        provider.close()

    texts = [json.dumps(body.get("messages", [])) for body in provider.bodies]
    # The resumed turn's model call carries the earlier exchange.
    resumed_calls = [text for text in texts if "second message" in text]
    assert any("first message" in text for text in resumed_calls)
    # A run without resume still starts clean.
    fresh_calls = [text for text in texts if "third message" in text]
    assert fresh_calls
    assert not any("first message" in text for text in fresh_calls)


@pytest.mark.parametrize("approve", [True, False], ids=["approved", "denied"])
def test_resume_preserves_pending_approval_isolation(tmp_path, monkeypatch, approve):
    provider = _ArmedProvider()
    try:
        runtime = _runtime(tmp_path, monkeypatch, provider, constraint=None)
        try:
            handled = _record_handler(runtime, monkeypatch, fail=False)
            agent = Agent(
                runtime=runtime,
                forced_tools=["memory.write"],
                session_id="sdk-resume-approval",
            )
            first = _waiting(agent, provider, ARGS, MESSAGE)
            other = Agent(
                runtime=runtime,
                forced_tools=["memory.write"],
                session_id="sdk-resume-approval",
            )
            approvals: list[Any] = []
            reply = other.run(
                "yes", resume=True, approval_callback=_callback(approvals, approve)
            )
        finally:
            runtime.close()
    finally:
        provider.close()

    # Resuming the session's latest thread meets the waiting call; the
    # approval callback decides it, exactly as with an explicit thread_id.
    assert reply.thread_id == first.thread_id
    assert _model_args(approvals) == [("memory.write", ARGS)]
    assert handled == ([ARGS] if approve else [])
    assert reply.text.endswith(REPLY if approve else DENIED_REPLY)
