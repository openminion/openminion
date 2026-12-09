"""Offline real-runtime documentation example for issue #1042 (v2).

Binding: openminion/openminion dev @ 278d7978
(278d7978240163da68a870a926342bf3e71979c9). a9a798c2 is main.

What this proves, in one real runtime turn per test:
- The existing compatible-HTTP fixture (`_Provider`, a scripted
  OpenAI-compatible server on 127.0.0.1 from
  tests/runtime/test_turn_capture_authorization.py) is connected to the
  actual runtime: `APIRuntime` built by the existing `_runtime` helper,
  driven through the public `Agent(runtime=...).run(...)` route, with the
  registered `memory.write` tool forced for the turn.
- Denial: the approval callback returns False -> the tool handler never
  runs, no memory record is written (no effect), and the turn ends with
  the denial reply.
- Approved effect: the approval callback returns True -> the registered
  tool handler runs exactly once and its memory record exists.
- Final outcome: the approved turn completes (`run_state == "completed"`)
  with the scripted answer, and the closure judge was consulted during
  the turn -- evidenced twice: a `purpose: judge` structured request
  reached the HTTP fixture, and the runtime's own
  `llm_call_counts_by_purpose` metadata records the judge call. The
  completed answer is the judge's scripted `final_answer`, so the
  outcome passed through the runtime closure gate, not only
  `ClosureJudgment.model_validate`. (The gate's
  `brain.closure_gate.completed` event is emitted on the brain session
  and is not readable through the runtime sessions store this fixture
  family uses, so it is not asserted here.)

Reuse only: no new public stub provider, no new fixture framework, no
automatic approvals (the callback is the test's explicit approve/deny,
as in tests/runtime/test_turn_denied_call_outcome.py), no judge/default
changes. Documentation/evidence work only; the brain/core hold is not
cleared. Fully offline: the only HTTP server is the fixture on loopback.

Run from the repo root:
    python -m pytest tests/runtime/test_example_1042_runtime.py -q
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openminion import Agent
from tests.runtime.test_turn_capture_authorization import (
    AGENT_ID,
    MESSAGE,
    NEUTRAL_CONSTRAINT,
    REPLY,
    TOOL_ARGS,
    _Provider,
    _events,
    _runtime,
    _store_rows,
    _text,
)

DENIED_REPLY = "Confirmation denied. The action was not run."
PENDING_REPLY = "Policy confirmation required."


class _CountingProvider(_Provider):
    """The existing fixture, plus a count of closure-judge requests.

    Behavior is unchanged (every response comes from `_Provider.respond`);
    the subclass only observes whether a structured `purpose: judge`
    request reached the fixture during the turn.
    """

    def __init__(self) -> None:
        super().__init__()
        self.judge_requests = 0

    def respond(self, body: dict[str, Any]) -> dict[str, Any]:
        choice = body.get("tool_choice")
        forced_submit = isinstance(choice, dict) and (
            (choice.get("function") or {}).get("name") == "submit_output"
        )
        text = _text(body)
        if forced_submit and ("purpose: judge" in text or "[JUDGE CONTEXT]" in text):
            self.judge_requests += 1
        return super().respond(body)


@pytest.fixture
def provider() -> Any:
    server = _CountingProvider()
    server.write_tool_call = True
    try:
        yield server
    finally:
        server.close()


def _record_handler(runtime: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record each run of the registered memory.write handler.

    Same call-through pattern as
    tests/runtime/test_turn_denied_call_outcome.py::_record_handler.
    """
    handled: list[Any] = []
    spec = runtime.tools.get("memory.write")
    assert spec is not None  # the tool is registered in the real runtime
    handler = spec.handler

    def recording_handler(args: dict[str, Any], ctx: Any) -> Any:
        handled.append({key: args[key] for key in TOOL_ARGS})
        return handler(args, ctx)

    monkeypatch.setattr(spec, "handler", recording_handler)
    return handled


def _run(runtime: Any, session_id: str, **run_kwargs: Any) -> Any:
    with Agent(runtime=runtime, forced_tools=["memory.write"]) as agent:
        result = agent.run(MESSAGE, session_id=session_id, **run_kwargs)
    assert result.run_state == "completed"
    return result


def test_runtime_turn_denied_tool_has_no_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: _CountingProvider
) -> None:
    runtime = _runtime(
        tmp_path, monkeypatch, provider, constraint=NEUTRAL_CONSTRAINT
    )
    approvals: list[Any] = []
    try:
        handled = _record_handler(runtime, monkeypatch)
        result = _run(
            runtime,
            "example-1042-denied",
            approval_callback=lambda name, args, _id: (
                approvals.append((name, args)) or False
            ),
        )
        rows = _store_rows(runtime)
    finally:
        runtime.close()

    # The registered tool was proposed and explicitly denied.
    assert approvals == [("memory.write", TOOL_ARGS)]
    # Denial means no effect: the handler never ran, no record was written.
    assert handled == []
    assert rows["tool_records"] == 0
    assert result.text.startswith(f"{AGENT_ID}: {DENIED_REPLY}")


def test_runtime_turn_approved_tool_runs_once_and_turn_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: _CountingProvider
) -> None:
    runtime = _runtime(
        tmp_path, monkeypatch, provider, constraint=NEUTRAL_CONSTRAINT
    )
    approvals: list[Any] = []
    try:
        handled = _record_handler(runtime, monkeypatch)
        result = _run(
            runtime,
            "example-1042-approved",
            approval_callback=lambda name, args, _id: (
                approvals.append((name, args)) or True
            ),
        )
        rows = _store_rows(runtime)
    finally:
        runtime.close()

    # Approved effect: exactly one approval, exactly one handler run,
    # and the tool's memory record now exists.
    assert approvals == [("memory.write", TOOL_ARGS)]
    assert handled == [TOOL_ARGS]
    assert rows["tool_records"] == 1

    # Final outcome through the actual closure gate: the scripted tool
    # call happened, the closure judge was consulted during this real
    # turn -- its structured request reached the HTTP fixture, and the
    # runtime's own per-purpose call counts record the judge call --
    # and the turn completed with the judge's scripted final answer.
    assert provider.requests.count("tool_call") == 1
    assert provider.judge_requests >= 1
    by_purpose = result.metadata["llm_call_counts_by_purpose"]
    if isinstance(by_purpose, str):
        by_purpose = json.loads(by_purpose)
    assert by_purpose.get("judge", 0) >= 1
    assert result.text == f"{AGENT_ID}: {REPLY}"


def test_runtime_turn_pending_confirmation_has_no_effect_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: _CountingProvider
) -> None:
    runtime = _runtime(
        tmp_path, monkeypatch, provider, constraint=NEUTRAL_CONSTRAINT
    )
    try:
        handled = _record_handler(runtime, monkeypatch)
        # No approval callback: the call waits for the user's confirmation.
        result = _run(runtime, "example-1042-pending")
        rows = _store_rows(runtime)
        prompts = _events(runtime, "policy_confirmation_prompt")
    finally:
        runtime.close()

    # Pending is distinct from denied and from approved: nothing ran,
    # nothing was written, and one confirmation prompt is outstanding.
    assert handled == []
    assert rows["tool_records"] == 0
    assert len(prompts) == 1
    assert result.text.startswith(f"{AGENT_ID}: {PENDING_REPLY}")
    assert result.metadata["respond_kind"] == "policy_confirmation_prompt"
