"""An approved call's turn consults the closure judge before it answers.

The denied and pending halves of this contract live in
`test_turn_denied_call_outcome.py`; this module keeps only the part that
file does not observe: the judge request reaching the provider fixture
and the satisfied close verdict on the real turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.runtime.test_turn_capture_authorization import (
    AGENT_ID,
    MESSAGE,
    NEUTRAL_CONSTRAINT,
    REPLY,
    _runtime,
    _text,
)
from tests.runtime.test_turn_denied_call_outcome import (
    ARGS,
    _ArgsProvider,
    _callback,
    _record_handler,
    _rows,
    _run,
)


class _JudgeObservingProvider(_ArgsProvider):
    """The scripted provider, plus a count of closure-judge requests."""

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
    server = _JudgeObservingProvider()
    server.write_tool_call = True
    try:
        yield server
    finally:
        server.close()


def test_approved_call_consults_closure_judge_and_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: _JudgeObservingProvider,
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, provider, constraint=NEUTRAL_CONSTRAINT)
    approvals: list[Any] = []
    try:
        handled = _record_handler(runtime, monkeypatch, fail=False)
        result = _run(
            runtime,
            MESSAGE,
            "approved-call",
            approval_callback=_callback(approvals, True),
        )
        rows = _rows(runtime)
    finally:
        runtime.close()

    assert approvals == [("memory.write", ARGS)]
    assert handled == [ARGS]
    assert rows["records"] == [ARGS["title"]]
    assert provider.requests.count("tool_call") == 1
    assert provider.judge_requests >= 1
    counts = json.loads(result.metadata["llm_call_counts_by_purpose"])
    assert counts["judge"] == 1
    assert result.text == f"{AGENT_ID}: {REPLY}"
