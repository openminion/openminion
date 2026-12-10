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

JUDGE_REPLY = "Judge-confirmed: tabs over spaces."


class _JudgeObservingProvider(_ArgsProvider):
    """The scripted provider, plus a count of closure-judge requests.

    The judge's `final_answer` is overridden to `JUDGE_REPLY`, distinct
    from the fixture's ordinary `REPLY`, so the turn's final text can
    only match if the runtime actually surfaces the judge's answer.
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
        reply = super().respond(body)
        if forced_submit and ("purpose: judge" in text or "[JUDGE CONTEXT]" in text):
            self.judge_requests += 1
            for call in reply["choices"][0]["message"].get("tool_calls") or []:
                if call["function"]["name"] == "submit_output":
                    arguments = json.loads(call["function"]["arguments"])
                    arguments["final_answer"] = JUDGE_REPLY
                    call["function"]["arguments"] = json.dumps(arguments)
        elif forced_submit and "finalization_status" in text:
            # The base fixture answers structured requests with {}, which
            # leaves the typed finalization status unset and voids the
            # judge's close; declare the prior answer final instead.
            for call in reply["choices"][0]["message"].get("tool_calls") or []:
                if call["function"]["name"] == "submit_output":
                    call["function"]["arguments"] = json.dumps(
                        {
                            "status": "final_answer",
                            "reasoning": "The prior answer is complete.",
                        }
                    )
        return reply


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
    # The judge's answer is distinct from the ordinary fixture reply, so
    # this equality only holds if the turn surfaces the judge's answer.
    assert JUDGE_REPLY != REPLY
    assert result.text == f"{AGENT_ID}: {JUDGE_REPLY}"
