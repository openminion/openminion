from __future__ import annotations

from openminion.modules.tool.base import ToolExecutionResult
from openminion.services.agent.execution.progress import _completed_event


def test_completed_event_carries_validation_reason_code() -> None:
    result = ToolExecutionResult(
        tool_name="file.read",
        ok=False,
        content="",
        verified=False,
        error="Invalid tool arguments: path required",
        data={
            "reason_code": "tool_arg_validation_failed",
            "model_tool_name": "file.read",
        },
    )

    event = _completed_event(result, None, 1)

    assert event["reason_code"] == "tool_arg_validation_failed"
    assert event["model_tool_name"] == "file.read"
