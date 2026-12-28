import asyncio
import json
from threading import Event

import pytest

from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.runtime.sync import turn_cancellation_scope
from openminion.modules.telemetry import cli
from openminion.modules.telemetry.invocation_inspection import (
    build_invocation_snapshot,
    read_safe_invocation_event_rows,
)
from openminion.modules.telemetry.schemas import TelemetryEvent
from openminion.modules.telemetry.service import TelemetryCtl, TelemetryService
from openminion.modules.tool import build_default_tool_registry
from tests.tools.security.test_audit_report import audit_context as audit_context
from tests.tools.security.test_review_report import _initial, _source


def test_review_failure_and_cancellation_keep_diagnostics_private(
    audit_context, tmp_path, capsys
):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    own = _source(ctx, revision, author="reviewer")
    foreign = ctx.artifactctl.ingest_bytes(b"private-source-canary").ref
    root = tmp_path / "cas"
    db = root / "telemetry" / "telemetry.db"
    service = TelemetryService(str(db), include_local_content=True)
    ctl = TelemetryCtl(service)
    ctl.bind_execution(
        "session",
        "turn",
        invocation_id="review",
        execution_id="execution",
        agent_id="reviewer",
    )
    adapter = ToolAdapter(
        workspace_root=ctx.workspace,
        artifactctl=ctx.artifactctl,
        agent_id="reviewer",
        runtime_registry=build_default_tool_registry(strict=False),
        telemetryctl=ctl,
    )
    adapter.set_telemetry_context(session_id="session", turn_id="turn")

    def review(ref, call):
        return adapter.execute(
            command={
                "command_id": call,
                "tool_name": "security.review_report",
                "args": dict(_initial(ref), summary="token=private-guidance-canary"),
                "inputs": {"permission_mode": "readonly"},
            },
            session_id="session",
            trace_id="trace",
        )

    try:
        service.record_event_sync(
            TelemetryEvent(
                session_id="session",
                turn_id="turn",
                invocation_id="review",
                execution_id="execution",
                agent_id="reviewer",
                event_type="llm.call.completed",
                data={
                    "llm_call_id": "model-call",
                    "structural_only": True,
                    "response": "private-model-canary",
                },
            )
        )
        assert review(own, "self")["error"]["code"] == "POLICY_DENIED"
        assert review(foreign, "foreign")["error"]["code"] == "INVALID_ARGUMENT"
        cancel = Event()
        cancel.set()
        with turn_cancellation_scope(cancel), pytest.raises(asyncio.CancelledError):
            review(source, "cancel")
        rows = read_safe_invocation_event_rows(service, "review")
        snapshot, _ = build_invocation_snapshot(service, "review")
    finally:
        service.close_sync()

    terminal = [r for r in rows if r["event_type"] == "tool.execution.failed"]
    assert [(r["tool_call_id"], r["status"], r["error_code"]) for r in terminal] == [
        ("self", "failed", "POLICY_DENIED"),
        ("foreign", "failed", "INVALID_ARGUMENT"),
        ("cancel", "cancelled", "CANCELLED"),
    ]
    assert not any(r["event_type"] == "tool.execution.completed" for r in rows)
    assert snapshot["segments"][0]["status"] == "cancelled"
    assert snapshot["summary"]["usage_complete"] is False
    assert all(
        snapshot["summary"][field] is None
        for field in ("input_tokens", "output_tokens", "cost_usd")
    )
    assert (
        cli.main(
            ["--data-root", str(root), "debug", "bundle", "review", "--db", str(db)]
        )
        == 0
    )
    bundle = (
        root / json.loads(capsys.readouterr().out)["bundle"]["destination_relative"]
    )
    usage = json.loads((bundle / "token-summary.json").read_text())
    assert not usage["complete"] and usage["calls_with_usage"] == 0
    assert usage["cost_usd"] is None and usage["total_tokens"] is None
    contents = "".join(path.read_text() for path in bundle.rglob("*") if path.is_file())
    assert "CANCELLED" in contents and "INVALID_ARGUMENT" in contents
    for canary in (
        "private-source-canary",
        "private-guidance-canary",
        "private-model-canary",
    ):
        assert canary not in contents and canary not in str(rows)
