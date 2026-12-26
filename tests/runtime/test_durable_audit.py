from __future__ import annotations

import threading
from asyncio import CancelledError
from datetime import UTC, datetime
from pathlib import Path

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.modules.brain.runtime.safety import SafetyService, SafetyState
from openminion.modules.controlplane.runtime.audit import (
    ControlPlaneAuditLog,
    build_controlplane_audit_log,
)
from openminion.modules.controlplane.storage.sqlite import SQLiteControlPlaneStore
from openminion.modules.runtime.audit import (
    AuditEvent,
    AuditRetentionUnsupportedError,
)
from openminion.services.brain.factory.adapter import create_safety_api
from openminion.services.runtime import AgentRuntimeManager, TurnRequest, TurnResponse


def _open_log(path: Path) -> tuple[SQLiteControlPlaneStore, ControlPlaneAuditLog]:
    store = SQLiteControlPlaneStore(path)
    return store, ControlPlaneAuditLog(lambda: store)


def _event(*, trace_id: str = "trace-1", aggregate: bool = False) -> AuditEvent:
    return AuditEvent(
        kind="intervention_issued",
        actor_ref="actor-1",
        target_ref="turn:trace-1",
        timestamp=datetime(2026, 11, 30, 12, 0, tzinfo=UTC),
        trace_id=trace_id,
        session_id="session-1",
        policy_ref="kill_switch",
        artifact_refs=("artifact-1",),
        redaction_mode="strict",
        immutable=True,
        aggregate=aggregate,
    )


def _blocking_executor(started: threading.Event):
    def execute(req, emit_chunk, cancel_event):  # noqa: ANN001
        del emit_chunk
        started.set()
        cancel_event.wait(2)
        return TurnResponse(final_text=f"done:{req.trace_id}")

    return execute


def _fast_executor(req, emit_chunk, cancel_event):  # noqa: ANN001
    del emit_chunk, cancel_event
    return TurnResponse(final_text=f"done:{req.trace_id}")


class _FailingStore:
    def put_audit(self, event: object) -> None:
        del event
        raise RuntimeError("audit store unavailable")

    def list_audit(self, **kwargs: object) -> list[dict[str, object]]:
        del kwargs
        return []

    def close(self) -> None:
        return


class _CancellingStore:
    def put_audit(self, event: object) -> None:
        del event
        raise CancelledError

    def list_audit(self, **kwargs: object) -> list[dict[str, object]]:
        del kwargs
        return []

    def close(self) -> None:
        return


class _RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple[object, ...]] = []

    def emit_canonical_event(self, *args: object, **kwargs: object) -> bool:
        self.events.append((*args, kwargs))
        return True


def test_durable_adapter_round_trips_typed_event(tmp_path: Path) -> None:
    store, log = _open_log(tmp_path / "cp.db")
    event = _event(aggregate=True)

    event_id = log.append(event)

    assert list(log.iter_records()) == [(event_id, event)]
    assert store.list_audit(trace_id="trace-1")[0]["session_id"] == "session-1"
    store.close()


def test_durable_adapter_retention_delete_is_explicit(tmp_path: Path) -> None:
    store, log = _open_log(tmp_path / "cp.db")

    with pytest.raises(AuditRetentionUnsupportedError, match="cp_audit_events"):
        log.delete("audit-1")

    store.close()


def test_kill_switch_persists_per_trace_and_aggregate_read_after_restart(
    tmp_path: Path,
) -> None:
    store, log = _open_log(tmp_path / "cp.db")
    started = threading.Event()
    manager = AgentRuntimeManager(
        turn_executor=_blocking_executor(started),
        max_global_concurrency=1,
        audit_log=log,
    )
    manager.start()
    first = manager.submit_turn(
        TurnRequest(
            trace_id="trace-1",
            agent_id="agent-1",
            session_id="session-1",
            input_text="a",
        )
    )
    second = manager.submit_turn(
        TurnRequest(
            trace_id="trace-2",
            agent_id="agent-1",
            session_id="session-1",
            input_text="b",
        )
    )
    assert started.wait(2)

    manager.kill_switch(grace_s=1)
    first.result(timeout_s=3)
    second.result(timeout_s=3)
    store.close()

    fresh_store, fresh_log = _open_log(tmp_path / "cp.db")
    records = [event for _event_id, event in fresh_log.iter_records()]
    per_trace = {event.trace_id: event for event in records if not event.aggregate}
    aggregates = [event for event in records if event.aggregate]

    assert set(per_trace) == {"trace-1", "trace-2"}
    for event in per_trace.values():
        assert event.kind == "intervention_issued"
        assert event.actor_ref == "runtime.manager"
        assert event.target_ref == f"turn:{event.trace_id}"
        assert event.session_id == "session-1"
        assert event.policy_ref == "kill_switch"
        assert event.redaction_mode == "none"
        assert event.immutable is True
        assert event.artifact_refs == ()
        assert event.timestamp.tzinfo is not None
    assert len(aggregates) == 1
    assert aggregates[0].trace_id == "runtime:manager:kill"
    assert aggregates[0].aggregate is True
    assert len(fresh_store.list_audit(trace_id="trace-1")) == 1
    assert len(fresh_store.list_audit(session_id="session-1")) == 2
    assert len(fresh_store.list_audit(session_id="runtime:manager")) == 1
    fresh_store.close()


def test_kill_switch_without_traces_writes_only_aggregate(tmp_path: Path) -> None:
    store, log = _open_log(tmp_path / "cp.db")
    manager = AgentRuntimeManager(turn_executor=_fast_executor, audit_log=log)
    manager.start()

    manager.kill_switch(grace_s=0.5)

    records = [event for _event_id, event in log.iter_records()]
    assert len(records) == 1
    assert records[0].aggregate is True
    assert records[0].target_ref == "runtime:manager"
    store.close()


def test_repeated_kill_does_not_duplicate_per_trace_events(tmp_path: Path) -> None:
    store, log = _open_log(tmp_path / "cp.db")
    started = threading.Event()
    manager = AgentRuntimeManager(
        turn_executor=_blocking_executor(started),
        audit_log=log,
    )
    manager.start()
    handle = manager.submit_turn(
        TurnRequest(
            trace_id="trace-1",
            agent_id="agent-1",
            session_id="session-1",
            input_text="a",
        )
    )
    assert started.wait(2)

    manager.kill_switch(grace_s=1)
    handle.result(timeout_s=3)
    manager.kill_switch(grace_s=0.5)

    records = [event for _event_id, event in log.iter_records()]
    per_trace = [event for event in records if not event.aggregate]
    aggregates = [event for event in records if event.aggregate]
    assert len(per_trace) == 1
    assert len(aggregates) == 2
    store.close()


def test_audit_failure_does_not_block_kill_and_is_observable(
    tmp_path: Path,
) -> None:
    failed: object = _FailingStore()
    events: list[tuple[str, dict[str, object]]] = []
    manager = AgentRuntimeManager(
        turn_executor=_fast_executor,
        audit_log=ControlPlaneAuditLog(lambda: failed),
        on_runtime_event=lambda event_type, payload: events.append(
            (event_type, payload)
        ),
    )
    manager.start()

    manager.kill_switch(grace_s=0.5)

    names = [event_type for event_type, _payload in events]
    assert "runtime.manager.kill" in names
    assert "runtime.manager.audit_failed" in names
    failure_payload = dict(events[names.index("runtime.manager.audit_failed")][1])
    assert failure_payload["failed"] == 1
    assert failure_payload["error_type"] == "RuntimeError"
    assert set(failure_payload) <= {"failed", "error_type", "ts"}
    with pytest.raises(RuntimeError):
        manager.submit_turn(
            TurnRequest(
                trace_id="trace-after-kill",
                agent_id="agent-1",
                session_id="session-1",
                input_text="x",
            )
        )


def test_safety_kill_persists_session_trace_event_and_keeps_telemetry(
    tmp_path: Path,
) -> None:
    store, log = _open_log(tmp_path / "cp.db")
    telemetry = _RecordingTelemetry()

    service = SafetyService(telemetryctl=telemetry, audit_log=log)

    assert service.kill(
        session_id="session-1",
        reason="guardrail",
        metadata={"trace_id": "trace-1", "turn_id": "turn-1"},
    )
    assert service.state is SafetyState.KILLED
    assert telemetry.events and telemetry.events[0][2] == "safety.preempted"

    records = [event for _event_id, event in log.iter_records()]
    assert len(records) == 1
    assert records[0].trace_id == "trace-1"
    assert records[0].session_id == "session-1"
    assert records[0].policy_ref == "safety.kill"
    assert records[0].actor_ref == "safety.service"
    store.close()


def test_kill_switch_cancellation_completes_shutdown_then_propagates() -> None:
    started = threading.Event()
    events: list[tuple[str, dict[str, object]]] = []
    manager = AgentRuntimeManager(
        turn_executor=_blocking_executor(started),
        audit_log=ControlPlaneAuditLog(lambda: _CancellingStore()),
        on_runtime_event=lambda event_type, payload: events.append(
            (event_type, payload)
        ),
    )
    manager.start()
    handle = manager.submit_turn(
        TurnRequest(
            trace_id="trace-1",
            agent_id="agent-1",
            session_id="session-1",
            input_text="a",
        )
    )
    assert started.wait(2)

    with pytest.raises(CancelledError):
        manager.kill_switch(grace_s=1)

    handle.result(timeout_s=3)
    names = [event_type for event_type, _payload in events]
    assert "runtime.manager.kill" in names
    assert "runtime.manager.audit_failed" not in names
    kill_payload = dict(events[names.index("runtime.manager.kill")][1])
    assert kill_payload["audit_failures"] is None
    with pytest.raises(RuntimeError):
        manager.submit_turn(
            TurnRequest(
                trace_id="trace-after-kill",
                agent_id="agent-1",
                session_id="session-1",
                input_text="x",
            )
        )


def test_safety_kill_survives_ordinary_audit_failure() -> None:
    telemetry = _RecordingTelemetry()
    service = SafetyService(
        telemetryctl=telemetry,
        audit_log=ControlPlaneAuditLog(lambda: _FailingStore()),
    )

    assert service.kill(session_id="session-1", metadata={"trace_id": "trace-1"})
    assert service.state is SafetyState.KILLED
    assert telemetry.events and telemetry.events[0][2] == "safety.preempted"


def test_safety_kill_cancellation_keeps_killed_state_then_propagates() -> None:
    telemetry = _RecordingTelemetry()
    service = SafetyService(
        telemetryctl=telemetry,
        audit_log=ControlPlaneAuditLog(lambda: _CancellingStore()),
    )

    with pytest.raises(CancelledError):
        service.kill(session_id="session-1", metadata={"trace_id": "trace-1"})

    assert service.state is SafetyState.KILLED
    assert telemetry.events and telemetry.events[0][2] == "safety.preempted"


def test_safety_api_factory_passes_audit_log(tmp_path: Path) -> None:
    store, log = _open_log(tmp_path / "cp.db")
    service = create_safety_api(mode="local", audit_log=log)

    assert service.kill(session_id="session-2", metadata={"trace_id": "trace-2"})

    records = [event for _event_id, event in log.iter_records()]
    assert len(records) == 1
    assert records[0].trace_id == "trace-2"
    assert records[0].session_id == "session-2"
    store.close()


def test_controlplane_audit_log_factory_persists_and_reads(tmp_path: Path) -> None:
    config = OpenMinionConfig()
    home_root = tmp_path / "home"
    data_root = tmp_path / "data"
    home_root.mkdir()
    data_root.mkdir()
    event = _event()

    log = build_controlplane_audit_log(
        base_config=config, home_root=home_root, data_root=data_root
    )
    event_id = log.append(event)
    assert (data_root / "controlplane" / "cp.db").exists()
    log.close()

    fresh = build_controlplane_audit_log(
        base_config=config, home_root=home_root, data_root=data_root
    )
    assert list(fresh.iter_records()) == [(event_id, event)]
    fresh.close()
