import json
import logging
import sys
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Protocol, cast

from openminion.base.config import OpenMinionConfig
from openminion.base.time import utc_now_iso as _iso_now
from openminion.modules.controlplane.constants import (
    _RUNTIME_AUDIT_MARKER,
    _RUNTIME_AUDIT_READ_LIMIT,
)
from openminion.modules.controlplane.runtime.events import validate_audit_event
from openminion.modules.runtime.audit import (
    AUDIT_EVENT_KINDS,
    AuditEventKind,
    AuditRetentionUnsupportedError,
)
from openminion.modules.runtime.audit import (
    AuditEvent as RuntimeAuditEvent,
)


class AuditRecordInvalidError(ValueError):
    """Raised when a stored audit row cannot be reconstructed."""


class _AuditRecordStore(Protocol):
    def put_audit(self, event: object) -> None: ...

    def list_audit(
        self,
        *,
        event_type: str | None = None,
        session_id: str | None = None,
        trace_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...


_AUDIT_EVENT_FIELDS = (
    "outcome",
    "severity",
    "chat_key",
    "user_key",
    "session_id",
    "agent_id",
    "trace_id",
    "span_id",
)


def emit_audit_event(
    audit_logger: object | None, event_type: str, **details: object
) -> None:
    if audit_logger is None:
        return
    if hasattr(audit_logger, "emit"):
        event_fields = {
            key: value
            for key in _AUDIT_EVENT_FIELDS
            if isinstance((value := details.get(key)), str) and value
        }
        error = details.get("error")
        if isinstance(error, dict):
            event_fields["error"] = error
        audit_logger.emit(event_type, details=dict(details), **event_fields)
        return
    if hasattr(audit_logger, "log"):
        audit_logger.log(event_type, **details)


@dataclass
class AuditEvent:
    event_type: str
    outcome: str = "ok"
    severity: str = "info"
    chat_key: str | None = None
    user_key: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    span_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=_iso_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "outcome": self.outcome,
            "severity": self.severity,
            "chat_key": self.chat_key,
            "user_key": self.user_key,
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "details": self.details,
            "error": self.error,
        }


class AuditLogger:
    def __init__(
        self, sink: Any = None, *, schema_validation_enabled: bool = False
    ) -> None:
        self.events: list[AuditEvent] = []
        self._sink = sink  # callable(AuditEvent) -> None or None
        self._schema_validation_enabled = schema_validation_enabled
        self._logger = logging.getLogger(__name__)
        self._failures = 0
        self._last_error: str | None = None
        self._wizard_step_failures = 0

    def emit(
        self,
        event_type: str,
        *,
        outcome: str = "ok",
        severity: str = "info",
        chat_key: str | None = None,
        user_key: str | None = None,
        session_id: str | None = None,
        agent_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        details: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> AuditEvent:
        ev = AuditEvent(
            event_type=event_type,
            outcome=outcome,
            severity=severity,
            chat_key=chat_key,
            user_key=user_key,
            session_id=session_id,
            agent_id=agent_id,
            trace_id=trace_id or uuid.uuid4().hex,
            span_id=span_id,
            details=details or {},
            error=error,
        )
        validate_audit_event(ev, enabled=self._schema_validation_enabled)
        self.events.append(ev)
        if ev.event_type == "cp.wizard.step.failed":
            self._wizard_step_failures += 1
        if self._sink is not None:
            try:
                self._sink(ev)
            except Exception as exc:  # noqa: BLE001
                self._failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._logger.exception(
                    "audit.sink.failure",
                    extra={
                        "event_type": ev.event_type,
                        "session_id": ev.session_id,
                        "trace_id": ev.trace_id,
                        "failure_count": self._failures,
                    },
                )
                if self._failures % 100 == 0:
                    sys.stderr.write(
                        "audit.sink.failure "
                        f"count={self._failures} "
                        f"last_error={self._last_error}\n"
                    )
        return ev

    def log(self, event: str, **payload: object) -> None:
        self.emit(event, details=dict(payload))

    def list_events(
        self,
        *,
        event_type: str | None = None,
        session_id: str | None = None,
        trace_id: str | None = None,
    ) -> list[AuditEvent]:
        out = list(self.events)
        if event_type:
            out = [e for e in out if e.event_type == event_type]
        if session_id:
            out = [e for e in out if e.session_id == session_id]
        if trace_id:
            out = [e for e in out if e.trace_id == trace_id]
        return out

    def failure_count(self) -> int:
        return self._failures

    def health_status(self) -> dict[str, Any]:
        return {
            "healthy": self._failures == 0,
            "failures": self._failures,
            "last_error": self._last_error,
            "wizard_step_failures": self._wizard_step_failures,
        }


def _audit_record(event: RuntimeAuditEvent) -> dict[str, Any]:
    if not event.trace_id:
        raise ValueError("audit event trace_id is required by cp_audit_events")
    if event.timestamp.tzinfo is None:
        raise ValueError("audit event timestamp must be timezone-aware")
    return {
        "event_id": uuid.uuid4().hex,
        "timestamp": event.timestamp.isoformat(),
        "event_type": event.kind,
        "severity": "info",
        "outcome": "ok",
        "session_id": event.session_id,
        "agent_id": event.actor_ref,
        "trace_id": event.trace_id,
        "span_id": None,
        "details": {
            _RUNTIME_AUDIT_MARKER: True,
            "target_ref": event.target_ref,
            "policy_ref": event.policy_ref,
            "artifact_refs": list(event.artifact_refs),
            "redaction_mode": event.redaction_mode,
            "immutable": event.immutable,
            "aggregate": event.aggregate,
        },
    }


def _audit_details(row: dict[str, Any]) -> dict[str, Any] | None:
    raw = row.get("details_json")
    if not isinstance(raw, str) or not raw:
        raise AuditRecordInvalidError("cp_audit_events runtime row has no details_json")
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise AuditRecordInvalidError(
            f"cp_audit_events details_json is not valid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AuditRecordInvalidError("cp_audit_events details_json is not an object")
    if parsed.get(_RUNTIME_AUDIT_MARKER) is not True:
        return None
    return parsed


def _audit_text(details: dict[str, Any], key: str) -> str:
    value = details.get(key)
    if not isinstance(value, str) or not value:
        raise AuditRecordInvalidError(
            f"cp_audit_events runtime field {key!r} is missing"
        )
    return value


def _audit_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise AuditRecordInvalidError("cp_audit_events timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AuditRecordInvalidError(
            f"cp_audit_events timestamp is not ISO-8601: {value!r}"
        ) from exc
    if parsed.tzinfo is None:
        raise AuditRecordInvalidError("cp_audit_events timestamp is timezone-naive")
    return parsed


def _audit_artifact_refs(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        raise AuditRecordInvalidError(
            "cp_audit_events artifact_refs is not a string list"
        )
    return tuple(value)


def _audit_row_event(row: dict[str, Any]) -> tuple[str, RuntimeAuditEvent] | None:
    kind = row.get("event_type")
    if kind not in AUDIT_EVENT_KINDS:
        return None
    details = _audit_details(row)
    if details is None:
        return None
    event_id = row.get("event_id")
    trace_id = row.get("trace_id")
    if not isinstance(event_id, str) or not event_id:
        raise AuditRecordInvalidError("cp_audit_events event_id is missing")
    if not isinstance(trace_id, str) or not trace_id:
        raise AuditRecordInvalidError("cp_audit_events trace_id is missing")
    session_id = row.get("session_id")
    actor_ref = row.get("agent_id")
    immutable = details.get("immutable")
    aggregate = details.get("aggregate", False)
    if not isinstance(immutable, bool) or not isinstance(aggregate, bool):
        raise AuditRecordInvalidError("cp_audit_events runtime flags are not boolean")
    return event_id, RuntimeAuditEvent(
        kind=cast(AuditEventKind, kind),
        actor_ref=actor_ref if isinstance(actor_ref, str) else "",
        target_ref=_audit_text(details, "target_ref"),
        timestamp=_audit_timestamp(row.get("timestamp")),
        trace_id=trace_id,
        session_id=session_id if isinstance(session_id, str) else "",
        policy_ref=_audit_text(details, "policy_ref"),
        artifact_refs=_audit_artifact_refs(details.get("artifact_refs")),
        redaction_mode=_audit_text(details, "redaction_mode"),
        immutable=immutable,
        aggregate=aggregate,
    )


class ControlPlaneAuditLog:
    """Durable ``AuditLog`` over the existing ``cp_audit_events`` store.

    The typed fields map onto existing columns (actor to ``agent_id``, trace and
    session directly); target, policy, artifact, redaction, immutable and
    aggregate facts travel in the existing ``details_json`` payload. Reads
    reconstruct the event and skip rows that are not runtime audit records.
    """

    def __init__(self, store_factory: Callable[[], _AuditRecordStore]) -> None:
        self._store_factory = store_factory
        self._store_handle: _AuditRecordStore | None = None
        self._store_lock = Lock()

    def _store(self) -> _AuditRecordStore:
        with self._store_lock:
            if self._store_handle is None:
                self._store_handle = self._store_factory()
            return self._store_handle

    def append(self, event: RuntimeAuditEvent) -> str:
        record = _audit_record(event)
        self._store().put_audit(record)
        return str(record["event_id"])

    def iter_records(self) -> Iterable[tuple[str, RuntimeAuditEvent]]:
        records: list[tuple[str, RuntimeAuditEvent]] = []
        for kind in AUDIT_EVENT_KINDS:
            rows = self._store().list_audit(
                event_type=kind, limit=_RUNTIME_AUDIT_READ_LIMIT
            )
            if len(rows) >= _RUNTIME_AUDIT_READ_LIMIT:
                raise AuditRecordInvalidError(
                    f"cp_audit_events returned {_RUNTIME_AUDIT_READ_LIMIT} "
                    f"{kind!r} rows; paginate before reading further"
                )
            for row in rows:
                parsed = _audit_row_event(row)
                if parsed is not None:
                    records.append(parsed)
        records.sort(key=lambda item: (item[1].timestamp, item[0]))
        return records

    def delete(self, audit_event_id: str) -> None:
        raise AuditRetentionUnsupportedError(
            "controlplane cp_audit_events retention is owned by the controlplane "
            f"janitor; this adapter cannot delete {audit_event_id!r}"
        )

    def close(self) -> None:
        with self._store_lock:
            store = self._store_handle
            self._store_handle = None
        if store is not None:
            store.close()


def build_controlplane_audit_log(
    *,
    base_config: OpenMinionConfig,
    home_root: Path,
    data_root: Path,
) -> ControlPlaneAuditLog:
    """Build a lazy durable audit log over the controlplane cp.db store."""

    def open_store() -> _AuditRecordStore:
        from openminion.modules.controlplane.config import (
            from_base_config as controlplane_from_base_config,
        )
        from openminion.modules.controlplane.storage import build_controlplane_store
        from openminion.modules.storage.engine import StorageEngineConfig

        cp_cfg = controlplane_from_base_config(
            base_config=base_config,
            home_root=home_root,
            data_root=data_root,
        )
        cp_db_path = Path(cp_cfg.sqlite_path).expanduser().resolve(strict=False)
        return cast(
            _AuditRecordStore,
            build_controlplane_store(
                config=StorageEngineConfig(
                    root_dir=cp_db_path.parent,
                    sqlite_path=cp_db_path,
                    fallback_root=cp_db_path.parent,
                    wal=cp_cfg.wal,
                    record_backend=base_config.storage.record_backend(),
                    record_backend_options=base_config.storage.record_backend_options(),
                ),
                database_path=cp_db_path,
            ),
        )

    return ControlPlaneAuditLog(store_factory=open_store)
