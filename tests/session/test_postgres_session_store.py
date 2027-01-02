from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from urllib.parse import quote_plus
import uuid

import pytest

from openminion.modules.task.scheduling.schedule import parse_iso_datetime, to_iso_utc
from openminion.modules.session.retention import SessionRetentionService
from openminion.modules.session.runtime.factory import build_module_session_store
from openminion.modules.session.storage.base import SessionStore
from openminion.modules.session.storage.store import PostgresSessionStore
from openminion.modules.session.storage.turn_leases import (
    SessionTurnBusyError,
    SessionTurnFenceError,
)
from openminion.modules.storage.engine import StorageEngineConfig
from openminion.modules.storage.backends.postgres import (
    RecordStorePostgres,
)

from tests.storage.postgres_test_utils import open_postgres_record_store

pytestmark = pytest.mark.postgres


def _schema_url(base_url: str, schema_name: str) -> str:
    separator = "&" if "?" in base_url else "?"
    return f"{base_url}{separator}options={quote_plus(f'-csearch_path={schema_name}')}"


def _open_postgres_session_store(tmp_path: Path):
    postgres_url = str(os.getenv("OPENMINION_TEST_POSTGRES_URL", "")).strip()
    if not postgres_url:
        pytest.skip("OPENMINION_TEST_POSTGRES_URL is not set")

    sqlalchemy = pytest.importorskip("sqlalchemy")
    schema_name = f"ssew_session_{uuid.uuid4().hex}"
    admin_engine = sqlalchemy.create_engine(postgres_url, future=True)
    with admin_engine.begin() as conn:
        conn.execute(sqlalchemy.text(f'CREATE SCHEMA IF NOT EXISTS "{schema_name}"'))
    engine = sqlalchemy.create_engine(
        _schema_url(postgres_url, schema_name),
        future=True,
    )
    record_store = RecordStorePostgres(engine)
    store = PostgresSessionStore(tmp_path / "sessions.db", record_store=record_store)
    return sqlalchemy, admin_engine, engine, schema_name, store


@pytest.mark.parametrize("misfire_policy", ["skip", "run_once", "catch_up(max=3)"])
def test_postgres_future_one_shot_survives_early_poll_and_reopen(
    tmp_path: Path, misfire_policy: str
) -> None:
    due_at = "2030-01-01T00:30:00.100001-02:00"
    due_utc = "2030-01-01T02:30:00.100001+00:00"
    with open_postgres_record_store("future_cron") as (record_store, _schema):
        store = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            job_id = store.add_cron_job(
                name="future-one-shot",
                schedule={"kind": "at", "at": due_at},
                payload={"kind": "systemEvent", "event_text": "Reminder"},
                misfire_policy=misfire_policy,
                delete_after_run=False,
            )
            store.set_cron_job_enabled(job_id, True, next_due_at_override=due_at)
            before = store.get_cron_job(job_id)
            assert before is not None
            assert (
                store.enqueue_due_cron_runs(
                    "daemon", now_iso="2030-01-01T02:30:00.100000+00:00"
                )
                == []
            )
            after = store.get_cron_job(job_id)
            assert after is not None
            assert after == before
            assert store.list_cron_runs(job_id=job_id) == []
        finally:
            store.close()

        reopened = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            assert reopened.get_cron_job(job_id) == after
            queued = reopened.enqueue_due_cron_runs("daemon", now_iso=due_utc)
            assert len(queued) == 1
            assert queued[0]["job_id"] == job_id
            assert queued[0]["due_at"] == due_utc
            assert reopened.enqueue_due_cron_runs("daemon", now_iso=due_utc) == []
            assert reopened.get_cron_job(job_id)["next_due_at"] is None
            assert len(reopened.list_cron_runs(job_id=job_id)) == 1
        finally:
            reopened.close()


@pytest.mark.parametrize("equal_instants", [False, True])
def test_postgres_due_jobs_use_chronological_order_before_limit(
    tmp_path: Path, equal_instants: bool
) -> None:
    with open_postgres_record_store("due_order") as (record_store, _schema):
        store = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            timestamps = {
                "future": "2029-12-31T23:30:00-02:00",
                "later": "2030-01-01T00:40:00+00:00",
                "second": "2030-01-01T01:10:00.000001+01:00",
                "first": "2030-01-01T02:10:00+02:00",
            }
            if equal_instants:
                timestamps["second"] = "2030-01-01T01:10:00+01:00"
            for job_id, due_at in timestamps.items():
                store.add_cron_job(
                    job_id=job_id,
                    name=job_id,
                    schedule={"kind": "at", "at": due_at},
                    payload={"kind": "systemEvent", "event_text": job_id},
                    misfire_policy="run_once",
                    max_lateness_s=3600,
                    delete_after_run=False,
                )
                store.set_cron_job_enabled(job_id, True, next_due_at_override=due_at)
            future = store.get_cron_job("future")

            for job_id in ("first", "second", "later"):
                queued = store.enqueue_due_cron_runs(
                    "daemon", now_iso="2030-01-01T01:00:00+00:00", max_jobs=1
                )
                assert [run["job_id"] for run in queued] == [job_id]
                assert queued[0]["due_at"] == to_iso_utc(
                    parse_iso_datetime(timestamps[job_id])
                )
                job = store.get_cron_job(job_id)
                assert job is not None
                assert job["payload"] == {"kind": "systemEvent", "event_text": job_id}
                assert job["next_due_at"] is None
                assert store.get_cron_job("future") == future
            assert (
                store.enqueue_due_cron_runs(
                    "daemon", now_iso="2030-01-01T01:00:00+00:00", max_jobs=1
                )
                == []
            )
            assert len(store.list_cron_runs()) == 3
            queued = store.enqueue_due_cron_runs(
                "daemon", now_iso="2030-01-01T01:30:00+00:00", max_jobs=1
            )
            assert [run["job_id"] for run in queued] == ["future"]
            assert len(store.list_cron_runs()) == 4
        finally:
            store.close()


@pytest.mark.parametrize("invalid_due", ["!", "not-a-date", "2030-02-30T00:00:00Z"])
def test_postgres_invalid_due_timestamp_refuses_poll_without_partial_writes(
    tmp_path: Path, invalid_due: str
) -> None:
    with open_postgres_record_store("due_order") as (record_store, _schema):
        store = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            for job_id in ("valid", "invalid"):
                store.add_cron_job(
                    job_id=job_id,
                    name=job_id,
                    schedule={"kind": "at", "at": "2030-01-01T00:00:00Z"},
                    payload={"kind": "systemEvent", "event_text": job_id},
                    misfire_policy="run_once",
                )
            store.set_cron_job_enabled(
                "invalid", True, next_due_at_override=invalid_due
            )
            before = [store.get_cron_job(job_id) for job_id in ("valid", "invalid")]

            with pytest.raises(ValueError):
                store.enqueue_due_cron_runs(
                    "daemon", now_iso="2030-01-01T01:00:00Z", max_jobs=1
                )
            assert [
                store.get_cron_job(job_id) for job_id in ("valid", "invalid")
            ] == before
            assert store.list_cron_runs() == []
            store.set_cron_job_enabled("invalid", False)
            queued = store.enqueue_due_cron_runs(
                "daemon", now_iso="2030-01-01T01:00:00Z", max_jobs=1
            )
            assert [run["job_id"] for run in queued] == ["valid"]
        finally:
            store.close()


@pytest.mark.postgres
def test_postgres_session_store_core_lifecycle_round_trip(tmp_path: Path) -> None:
    sqlalchemy, admin_engine, engine, schema_name, store = _open_postgres_session_store(
        tmp_path
    )
    try:
        session_id = store.create_session(
            initial_agent_id="hello-agent",
            profile_version="v1",
            title="Postgres Session",
            tags=["postgres"],
        )
        turn_id = store.append_turn(
            session_id,
            role="user",
            content="hello from postgres",
            meta={"source": "test"},
        )
        event_id = store.append_event(
            session_id,
            event_type="tool.completed",
            payload={"tool_name": "time", "summary": "UTC time"},
            agent_id="hello-agent",
        )

        session = store.get_session(session_id)
        first_lease = store.acquire_session_turn_lease(
            session_id,
            owner="postgres-worker-a",
            request_id="pg-req-a",
            ttl_s=60,
            now_iso="2026-07-18T10:00:00+00:00",
        )
        with pytest.raises(SessionTurnBusyError):
            store.acquire_session_turn_lease(
                session_id,
                owner="postgres-worker-b",
                request_id="pg-req-b",
                ttl_s=60,
                now_iso="2026-07-18T10:00:05+00:00",
            )
        assert store.release_session_turn_lease(
            session_id,
            owner=first_lease.owner,
            fence_token=first_lease.fence_token,
            now_iso="2026-07-18T10:00:06+00:00",
        )
        second_lease = store.acquire_session_turn_lease(
            session_id,
            owner="postgres-worker-b",
            request_id="pg-req-b",
            ttl_s=60,
            now_iso="2026-07-18T10:00:07+00:00",
        )
        assert second_lease.fence_token == first_lease.fence_token + 1
        with pytest.raises(SessionTurnFenceError):
            store.append_turn(
                session_id,
                role="user",
                content="stale postgres write",
                session_turn_fence_token=first_lease.fence_token,
            )
        fenced_turn_id = store.append_turn(
            session_id,
            role="user",
            content="active postgres write",
            session_turn_fence_token=second_lease.fence_token,
        )
        recent_turns = store.get_recent_turns(session_id, limit_messages=5)
        sessions = store.list_sessions(limit=5)
        store.update_summary(
            session_id,
            "short summary",
            summary_long="long summary",
            based_on_seq=1,
        )
        session_slice = store.get_slice(
            session_id, purpose="act", limits={"max_turns": 4}
        )

        assert session is not None
        assert session["session_id"] == session_id
        assert session["active_agent_id"] == "hello-agent"
        turn_ids = {turn["turn_id"] for turn in recent_turns}
        assert turn_id in turn_ids
        assert fenced_turn_id in turn_ids
        assert event_id in {
            event["event_id"] for event in store.get_events(session_id, limit=10)
        }
        assert any(item["session_id"] == session_id for item in sessions)
        assert session_slice["session_id"] == session_id
        assert session_slice["summary"]
    finally:
        try:
            store.close()
        finally:
            engine.dispose()
            with admin_engine.begin() as conn:
                conn.execute(
                    sqlalchemy.text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
                )
            admin_engine.dispose()


@pytest.mark.postgres
def test_build_module_session_store_returns_postgres_store(tmp_path: Path) -> None:
    postgres_url = str(os.getenv("OPENMINION_TEST_POSTGRES_URL", "")).strip()
    if not postgres_url:
        pytest.skip("OPENMINION_TEST_POSTGRES_URL is not set")

    sqlalchemy = pytest.importorskip("sqlalchemy")
    schema_name = f"ssew_factory_{uuid.uuid4().hex}"
    admin_engine = sqlalchemy.create_engine(postgres_url, future=True)
    with admin_engine.begin() as conn:
        conn.execute(sqlalchemy.text(f'CREATE SCHEMA IF NOT EXISTS "{schema_name}"'))
    try:
        store = build_module_session_store(
            config=StorageEngineConfig(
                root_dir=tmp_path / "storage",
                sqlite_path=tmp_path / "sessions.db",
                fallback_root=tmp_path,
                record_backend="record.postgres",
                record_backend_options={"url": _schema_url(postgres_url, schema_name)},
            ),
            database_path=tmp_path / "sessions.db",
            env={},
        )
        try:
            assert isinstance(store, PostgresSessionStore)
            assert isinstance(store, SessionStore)
        finally:
            store.close()
    finally:
        with admin_engine.begin() as conn:
            conn.execute(
                sqlalchemy.text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
            )
        admin_engine.dispose()


@pytest.mark.parametrize("operation", ["add", "reactivate", "release"])
def test_postgres_retention_rolls_back_event_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    with open_postgres_record_store("retention") as (record_store, _schema):
        store = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        service = SessionRetentionService(store)
        session_id = store.create_session(session_id="retention-rollback")
        hold_id = None
        if operation != "add":
            hold_id = service.add_hold(session_id=session_id, reason="legal")
        if operation == "reactivate":
            assert service.release_hold(hold_id)
        before_holds = record_store.query_rows("session_retention_holds")
        before_events = store.get_events(session_id)
        before_session = store.get_session(session_id)
        append_event = store.append_event

        def fail_after_event(*args, **kwargs):
            append_event(*args, **kwargs)
            raise RuntimeError("after real event")

        with monkeypatch.context() as patch:
            patch.setattr(store, "append_event", fail_after_event)
            with pytest.raises(RuntimeError, match="after real event"):
                if operation == "release":
                    service.release_hold(hold_id)
                else:
                    service.add_hold(session_id=session_id, reason="legal")
        store.close()
        reopened = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            assert record_store.query_rows("session_retention_holds") == before_holds
            assert reopened.get_events(session_id) == before_events
            assert reopened.get_session(session_id) == before_session
            service = SessionRetentionService(reopened)
            if operation == "release":
                assert service.release_hold(hold_id)
            else:
                assert service.add_hold(session_id=session_id, reason="legal")
            assert len(reopened.get_events(session_id)) == len(before_events) + 1
        finally:
            reopened.close()


def test_postgres_retention_hold_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_postgres_record_store("retention") as (record_store, _schema):
        store = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        service = SessionRetentionService(store)
        session_id = store.create_session(session_id="retention-lifecycle")
        created_at = "2026-01-01T00:00:00+00:00"
        monkeypatch.setattr(
            "openminion.modules.session.retention._utc_now",
            lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        hold_id = service.add_hold(session_id=session_id, reason="legal")
        assert service.add_hold(session_id=session_id, reason="legal") == hold_id
        assert service.release_hold(hold_id)
        assert not service.release_hold(hold_id)
        assert not service.release_hold("missing")
        monkeypatch.setattr(
            "openminion.modules.session.retention._utc_now",
            lambda: datetime(2026, 1, 3, tzinfo=timezone.utc),
        )
        monkeypatch.setattr(
            store._event_writer, "_utc_now_iso", lambda: "2026-01-03T00:00:00+00:00"
        )
        assert service.add_hold(session_id=session_id, reason="legal") == hold_id
        store.close()
        reopened = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            holds = record_store.query_rows("session_retention_holds")
            assert len(holds) == 1
            assert holds[0]["created_at"] == created_at
            assert holds[0]["released_at"] is None
            events = reopened.get_events(session_id)
            assert [event["event_type"] for event in events] == [
                "session.retention.hold_added",
                "session.retention.hold_released",
                "session.retention.hold_added",
            ]
            assert events[-1]["timestamp"] == "2026-01-03T00:00:00+00:00"
        finally:
            reopened.close()


def test_postgres_late_result_keeps_fences_history_and_reopen(tmp_path):
    from tests.session.test_tool_transcript_events import (
        _assert_late_result_fence_and_history,
    )

    with open_postgres_record_store("late_tool") as (record_store, _schema):
        store = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            session_id, events = _assert_late_result_fence_and_history(store)
        finally:
            store.close()
        reopened = PostgresSessionStore(
            tmp_path / "sessions.db", record_store=record_store
        )
        try:
            assert reopened.get_tool_transcript(session_id)["events"] == events
        finally:
            reopened.close()
