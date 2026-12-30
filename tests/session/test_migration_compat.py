from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading

import pytest

from openminion.modules.session.storage import store as store_module
from openminion.modules.session.storage.migrations import MIGRATIONS, Migration
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore
from openminion.modules.storage.record_store import RecordStoreSQLite


def _bootstrap_legacy_schema(db_path, session_id: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE sessions (
              session_id           TEXT PRIMARY KEY,
              created_at           TEXT NOT NULL,
              updated_at           TEXT NOT NULL,
              title                TEXT,
              status               TEXT NOT NULL,
              active_agent_id      TEXT,
              participants_json    TEXT NOT NULL DEFAULT '[]',
              root_goal            TEXT,
              tags_json            TEXT NOT NULL DEFAULT '[]',
              config_snapshot_ref  TEXT,
              meta_json            TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE turns (
              turn_id           TEXT PRIMARY KEY,
              session_id        TEXT NOT NULL,
              ts                TEXT NOT NULL,
              role              TEXT NOT NULL,
              content           TEXT NOT NULL,
              attachments_json  TEXT NOT NULL DEFAULT '[]',
              meta_json         TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE events (
              event_id            TEXT PRIMARY KEY,
              session_id          TEXT NOT NULL,
              ts                  TEXT NOT NULL,
              type                TEXT NOT NULL,
              agent_id            TEXT,
              trace_id            TEXT,
              task_id             TEXT,
              parent_id           TEXT,
              payload_json        TEXT NOT NULL DEFAULT '{}',
              artifact_refs_json  TEXT NOT NULL DEFAULT '[]',
              memory_refs_json    TEXT NOT NULL DEFAULT '[]',
              status              TEXT,
              error_json          TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO sessions(session_id, created_at, updated_at, title, status, active_agent_id)
            VALUES (?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'legacy session', 'active', NULL)
            """,
            (session_id,),
        )
        conn.commit()
    finally:
        conn.close()


def test_existing_v1_schema_is_migrated_transparently(tmp_path) -> None:
    session_id = "legacy-session"
    db_path = tmp_path / "legacy.db"
    _bootstrap_legacy_schema(db_path, session_id)

    store = SQLiteSessionStore(db_path)
    try:
        session = store.get_session(session_id)
        assert session is not None
        assert session["title"] == "legacy session"
        assert session.get("active_profile_version") is None

        columns = {
            row["name"]
            for row in store._conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        assert "active_profile_version" in columns

        applied_migrations = {
            row["version"]
            for row in store._conn.execute("SELECT version FROM migrations").fetchall()
        }
        assert {1, 2}.issubset(applied_migrations)

        store.bind_agent(session_id, agent_id="agent.beta", profile_version="pv2")
        updated = store.get_session(session_id)
        assert updated is not None
        assert updated["active_agent_id"] == "agent.beta"
        assert updated["active_profile_version"] == "pv2"

        turn_id = store.append_turn(session_id, role="user", content="hi from legacy")
        assert turn_id

        events = store.get_events(session_id, limit=10)
        assert len(events) >= 1
    finally:
        store.close()


def _ledger(path):
    with sqlite3.connect(path) as connection:
        return [
            row[0]
            for row in connection.execute(
                "SELECT version FROM migrations ORDER BY version"
            )
        ]


def _schema(path):
    with sqlite3.connect(path) as connection:
        return sorted(
            connection.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%'"
            )
        )


def test_failed_session_migration_rolls_back_only_itself(tmp_path, monkeypatch):
    path = tmp_path / "session-failing.db"
    store = SQLiteSessionStore(path)
    try:
        ledger, schema = _ledger(path), _schema(path)
        last = max(migration.version for migration in MIGRATIONS)
        added = (
            Migration(
                last + 1, "first", ("CREATE TABLE a (x)", "INSERT INTO a VALUES (1)")
            ),
            Migration(
                last + 2,
                "broken",
                ("CREATE TABLE b (x)", "ALTER TABLE missing ADD COLUMN y"),
            ),
        )
        monkeypatch.setattr(store_module, "MIGRATIONS", (*MIGRATIONS, *added))
        with pytest.raises(sqlite3.OperationalError, match="missing"):
            store._migrate()
    finally:
        store.close()
    assert _ledger(path) == [*ledger, last + 1]
    after = _schema(path)
    assert [row for row in after if row not in schema] == [
        ("table", "a", "CREATE TABLE a (x)")
    ]
    assert all(row in after for row in schema)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT x FROM a").fetchall() == [(1,)]


def test_constructor_rechecks_a_ledger_changed_by_another_store(tmp_path, monkeypatch):
    path = tmp_path / "stale-ledger.db"
    store = SQLiteSessionStore(path)
    try:
        session_id = store.create_session(title="preserved")
    finally:
        store.close()
    migration = Migration(
        MIGRATIONS[-1].version + 1,
        "pending",
        ("CREATE TABLE applied_once (value)", "INSERT INTO applied_once VALUES (1)"),
    )
    monkeypatch.setattr(store_module, "MIGRATIONS", (*MIGRATIONS, migration))
    query_dicts = RecordStoreSQLite.query_dicts
    intervened = []

    def read_ledger(record_store, sql, params=None):
        rows = query_dicts(record_store, sql, params)
        if sql == "SELECT version FROM migrations" and not intervened:
            intervened.append(True)
            SQLiteSessionStore(path).close()
        return rows

    monkeypatch.setattr(RecordStoreSQLite, "query_dicts", read_ledger)
    store = SQLiteSessionStore(path)
    try:
        assert intervened == [True]
        assert store.get_session(session_id)["title"] == "preserved"
    finally:
        store.close()
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT value FROM applied_once").fetchall() == [(1,)]
    assert _ledger(path) == [m.version for m in (*MIGRATIONS, migration)]
    reopened = SQLiteSessionStore(path)
    try:
        assert reopened.get_session(session_id)["title"] == "preserved"
    finally:
        reopened.close()


def test_separate_connections_recheck_the_same_pending_migration(tmp_path, monkeypatch):
    path = tmp_path / "competing.db"
    stores = [SQLiteSessionStore(path), SQLiteSessionStore(path)]
    migration = Migration(
        MIGRATIONS[-1].version + 1,
        "pending",
        ("CREATE TABLE applied_once (value)", "INSERT INTO applied_once VALUES (1)"),
    )
    monkeypatch.setattr(store_module, "MIGRATIONS", (*MIGRATIONS, migration))
    barrier = threading.Barrier(2, timeout=5)
    query_dicts = RecordStoreSQLite.query_dicts

    def read_ledger(record_store, sql, params=None):
        rows = query_dicts(record_store, sql, params)
        if sql == "SELECT version FROM migrations":
            barrier.wait()
        return rows

    monkeypatch.setattr(RecordStoreSQLite, "query_dicts", read_ledger)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(store._migrate) for store in stores]
            for future in futures:
                assert future.result(timeout=10) is None
    finally:
        for store in stores:
            store.close()
    assert _ledger(path) == [m.version for m in (*MIGRATIONS, migration)]
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT value FROM applied_once").fetchall() == [(1,)]


def test_current_session_migrations_do_not_acquire_a_write_lock(tmp_path):
    path = tmp_path / "current.db"
    store = SQLiteSessionStore(path)
    statements = []
    store._conn.execute("PRAGMA busy_timeout=50")
    store._conn.set_trace_callback(statements.append)
    writer = sqlite3.connect(path)
    try:
        writer.execute("BEGIN IMMEDIATE")
        store._migrate()
        assert "BEGIN IMMEDIATE" not in statements
    finally:
        writer.rollback()
        writer.close()
        store.close()


def test_pending_session_migration_preserves_lock_error(tmp_path, monkeypatch):
    path = tmp_path / "blocked.db"
    store = SQLiteSessionStore(path)
    before = _ledger(path), _schema(path)
    migration = Migration(
        MIGRATIONS[-1].version + 1, "pending", ("CREATE TABLE pending (value)",)
    )
    monkeypatch.setattr(store_module, "MIGRATIONS", (*MIGRATIONS, migration))
    store._conn.execute("PRAGMA busy_timeout=50")
    statements = []
    store._conn.set_trace_callback(statements.append)
    writer = sqlite3.connect(path)
    try:
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            store._migrate()
        assert "BEGIN IMMEDIATE" in statements
        assert not store._conn.in_transaction
    finally:
        writer.rollback()
        writer.close()
        store.close()
    assert (_ledger(path), _schema(path)) == before


@pytest.fixture(
    params=[
        ("sessions", "active_profile_version"),
        ("session_events", "prompt_context_id"),
        ("run_records", "invocation_id"),
        ("run_records", "thread_id"),
    ]
)
def missing_session_column(tmp_path, request):
    path = tmp_path / "missing-column.db"
    table, column = request.param
    store = SQLiteSessionStore(path)
    try:
        session_id = store.create_session(title="preserved")
        store.append_turn(session_id, role="user", content="retained message")
        store._conn.execute(
            "INSERT INTO run_records(run_id, session_id, meta_json) VALUES (?, ?, ?)",
            ("retained-run", session_id, '{"retained":true}'),
        )
        store._conn.execute("DROP INDEX IF EXISTS idx_run_records_invocation")
        store._conn.execute("DROP INDEX IF EXISTS idx_run_records_session_thread")
        store._conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        store._conn.commit()
    finally:
        store.close()
    return path, table, column, session_id


def test_constructor_rechecks_column_repaired_by_another_store(
    missing_session_column, monkeypatch
):
    path, table, column, session_id = missing_session_column
    ledger = _ledger(path)
    query_dicts = RecordStoreSQLite.query_dicts
    intervened = []
    reads = []

    def read_columns(record_store, sql, params=None):
        rows = query_dicts(record_store, sql, params)
        if sql == f"PRAGMA table_info({table})":
            reads.append(sql)
        target_read = 2 if column == "thread_id" else 1
        if sql == f"PRAGMA table_info({table})" and len(reads) == target_read:
            assert column not in {row["name"] for row in rows}
            intervened.append(True)
            SQLiteSessionStore(path).close()
        return rows

    monkeypatch.setattr(RecordStoreSQLite, "query_dicts", read_columns)
    store = SQLiteSessionStore(path)
    try:
        assert intervened == [True]
        assert store.get_session(session_id)["title"] == "preserved"
        assert (
            store._conn.execute(
                "SELECT content FROM turns WHERE session_id = ?", (session_id,)
            ).fetchall()[0][0]
            == "retained message"
        )
        assert (
            store._conn.execute(
                "SELECT meta_json FROM run_records WHERE run_id = 'retained-run'"
            ).fetchone()[0]
            == '{"retained":true}'
        )
        assert [
            row["name"] for row in store._conn.execute(f"PRAGMA table_info({table})")
        ].count(column) == 1
        assert not store._conn.in_transaction
    finally:
        store.close()
    assert _ledger(path) == ledger
    reopened = SQLiteSessionStore(path)
    try:
        assert reopened.get_session(session_id)["title"] == "preserved"
    finally:
        reopened.close()


def test_separate_connections_recheck_missing_column(tmp_path, monkeypatch):
    path = tmp_path / "column-race.db"
    stores = [SQLiteSessionStore(path), SQLiteSessionStore(path)]
    stores[0]._conn.execute("ALTER TABLE sessions DROP COLUMN active_profile_version")
    stores[0]._conn.commit()
    ledger = _ledger(path)
    barrier = threading.Barrier(2, timeout=5)
    query_dicts = RecordStoreSQLite.query_dicts

    def read_columns(record_store, sql, params=None):
        rows = query_dicts(record_store, sql, params)
        if (
            sql == "PRAGMA table_info(sessions)"
            and not record_store._conn.in_transaction
        ):
            barrier.wait()
        return rows

    monkeypatch.setattr(RecordStoreSQLite, "query_dicts", read_columns)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    store._ensure_column, "sessions", "active_profile_version", "TEXT"
                )
                for store in stores
            ]
            for future in futures:
                assert future.result(timeout=10) is None
        assert [
            row["name"]
            for row in stores[0]._conn.execute("PRAGMA table_info(sessions)")
        ].count("active_profile_version") == 1
    finally:
        for store in stores:
            store.close()
    assert _ledger(path) == ledger


def test_column_repair_rolls_back_ddl_error(tmp_path):
    path = tmp_path / "column-error.db"
    store = SQLiteSessionStore(path)
    before = _schema(path), _ledger(path)
    statements = []
    store._conn.set_trace_callback(statements.append)
    try:
        with pytest.raises(sqlite3.OperationalError):
            store._ensure_column("sessions", "broken", "TEXT NOT VALID SQL")
        assert "ROLLBACK" in statements
        assert not store._conn.in_transaction
        store._ensure_column("absent_table", "unused", "TEXT")
    finally:
        store.close()
    assert (_schema(path), _ledger(path)) == before


def test_column_repair_preserves_lock_error(tmp_path):
    path = tmp_path / "locked-column.db"
    store = SQLiteSessionStore(path)
    store._conn.execute("ALTER TABLE sessions DROP COLUMN active_profile_version")
    store._conn.commit()
    store._conn.execute("PRAGMA busy_timeout=50")
    before = _schema(path), _ledger(path)
    writer = sqlite3.connect(path)
    try:
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            store._ensure_column("sessions", "active_profile_version", "TEXT")
        assert not store._conn.in_transaction
    finally:
        writer.rollback()
        writer.close()
        store.close()
    assert (_schema(path), _ledger(path)) == before
