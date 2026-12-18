"""First starts on one new SQLite file, and the neighbouring contracts (#1223)."""

import sqlite3
import threading
import time

import pytest

from openminion.modules.storage.runtime.migrations import (
    DEFAULT_MIGRATIONS,
    Migration,
    MigrationError,
    run_migrations,
)


def _start_together(target, count=4):
    barrier, errors = threading.Barrier(count), []

    def worker():
        barrier.wait()
        try:
            target()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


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


def _migrate_runtime_file(path, timeout=30, trace=None):
    connection = sqlite3.connect(path, timeout=timeout, isolation_level=None)
    connection.set_trace_callback(trace)
    try:
        return run_migrations(connection)
    finally:
        connection.close()


def _seed_ledger(path):
    # An existing ledger with only the first version: the rest are pending.
    first = min(DEFAULT_MIGRATIONS, key=lambda migration: migration.version)
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        run_migrations(connection, migrations=(first,))
    finally:
        connection.close()
    return [first.version]


def _hold_writer(path):
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    return writer


def test_competing_connections_migrate_one_new_file(tmp_path):
    reference = tmp_path / "reference.db"
    _migrate_runtime_file(reference)
    expected = sorted(migration.version for migration in DEFAULT_MIGRATIONS)
    assert _ledger(reference) == expected

    for round_number in range(10):
        path = tmp_path / f"{round_number}.db"
        assert _start_together(lambda path=path: _migrate_runtime_file(path)) == []
        assert _ledger(path) == expected
        assert _schema(path) == _schema(reference)


def test_session_stores_opened_together_on_one_new_file(tmp_path):
    from openminion.modules.session.storage.migrations import MIGRATIONS
    from openminion.modules.session.storage.store import SQLiteSessionStore

    reference = tmp_path / "session-reference.db"
    SQLiteSessionStore(reference).close()
    expected = sorted(migration.version for migration in MIGRATIONS)
    assert _ledger(reference) == expected

    for round_number in range(8):
        path = tmp_path / f"session-{round_number}.db"
        # Switch the new file to WAL first: that switch is a separate start-up
        # step with its own lock failure, outside these migration owners.
        with sqlite3.connect(path) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
        assert _start_together(lambda path=path: SQLiteSessionStore(path).close()) == []
        assert _ledger(path) == expected
        assert _schema(path) == _schema(reference)


def test_current_runtime_database_needs_no_write_lock(tmp_path):
    path = tmp_path / "current.db"
    _migrate_runtime_file(path)
    writer = _hold_writer(path)
    try:
        result = _migrate_runtime_file(path, timeout=0.02)
    finally:
        writer.rollback()
        writer.close()
    assert result.applied_versions == ()


def test_current_session_store_needs_no_write_lock(tmp_path):
    from openminion.modules.session.storage.store import SQLiteSessionStore

    path = tmp_path / "session-current.db"
    store = SQLiteSessionStore(path)
    writer = _hold_writer(path)
    done = threading.Event()
    try:
        worker = threading.Thread(target=lambda: (store._migrate(), done.set()))
        worker.start()
        worker.join(timeout=2)
        assert done.is_set()
    finally:
        writer.rollback()
        writer.close()
        worker.join()
        store.close()


def test_failed_migration_rolls_back_only_itself(tmp_path):
    path = tmp_path / "failing.db"
    migrations = (
        Migration(version=1, name="first", statements=("CREATE TABLE a (x)",)),
        Migration(
            version=2,
            name="broken",
            statements=("CREATE TABLE b (x)", "ALTER TABLE missing ADD COLUMN y"),
        ),
    )
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        with pytest.raises(MigrationError, match="Migration v2"):
            run_migrations(connection, migrations=migrations)
    finally:
        connection.close()
    assert _ledger(path) == [1]
    assert [row[1] for row in _schema(path) if row[0] == "table"] == [
        "a",
        "migrations",
    ]


def test_failed_session_migration_rolls_back_only_itself(tmp_path, monkeypatch):
    from openminion.modules.session.storage import store as store_module
    from openminion.modules.session.storage.migrations import MIGRATIONS
    from openminion.modules.session.storage.migrations import Migration as Step
    from openminion.modules.session.storage.store import SQLiteSessionStore

    path = tmp_path / "session-failing.db"
    store = SQLiteSessionStore(path)
    try:
        ledger, schema = _ledger(path), _schema(path)
        last = max(migration.version for migration in MIGRATIONS)
        added = (
            Step(last + 1, "first", ("CREATE TABLE a (x)", "INSERT INTO a VALUES (1)")),
            Step(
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


def test_blocked_migration_does_not_delay_an_unrelated_database(tmp_path):
    blocked, current = tmp_path / "blocked.db", tmp_path / "unrelated.db"
    _migrate_runtime_file(current)
    _seed_ledger(blocked)
    writer = _hold_writer(blocked)
    entered, outcome = threading.Event(), []

    def trace(statement):
        if statement == "BEGIN IMMEDIATE":
            entered.set()

    worker = threading.Thread(
        target=lambda: outcome.append(
            _migrate_runtime_file(blocked, timeout=10, trace=trace)
        )
    )
    try:
        worker.start()
        assert entered.wait(timeout=5)
        assert _migrate_runtime_file(current, timeout=0.02).applied_versions == ()
        assert worker.is_alive() and not outcome
    finally:
        writer.rollback()
        writer.close()
        worker.join()
    assert outcome and outcome[0].applied_versions


def test_pending_migration_keeps_the_connection_timeout_and_error(tmp_path):
    path = tmp_path / "locked.db"
    seeded = _seed_ledger(path)
    statements = []
    writer = _hold_writer(path)
    try:
        started = time.monotonic()
        with pytest.raises(MigrationError, match="database is locked") as raised:
            _migrate_runtime_file(path, timeout=0.2, trace=statements.append)
        elapsed = time.monotonic() - started
    finally:
        writer.rollback()
        writer.close()
    assert "BEGIN IMMEDIATE" in statements
    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)
    assert "database is locked" in str(raised.value.__cause__)
    assert 0.15 <= elapsed < 5
    assert _ledger(path) == seeded


def test_ledger_creation_under_a_writer_keeps_the_connection_error(tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    statements = []
    writer = _hold_writer(path)
    try:
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            _migrate_runtime_file(path, timeout=0.05, trace=statements.append)
    finally:
        writer.rollback()
        writer.close()
    assert "CREATE TABLE IF NOT EXISTS migrations" in statements[-1]
    assert "BEGIN IMMEDIATE" not in statements


def _stale_once(real, stale):
    calls = []

    def read(*args, **kwargs):
        calls.append(args)
        return stale if len(calls) == 1 else real(*args, **kwargs)

    return read


def test_runtime_migration_rechecks_a_stale_ledger_under_its_transaction(
    tmp_path, monkeypatch
):
    # Models another connection applying every migration after this one read
    # the ledger but before it took the write transaction.
    from openminion.modules.storage.runtime import migrations as module

    path = tmp_path / "stale-ledger.db"
    _migrate_runtime_file(path)
    monkeypatch.setattr(
        module,
        "_load_applied_versions",
        _stale_once(module._load_applied_versions, set()),
    )
    assert _migrate_runtime_file(path).applied_versions == ()
    assert _ledger(path) == sorted(m.version for m in DEFAULT_MIGRATIONS)


def test_session_migration_rechecks_a_stale_ledger_under_its_transaction(tmp_path):
    from openminion.modules.session.storage.store import SQLiteSessionStore

    path = tmp_path / "session-stale-ledger.db"
    store = SQLiteSessionStore(path)
    try:
        before = _ledger(path)
        record_store = store._record_store
        real = record_store.query_dicts
        seen = []

        def query_dicts(sql, *args, **kwargs):
            if " ".join(sql.split()) == "SELECT version FROM migrations" and not seen:
                seen.append(sql)
                return []
            return real(sql, *args, **kwargs)

        record_store.query_dicts = query_dicts
        store._migrate()
        assert seen
    finally:
        store.close()
    assert _ledger(path) == before


def test_session_column_is_rechecked_under_its_transaction(tmp_path, monkeypatch):
    # Models another store adding the column between this store's check and
    # its ALTER TABLE.
    from openminion.modules.session.storage import schema
    from openminion.modules.session.storage.store import SQLiteSessionStore

    path = tmp_path / "session-stale-columns.db"
    store = SQLiteSessionStore(path)
    try:
        stale = _stale_once(schema._table_columns, {"session_id"})
        monkeypatch.setattr(schema, "_table_columns", stale)
        store._ensure_column("session_events", "prompt_context_id", "TEXT")
    finally:
        store.close()
