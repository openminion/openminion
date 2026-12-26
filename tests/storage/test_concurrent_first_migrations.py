"""Concurrent SQLite runtime migrations and transaction boundaries."""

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


def test_runtime_migration_rechecks_a_stale_ledger_under_its_transaction(
    tmp_path, monkeypatch
):
    # Models another connection applying every migration after this one read
    # the ledger but before it took the write transaction.
    from openminion.modules.storage.runtime import migrations as module

    path = tmp_path / "stale-ledger.db"
    _migrate_runtime_file(path)
    load_applied_versions = module._load_applied_versions
    reads = 0

    def load_stale_once(connection):
        nonlocal reads
        reads += 1
        return set() if reads == 1 else load_applied_versions(connection)

    monkeypatch.setattr(module, "_load_applied_versions", load_stale_once)
    result = _migrate_runtime_file(path)
    assert result.applied_versions == ()
    assert result.current_version == max(m.version for m in DEFAULT_MIGRATIONS)
    assert _ledger(path) == sorted(m.version for m in DEFAULT_MIGRATIONS)
