"""Several first starts on one new SQLite file must all succeed (#1223)."""

import sqlite3
import threading

from openminion.modules.storage.runtime.migrations import run_migrations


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


def test_competing_connections_migrate_one_new_file(tmp_path):
    for round_number in range(10):
        path = tmp_path / f"{round_number}.db"

        def migrate(path=path):
            connection = sqlite3.connect(path, timeout=30, isolation_level=None)
            try:
                run_migrations(connection)
            finally:
                connection.close()

        assert _start_together(migrate) == []
        connection = sqlite3.connect(path)
        versions = [
            row[0]
            for row in connection.execute(
                "SELECT version FROM migrations ORDER BY version"
            )
        ]
        connection.close()
        assert versions == sorted(set(versions)) and versions


def test_session_stores_opened_together_on_one_new_file(tmp_path):
    from openminion.modules.session.storage.store import SQLiteSessionStore

    for round_number in range(8):
        path = tmp_path / f"session-{round_number}.db"

        def open_store(path=path):
            SQLiteSessionStore(path).close()

        assert _start_together(open_store) == []


def _migrate_memory_file(path, barrier):
    from openminion.modules.memory.storage.sqlite.migrations import (
        run_migrations as run_memory_migrations,
    )

    connection = sqlite3.connect(path, timeout=30)
    barrier.wait()
    try:
        run_memory_migrations(connection)
    finally:
        connection.close()


def test_memory_migrations_from_several_processes_on_one_new_file(tmp_path):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    for round_number in range(4):
        path = tmp_path / f"memory-{round_number}.db"
        barrier = context.Barrier(4)
        processes = [
            context.Process(target=_migrate_memory_file, args=(str(path), barrier))
            for _ in range(4)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=120)
        assert [process.exitcode for process in processes] == [0, 0, 0, 0]
