"""Restore rows and recovery files through the actual SQLite owner."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from openminion.modules.storage.migrations import (
    BackupError,
    create_snapshot,
    restore_snapshot,
)

_CRASH_AFTER_WAL_WRITE = """
import os
import sqlite3
import sys

conn = sqlite3.connect(sys.argv[1])
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA wal_autocheckpoint=0")
conn.execute("UPDATE items SET value = 'after-snapshot' WHERE id = 1")
conn.execute("INSERT INTO items VALUES (2, 'after-snapshot')")
conn.commit()
os._exit(1)
"""

_CRASH_DURING_JOURNAL_WRITE = """
import os
import sqlite3
import sys

conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("UPDATE items SET value = 'after-snapshot' WHERE id = 1")
conn.execute("PRAGMA cache_size=1")
conn.execute("BEGIN")
conn.executemany("INSERT INTO items (value) VALUES (?)", [("x" * 4096,)] * 64)
os._exit(1)
"""

_SNAPSHOT_ROWS = [(1, "snapshot")]
_COMMITTED_AFTER_SNAPSHOT_ROWS = [(1, "after-snapshot"), (2, "after-snapshot")]


def _rows(db_path: Path) -> list[tuple[int, str]]:
    with closing(sqlite3.connect(str(db_path))) as conn:
        return conn.execute("SELECT id, value FROM items ORDER BY id").fetchall()


def _snapshot_then_crash(
    tmp_path: Path, *, journal_mode: str, crash_script: str
) -> tuple[Path, Path]:
    db_path = tmp_path / "module.db"
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(f"PRAGMA journal_mode={journal_mode}")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO items VALUES (1, 'snapshot')")
        conn.commit()
    artifact = create_snapshot(
        module_id="test",
        source_db_path=db_path,
        snapshot_root=tmp_path / "snapshots",
        mode="online",
        user_version=1,
        schema_head="0001",
    )
    crashed = subprocess.run(
        [sys.executable, "-c", crash_script, str(db_path)], check=False
    )
    assert crashed.returncode == 1
    return db_path, Path(artifact.snapshot_path)


def _snapshot_then_commit_to_wal(tmp_path: Path) -> tuple[Path, Path]:
    db_path, snapshot_path = _snapshot_then_crash(
        tmp_path, journal_mode="WAL", crash_script=_CRASH_AFTER_WAL_WRITE
    )
    assert Path(f"{db_path}-wal").stat().st_size > 0
    main_file_only = tmp_path / "main-file-only.db"
    shutil.copyfile(db_path, main_file_only)
    assert _rows(main_file_only) == _SNAPSHOT_ROWS
    return db_path, snapshot_path


def test_restore_snapshot_restores_wal_database_in_place(
    tmp_path: Path,
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)

    restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert _rows(db_path) == _SNAPSHOT_ROWS
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_restore_snapshot_restores_hot_journal_database_in_place(
    tmp_path: Path,
) -> None:
    db_path, snapshot_path = _snapshot_then_crash(
        tmp_path, journal_mode="DELETE", crash_script=_CRASH_DURING_JOURNAL_WRITE
    )
    assert Path(f"{db_path}-journal").stat().st_size > 0

    restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert not Path(f"{db_path}-journal").exists()
    assert _rows(db_path) == _SNAPSHOT_ROWS


@pytest.mark.parametrize("target_exists", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_copy_preserves_target_and_closes_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_exists: bool, cancel: bool
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    target = db_path if target_exists else tmp_path / "new.db"
    error = KeyboardInterrupt() if cancel else OSError("copy interrupted")
    connect = sqlite3.connect
    opened = []
    copied = []

    class Connection(sqlite3.Connection):
        def backup(self, destination, **kwargs):
            def interrupt(status, remaining, total):
                kwargs["progress"](status, remaining, total)
                assert status == sqlite3.SQLITE_OK
                assert 0 < remaining < total
                copied.append(True)
                raise error

            super().backup(destination, pages=1, progress=interrupt, sleep=0.0)

    def tracked_connect(*args, **kwargs):
        connection = connect(*args, **kwargs, factory=Connection)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)
    with pytest.raises(type(error)) as caught:
        restore_snapshot(snapshot_path=snapshot_path, target_db_path=target)
    assert caught.value is error
    assert copied == [True]
    assert len(opened) == (3 if target_exists else 2)
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    assert _rows(snapshot_path) == _SNAPSHOT_ROWS
    if target_exists:
        assert _rows(target) == _COMMITTED_AFTER_SNAPSHOT_ROWS
        with closing(connect(target)) as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    else:
        assert target.exists()
        with closing(connect(target)) as connection:
            assert connection.execute("SELECT name FROM sqlite_master").fetchall() == []


@pytest.mark.parametrize("journal_mode", ["DELETE", "WAL"])
@pytest.mark.parametrize("transaction", ["BEGIN", "BEGIN IMMEDIATE"])
def test_restore_refuses_active_target_without_losing_committed_rows(
    tmp_path: Path, journal_mode: str, transaction: str
) -> None:
    db_path, snapshot_path = _snapshot_then_crash(
        tmp_path, journal_mode=journal_mode, crash_script=_CRASH_AFTER_WAL_WRITE
    )
    with closing(sqlite3.connect(db_path, isolation_level=None)) as blocker:
        blocker.execute(f"PRAGMA journal_mode={journal_mode}")
        blocker.execute(transaction)
        assert blocker.execute("SELECT count(*) FROM items").fetchone() == (2,)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)
        assert (
            blocker.execute("SELECT id, value FROM items ORDER BY id").fetchall()
            == _COMMITTED_AFTER_SNAPSHOT_ROWS
        )
    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS
    assert _rows(snapshot_path) == _SNAPSHOT_ROWS


@pytest.mark.parametrize("source_mode", ["DELETE", "WAL"])
def test_snapshot_validation_and_copy_share_one_read_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_mode: str
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    connect = sqlite3.connect
    observed = []
    with closing(connect(snapshot_path)) as connection:
        connection.execute(f"PRAGMA journal_mode={source_mode}")

    class Connection(sqlite3.Connection):
        def backup(self, destination, **kwargs):
            with closing(connect(snapshot_path, timeout=0.0)) as writer:
                try:
                    with writer:
                        writer.execute("UPDATE items SET value = 'new snapshot'")
                except sqlite3.OperationalError as exc:
                    assert source_mode == "DELETE"
                    assert "locked" in str(exc)
                    observed.append("locked")
                else:
                    assert source_mode == "WAL"
                    observed.append("newer version committed")
            assert self.in_transaction is True
            super().backup(destination, **kwargs)

    def connect_source(*args, **kwargs):
        return connect(*args, **kwargs, factory=Connection)

    monkeypatch.setattr(sqlite3, "connect", connect_source)
    restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)
    assert observed == (
        ["locked"] if source_mode == "DELETE" else ["newer version committed"]
    )
    assert _rows(db_path) == _SNAPSHOT_ROWS


@pytest.mark.parametrize(
    "failure",
    [
        "invalid-source",
        "busy-source",
        "corrupt-target",
        "orphan-wal",
        "orphan-journal",
        "orphan-shm",
    ],
)
def test_restore_refusal_preserves_recovery_files(tmp_path: Path, failure: str) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    with closing(sqlite3.connect(snapshot_path, timeout=0.0)) as blocker:
        if failure == "invalid-source":
            snapshot_path.write_bytes(b"invalid snapshot")
        elif failure == "busy-source":
            blocker.execute("PRAGMA journal_mode=DELETE")
            blocker.execute("BEGIN EXCLUSIVE")
        elif failure == "corrupt-target":
            db_path.write_bytes(b"corrupt target")
        else:
            db_path.unlink()
            Path(f"{db_path}-{failure.split('-')[1]}").write_bytes(
                b"orphan recovery data"
            )
        before = {
            p: p.read_bytes()
            for p in tmp_path.rglob("*")
            if p.is_file() and not p.name.endswith("-shm")
        }
        expected = BackupError if failure.startswith("orphan-") else sqlite3.Error
        with pytest.raises(expected):
            restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)
        after = {
            p: p.read_bytes()
            for p in tmp_path.rglob("*")
            if p.is_file() and not p.name.endswith("-shm")
        }
        assert after == before


def test_restore_refuses_snapshot_alias(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "snapshot.db"
    with closing(sqlite3.connect(snapshot_path)) as connection:
        connection.execute("CREATE TABLE sample(value TEXT)")
    target = tmp_path / "target.db"
    target.hardlink_to(snapshot_path)
    original = snapshot_path.read_bytes()
    with pytest.raises(BackupError, match="different databases"):
        restore_snapshot(snapshot_path=snapshot_path, target_db_path=target)
    assert snapshot_path.read_bytes() == target.read_bytes() == original


@pytest.mark.parametrize("primary_failure", [False, True])
def test_wal_cleanup_failure_is_visible_without_replacing_primary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, primary_failure: bool
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    connect = sqlite3.connect
    primary = OSError("copy failed")
    cleanup = sqlite3.OperationalError("WAL restoration failed")

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "PRAGMA journal_mode=WAL":
                raise cleanup
            return super().execute(sql, *args)

        def backup(self, destination, **kwargs):
            if primary_failure:
                raise primary
            return super().backup(destination, **kwargs)

    def connect_with_failure(*args, **kwargs):
        return connect(*args, **kwargs, factory=Connection)

    monkeypatch.setattr(sqlite3, "connect", connect_with_failure)
    with pytest.raises((OSError, sqlite3.OperationalError)) as caught:
        restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)
    assert caught.value is (primary if primary_failure else cleanup)
    if primary_failure:
        assert primary.__notes__ == [
            "Restoring target WAL mode also failed: WAL restoration failed"
        ]
    assert _rows(db_path) == (
        _COMMITTED_AFTER_SNAPSHOT_ROWS if primary_failure else _SNAPSHOT_ROWS
    )


@pytest.mark.parametrize("caller", ["runner", "module", "runtime"])
def test_restore_callers_preserve_snapshot_rows(tmp_path: Path, caller: str) -> None:
    from openminion.modules.storage.migrations import MigrationRunner
    from openminion.modules.storage.runtime.module_io import restore_module_db
    from openminion.modules.storage.runtime.module_ops import StorageModuleOps

    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    if caller == "runtime":
        restore_module_db(snapshot_path, db_path)
    elif caller == "runner":
        runner = MigrationRunner(
            module_id="storage", db_path=db_path, module_application_id=0
        )
        runner.restore(snapshot_path=snapshot_path)
    else:
        ops = StorageModuleOps(
            module_id="storage", db_path=db_path, module_application_id=0
        )
        envelope = ops.restore_envelope(snapshot_path=snapshot_path)
        assert envelope.ok is True
        assert envelope.data["db_path"] == str(db_path)
    assert _rows(db_path) == _SNAPSHOT_ROWS


@pytest.mark.parametrize("new_target", [False, True])
def test_target_lock_excludes_other_process_during_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, new_target: bool
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    target = tmp_path / "new.db" if new_target else db_path
    connect = sqlite3.connect
    observations = []

    class Connection(sqlite3.Connection):
        def backup(self, destination, **kwargs):
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import sqlite3
import sys
from contextlib import closing
with closing(sqlite3.connect(sys.argv[1], timeout=0.0)) as connection:
    for statement in ("SELECT name FROM sqlite_master", "BEGIN IMMEDIATE"):
        try:
            connection.execute(statement).fetchall()
        except sqlite3.OperationalError as error:
            assert "locked" in str(error)
        else:
            raise AssertionError("restore lock did not exclude contender")
print("reader and writer refused")
""",
                    str(target),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            observations.append(result.stdout.strip())
            return super().backup(destination, **kwargs)

    def connect_with_observer(*args, **kwargs):
        return connect(*args, **kwargs, factory=Connection)

    monkeypatch.setattr(sqlite3, "connect", connect_with_observer)
    restore_snapshot(snapshot_path=snapshot_path, target_db_path=target)
    assert observations == ["reader and writer refused"]
    assert _rows(target) == _SNAPSHOT_ROWS


def test_backup_busy_status_refuses_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    connect = sqlite3.connect
    statuses = []

    class Connection(sqlite3.Connection):
        def backup(self, destination, **kwargs):
            assert kwargs["sleep"] == 0.0
            for status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_DONE):
                statuses.append(status)
                kwargs["progress"](status, 1, 2)

    def connect_busy(*args, **kwargs):
        return connect(*args, **kwargs, factory=Connection)

    monkeypatch.setattr(sqlite3, "connect", connect_busy)
    with pytest.raises(BackupError, match="Restore is busy"):
        restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)
    assert statuses == [sqlite3.SQLITE_BUSY]
    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS


def test_process_exit_during_copy_preserves_committed_target(tmp_path: Path) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sqlite3
import sys
from pathlib import Path
from openminion.modules.storage.migrations import restore_snapshot

connect = sqlite3.connect
class Connection(sqlite3.Connection):
    def backup(self, destination, **kwargs):
        def crash(status, remaining, total):
            assert status == sqlite3.SQLITE_OK and 0 < remaining < total
            os._exit(17)
        super().backup(destination, pages=1, progress=crash, sleep=0.0)
def connect_with_crash(*args, **kwargs):
    return connect(*args, **kwargs, factory=Connection)
sqlite3.connect = connect_with_crash
restore_snapshot(snapshot_path=Path(sys.argv[1]), target_db_path=Path(sys.argv[2]))
""",
            str(snapshot_path),
            str(db_path),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 17, result.stderr
    assert Path(f"{db_path}-journal").exists()
    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS
    assert _rows(snapshot_path) == _SNAPSHOT_ROWS


def test_refused_restore_keeps_existing_writer_locked_against_other_processes(
    tmp_path: Path,
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=DELETE")
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sqlite3
import sys
from contextlib import closing
with closing(sqlite3.connect(sys.argv[1], timeout=0.0)) as contender:
    try:
        contender.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as error:
        assert "locked" in str(error)
    else:
        contender.rollback()
        raise AssertionError("restore dropped the original writer lock")
""",
                str(db_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS
