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


def test_restore_snapshot_discards_stale_wal_from_replaced_database(
    tmp_path: Path,
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)

    restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()
    assert _rows(db_path) == _SNAPSHOT_ROWS


def test_restore_snapshot_discards_hot_journal_from_replaced_database(
    tmp_path: Path,
) -> None:
    db_path, snapshot_path = _snapshot_then_crash(
        tmp_path, journal_mode="DELETE", crash_script=_CRASH_DURING_JOURNAL_WRITE
    )
    assert Path(f"{db_path}-journal").stat().st_size > 0

    restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert not Path(f"{db_path}-journal").exists()
    assert _rows(db_path) == _SNAPSHOT_ROWS


def test_restore_snapshot_publication_failure_keeps_committed_wal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)
    publications: list[tuple[Path, Path, bool]] = []

    def fail_replace(self: Path, target: Path) -> Path:
        publications.append((self, target, Path(f"{target}-wal").exists()))
        raise OSError("injected publication failure")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="injected publication failure"):
        restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert publications == [(Path(f"{db_path}.restore.tmp"), db_path, False)]
    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS


def test_restore_snapshot_copy_failure_keeps_committed_wal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)

    def fail_copy(src: Path, dst: Path) -> Path:
        raise OSError("injected copy failure")

    monkeypatch.setattr(shutil, "copy2", fail_copy)

    with pytest.raises(OSError, match="injected copy failure"):
        restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert Path(f"{db_path}-wal").stat().st_size > 0
    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS


def test_restore_snapshot_refuses_target_with_open_reader(tmp_path: Path) -> None:
    db_path, snapshot_path = _snapshot_then_commit_to_wal(tmp_path)

    with closing(sqlite3.connect(str(db_path), isolation_level=None)) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM items").fetchone() == (2,)

        with pytest.raises(BackupError, match="in use"):
            restore_snapshot(snapshot_path=snapshot_path, target_db_path=db_path)

    assert _rows(db_path) == _COMMITTED_AFTER_SNAPSHOT_ROWS
