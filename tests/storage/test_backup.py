"""Snapshot publication and SQLite CLI filename handling."""

from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess

import pytest

from openminion.modules.storage.migrations import backup


@pytest.mark.parametrize("mode", ["online", "vacuum-into", "cli-backup"])
@pytest.mark.parametrize("name", ["plain", "with space", "with'apostrophe", "日本語"])
def test_snapshot_preserves_rows_and_paths(
    tmp_path: Path, mode: str, name: str
) -> None:
    source = tmp_path / f"{name}.sqlite"
    with closing(sqlite3.connect(source)) as conn:
        conn.execute("CREATE TABLE items (value TEXT)")
        conn.execute("INSERT INTO items VALUES ('retained')")
        conn.commit()
    before = source.read_bytes()
    root = tmp_path / name

    artifact = backup.create_snapshot(
        module_id="test",
        source_db_path=source,
        snapshot_root=root,
        mode=mode,
        user_version=0,
        schema_head=None,
    )

    snapshot = Path(artifact.snapshot_path)
    assert snapshot.parent == root / f"{source.name}.bak"
    assert artifact.source_db_path == str(source)
    assert artifact.mode == mode
    assert list(snapshot.parent.iterdir()) == [snapshot]
    with closing(sqlite3.connect(snapshot)) as conn:
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT value FROM items").fetchall() == [("retained",)]
    assert source.read_bytes() == before


def test_cli_destination_token_roundtrips_quotes_and_backslashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.sqlite"
    destination = tmp_path / 'nested\\name"quoted.sqlite'
    run = subprocess.run
    calls = []

    def inspect_command(command, **kwargs):
        calls.append(command)
        assert command[:2] == ["sqlite3", str(source)]
        assert kwargs == {"check": True, "capture_output": True, "text": True}
        token = command[2].removeprefix(".backup ")
        result = run(["sqlite3", ":memory:", f".print {token}"], **kwargs)
        assert result.stdout == f"{destination}\n"
        return result

    monkeypatch.setattr(backup.subprocess, "run", inspect_command)

    backup.backup_cli(source, destination)

    assert len(calls) == 1


@pytest.mark.parametrize(
    "failure", ["missing-source", "missing-cli", "invalid-database"]
)
def test_cli_failure_publishes_no_snapshot(tmp_path: Path, failure: str) -> None:
    source = tmp_path / "source.sqlite"
    if failure != "missing-source":
        source.write_bytes(b"not a SQLite database")
    binary = (
        str(tmp_path / "missing-sqlite3") if failure == "missing-cli" else "sqlite3"
    )
    expected = {
        "missing-source": "Source database does not exist",
        "missing-cli": "sqlite3 CLI not found",
        "invalid-database": "sqlite3 .backup failed",
    }[failure]

    with pytest.raises(backup.BackupError, match=expected):
        backup.create_snapshot(
            module_id="test",
            source_db_path=source,
            snapshot_root=tmp_path / "snapshots",
            mode="cli-backup",
            user_version=0,
            schema_head=None,
            sqlite3_bin=binary,
        )

    assert not list((tmp_path / "snapshots").rglob("*.sqlite"))
    if failure == "missing-source":
        assert not source.exists()
    else:
        assert source.read_bytes() == b"not a SQLite database"
