from __future__ import annotations

import importlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from openminion.modules.storage.migrations import Finding
from openminion.modules.storage.migrations.alembic import (
    discover_module_alembic_paths,
)
from openminion.modules.storage.migrations.module_ids import get_module_application_id
from openminion.modules.storage.migrations.registry import POSTGRES_VALIDATED_MODULES
from openminion.modules.storage.migrations.runner import MigrationRunner


ONBOARDED_MODULES = [
    "session",
    "secret",
    "skill",
    "registry",
    "artifact",
    "identity",
    "telemetry",
    "task",
    "policy",
    "retrieve",
    "a2a",
    "controlplane",
    "controlplane_telegram",
    "memory",
    "authoring",
    "compress",
]


MODULE_IMPORT_PATHS: dict[str, str] = {
    "controlplane_telegram": "openminion.modules.controlplane.channels.telegram.storage.migrations",
    "authoring": "openminion.modules.tool.authoring.storage.migrations",
    "compress": "openminion.modules.context.compress.storage.migrations",
}


@pytest.mark.parametrize("module_id", ONBOARDED_MODULES)
def test_module_run_migrations_bootstraps_alembic_baseline(
    tmp_path: Path, module_id: str
) -> None:
    db_path = tmp_path / f"{module_id}.db"
    import_path = MODULE_IMPORT_PATHS.get(
        module_id, f"openminion.modules.{module_id}.storage.migrations"
    )
    migrations = importlib.import_module(import_path)

    migrations.run_migrations(db_path)

    runner = MigrationRunner(
        module_id=module_id,
        db_path=db_path,
        module_application_id=get_module_application_id(module_id),
    )
    state = runner.detect()
    declared = migrations.list_migrations()
    schema_head = declared[-1]

    assert state.exists is True
    assert state.application_id == get_module_application_id(module_id)
    assert state.application_id_matches is True
    assert state.alembic_revision == schema_head
    assert state.om_meta["schema_head"] == schema_head
    assert "0001_baseline" in declared
    assert declared[-1] == schema_head


def test_discovery_finds_the_compress_storage_package() -> None:
    storage = importlib.import_module("openminion.modules.context.compress.storage")
    storage_root = Path(storage.__file__).resolve().parent

    ini_path, script_location = discover_module_alembic_paths("compress")

    assert script_location == storage_root / "migrations"
    assert ini_path == storage_root / "alembic.ini"


def test_every_postgres_validated_module_has_a_script_location() -> None:
    # `storage migrate --backend postgres` runs these modules and finds their
    # migrations through discovery; this catches a moved package without a database.
    missing = [
        module_id
        for module_id in sorted(POSTGRES_VALIDATED_MODULES)
        if discover_module_alembic_paths(module_id)[1] is None
    ]

    assert missing == []


@pytest.mark.parametrize("module_id", ONBOARDED_MODULES)
@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
@pytest.mark.parametrize("reject", [False, True])
def test_module_migration_verifies_before_commit(
    tmp_path, module_id, journal_mode, reject
):
    database = tmp_path / f"{module_id}.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute(f"PRAGMA journal_mode={journal_mode}")
    observed = []

    def verifier(connection):
        if (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name='alembic_version'"
            ).fetchone()
            is None
        ):
            return []
        assert connection.in_transaction
        revision = connection.execute(
            "SELECT version_num FROM alembic_version"
        ).fetchone()[0]
        assert connection.execute(
            "SELECT value FROM om_meta WHERE key='schema_head'"
        ).fetchone() == (revision,)
        with closing(sqlite3.connect(database, timeout=0)) as other:
            assert other.execute("SELECT name FROM sqlite_master").fetchall() == []
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("CREATE TABLE competing (value TEXT)")
        observed.append(revision)
        return (
            [
                Finding(
                    severity="fatal",
                    code="controlled_rejection",
                    message="Reject migration",
                )
            ]
            if reject
            else []
        )

    runner = MigrationRunner(
        module_id=module_id,
        db_path=database,
        module_application_id=get_module_application_id(module_id),
        verifier_hook=verifier,
    )
    report = runner.migrate_with_verify()
    assert report.success is not reject
    assert report.rolled_back is reject
    assert len(observed) == 1
    with closing(sqlite3.connect(database)) as connection:
        if reject:
            assert connection.execute("SELECT name FROM sqlite_master").fetchall() == []
            assert connection.execute("PRAGMA application_id").fetchone()[0] == 0
        else:
            assert connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone() == (observed[0],)
            assert connection.execute("PRAGMA application_id").fetchone()[
                0
            ] == get_module_application_id(module_id)
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == journal_mode
        connection.execute("CREATE TABLE after_migration (value TEXT)")
