import sqlite3
import json
from dataclasses import replace
from pathlib import Path

from openminion.modules.memory.storage.sqlite.migrations import (
    MIGRATIONS,
    run_migrations,
)
from openminion.modules.memory.storage.sqlite import migrations
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore
from openminion.modules.memory.models import MemoryNamespace


def test_migrations_are_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"

    with sqlite3.connect(db_path) as conn:
        run_migrations(conn)

        cursor = conn.execute("SELECT name FROM migrations ORDER BY version")
        applied = [row[0] for row in cursor.fetchall()]
        assert applied == [migration[1] for migration in MIGRATIONS]

        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
        assert "memory_records" in tables
        assert "memory_candidates" in tables
        assert "memory_fts" in tables
        assert "memory_tier_transitions" in tables

        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(memory_records)").fetchall()
        }
        assert "tier" in columns
        assert "access_count" in columns
        assert "event_time" in columns
        assert "valid_to" in columns

    with sqlite3.connect(db_path) as conn:
        run_migrations(conn)
        cursor = conn.execute("SELECT count(*) FROM migrations")
        count = cursor.fetchone()[0]
        assert count == len(MIGRATIONS)


def test_candidate_namespace_upgrade_preserves_old_rows(tmp_path, monkeypatch) -> None:
    path = tmp_path / "memory.db"
    with monkeypatch.context() as legacy:
        legacy.setattr(migrations, "MIGRATIONS", MIGRATIONS[:10])
        with sqlite3.connect(path) as conn:
            run_migrations(conn)
            conn.execute(
                """INSERT INTO memory_candidates (
                    candidate_id, session_id, proposed_scope, type, content_json,
                    tags_json, entities_json, source, confidence, evidence_json,
                    meta_json, status, created_at, updated_at
                ) VALUES ('legacy', 's1', 'session:s1', 'fact', ?, '[]', '[]',
                          'imported', 0.8, '[]', ?, 'proposed', 'before', 'before')""",
                (json.dumps({"text": "retained"}), json.dumps({"owner": "reporter"})),
            )
            old_columns = [
                row[1] for row in conn.execute("PRAGMA table_info(memory_candidates)")
            ]
            before = conn.execute("SELECT * FROM memory_candidates").fetchall()
    store = SQLiteMemoryStore(path, artifactctl=None)
    legacy_candidate = store.candidate_get("legacy")
    assert legacy_candidate is not None and legacy_candidate.namespace is None
    with sqlite3.connect(path) as conn:
        assert (
            conn.execute(
                f"SELECT {','.join(old_columns)} FROM memory_candidates"
            ).fetchall()
            == before
        )
        assert conn.execute(
            "SELECT namespace_json FROM memory_candidates"
        ).fetchone() == (None,)
    namespace = MemoryNamespace(session_id="s1", tenant_id="tenant-a")
    scoped = replace(legacy_candidate, candidate_id="scoped", namespace=namespace)
    store.candidate_put(scoped)
    store.close()
    reopened = SQLiteMemoryStore(path, artifactctl=None)
    try:
        assert reopened.candidate_get("legacy") == legacy_candidate
        assert reopened.candidate_get("scoped") == scoped
        assert (
            reopened.candidate_update("scoped", {"title": "reviewed"}).namespace
            == namespace
        )
    finally:
        reopened.close()
