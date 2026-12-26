from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence, Tuple

from openminion.modules.storage.record_store import RecordStore

from .session_store.metadata_strings import backfill_session_metadata_strings
from .session_store.run_facts import backfill_event_run_facts
from .sqlite import connect_database, resolve_database_path


class MigrationRows(Protocol):
    """The rows of the open migration transaction, as a `backfill` reads them."""

    def query_dicts(self, sql: str, params: Sequence[Any]) -> list[dict[str, Any]]: ...

    def insert_many(self, table: str, rows: list[dict[str, Any]]) -> int: ...


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: Tuple[str, ...]
    # Python step run after `statements`, in the same transaction, before the
    # ledger entry: a failure rolls back the whole migration.
    backfill: Callable[[MigrationRows], None] | None = None


@dataclass(frozen=True)
class MigrationResult:
    applied_versions: Tuple[int, ...]
    current_version: int


class MigrationError(RuntimeError):
    """Raised when a schema migration fails or is invalid."""


# Existing messages get the order available when the migration runs: the SQLite
# rowid order, or on Postgres, which stores no insertion order, the pre-upgrade
# read order `(created_at, id)`.
_MESSAGE_APPEND_SEQ_BACKFILL = """
            UPDATE messages
            SET append_seq = rowid
            """
_POSTGRES_MESSAGE_APPEND_SEQ_BACKFILL = """
            UPDATE messages
            SET append_seq = ordered.append_seq
            FROM (
                SELECT
                    id,
                    ROW_NUMBER() OVER (
                        PARTITION BY session_id
                        ORDER BY created_at ASC, id ASC
                    ) AS append_seq
                FROM messages
            ) AS ordered
            WHERE messages.id = ordered.id
            """


DEFAULT_MIGRATIONS: Tuple[Migration, ...] = (
    Migration(
        version=1,
        name="bootstrap_core_tables",
        statements=(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL UNIQUE,
                channel TEXT NOT NULL,
                target TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_sessions_channel_target ON sessions(channel, target)
            """,
            """
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                body TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_messages_session_created ON messages(session_id, created_at, id)
            """,
            """
            CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_events_session_created ON events(session_id, created_at, id)
            """,
            """
            CREATE TABLE idempotency_keys (
                method TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                request_hash TEXT NOT NULL DEFAULT '',
                response_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'completed',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (method, idempotency_key)
            )
            """,
            """
            CREATE INDEX idx_idempotency_keys_created ON idempotency_keys(created_at)
            """,
        ),
    ),
    Migration(
        version=2,
        name="add_session_contexts_table",
        statements=(
            """
            CREATE TABLE session_contexts (
                session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                pinned_context TEXT NOT NULL DEFAULT '',
                rolling_summary TEXT NOT NULL DEFAULT '',
                compacted_until_rowid INTEGER NOT NULL DEFAULT 0,
                compacted_until_created_at TEXT NOT NULL DEFAULT '',
                compacted_until_message_id TEXT NOT NULL DEFAULT '',
                compacted_message_count INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_session_contexts_updated ON session_contexts(updated_at)
            """,
        ),
    ),
    Migration(
        version=3,
        name="add_agent_runtime_and_a2a_tables",
        statements=(
            """
            CREATE TABLE daemon_registry (
                agent_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                config_path TEXT NOT NULL DEFAULT '',
                workspace_root TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'stopped',
                registered_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_daemon_registry_status ON daemon_registry(status)
            """,
            """
            CREATE TABLE daemon_heartbeats (
                agent_id TEXT PRIMARY KEY,
                pid INTEGER NOT NULL DEFAULT 0,
                host TEXT NOT NULL DEFAULT '',
                port INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'idle',
                active_run_id TEXT NOT NULL DEFAULT '',
                last_heartbeat_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE INDEX idx_daemon_heartbeats_last_heartbeat ON daemon_heartbeats(last_heartbeat_at)
            """,
            """
            CREATE TABLE a2a_jobs (
                id TEXT PRIMARY KEY,
                from_agent TEXT NOT NULL DEFAULT '',
                to_agent TEXT NOT NULL DEFAULT '',
                message_type TEXT NOT NULL DEFAULT 'task',
                payload_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'new',
                idempotency_key TEXT NOT NULL DEFAULT '',
                lease_token TEXT NOT NULL DEFAULT '',
                lease_expires_at TEXT NOT NULL DEFAULT '',
                retry_count INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 3,
                priority INTEGER NOT NULL DEFAULT 0,
                visible_after TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                result_json TEXT NOT NULL DEFAULT '{}',
                error TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_a2a_jobs_to_agent_status ON a2a_jobs(to_agent, status, visible_after)
            """,
            """
            CREATE INDEX idx_a2a_jobs_idempotency ON a2a_jobs(to_agent, idempotency_key)
            """,
        ),
    ),
    Migration(
        version=4,
        name="add_vector_memory_tables",
        statements=(
            """
            CREATE TABLE memory_records (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                message_id TEXT,
                event_id INTEGER,
                chunk_ref TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                content_type TEXT NOT NULL DEFAULT 'text',
                scope TEXT NOT NULL DEFAULT 'session',
                agent_id TEXT NOT NULL DEFAULT '',
                project_id TEXT NOT NULL DEFAULT '',
                idempotency_key TEXT NOT NULL UNIQUE,
                importance INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_memory_records_session ON memory_records(session_id, created_at)
            """,
            """
            CREATE INDEX idx_memory_records_idempotency ON memory_records(idempotency_key)
            """,
            """
            CREATE INDEX idx_memory_records_scope ON memory_records(scope, agent_id, project_id)
            """,
            """
            CREATE TABLE memory_vectors (
                id TEXT PRIMARY KEY,
                memory_record_id TEXT NOT NULL REFERENCES memory_records(id) ON DELETE CASCADE,
                provider TEXT NOT NULL DEFAULT 'zvec',
                model TEXT NOT NULL DEFAULT '',
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL DEFAULT 1536,
                sync_status TEXT NOT NULL DEFAULT 'pending',
                error_message TEXT NOT NULL DEFAULT '',
                retry_count INTEGER NOT NULL DEFAULT 0,
                last_retry_at TEXT NOT NULL DEFAULT '',
                embedded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE INDEX idx_memory_vectors_record ON memory_vectors(memory_record_id)
            """,
            """
            CREATE INDEX idx_memory_vectors_status ON memory_vectors(sync_status, created_at)
            """,
        ),
    ),
    Migration(
        version=5,
        name="add_message_conversation_id",
        statements=(
            """
            ALTER TABLE messages
            ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''
            """,
            """
            CREATE INDEX idx_messages_session_conversation_created
            ON messages(session_id, conversation_id, created_at, id)
            """,
        ),
    ),
    Migration(
        version=6,
        name="add_message_thread_attach_ids",
        statements=(
            """
            ALTER TABLE messages
            ADD COLUMN thread_id TEXT NOT NULL DEFAULT ''
            """,
            """
            ALTER TABLE messages
            ADD COLUMN attach_id TEXT NOT NULL DEFAULT ''
            """,
            """
            CREATE INDEX idx_messages_session_conversation_thread_created
            ON messages(session_id, conversation_id, thread_id, created_at, id)
            """,
        ),
    ),
    Migration(
        version=7,
        name="add_session_lifecycle_columns",
        statements=(
            """
            ALTER TABLE sessions
            ADD COLUMN status TEXT NOT NULL DEFAULT 'active'
            """,
            """
            ALTER TABLE sessions
            ADD COLUMN last_activity_at TEXT NOT NULL DEFAULT ''
            """,
            """
            ALTER TABLE sessions
            ADD COLUMN closed_at TEXT DEFAULT NULL
            """,
            """
            ALTER TABLE sessions
            ADD COLUMN expires_at TEXT DEFAULT NULL
            """,
        ),
    ),
    Migration(
        version=8,
        name="add_session_context_summary_short",
        statements=(
            """
            ALTER TABLE session_contexts
            ADD COLUMN summary_short TEXT NOT NULL DEFAULT ''
            """,
        ),
    ),
    Migration(
        version=9,
        name="add_room_participants_and_active_agent",
        statements=(
            """
            ALTER TABLE sessions
            ADD COLUMN active_agent_id TEXT DEFAULT NULL
            """,
            """
            CREATE TABLE room_participants (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                participant_type TEXT NOT NULL,
                participant_id TEXT NOT NULL,
                channel TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL DEFAULT 'participant',
                display_name TEXT NOT NULL DEFAULT '',
                joined_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                left_at TEXT DEFAULT NULL,
                UNIQUE(session_id, participant_type, participant_id)
            )
            """,
            """
            CREATE INDEX idx_room_participants_session_joined
            ON room_participants(session_id, joined_at, id)
            """,
            """
            CREATE INDEX idx_room_participants_lookup
            ON room_participants(session_id, participant_type, participant_id, left_at)
            """,
        ),
    ),
    Migration(
        version=10,
        name="add_session_turn_leases",
        statements=(
            """
            CREATE TABLE session_turn_leases (
                session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                owner TEXT NOT NULL,
                request_id TEXT NOT NULL,
                fence_token INTEGER NOT NULL,
                acquired_at TEXT NOT NULL,
                renewed_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                released_at TEXT DEFAULT NULL
            )
            """,
            """
            CREATE INDEX idx_session_turn_leases_expires
            ON session_turn_leases(expires_at)
            """,
        ),
    ),
    Migration(
        version=11,
        name="add_canonical_events_and_capture_holds",
        statements=(
            """
            ALTER TABLE events
            ADD COLUMN canonical_event_id TEXT DEFAULT NULL
            """,
            """
            CREATE UNIQUE INDEX idx_events_canonical_event_id
            ON events(canonical_event_id)
            """,
            """
            CREATE TABLE session_retention_holds (
                hold_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                reason TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                released_at TEXT DEFAULT NULL,
                schema_version TEXT NOT NULL DEFAULT 'session_retention_hold.v1'
            )
            """,
            """
            CREATE INDEX idx_session_retention_holds_session
            ON session_retention_holds(session_id, released_at)
            """,
        ),
    ),
    Migration(
        version=12,
        name="add_message_append_seq",
        statements=(
            """
            ALTER TABLE messages
            ADD COLUMN append_seq INTEGER NOT NULL DEFAULT 0
            """,
            _MESSAGE_APPEND_SEQ_BACKFILL,
            """
            CREATE UNIQUE INDEX idx_messages_session_append_seq
            ON messages(session_id, append_seq)
            """,
            """
            DROP INDEX idx_messages_session_created
            """,
            """
            CREATE INDEX idx_messages_session_created
            ON messages(session_id, created_at, append_seq)
            """,
            # A compaction boundary is a message position. Positions inside a
            # group of messages sharing one created_at were decided by the
            # random message id, so which of them were compacted is unknown.
            # When the anchor message shares its created_at with another
            # message, or is missing, move the boundary back to the last message
            # stored before that created_at and treat the whole group as not
            # compacted.
            """
            UPDATE session_contexts
            SET
                compacted_message_count = CASE
                    WHEN compacted_message_count - compacted_until_rowid + (
                        SELECT COUNT(*)
                        FROM messages AS earlier
                        WHERE earlier.session_id = session_contexts.session_id
                          AND earlier.created_at
                              < session_contexts.compacted_until_created_at
                    ) < 0 THEN 0
                    ELSE compacted_message_count - compacted_until_rowid + (
                        SELECT COUNT(*)
                        FROM messages AS earlier
                        WHERE earlier.session_id = session_contexts.session_id
                          AND earlier.created_at
                              < session_contexts.compacted_until_created_at
                    )
                END,
                compacted_until_message_id = COALESCE(
                    (
                        SELECT earlier.id
                        FROM messages AS earlier
                        WHERE earlier.session_id = session_contexts.session_id
                          AND earlier.created_at
                              < session_contexts.compacted_until_created_at
                        ORDER BY earlier.created_at DESC, earlier.append_seq DESC
                        LIMIT 1
                    ),
                    ''
                ),
                compacted_until_created_at = COALESCE(
                    (
                        SELECT earlier.created_at
                        FROM messages AS earlier
                        WHERE earlier.session_id = session_contexts.session_id
                          AND earlier.created_at
                              < session_contexts.compacted_until_created_at
                        ORDER BY earlier.created_at DESC, earlier.append_seq DESC
                        LIMIT 1
                    ),
                    ''
                ),
                compacted_until_rowid = (
                    SELECT COUNT(*)
                    FROM messages AS earlier
                    WHERE earlier.session_id = session_contexts.session_id
                      AND earlier.created_at
                          < session_contexts.compacted_until_created_at
                )
            WHERE compacted_until_rowid > (
                SELECT COUNT(*)
                FROM messages AS earlier
                WHERE earlier.session_id = session_contexts.session_id
                  AND earlier.created_at < session_contexts.compacted_until_created_at
            )
              AND (
                  EXISTS (
                      SELECT 1
                      FROM messages AS tied
                      WHERE tied.session_id = session_contexts.session_id
                        AND tied.created_at = session_contexts.compacted_until_created_at
                        AND tied.id <> session_contexts.compacted_until_message_id
                  )
                  OR NOT EXISTS (
                      SELECT 1
                      FROM messages AS anchor
                      WHERE anchor.session_id = session_contexts.session_id
                        AND anchor.id = session_contexts.compacted_until_message_id
                        AND anchor.created_at
                            = session_contexts.compacted_until_created_at
                  )
              )
            """,
        ),
    ),
    Migration(
        version=13,
        name="add_event_run_facts",
        statements=(
            """
            CREATE TABLE event_run_facts (
                event_id INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
                session_id TEXT NOT NULL,
                run_key TEXT NOT NULL,
                run_key_digest TEXT NOT NULL,
                run_state TEXT NOT NULL,
                has_step INTEGER NOT NULL,
                has_error INTEGER NOT NULL,
                conversation_key TEXT NOT NULL,
                thread_key TEXT NOT NULL,
                has_invocation INTEGER NOT NULL,
                has_attach INTEGER NOT NULL,
                attach_role TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX idx_event_run_facts_session
            ON event_run_facts(session_id, event_id)
            """,
            """
            CREATE INDEX idx_event_run_facts_run
            ON event_run_facts(session_id, run_key_digest, event_id)
            """,
        ),
        backfill=backfill_event_run_facts,
    ),
    Migration(
        version=14,
        name="add_room_participant_join_seq",
        statements=(
            """
            ALTER TABLE room_participants
            ADD COLUMN join_seq INTEGER NOT NULL DEFAULT 0
            """,
            # Existing participants keep the order they listed in before the
            # upgrade: each session's rows are numbered in (joined_at, id)
            # order. UPDATE ... FROM needs SQLite 3.33; the correlated
            # subquery keeps the same numbering on SQLite and PostgreSQL.
            # Which participant of two with one joined_at joined first was
            # not stored, so ties keep their id order.
            """
            UPDATE room_participants
            SET join_seq = (
                SELECT COUNT(*) + 1
                FROM room_participants AS earlier
                WHERE earlier.session_id = room_participants.session_id
                  AND (
                      earlier.joined_at < room_participants.joined_at
                      OR (
                          earlier.joined_at = room_participants.joined_at
                          AND earlier.id < room_participants.id
                      )
                  )
            )
            """,
            """
            CREATE UNIQUE INDEX idx_room_participants_session_join_seq
            ON room_participants(session_id, join_seq)
            """,
        ),
    ),
    Migration(
        version=15,
        name="add_session_metadata_strings",
        statements=(
            # The string members of each session's metadata, for the
            # PostgreSQL metadata filter (session_store/metadata_strings.py).
            # Names and values are stored as their JSON string text; only
            # the digest is indexed, so long names and values add no index
            # size limit.
            """
            CREATE TABLE session_metadata_strings (
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                entry_digest TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX idx_session_metadata_strings_entry
            ON session_metadata_strings(entry_digest, session_id)
            """,
            """
            CREATE INDEX idx_session_metadata_strings_session
            ON session_metadata_strings(session_id)
            """,
        ),
        backfill=backfill_session_metadata_strings,
    ),
    Migration(
        version=16,
        name="session_image_generation",
        statements=(
            "ALTER TABLE sessions ADD COLUMN image_generation TEXT NOT NULL DEFAULT ''",
            "UPDATE sessions SET image_generation = lower(hex(randomblob(16)))",
        ),
    ),
)


_MIGRATION_LEDGER_SQL = """
CREATE TABLE IF NOT EXISTS migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


def migrate_database(
    database_path: str | Path,
    migrations: Sequence[Migration] = DEFAULT_MIGRATIONS,
) -> MigrationResult:
    path = resolve_database_path(database_path)
    connection = connect_database(path)
    try:
        return run_migrations(connection, migrations=migrations)
    finally:
        connection.close()


def run_migrations(
    connection: sqlite3.Connection,
    migrations: Sequence[Migration] = DEFAULT_MIGRATIONS,
) -> MigrationResult:
    ordered_migrations = _normalize_migrations(migrations)
    _ensure_migration_ledger(connection)
    applied_versions = _load_applied_versions(connection)
    newly_applied: list[int] = []

    for migration in ordered_migrations:
        if migration.version in applied_versions:
            continue

        try:
            connection.execute("BEGIN IMMEDIATE")
            if migration.version in _load_applied_versions(connection):
                # Another connection applied it while this one waited for the lock.
                connection.rollback()
                applied_versions.add(migration.version)
                continue
            for statement in migration.statements:
                connection.execute(statement)
            if migration.backfill is not None:
                migration.backfill(_SqliteMigrationRows(connection))
            connection.execute(
                "INSERT INTO migrations(version, name, applied_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
                (migration.version, migration.name),
            )
            connection.commit()
            applied_versions.add(migration.version)
            newly_applied.append(migration.version)
        except (sqlite3.Error, ValueError) as exc:
            # ValueError: a backfill that cannot read a stored row.
            connection.rollback()
            raise MigrationError(
                f"Migration v{migration.version} ({migration.name}) failed: {exc}"
            ) from exc
        finally:
            # Any other error from a backfill rolls the migration back too.
            if connection.in_transaction:
                connection.rollback()

    current_version = max(applied_versions) if applied_versions else 0
    return MigrationResult(
        applied_versions=tuple(newly_applied), current_version=current_version
    )


class _SqliteMigrationRows:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def query_dicts(self, sql: str, params: Sequence[Any]) -> list[dict[str, Any]]:
        cursor = self._connection.execute(sql, tuple(params))
        columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def insert_many(self, table: str, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        columns = list(rows[0])
        self._connection.executemany(
            f"INSERT INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            [tuple(row[column] for column in columns) for row in rows],
        )
        return len(rows)


def _normalize_migrations(migrations: Iterable[Migration]) -> list[Migration]:
    ordered = sorted(migrations, key=lambda item: item.version)
    seen_versions: set[int] = set()

    for migration in ordered:
        if migration.version <= 0:
            raise MigrationError(
                f"Migration version must be positive: {migration.version}"
            )
        if migration.version in seen_versions:
            raise MigrationError(
                f"Duplicate migration version detected: {migration.version}"
            )
        if not migration.statements:
            raise MigrationError(f"Migration v{migration.version} has no statements")

        seen_versions.add(migration.version)

    return ordered


def _ensure_migration_ledger(connection: sqlite3.Connection) -> None:
    connection.execute(_MIGRATION_LEDGER_SQL)
    connection.commit()


def _load_applied_versions(connection: sqlite3.Connection) -> set[int]:
    rows = connection.execute(
        "SELECT version FROM migrations ORDER BY version ASC"
    ).fetchall()
    versions: set[int] = set()
    for row in rows:
        if isinstance(row, sqlite3.Row):
            versions.add(int(row["version"]))
        else:
            versions.add(int(row[0]))
    return versions


def migrate_record_store(
    record_store: RecordStore,
    *,
    backend_type: str,
    migrations: Sequence[Migration] = DEFAULT_MIGRATIONS,
) -> MigrationResult:
    ordered_migrations = _normalize_migrations(migrations)
    _ensure_migration_ledger_store(record_store)
    applied_versions = _load_applied_versions_store(record_store)
    newly_applied: list[int] = []

    for migration in ordered_migrations:
        if migration.version in applied_versions:
            continue
        statements = _adapt_migration_statements(
            migration.statements,
            backend_type=backend_type,
        )
        try:
            with record_store.transaction():
                for statement in statements:
                    record_store.execute_count(statement)
                if migration.backfill is not None:
                    migration.backfill(record_store)
                record_store.execute_count(
                    "INSERT INTO migrations(version, name, applied_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
                    (migration.version, migration.name),
                )
        except Exception as exc:  # noqa: BLE001
            raise MigrationError(
                f"Migration v{migration.version} ({migration.name}) failed: {exc}"
            ) from exc
        applied_versions.add(migration.version)
        newly_applied.append(migration.version)

    current_version = max(applied_versions) if applied_versions else 0
    return MigrationResult(
        applied_versions=tuple(newly_applied),
        current_version=current_version,
    )


def _ensure_migration_ledger_store(record_store: RecordStore) -> None:
    record_store.execute_count(_MIGRATION_LEDGER_SQL)


def _load_applied_versions_store(record_store: RecordStore) -> set[int]:
    rows = record_store.query_dicts(
        "SELECT version FROM migrations ORDER BY version ASC"
    )
    return {int(row["version"]) for row in rows}


def _adapt_migration_statements(
    statements: Sequence[str],
    *,
    backend_type: str,
) -> tuple[str, ...]:
    if backend_type.strip().lower() != "postgres":
        return tuple(statements)
    adapted: list[str] = []
    for statement in statements:
        normalized = (
            statement.replace(
                "id INTEGER PRIMARY KEY AUTOINCREMENT",
                "id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY",
            )
            .replace("embedding BLOB NOT NULL", "embedding BYTEA NOT NULL")
            .replace("event_id INTEGER PRIMARY KEY", "event_id BIGINT PRIMARY KEY")
            .replace(
                "lower(hex(randomblob(16)))",
                "replace(gen_random_uuid()::text, '-', '')",
            )
            .replace(
                _MESSAGE_APPEND_SEQ_BACKFILL, _POSTGRES_MESSAGE_APPEND_SEQ_BACKFILL
            )
        )
        adapted.append(normalized)
    return tuple(adapted)
