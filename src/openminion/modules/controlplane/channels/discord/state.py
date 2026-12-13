"""Durable SQLite state for Discord dedupe, pairing and send reconciliation."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path


class DiscordStateStore:
    def __init__(self, sqlite_path: str | Path) -> None:
        self.path = Path(sqlite_path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def mark_message_seen(self, message_id: str) -> bool:
        """Durably record a message before dispatch.

        The message id stays in the table so a reconnect or a second adapter
        process cannot execute the same inbound event twice. There is no TTL
        deletion on this table.
        """

        value = str(message_id or "").strip()
        if not value:
            return False
        try:
            self._conn.execute(
                "INSERT INTO discord_seen(message_id, seen_at) VALUES (?, ?)",
                (value, time.time()),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            return False
        return True

    def issue_pair_code(self, code: str, *, ttl_seconds: int = 600) -> None:
        now = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO discord_pair_codes(code_hash, created_at, expires_at, used) VALUES (?, ?, ?, 0)",
            (_hash(code), now, now + ttl_seconds),
        )
        self._conn.commit()

    def consume_pair_code(self, code: str) -> bool:
        digest = _hash(code)
        row = self._conn.execute(
            "SELECT expires_at, used FROM discord_pair_codes WHERE code_hash = ?",
            (digest,),
        ).fetchone()
        if row is None or bool(row["used"]) or float(row["expires_at"]) < time.time():
            return False
        self._conn.execute(
            "UPDATE discord_pair_codes SET used = 1 WHERE code_hash = ?", (digest,)
        )
        self._conn.commit()
        return True

    def mark_paired(self, user_key: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO discord_pairings(user_key, paired_at) VALUES (?, ?)",
            (user_key, time.time()),
        )
        self._conn.commit()

    def is_paired(self, user_key: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM discord_pairings WHERE user_key = ?", (user_key,)
        ).fetchone()
        return bool(row)

    def remember_sent(
        self, outbox_id: str, message_id: str | None, *, unknown: bool = False
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO discord_sent(outbox_id, message_id, status, sent_at) VALUES (?, ?, ?, ?)",
            (outbox_id, message_id, "unknown" if unknown else "sent", time.time()),
        )
        self._conn.commit()

    def reconcile_sent(self, outbox_id: str, message_id: str) -> None:
        self._conn.execute(
            "UPDATE discord_sent SET message_id = ?, status = 'sent' WHERE outbox_id = ?",
            (message_id, outbox_id),
        )
        self._conn.commit()

    def unknown_sends(self) -> list[dict[str, str | None]]:
        rows = self._conn.execute(
            "SELECT outbox_id, message_id FROM discord_sent WHERE status = 'unknown'"
        ).fetchall()
        return [
            {"outbox_id": str(row["outbox_id"]), "message_id": row["message_id"]}
            for row in rows
        ]

    def mark_reconnect(self) -> None:
        self._conn.execute(
            "INSERT INTO discord_reconnects(at) VALUES (?)", (time.time(),)
        )
        self._conn.commit()

    def reconnect_count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM discord_reconnects"
        ).fetchone()
        return int(row["n"] if row else 0)

    def close(self) -> None:
        self._conn.close()

    def _migrate(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS discord_seen (
                message_id TEXT PRIMARY KEY,
                seen_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS discord_pair_codes (
                code_hash TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                used INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS discord_pairings (
                user_key TEXT PRIMARY KEY,
                paired_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS discord_sent (
                outbox_id TEXT PRIMARY KEY,
                message_id TEXT,
                status TEXT NOT NULL,
                sent_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS discord_reconnects (at REAL NOT NULL);
            """
        )
        self._conn.commit()


def _hash(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()
