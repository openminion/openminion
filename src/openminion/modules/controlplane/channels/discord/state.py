"""Thread-safe SQLite state for Discord send outcomes and reconnect accounting."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path


class DiscordStateStore:
    def __init__(self, sqlite_path: str | Path) -> None:
        self.path = Path(sqlite_path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._lock = threading.RLock()
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def remember_sent(
        self, outbox_id: str, message_id: str | None, *, unknown: bool = False
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO discord_sent(outbox_id, message_id, status, sent_at) VALUES (?, ?, ?, ?)",
                (outbox_id, message_id, "unknown" if unknown else "sent", time.time()),
            )
            self._conn.commit()

    def reconcile_sent(self, outbox_id: str, message_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE discord_sent SET message_id = ?, status = 'sent' WHERE outbox_id = ?",
                (message_id, outbox_id),
            )
            self._conn.commit()

    def unknown_sends(self) -> list[dict[str, str | None]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT outbox_id, message_id FROM discord_sent WHERE status = 'unknown'"
            ).fetchall()
        return [
            {"outbox_id": str(row["outbox_id"]), "message_id": row["message_id"]}
            for row in rows
        ]

    def mark_reconnect(self) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO discord_reconnects(at) VALUES (?)", (time.time(),)
            )
            self._conn.commit()

    def reconnect_count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM discord_reconnects"
            ).fetchone()
        return int(row["n"] if row else 0)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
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
