"""Durable SQLite state for Discord dedupe, pairing and send reconciliation."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _synchronized(method: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(self: DiscordStateStore, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class DiscordStateStore:
    def __init__(self, sqlite_path: str | Path) -> None:
        self.path = Path(sqlite_path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._lock = threading.RLock()
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    @_synchronized
    def remember_sent(
        self, outbox_id: str, message_id: str | None, *, unknown: bool = False
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO discord_sent(outbox_id, message_id, status, sent_at) VALUES (?, ?, ?, ?)",
            (outbox_id, message_id, "unknown" if unknown else "sent", time.time()),
        )
        self._conn.commit()

    @_synchronized
    def reconcile_sent(self, outbox_id: str, message_id: str) -> None:
        self._conn.execute(
            "UPDATE discord_sent SET message_id = ?, status = 'sent' WHERE outbox_id = ?",
            (message_id, outbox_id),
        )
        self._conn.commit()

    @_synchronized
    def unknown_sends(self) -> list[dict[str, str | None]]:
        rows = self._conn.execute(
            "SELECT outbox_id, message_id FROM discord_sent WHERE status = 'unknown'"
        ).fetchall()
        return [
            {"outbox_id": str(row["outbox_id"]), "message_id": row["message_id"]}
            for row in rows
        ]

    @_synchronized
    def mark_reconnect(self) -> None:
        self._conn.execute(
            "INSERT INTO discord_reconnects(at) VALUES (?)", (time.time(),)
        )
        self._conn.commit()

    @_synchronized
    def reconnect_count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM discord_reconnects"
        ).fetchone()
        return int(row["n"] if row else 0)

    @_synchronized
    def close(self) -> None:
        self._conn.close()

    @_synchronized
    def _migrate(self) -> None:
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


def _hash(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()
