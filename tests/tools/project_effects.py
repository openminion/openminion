"""Committed checkpoint writes in project tool tests."""

from collections.abc import Iterator
from contextlib import contextmanager

from openminion.modules.task import TaskManager


@contextmanager
def checkpoint_writes(manager: TaskManager, expected: int) -> Iterator[None]:
    # TEMP trigger rows roll back with the write, including same-value updates.
    conn = manager.lifecycle_repository._conn
    conn.execute("CREATE TEMP TABLE checkpoint_writes (operation TEXT)")
    for operation in ("INSERT", "UPDATE"):
        conn.execute(
            f"CREATE TEMP TRIGGER count_{operation} AFTER {operation} ON task_checkpoints "
            f"BEGIN INSERT INTO checkpoint_writes VALUES ('{operation}'); END"
        )
    try:
        yield
        assert not conn.in_transaction
        writes = conn.execute("SELECT operation FROM checkpoint_writes").fetchall()
        assert len(writes) == expected
    finally:
        conn.execute("DROP TRIGGER count_INSERT")
        conn.execute("DROP TRIGGER count_UPDATE")
        conn.execute("DROP TABLE temp.checkpoint_writes")
