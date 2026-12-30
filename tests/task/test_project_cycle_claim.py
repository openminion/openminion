from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from threading import Event
from unittest.mock import patch

import pytest

from openminion.modules.task import TaskManager
from openminion.modules.task.runtime import lifecycle_checkpoints
from openminion.modules.task.runtime.lifecycle import (
    ProjectCycleClaimUnavailable,
    StaleProjectCycleClaim,
)


def _manager(tmp_path) -> TaskManager:
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    manager.create_task(
        session_id="session-1",
        mode_name="project",
        goal="complete a durable project",
        agent_id="agent-1",
        task_id="task-1",
    )
    return manager


@pytest.fixture
def repositories(tmp_path):
    with (
        closing(_manager(tmp_path)) as manager,
        closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as peer,
    ):
        yield manager.lifecycle_repository, peer.lifecycle_repository


def test_resume_cannot_undo_cancellation(repositories):
    repo, peer = repositories
    paused = repo.transition(task_id="task-1", to_state="paused")
    cancelled = peer.transition(task_id="task-1", to_state="cancelled")
    with (
        patch.object(repo, "get", return_value=paused),
        pytest.raises(ValueError, match="state changed"),
    ):
        repo.transition(task_id="task-1", to_state="active")
    assert peer.get("task-1") == cancelled


@contextmanager
def _overlap(first, second, first_action):
    writing = Event()
    contending = Event()
    finished = Event()
    waits = []

    def hold_writer(sql):
        if not writing.is_set() and sql.lstrip().startswith(("INSERT", "UPDATE")):
            writing.set()
            waits.append(contending.wait(5))

    def enter_second(sql):
        # The old deferred transaction only reached its first write after stale reads.
        if sql == "BEGIN IMMEDIATE":
            contending.set()
        elif not contending.is_set() and sql.lstrip().startswith(("INSERT", "UPDATE")):
            contending.set()
            waits.append(finished.wait(5))

    first._conn.set_trace_callback(hold_writer)
    second._conn.set_trace_callback(enter_second)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(first_action)
            result.add_done_callback(lambda _: finished.set())
            try:
                assert writing.wait(5)
                yield result, contending
            finally:
                result.result(timeout=5)
            assert contending.is_set() and waits and all(waits)
    finally:
        first._conn.set_trace_callback(None)
        second._conn.set_trace_callback(None)


def test_competing_project_claims(repositories) -> None:
    _race_acquisitions(repositories, "worker-2", expired=False)


@pytest.mark.parametrize("owner_id", ["worker-1", "worker-2"])
def test_competing_expired_claims(repositories, owner_id) -> None:
    _race_acquisitions(repositories, owner_id, expired=True)


def _race_acquisitions(repositories, owner_id, *, expired):
    first, second = repositories
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    if expired:
        first.acquire_project_cycle_claim(
            task_id="task-1",
            owner_id="previous",
            expected_checkpoint_id=None,
            ttl_seconds=1,
            now=now - timedelta(seconds=1),
        )

    def acquire(repository, owner, expected=None):
        return repository.acquire_project_cycle_claim(
            task_id="task-1", owner_id=owner, expected_checkpoint_id=expected, now=now
        )

    with _overlap(first, second, lambda: acquire(first, "worker-1")) as (winner, _):
        with pytest.raises(ProjectCycleClaimUnavailable):
            acquire(second, owner_id)
    claim = winner.result()
    assert claim.fence_token == (2 if expired else 1)
    assert second.get_project_cycle_claim("task-1") == claim
    with pytest.raises(ProjectCycleClaimUnavailable):
        acquire(second, "worker-1")
    with pytest.raises(StaleProjectCycleClaim, match="expected checkpoint"):
        acquire(second, owner_id, "missing")
    assert second.get_project_cycle_claim("task-1") == claim


@pytest.fixture
def live_claim(repositories):
    owner, _ = repositories
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    claim = owner.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker",
        expected_checkpoint_id=None,
        ttl_seconds=5,
        now=now,
    )
    return claim, now, datetime.fromisoformat(claim.expires_at)


def _take_over(peer, now):
    return peer.acquire_project_cycle_claim(
        task_id="task-1", owner_id="worker", expected_checkpoint_id=None, now=now
    )


def _operate(repository, claim, operation, now=None):
    if operation == "refresh":
        return repository.refresh_project_cycle_claim(claim, now=now)
    if operation == "release":
        return repository.release_project_cycle_claim(claim, now=now)
    return repository.commit_project_cycle_checkpoint(
        claim, checkpoint_id="next", state={"cycle": 1}, now=now
    )


@pytest.mark.parametrize("operation", ["refresh", "release", "commit"])
def test_takeover_fences_waiting_owner(repositories, live_claim, operation):
    owner, peer = repositories
    claim, now, expiry = live_claim
    task = owner.get("task-1")
    take_over = partial(_take_over, peer, expiry)
    with patch.object(lifecycle_checkpoints, "datetime", wraps=datetime) as clock:
        with _overlap(peer, owner, take_over) as (winner, contending):
            clock.now.side_effect = lambda tz: expiry if contending.is_set() else now
            with pytest.raises(StaleProjectCycleClaim):
                _operate(owner, claim, operation)

    successor = winner.result()
    assert successor.fence_token == claim.fence_token + 1
    with closing(TaskManager.for_lifecycle_db(db_path=owner.db_path)) as reopened:
        stored = reopened.lifecycle_repository.get_project_cycle_claim("task-1")
        assert stored == successor
        assert reopened.get_latest_checkpoint("task-1") is None
        assert reopened.get_task("task-1") == task


@pytest.mark.parametrize("operation", ["refresh", "release", "commit"])
def test_owner_writes_before_takeover(repositories, live_claim, operation):
    owner, peer = repositories
    claim, now, expiry = live_claim
    write = partial(_operate, owner, claim, operation, now)
    with _overlap(owner, peer, write) as (result, _):
        if operation == "release":
            successor = _take_over(peer, now)
            assert successor.fence_token == claim.fence_token + 1
        elif operation == "refresh":
            with pytest.raises(ProjectCycleClaimUnavailable):
                _take_over(peer, expiry)
            assert peer.get_project_cycle_claim("task-1") == result.result(timeout=5)
        else:
            with pytest.raises(StaleProjectCycleClaim, match="expected checkpoint"):
                _take_over(peer, expiry)
            latest = peer.get_latest_checkpoint(task_id="task-1")
            assert latest == ("next", {"cycle": 1})
            assert peer.get("task-1").metadata["last_checkpoint_id"] == "next"


@pytest.mark.parametrize("operation", ["acquire", "refresh", "release", "commit"])
def test_claim_clock_after_writer_wait(repositories, live_claim, operation):
    owner, peer = repositories
    claim, now, expiry = live_claim
    later = expiry + timedelta(seconds=1)

    def update():
        peer.mutate_metadata(task_id="task-1", mutate=lambda metadata: metadata)

    with patch.object(lifecycle_checkpoints, "datetime", wraps=datetime) as clock:
        with _overlap(peer, owner, update) as (_, contending):
            clock.now.side_effect = lambda tz: later if contending.is_set() else now
            if operation == "acquire":
                successor = _take_over(owner, None)
                expected = later + timedelta(seconds=120)
                assert successor.expires_at == expected.isoformat()
            elif operation == "release":
                owner.release_project_cycle_claim(claim)
                assert owner.get_project_cycle_claim("task-1") == claim
            else:
                with pytest.raises(StaleProjectCycleClaim, match="expired"):
                    _operate(owner, claim, operation)


def test_project_cycle_claim_fences_checkpoint_commit(tmp_path) -> None:
    manager = _manager(tmp_path)
    repository = manager.lifecycle_repository
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    claim = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-1",
        expected_checkpoint_id=None,
        now=now,
    )

    committed = repository.commit_project_cycle_checkpoint(
        claim,
        checkpoint_id="checkpoint-1",
        state={"kind": "project_run", "cycle": 1},
        now=now + timedelta(seconds=1),
    )

    assert committed == {"kind": "project_run", "cycle": 1}
    assert manager.get_latest_checkpoint("task-1") == ("checkpoint-1", committed)
    assert manager.get_task("task-1").metadata["last_checkpoint_id"] == "checkpoint-1"
    with pytest.raises(StaleProjectCycleClaim, match="expected checkpoint"):
        repository.commit_project_cycle_checkpoint(
            claim,
            checkpoint_id="checkpoint-2",
            state={"kind": "project_run", "cycle": 2},
            now=now + timedelta(seconds=2),
        )
    with pytest.raises(StaleProjectCycleClaim, match="expected checkpoint"):
        repository.refresh_project_cycle_claim(claim, now=now + timedelta(seconds=2))
    repository.release_project_cycle_claim(claim, now=now + timedelta(seconds=3))
    successor = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-2",
        expected_checkpoint_id="checkpoint-1",
        now=now + timedelta(seconds=3),
    )
    assert successor.fence_token == claim.fence_token + 1


@pytest.mark.parametrize("terminal", ["cancelled", "done", "failed"])
def test_terminal_task_rejects_cycle_commit(repositories, terminal):
    owner, peer = repositories
    claim = owner.acquire_project_cycle_claim(
        task_id="task-1", owner_id="worker", expected_checkpoint_id=None
    )
    task = peer.transition(task_id="task-1", to_state=terminal)
    with pytest.raises(StaleProjectCycleClaim):
        _operate(owner, claim, "commit")
    assert peer.get_latest_checkpoint(task_id="task-1") is None
    assert peer.get("task-1") == task


def test_cancelled_repository_check_settlement_cannot_wake(repositories):
    owner, peer = repositories
    peer.transition(task_id="task-1", to_state="cancelled")
    claim = owner.acquire_project_cycle_claim(
        task_id="task-1", owner_id="worker", expected_checkpoint_id=None
    )
    state = {
        "kind": "project_run",
        "project_run": {
            "status": "cancelled",
            "phase": "closed",
            "task_state": "cancelled",
            "next_wake_job_id": None,
        },
        "payload": {
            "decision": "stop",
            "decision_reason": "repository_checks_cancelled",
        },
        "next_wake_job_id": None,
    }
    with pytest.raises(StaleProjectCycleClaim):
        owner.commit_project_cycle_checkpoint(
            claim, checkpoint_id="wake", state={**state, "next_wake_job_id": "wake"}
        )
    committed = owner.commit_project_cycle_checkpoint(
        claim, checkpoint_id="stop", state=state
    )
    assert committed == state
    assert peer.get_latest_checkpoint(task_id="task-1") == ("stop", state)
    assert peer.get("task-1").state == "cancelled"


def test_checkpoint_insert_rolls_back_with_metadata(repositories):
    owner, peer = repositories
    claim = owner.acquire_project_cycle_claim(
        task_id="task-1", owner_id="worker", expected_checkpoint_id=None
    )
    owner._conn.execute(
        """CREATE TEMP TRIGGER fail_metadata BEFORE UPDATE OF metadata ON scheduled_tasks
           BEGIN SELECT RAISE(ABORT, 'metadata failed'); END"""
    )
    with pytest.raises(sqlite3.IntegrityError, match="metadata failed"):
        _operate(owner, claim, "commit")
    assert peer.get_latest_checkpoint(task_id="task-1") is None
    assert "last_checkpoint_id" not in peer.get("task-1").metadata


def test_project_cycle_claim_can_commit_after_legacy_default_window(tmp_path) -> None:
    manager = _manager(tmp_path)
    repository = manager.lifecycle_repository
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    claim = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-1",
        expected_checkpoint_id=None,
        ttl_seconds=2_700,
        now=now,
    )

    repository.commit_project_cycle_checkpoint(
        claim,
        checkpoint_id="checkpoint-1",
        state={"kind": "project_run", "cycle": 1},
        now=now + timedelta(seconds=121),
    )

    assert manager.get_latest_checkpoint("task-1") == (
        "checkpoint-1",
        {"kind": "project_run", "cycle": 1},
    )


def test_project_cycle_claim_blocks_live_owner_and_allows_expiry_takeover(
    tmp_path,
) -> None:
    repository = _manager(tmp_path).lifecycle_repository
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    first = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-1",
        expected_checkpoint_id=None,
        ttl_seconds=10,
        now=now,
    )

    with pytest.raises(ProjectCycleClaimUnavailable):
        repository.acquire_project_cycle_claim(
            task_id="task-1",
            owner_id="worker-2",
            expected_checkpoint_id=None,
            now=now + timedelta(seconds=5),
        )

    second = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-2",
        expected_checkpoint_id=None,
        now=now + timedelta(seconds=11),
    )

    assert second.fence_token == first.fence_token + 1
    with pytest.raises(StaleProjectCycleClaim, match="stale"):
        repository.refresh_project_cycle_claim(
            first,
            now=now + timedelta(seconds=12),
        )


def test_project_cycle_claim_release_preserves_monotonic_fence(tmp_path) -> None:
    repository = _manager(tmp_path).lifecycle_repository
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    first = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-1",
        expected_checkpoint_id=None,
        now=now,
    )
    repository.release_project_cycle_claim(first, now=now + timedelta(seconds=1))

    second = repository.acquire_project_cycle_claim(
        task_id="task-1",
        owner_id="worker-2",
        expected_checkpoint_id=None,
        now=now + timedelta(seconds=2),
    )

    assert second.fence_token == first.fence_token + 1
