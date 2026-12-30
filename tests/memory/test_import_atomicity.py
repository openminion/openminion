"""SQLite import transaction, reference and publication contracts."""

from contextlib import closing, contextmanager
from dataclasses import replace
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from openminion.modules.memory.errors import InvalidArgumentError, StoreWriteError
from openminion.modules.memory.models import (
    MemoryCandidate,
    MemoryNamespace,
    MemoryRecord,
    MemoryRelation,
    MemoryTierTransition,
)
from openminion.modules.memory.portability.models import (
    MemoryBundleImportOptions,
    MemoryBundleSnapshot,
)
from openminion.modules.memory.portability.merger import MemoryMerger
from openminion.modules.memory.portability.review_contracts import (
    build_memory_review_artifact,
    MemoryReviewError,
)
from openminion.modules.memory.service import MemoryService
from openminion.modules.memory.storage.audit import (
    AuditedMemoryStore,
    InMemoryMemoryAuditSink,
)
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore


def _record(record_id, **changes):
    return replace(
        MemoryRecord(
            id=record_id,
            scope="agent:target",
            type="fact",
            content=record_id,
            entities=[record_id],
            created_at="2026-12-01T00:00:00+00:00",
            updated_at="2026-12-01T00:00:00+00:00",
        ),
        **changes,
    )


@pytest.fixture
def target(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=None)
    sink = InMemoryMemoryAuditSink()
    service = MemoryService(AuditedMemoryStore(store, sink=sink))
    yield service, store, sink
    store.close()


@pytest.mark.parametrize("key", [None, "shared-key"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("id_mode", ["preserve", "regenerate"])
def test_superseded_pair_retains_history_and_final_references(
    target, key, reverse, id_mode
):
    service, store, _ = target
    records = [
        _record("old", key=key, is_deleted=True, superseded_by_id="new"),
        _record("new", key=key, supersedes_id="old"),
    ]
    if reverse:
        records.reverse()
    snapshot = MemoryBundleSnapshot(
        manifest={},
        records=records,
        relations=[
            MemoryRelation(
                relation_id="rel",
                source_record_id="old",
                target_record_id="new",
                relation_type="related_to",
                created_at="2026-12-01T00:00:00Z",
            )
        ],
    )
    result = service.import_bundle_snapshot(
        snapshot,
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")], id_mode=id_mode
        ),
    )
    assert result.applied and result.imported_records == 2
    with closing(sqlite3.connect(store.db_path)) as conn:
        rows = conn.execute(
            "SELECT id, content_json, supersedes_id, superseded_by_id, is_deleted FROM memory_records"
        ).fetchall()
        old = next(row for row in rows if row[1] == '"old"')
        new = next(row for row in rows if row[1] == '"new"')
        assert old[3:] == (new[0], 1)
        assert new[2:] == (old[0], None, 0)
        assert conn.execute(
            "SELECT source_record_id,target_record_id FROM memory_relations"
        ).fetchall() == [(old[0], new[0])]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]


def test_keyed_conflict_commits_one_active_record_and_audits_after_commit(target):
    service, store, sink = target
    store.put(_record("old", key="shared-key"))
    result = service.import_bundle_snapshot(
        MemoryBundleSnapshot(manifest={}, records=[_record("new", key=" shared-key ")]),
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")],
            conflict_mode="supersede",
        ),
    )
    assert result.imported_records == 1
    assert store.get("old").superseded_by_id == "new"
    assert store.get("old").is_deleted
    assert store.get("new").supersedes_id == "old"
    assert not store.get("new").is_deleted
    assert store.get("new").key == "shared-key"
    assert store.get("old").updated_at == store.get("new").updated_at
    assert store.get("new").updated_at != "2026-12-01T00:00:00+00:00"
    assert [event.event_type for event in sink.events] == [
        "memory.record.put",
        "memory.record.supersede",
    ]
    assert sink.events[0].record_key == " shared-key "
    assert sink.events[1].record_key == "shared-key"
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute(
            "SELECT id FROM memory_records WHERE is_deleted=0 AND superseded_by_id IS NULL"
        ).fetchall() == [("new",)]
        assert conn.execute("SELECT id FROM memory_fts").fetchall() == [("new",)]
    repeated = service.import_bundle_snapshot(
        MemoryBundleSnapshot(manifest={}, records=[_record("new", key=" shared-key ")]),
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")],
            conflict_mode="supersede",
        ),
    )
    assert repeated.imported_records == 0 and repeated.skipped_records == 1


def test_failed_keyed_supersession_restores_previous_record_and_fts(
    target, monkeypatch
):
    service, store, sink = target
    store.put(_record("old", key="shared-key"))
    before = store.get("old")
    supersede = store._apply_supersession

    def fail_after_supersession(*args, **kwargs):
        supersede(*args, **kwargs)
        raise RuntimeError("supersession failure")

    monkeypatch.setattr(store, "_apply_supersession", fail_after_supersession)
    with pytest.raises(RuntimeError, match="supersession failure"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(
                manifest={}, records=[_record("new", key="shared-key")]
            ),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
                conflict_mode="supersede",
            ),
        )
    assert store.get("old") == before and store.get("new") is None
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT id FROM memory_fts").fetchall() == [("old",)]
    assert sink.events == []


def test_invalidated_incoming_record_cannot_supersede_current_record(target):
    service, store, sink = target
    store.put(_record("old", key="shared-key"))
    with pytest.raises(InvalidArgumentError, match="supersession records are stale"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(
                manifest={},
                records=[
                    _record("new", key="shared-key", valid_to="2020-01-01T00:00:00Z")
                ],
            ),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
                conflict_mode="supersede",
            ),
        )
    assert not store.get("old").is_deleted
    assert store.get("old").superseded_by_id is None
    assert store.get("new") is None
    assert sink.events == []


@pytest.mark.parametrize(
    "stage", ["put", "candidate_put", "put_relation", "put_tier_transition"]
)
def test_failure_after_each_write_rolls_back_all_tables_and_audit(
    target, monkeypatch, stage
):
    service, store, sink = target
    store.put(_record("retained"))
    snapshot = MemoryBundleSnapshot(
        manifest={},
        records=[_record("one"), _record("two")],
        candidates=[
            MemoryCandidate(
                candidate_id="candidate",
                session_id="session",
                proposed_scope="agent:target",
                type="fact",
                content="candidate",
            )
        ],
        relations=[
            MemoryRelation(
                relation_id="relation",
                source_record_id="one",
                target_record_id="two",
                relation_type="related_to",
                created_at="2026-12-01T00:00:00Z",
            )
        ],
        tier_transitions=[
            MemoryTierTransition(
                transition_id="transition",
                record_id="one",
                scope="agent:target",
                record_type="fact",
                from_tier="working",
                to_tier="archival",
                transition_reason="manual_override",
                transition_at="2026-12-01T00:00:00Z",
            )
        ],
    )
    original = getattr(store, stage)

    def fail_after_write(value):
        original(value)
        raise RuntimeError("injected write failure")

    monkeypatch.setattr(store, stage, fail_after_write)
    with pytest.raises(RuntimeError, match="injected write failure"):
        service.import_bundle_snapshot(
            snapshot,
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
            ),
        )
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT id FROM memory_records").fetchall() == [
            ("retained",)
        ]
        assert conn.execute("SELECT id FROM memory_fts").fetchall() == [("retained",)]
        assert conn.execute("SELECT record_id FROM memory_entities").fetchall() == [
            ("retained",)
        ]
        for table in (
            "memory_candidates",
            "memory_relations",
            "memory_tier_transitions",
        ):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    assert sink.events == []
    assert store._import_connection.get() is None


def test_conflict_refusal_preserves_earlier_nonconflicting_record(target):
    service, store, sink = target
    store.put(_record("conflict", content="retained"))
    result = service.import_bundle_snapshot(
        MemoryBundleSnapshot(
            manifest={}, records=[_record("first"), _record("conflict")]
        ),
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")],
            conflict_mode="error",
        ),
    )
    assert not result.applied
    assert result.imported_records == 0
    assert len(result.conflicts) == 1
    assert store.get("first") is None
    assert store.get("conflict").content == "retained"
    assert sink.events == []


@pytest.mark.parametrize("dry_run", [False, True])
def test_missing_supersession_endpoint_refuses_without_reactivation(target, dry_run):
    service, store, sink = target
    with pytest.raises(InvalidArgumentError, match="endpoint is missing"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(
                manifest={},
                records=[
                    _record("first"),
                    _record("old", is_deleted=True, superseded_by_id="missing"),
                ],
            ),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
                dry_run=dry_run,
            ),
        )
    assert store.get("first") is None and store.get("old") is None
    assert sink.events == []


def test_reimport_is_no_change_and_ambiguous_ids_refuse(target):
    service, store, sink = target
    snapshot = MemoryBundleSnapshot(
        manifest={"bundle_id": "bundle"}, records=[_record("one")]
    )
    options = MemoryBundleImportOptions(
        namespace_allowlist=[MemoryNamespace(agent_id="target")],
        conflict_mode="supersede",
    )
    service.import_bundle_snapshot(snapshot, options)
    before = store.get("one")
    sink.events.clear()
    result = service.import_bundle_snapshot(snapshot, options)
    assert result.imported_records == 0 and result.skipped_records == 1
    assert store.get("one") == before
    assert sink.events == []
    with pytest.raises(InvalidArgumentError, match="repeated record IDs"):
        service.import_bundle_snapshot(
            replace(
                snapshot,
                records=[
                    _record("duplicate"),
                    _record("duplicate", content="different"),
                ],
            ),
            options,
        )
    assert store.get("duplicate") is None


@pytest.mark.parametrize("stage", ["artifact_references", "audit"])
def test_external_failure_reports_committed_database_without_rollback(
    target, monkeypatch, stage
):
    service, store, sink = target

    def fail(*args, **kwargs):
        assert store.get("one") is not None
        raise OSError("sensitive external failure")

    snapshot = MemoryBundleSnapshot(manifest={}, records=[_record("one")])
    if stage == "artifact_references":
        monkeypatch.setattr(store, "_resolve_artifactctl", fail)
        from openminion.modules.memory.models import ArtifactRef

        snapshot = replace(
            snapshot,
            records=[
                _record(
                    "one",
                    evidence_refs=[
                        ArtifactRef(
                            ref="a" * 64,
                            mime="text/plain",
                            sha256="a" * 64,
                            size_bytes=1,
                        )
                    ],
                )
            ],
        )
    else:
        monkeypatch.setattr(sink, "append_event", fail)
    with pytest.raises(StoreWriteError) as caught:
        service.import_bundle_snapshot(
            snapshot,
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
            ),
        )
    assert caught.value.details == {
        "database_committed": True,
        "incomplete_stage": stage,
    }
    assert "sensitive" not in str(caught.value)
    assert store.get("one") is not None
    assert store._import_connection.get() is None
    assert sink.events == []


def test_import_connection_is_shared_only_with_current_caller(target):
    service, store, _ = target
    with ThreadPoolExecutor(max_workers=1) as executor:
        with MemoryMerger(service).transaction():
            store.put(_record("uncommitted"))
            assert store.get("uncommitted") is not None
            assert executor.submit(store.get, "uncommitted").result(timeout=5) is None
        assert (
            executor.submit(store.get, "uncommitted").result(timeout=5).id
            == "uncommitted"
        )


def test_review_rechecks_target_after_acquiring_transaction(
    target, tmp_path, monkeypatch
):
    service, store, _ = target
    artifact = build_memory_review_artifact(
        MemoryBundleSnapshot(manifest={}, records=[_record("one")])
    )
    options = MemoryBundleImportOptions(
        namespace_allowlist=[MemoryNamespace(agent_id="target")],
    )
    plan = service.plan_review_import(artifact, options)
    receipt = service.decide_review_import(
        plan, reviewer="operator", decision="approve"
    )
    original = store.import_transaction

    @contextmanager
    def concurrent_change():
        other = SQLiteMemoryStore(store.db_path, artifactctl=None)
        other.put(_record("concurrent"))
        other.close()
        with original() as changes:
            yield changes

    monkeypatch.setattr(store, "import_transaction", concurrent_change)
    with pytest.raises(MemoryReviewError) as caught:
        service.apply_review_import(
            artifact, plan, receipt, options, generated_root=tmp_path
        )
    assert caught.value.reason_code == "target_state_changed"
    assert store.get("one") is None
    assert store.get("concurrent") is not None


@pytest.mark.parametrize("kind", ["relation", "transition"])
def test_missing_link_endpoint_refuses_before_any_write(target, kind):
    service, store, sink = target
    snapshot = MemoryBundleSnapshot(manifest={}, records=[_record("one")])
    if kind == "relation":
        snapshot = replace(
            snapshot,
            relations=[
                MemoryRelation(
                    relation_id="link",
                    source_record_id="one",
                    target_record_id="missing",
                    relation_type="related_to",
                    created_at="2026-12-01T00:00:00Z",
                )
            ],
        )
    else:
        snapshot = replace(
            snapshot,
            tier_transitions=[
                MemoryTierTransition(
                    transition_id="transition",
                    record_id="missing",
                    scope="agent:target",
                    record_type="fact",
                    from_tier="working",
                    to_tier="archival",
                    transition_reason="manual_override",
                    transition_at="2026-12-01T00:00:00Z",
                )
            ],
        )
    with pytest.raises(InvalidArgumentError, match="endpoint is missing"):
        service.import_bundle_snapshot(
            snapshot,
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
            ),
        )
    assert store.get("one") is None
    assert sink.events == []


def test_candidate_import_failure_rolls_back_staging(target, monkeypatch):
    service, store, sink = target
    original = store.candidate_put
    calls = []

    def fail_second(candidate):
        calls.append(candidate.candidate_id)
        original(candidate)
        if len(calls) == 2:
            raise RuntimeError("candidate failure")

    monkeypatch.setattr(store, "candidate_put", fail_second)
    with pytest.raises(RuntimeError, match="candidate failure"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(manifest={}, records=[_record("one"), _record("two")]),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
                trust_mode="candidate",
            ),
        )
    assert len(calls) == 2
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM memory_candidates").fetchone() == (0,)
    assert sink.events == []


def test_review_external_failure_preserves_commit_and_avoids_restore(
    target, tmp_path, monkeypatch
):
    service, store, sink = target
    artifact = build_memory_review_artifact(
        MemoryBundleSnapshot(manifest={}, records=[_record("one")])
    )
    options = MemoryBundleImportOptions(
        namespace_allowlist=[MemoryNamespace(agent_id="target")],
    )
    plan = service.plan_review_import(artifact, options)
    receipt = service.decide_review_import(
        plan, reviewer="operator", decision="approve"
    )

    def fail(event):
        raise OSError("audit unavailable")

    def reject_restore(path):
        pytest.fail("post-commit failure must not restore a backup")

    monkeypatch.setattr(sink, "append_event", fail)
    monkeypatch.setattr(store, "restore_from", reject_restore)
    with pytest.raises(MemoryReviewError) as caught:
        service.apply_review_import(
            artifact, plan, receipt, options, generated_root=tmp_path
        )
    assert caught.value.reason_code == "external_import_incomplete"
    assert caught.value.details["database_committed"] is True
    assert caught.value.details["incomplete_stage"] == "audit"
    assert store.get("one") is not None


def test_sqlite_write_lock_prevents_conflict_changes_during_import(target):
    service, store, _ = target
    other = SQLiteMemoryStore(store.db_path, busy_timeout=0, artifactctl=None)
    try:
        with MemoryMerger(service).transaction():
            store.put(_record("one"))
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.put(_record("other"))
        other.put(_record("other"))
        assert store.get("one") is not None and store.get("other") is not None
    finally:
        other.close()


def test_review_cli_reports_committed_database_and_incomplete_stage(
    target, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from openminion.modules.memory import cli
    from openminion.modules.memory.portability.review_contracts import (
        write_review_document,
    )

    service, store, sink = target
    artifact = build_memory_review_artifact(
        MemoryBundleSnapshot(manifest={}, records=[_record("one")])
    )
    plan = service.plan_review_import(
        artifact,
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")],
        ),
    )
    receipt = service.decide_review_import(
        plan, reviewer="operator", decision="approve"
    )
    for name, document in (
        ("artifact", artifact),
        ("plan", plan),
        ("receipt", receipt),
    ):
        write_review_document(document, tmp_path / f"{name}.json")

    def fail(event):
        raise OSError("sensitive audit failure")

    monkeypatch.setattr(sink, "append_event", fail)
    monkeypatch.setattr(cli, "_get_service", lambda db, ctx: service)
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv(
        "OPENMINION_GENERATED_ROOT", str(tmp_path / "data" / "runtime" / "generated")
    )
    result = CliRunner().invoke(
        cli._build_app(),
        [
            "review",
            "apply",
            "--artifact",
            str(tmp_path / "artifact.json"),
            "--plan",
            str(tmp_path / "plan.json"),
            "--receipt",
            str(tmp_path / "receipt.json"),
        ],
    )
    assert result.exit_code == 1
    assert "Error [external_import_incomplete]" in result.output
    assert "database committed" in result.output
    assert "incomplete: audit" in result.output
    assert "Do not repeat the import" in result.output
    assert "sensitive" not in result.output and "applied: True" not in result.output
    assert store.get("one") is not None


@pytest.mark.parametrize("reviewed", [False, True])
def test_missing_artifact_reports_committed_database(tmp_path, reviewed):
    from openminion.modules.memory.models import ArtifactRef
    from tests.artifact.utils import artifact_ctl

    with (
        artifact_ctl(tmp_path) as ctl,
        closing(SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=ctl)) as store,
    ):
        service = MemoryService(store)
        snapshot = MemoryBundleSnapshot(
            manifest={},
            records=[
                _record(
                    "one",
                    evidence_refs=[
                        ArtifactRef(
                            ref="a" * 64,
                            mime="text/plain",
                            sha256="a" * 64,
                            size_bytes=1,
                        )
                    ],
                )
            ],
        )
        options = MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")],
        )
        if reviewed:
            artifact = build_memory_review_artifact(snapshot)
            plan = service.plan_review_import(artifact, options)
            receipt = service.decide_review_import(
                plan, reviewer="operator", decision="approve"
            )
        with pytest.raises(
            MemoryReviewError if reviewed else StoreWriteError
        ) as caught:
            if reviewed:
                service.apply_review_import(
                    artifact, plan, receipt, options, generated_root=tmp_path
                )
            else:
                service.import_bundle_snapshot(snapshot, options)
        assert caught.value.details["database_committed"] is True
        assert caught.value.details["incomplete_stage"] == "artifact_references"
        assert "a" * 64 not in str(caught.value)
        assert store.get("one") is not None


@pytest.mark.parametrize("key", [None, "shared-key"])
def test_exact_id_supersession_and_identical_reimport(target, key):
    service, store, sink = target
    store.put(_record("same", key=key, content="old"))
    snapshot = MemoryBundleSnapshot(
        manifest={}, records=[_record("same", key=key, content="new")]
    )
    options = MemoryBundleImportOptions(
        namespace_allowlist=[MemoryNamespace(agent_id="target")],
        conflict_mode="supersede",
    )
    result = service.import_bundle_snapshot(snapshot, options)
    previous = store.get("same")
    assert result.imported_records == 1
    assert previous.is_deleted and previous.superseded_by_id is not None
    current = store.get(previous.superseded_by_id)
    assert current.content == "new" and current.supersedes_id == "same"
    assert not current.is_deleted
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT id FROM memory_fts").fetchall() == [(current.id,)]
    sink.events.clear()
    repeated = service.import_bundle_snapshot(snapshot, options)
    assert repeated.imported_records == 0 and repeated.skipped_records == 1
    assert store.get(current.id) == current
    assert sink.events == []
    changed = replace(snapshot, records=[_record("same", key=key, content="third")])
    if key is None:
        with pytest.raises(
            InvalidArgumentError, match="supersession records are stale"
        ):
            service.import_bundle_snapshot(changed, options)
        assert store.get(current.id) == current
    else:
        assert service.import_bundle_snapshot(changed, options).imported_records == 1
        assert store.get(current.id).is_deleted
        assert store.get(store.get(current.id).superseded_by_id).content == "third"


def test_conflicting_exact_id_and_key_preserve_both_records(target):
    service, store, sink = target
    original = _record("same", key="original-key", content="original")
    other = _record("other", key="other-key", content="other")
    store.put(original)
    store.put(other)
    before = (store.get("same"), store.get("other"))
    with pytest.raises(InvalidArgumentError, match="different records"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(
                manifest={},
                records=[_record("same", key="other-key", content="replacement")],
            ),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="target")],
                conflict_mode="supersede",
            ),
        )
    assert (store.get("same"), store.get("other")) == before
    assert sink.events == []
