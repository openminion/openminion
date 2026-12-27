"""Destination authority across memory import and reviewed apply."""

from dataclasses import replace

import pytest

from openminion.modules.memory.errors import InvalidArgumentError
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
from openminion.modules.memory.portability.review import _normalized_options
from openminion.modules.memory.service import MemoryService
from openminion.modules.memory.storage.audit import (
    AuditedMemoryStore,
    InMemoryMemoryAuditSink,
)
from openminion.modules.memory.storage.memory import InMemoryMemoryStore
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore


def _record(record_id, scope="agent:allowed", **changes):
    return replace(
        MemoryRecord(
            id=record_id,
            scope=scope,
            type="fact",
            content=record_id,
            created_at="2026-12-27T00:00:00+00:00",
            updated_at="2026-12-27T00:00:00+00:00",
        ),
        **changes,
    )


@pytest.fixture(params=["sqlite", "memory"])
def target(request, tmp_path):
    store = (
        SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=None)
        if request.param == "sqlite"
        else InMemoryMemoryStore()
    )
    sink = InMemoryMemoryAuditSink()
    yield MemoryService(AuditedMemoryStore(store, sink=sink)), store, sink
    store.close()


@pytest.mark.parametrize("allowlist", [None, [], [MemoryNamespace(agent_id="other")]])
@pytest.mark.parametrize("trust", ["direct", "candidate"])
def test_missing_or_unmatched_authority_refuses_without_writes(
    target, allowlist, trust
):
    service, store, sink = target
    with pytest.raises(InvalidArgumentError, match="destination"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(manifest={}, records=[_record("new")]),
            MemoryBundleImportOptions(namespace_allowlist=allowlist, trust_mode=trust),
        )
    assert store.list_all() == []
    assert sink.events == []


@pytest.mark.parametrize("trust", ["direct", "candidate"])
def test_scope_rewrite_preserves_authorized_namespace(target, trust):
    service, store, _ = target
    namespace = MemoryNamespace(agent_id="source", tenant_id="tenant-a")
    result = service.import_bundle_snapshot(
        MemoryBundleSnapshot(
            manifest={}, records=[_record("new", "agent:source", namespace=namespace)]
        ),
        MemoryBundleImportOptions(
            namespace_allowlist=[
                MemoryNamespace(agent_id="allowed", tenant_id="tenant-a")
            ],
            scope_rewrites={"agent:source": "agent:allowed"},
            trust_mode=trust,
        ),
    )
    assert result.applied
    if trust == "direct":
        row = store.get("new")
    else:
        from openminion.modules.memory.storage.base import CandidateListOptions

        row = store.candidate_list(CandidateListOptions(limit=None))[0]
    assert row.namespace == MemoryNamespace(agent_id="allowed", tenant_id="tenant-a")


@pytest.mark.parametrize("conflict", ["skip", "supersede", "error"])
def test_foreign_exact_owner_is_not_a_skippable_conflict(target, conflict):
    service, store, sink = target
    foreign = _record("same", "agent:foreign")
    store.put(foreign)
    with pytest.raises(InvalidArgumentError, match="destination"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(
                manifest={}, records=[_record("first"), _record("same")]
            ),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="allowed")],
                conflict_mode=conflict,
            ),
        )
    assert store.get("same").scope == foreign.scope
    assert store.get("first") is None
    assert sink.events == []


def test_foreign_key_owner_and_inconsistent_namespace_refuse(target):
    service, store, sink = target
    store.put(
        _record(
            "held",
            key="shared",
            namespace=MemoryNamespace(agent_id="allowed", tenant_id="other"),
        )
    )
    options = MemoryBundleImportOptions(
        namespace_allowlist=[MemoryNamespace(tenant_id="tenant-a")],
        conflict_mode="supersede",
    )
    for namespace in [
        MemoryNamespace(agent_id="allowed", tenant_id="tenant-a"),
        MemoryNamespace(agent_id="foreign", tenant_id="tenant-a"),
    ]:
        with pytest.raises(InvalidArgumentError):
            service.import_bundle_snapshot(
                MemoryBundleSnapshot(
                    manifest={},
                    records=[_record("new", key="shared", namespace=namespace)],
                ),
                options,
            )
        assert store.get("new") is None
        assert not store.get("held").is_deleted
    assert sink.events == []


def test_candidate_collision_preserves_foreign_owner(target):
    service, store, sink = target
    candidate = MemoryCandidate(
        candidate_id="same",
        session_id="session",
        proposed_scope="agent:foreign",
        type="fact",
        content="held",
    )
    store.candidate_put(candidate)
    with pytest.raises(InvalidArgumentError, match="destination"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(
                manifest={},
                records=[_record("first")],
                candidates=[
                    replace(
                        candidate, proposed_scope="agent:allowed", content="incoming"
                    )
                ],
            ),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="allowed")]
            ),
        )
    assert store.candidate_get("same").proposed_scope == "agent:foreign"
    assert store.get("first") is None
    assert sink.events == []


@pytest.mark.parametrize("section", ["relation", "transition", "supersession"])
def test_foreign_reference_preserves_all_rows(target, section):
    service, store, sink = target
    store.put(_record("foreign", "agent:foreign"))
    snapshot = MemoryBundleSnapshot(manifest={}, records=[_record("first")])
    if section == "relation":
        snapshot.relations.append(
            MemoryRelation(
                relation_id="rel",
                source_record_id="first",
                target_record_id="foreign",
                relation_type="related_to",
                created_at="2026-12-27T00:00:00+00:00",
            )
        )
    elif section == "transition":
        snapshot.tier_transitions.append(
            MemoryTierTransition(
                transition_id="tier",
                record_id="first",
                scope="agent:foreign",
                record_type="fact",
                from_tier="working",
                to_tier="archival",
                transition_reason="manual_override",
                transition_at="2026-12-27T00:00:00+00:00",
            )
        )
    else:
        snapshot.records[0] = replace(snapshot.records[0], supersedes_id="foreign")
    with pytest.raises(InvalidArgumentError, match="destination"):
        service.import_bundle_snapshot(
            snapshot,
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="allowed")]
            ),
        )
    assert store.get("first") is None
    assert not store.get("foreign").is_deleted
    assert sink.events == []


def test_plan_options_keep_omitted_and_empty_authority_distinct():
    omitted = _normalized_options(MemoryBundleImportOptions())
    empty = _normalized_options(MemoryBundleImportOptions(namespace_allowlist=[]))
    assert omitted["namespace_allowlist"] is None
    assert empty["namespace_allowlist"] == []
    assert omitted != empty


@pytest.mark.parametrize("section", ["relation", "transition"])
def test_reused_global_id_cannot_displace_foreign_ownership(target, section):
    service, store, sink = target
    store.put(_record("foreign", "agent:foreign"))
    store.put(_record("foreign-next", "agent:foreign"))
    snapshot = MemoryBundleSnapshot(
        manifest={}, records=[_record("first"), _record("next")]
    )
    if section == "relation":
        held = MemoryRelation(
            relation_id="same",
            source_record_id="foreign",
            target_record_id="foreign-next",
            relation_type="related_to",
            created_at="2026-12-27T00:00:00+00:00",
        )
        store.put_relation(held)
        snapshot.relations.append(
            replace(held, source_record_id="first", target_record_id="next")
        )
    else:
        held = MemoryTierTransition(
            transition_id="same",
            record_id="foreign",
            scope="agent:foreign",
            record_type="fact",
            from_tier="working",
            to_tier="archival",
            transition_reason="manual_override",
            transition_at="2026-12-27T00:00:00+00:00",
        )
        store.put_tier_transition(held)
        snapshot.tier_transitions.append(
            replace(held, record_id="first", scope="agent:allowed")
        )
    with pytest.raises(InvalidArgumentError, match="destination"):
        service.import_bundle_snapshot(
            snapshot,
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(agent_id="allowed")]
            ),
        )
    if section == "relation":
        assert store.list_relations("foreign", limit=None) == [held]
    else:
        assert store.list_tier_transitions(record_id="foreign", limit=None) == [held]
    assert store.get("first") is None
    assert store.get("next") is None
    assert sink.events == []


@pytest.mark.parametrize(
    "allowlist", [None, [], [MemoryNamespace(agent_id="allowed", tenant_id="tenant-a")]]
)
def test_review_documents_and_cli_reconstruction_preserve_authority(
    tmp_path, allowlist
):
    from openminion.modules.memory.portability.review_contracts import (
        build_memory_review_artifact,
        read_review_plan,
        write_review_document,
    )
    from openminion.modules.memory.review_cli import _options_from_plan

    store = SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=None)
    try:
        service = MemoryService(store)
        artifact = build_memory_review_artifact(
            MemoryBundleSnapshot(manifest={}, records=[_record("new")])
        )
        options = MemoryBundleImportOptions(namespace_allowlist=allowlist)
        plan = service.plan_review_import(artifact, options)
        path = tmp_path / "plan.json"
        write_review_document(plan, path)
        restored = read_review_plan(path)
        assert restored.version == "memory_review_plan.v2"
        assert _options_from_plan(restored).namespace_allowlist == allowlist
        assert restored.options_sha256 == plan.options_sha256
    finally:
        store.close()


def test_scope_rewrite_refuses_conflicting_retained_namespace(target):
    service, store, sink = target
    record = _record(
        "new",
        "agent:source",
        namespace=MemoryNamespace(agent_id="source", project_id="original"),
    )
    with pytest.raises(InvalidArgumentError, match="conflicting namespace"):
        service.import_bundle_snapshot(
            MemoryBundleSnapshot(manifest={}, records=[record]),
            MemoryBundleImportOptions(
                namespace_allowlist=[MemoryNamespace(project_id="replacement")],
                scope_rewrites={"agent:source": "project:replacement"},
            ),
        )
    assert store.list_all() == []
    assert sink.events == []


@pytest.mark.parametrize("id_mode", ["preserve", "regenerate"])
def test_candidate_namespace_survives_bundle_import_and_reopen(tmp_path, id_mode):
    from openminion.modules.memory.portability.codec import (
        read_bundle_snapshot,
        write_bundle_snapshot,
    )

    namespace = MemoryNamespace(agent_id="source", tenant_id="tenant-a")
    candidate = MemoryCandidate(
        candidate_id="candidate",
        session_id="session",
        proposed_scope="agent:source",
        type="fact",
        content="candidate",
        namespace=namespace,
    )
    snapshot = MemoryBundleSnapshot(manifest={}, records=[], candidates=[candidate])
    loaded = read_bundle_snapshot(
        write_bundle_snapshot(snapshot, tmp_path / "bundle.tar.gz")
    )
    assert loaded.candidates == [candidate]
    path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(path, artifactctl=None)
    result = MemoryService(store).import_bundle_snapshot(
        loaded,
        MemoryBundleImportOptions(
            namespace_allowlist=[
                MemoryNamespace(agent_id="allowed", tenant_id="tenant-a")
            ],
            scope_rewrites={"agent:source": "agent:allowed"},
            id_mode=id_mode,
        ),
    )
    assert result.imported_candidates == 1
    store.close()
    reopened = SQLiteMemoryStore(path, artifactctl=None)
    try:
        from openminion.modules.memory.storage.base import CandidateListOptions

        rows = reopened.candidate_list(CandidateListOptions())
        assert len(rows) == 1
        assert rows[0].namespace == MemoryNamespace(
            agent_id="allowed", tenant_id="tenant-a"
        )
        assert rows[0].proposed_scope == "agent:allowed"
        assert (rows[0].candidate_id == "candidate") == (id_mode == "preserve")
    finally:
        reopened.close()


@pytest.mark.parametrize("allowlist", [None, []])
def test_review_approval_cannot_supply_missing_authority(tmp_path, allowlist):
    from openminion.modules.memory.portability.review_contracts import (
        build_memory_review_artifact,
        MemoryReviewError,
    )

    store = SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=None)
    try:
        service = MemoryService(store)
        artifact = build_memory_review_artifact(
            MemoryBundleSnapshot(manifest={}, records=[_record("new")])
        )
        options = MemoryBundleImportOptions(namespace_allowlist=allowlist)
        plan = service.plan_review_import(artifact, options)
        receipt = service.decide_review_import(
            plan, reviewer="operator", decision="approve"
        )
        with pytest.raises(MemoryReviewError) as refused:
            service.apply_review_import(
                artifact, plan, receipt, options, generated_root=tmp_path
            )
        assert refused.value.reason_code == "rollback_succeeded"
        assert store.list_all() == []
    finally:
        store.close()


def test_old_review_plan_requires_replanning(tmp_path):
    from openminion.modules.memory.portability.review_contracts import (
        build_memory_review_artifact,
        MemoryReviewError,
    )

    store = SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=None)
    try:
        service = MemoryService(store)
        artifact = build_memory_review_artifact(
            MemoryBundleSnapshot(manifest={}, records=[_record("new")])
        )
        options = MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="allowed")]
        )
        plan = replace(
            service.plan_review_import(artifact, options),
            version="memory_review_plan.v1",
        )
        receipt = service.decide_review_import(
            plan, reviewer="operator", decision="approve"
        )
        with pytest.raises(MemoryReviewError, match="new plan and approval"):
            service.apply_review_import(
                artifact, plan, receipt, options, generated_root=tmp_path
            )
        assert store.list_all() == []
        assert not (tmp_path / "memory-review").exists()
    finally:
        store.close()
