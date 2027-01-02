from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tarfile

import pytest

from openminion.modules.memory.models import (
    MemoryCandidate,
    MemoryNamespace,
    MemoryRecord,
    MemoryRelation,
    MemoryTierTransition,
)
from openminion.modules.memory.errors import MemctlError
from openminion.modules.memory.portability.codec import (
    read_bundle_snapshot,
    write_bundle_snapshot,
)
from openminion.modules.memory.portability.models import (
    MemoryBundleExportOptions,
    MemoryBundleImportOptions,
    MemoryBundleSnapshot,
)
from openminion.modules.memory.runtime.promotion import PromotionPolicy
from openminion.modules.memory.service import MemoryService
from openminion.modules.memory.storage.base import (
    CandidateListOptions,
    ListQueryOptions,
)
from openminion.modules.memory.storage.memory import InMemoryMemoryStore
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore


def _service() -> MemoryService:
    return MemoryService(InMemoryMemoryStore(), PromotionPolicy())


def _sample_snapshot() -> MemoryBundleSnapshot:
    record = MemoryRecord(
        id="mem-1",
        scope="agent:source",
        type="fact",
        key="pref:lint",
        title="Lint tool",
        content="Use ruff",
        confidence=0.9,
        created_at="2026-05-11T00:00:00+00:00",
        updated_at="2026-05-11T00:00:00+00:00",
        event_time="2026-05-11T00:00:00+00:00",
        valid_to="2026-05-12T00:00:00+00:00",
    )
    candidate = MemoryCandidate(
        candidate_id="cand-1",
        session_id="sess-1",
        proposed_scope="agent:source",
        type="fact",
        key="cand:key",
        title="Candidate",
        content="candidate content",
        confidence=0.6,
    )
    relation = MemoryRelation(
        relation_id="rel-1",
        source_record_id="mem-1",
        target_record_id="mem-2",
        relation_type="related_to",
        created_at="2026-05-11T00:00:00+00:00",
    )
    transition = MemoryTierTransition(
        transition_id="mtt-1",
        record_id="mem-1",
        scope="agent:source",
        record_type="fact",
        from_tier="working",
        to_tier="archival",
        transition_reason="manual_override",
        transition_at="2026-05-11T00:00:00+00:00",
    )
    return MemoryBundleSnapshot(
        manifest={
            "bundle_id": "bundle-1",
            "created_at": "2026-05-11T00:00:00+00:00",
            "source_backend": "InMemoryMemoryStore",
            "source_instance": {"store_class": "InMemoryMemoryStore"},
            "scopes": ["agent:source"],
            "filters": {"types": [], "limit": None},
        },
        records=[
            record,
            MemoryRecord(
                id="mem-2",
                scope="agent:source",
                type="fact",
                key="pref:test",
                title="Test tool",
                content="Use pytest",
                confidence=0.8,
                created_at="2026-05-11T00:00:00+00:00",
                updated_at="2026-05-11T00:00:00+00:00",
            ),
        ],
        candidates=[candidate],
        relations=[relation],
        tier_transitions=[transition],
    )


def test_bundle_codec_round_trip(tmp_path: Path) -> None:
    snapshot = _sample_snapshot()
    bundle_path = tmp_path / "memory.tar.gz"

    written = write_bundle_snapshot(snapshot, bundle_path)
    loaded = read_bundle_snapshot(written)

    assert loaded.manifest["bundle_id"] == "bundle-1"
    assert len(loaded.records) == 2
    assert loaded.records[0].key == "pref:lint"
    assert loaded.records[0].event_time == "2026-05-11T00:00:00+00:00"
    assert loaded.records[0].valid_to == "2026-05-12T00:00:00+00:00"
    assert len(loaded.candidates) == 1
    assert len(loaded.relations) == 1
    assert len(loaded.tier_transitions) == 1


def test_bundle_codec_rejects_checksum_mismatch(tmp_path: Path) -> None:
    snapshot = _sample_snapshot()
    bundle_path = tmp_path / "memory.tar.gz"
    write_bundle_snapshot(snapshot, bundle_path)

    with tarfile.open(bundle_path, "r:gz") as archive:
        members = {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    records_name = "memory-bundle/records.jsonl"
    members[records_name] = members[records_name].replace(b"Use ruff", b"Use flake8")
    with tarfile.open(bundle_path, "w:gz") as archive:
        import io

        for name, payload in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))

    with pytest.raises(MemctlError, match="checksum mismatch"):
        read_bundle_snapshot(bundle_path)


def test_service_export_bundle_snapshot_includes_requested_sections() -> None:
    service = _service()
    service._store.put(_sample_snapshot().records[0])  # noqa: SLF001
    service._store.put(_sample_snapshot().records[1])  # noqa: SLF001
    service.candidate_put(_sample_snapshot().candidates[0])
    service._store.put_relation(_sample_snapshot().relations[0])  # noqa: SLF001
    service.put_tier_transition(_sample_snapshot().tier_transitions[0])

    snapshot = service.export_bundle_snapshot(
        MemoryBundleExportOptions(
            scopes=["agent:source"],
            include_candidates=True,
            include_tier_history=True,
        )
    )

    assert snapshot.manifest["counts"]["records"] == 2
    assert snapshot.manifest["counts"]["candidates"] == 1
    assert snapshot.manifest["counts"]["relations"] == 1
    assert snapshot.manifest["counts"]["tier_transitions"] == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("scopes", "include_candidates", "expected_ids"),
    [
        ([], True, ["cand-1", "cand-2", "cand-3"]),
        (["agent:source"], True, ["cand-1", "cand-3"]),
        (["agent:other"], True, ["cand-2"]),
        (["agent:source", "agent:other"], True, ["cand-1", "cand-3", "cand-2"]),
        ([], False, []),
    ],
)
def test_service_export_candidate_scopes(
    tmp_path: Path,
    backend: str,
    scopes: list[str],
    include_candidates: bool,
    expected_ids: list[str],
) -> None:
    store = (
        InMemoryMemoryStore()
        if backend == "memory"
        else SQLiteMemoryStore(tmp_path / "memory.db", artifactctl=None)
    )
    service = MemoryService(store, PromotionPolicy())
    sample = _sample_snapshot()
    store.put(sample.records[0])
    candidate = replace(sample.candidates[0], created_at="2026-05-11T00:00:00+00:00")
    for item in (
        candidate,
        replace(candidate, candidate_id="cand-2", proposed_scope="agent:other"),
        replace(candidate, candidate_id="cand-3", status="rejected"),
    ):
        service.candidate_put(item)
    before = service.candidate_list(CandidateListOptions())
    records = service.list(ListQueryOptions(scopes=[]))

    snapshot = service.export_bundle_snapshot(
        MemoryBundleExportOptions(scopes=scopes, include_candidates=include_candidates)
    )
    loaded = read_bundle_snapshot(
        write_bundle_snapshot(snapshot, tmp_path / "memory.tar.gz")
    )

    assert [item.candidate_id for item in snapshot.candidates] == expected_ids
    assert loaded.candidates == snapshot.candidates
    assert loaded.manifest["counts"]["candidates"] == len(expected_ids)
    assert [item.id for item in loaded.records] == (
        [] if scopes == ["agent:other"] else ["mem-1"]
    )
    assert service.candidate_list(CandidateListOptions()) == before
    assert service.list(ListQueryOptions(scopes=[])) == records


def test_service_export_empty_candidates() -> None:
    snapshot = _service().export_bundle_snapshot(
        MemoryBundleExportOptions(scopes=[], include_candidates=True)
    )
    assert snapshot.candidates == []
    assert snapshot.manifest["counts"]["candidates"] == 0


def test_direct_import_supersedes_existing_normalized_key_conflict() -> None:
    target = _service()
    target._store.put(  # noqa: SLF001
        MemoryRecord(
            id="existing-1",
            scope="agent:target",
            type="fact",
            key="pref:lint",
            title="Lint tool",
            content="Use flake8",
            confidence=0.4,
            created_at="2026-05-11T00:00:00+00:00",
            updated_at="2026-05-11T00:00:00+00:00",
        )
    )
    incoming = MemoryBundleSnapshot(
        manifest={
            "bundle_id": "bundle-2",
            "created_at": "2026-05-11T00:00:00+00:00",
            "source_backend": "InMemoryMemoryStore",
            "source_instance": {"store_class": "InMemoryMemoryStore"},
            "scopes": ["agent:source"],
            "filters": {"types": [], "limit": None},
        },
        records=[
            MemoryRecord(
                id="incoming-1",
                scope="agent:source",
                type="fact",
                key="pref:lint",
                title="Lint tool",
                content="Use ruff",
                confidence=0.9,
                created_at="2026-05-11T00:00:00+00:00",
                updated_at="2026-05-11T00:00:00+00:00",
            )
        ],
    )

    result = target.import_bundle_snapshot(
        incoming,
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="target")],
            scope_rewrites={"agent:source": "agent:target"},
            trust_mode="direct",
            conflict_mode="supersede",
            id_mode="regenerate",
        ),
    )

    assert result.imported_records == 1
    records = target.list(ListQueryOptions(scopes=["agent:target"], limit=None))
    active = [
        record
        for record in records
        if not record.is_deleted and not record.superseded_by_id
    ]
    assert len(active) == 1
    assert active[0].content == "Use ruff"
    history = target._store.history("agent:target", "fact", "pref:lint")  # noqa: SLF001
    assert any(item.superseded_by_id for item in history)


def test_candidate_mode_import_stages_records_and_skips_durable_sections() -> None:
    service = _service()
    snapshot = _sample_snapshot()

    result = service.import_bundle_snapshot(
        snapshot,
        MemoryBundleImportOptions(
            namespace_allowlist=[MemoryNamespace(agent_id="source")],
            trust_mode="candidate",
            conflict_mode="skip",
            id_mode="preserve",
        ),
    )

    assert result.staged_candidates == 2
    assert set(result.skipped_sections) == {
        "candidates",
        "relations",
        "tier_transitions",
    }
    candidates = service.candidate_list(
        CandidateListOptions(proposed_scope="agent:source", limit=None)
    )
    assert len(candidates) == 2
    records = service.list(ListQueryOptions(scopes=["agent:source"], limit=None))
    assert records == []


@pytest.mark.parametrize("key", [None, "shared-key"])
def test_exact_id_import_supersedes_and_reimport_is_unchanged(key) -> None:
    service = _service()
    record = replace(_sample_snapshot().records[0], key=key, valid_to=None)
    service._store.put(record)
    snapshot = MemoryBundleSnapshot(
        manifest={}, records=[replace(record, content="replacement")]
    )
    options = MemoryBundleImportOptions(
        namespace_allowlist=[MemoryNamespace(agent_id="source")],
        conflict_mode="supersede",
    )
    assert service.import_bundle_snapshot(snapshot, options).imported_records == 1
    previous = service._store.get(record.id)
    assert previous.is_deleted and previous.superseded_by_id is not None
    current = service._store.get(previous.superseded_by_id)
    assert current.supersedes_id == record.id and current.content == "replacement"
    assert not current.is_deleted
    result = service.import_bundle_snapshot(snapshot, options)
    assert result.imported_records == 0 and result.skipped_records == 1
    assert service._store.get(current.id) == current
