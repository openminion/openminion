"""Memory bundle import planning and publication."""

from dataclasses import asdict, replace
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
import sqlite3
import uuid
from typing import Any

from openminion.base.time import utc_now_iso as _now_iso
from openminion.modules.artifact.errors import ArtifactCtlError
from openminion.modules.memory.models import (
    MemoryCandidate,
    MemoryNamespace,
    MemoryRecord,
    MemoryRelation,
    MemoryTierTransition,
)

from .models import (
    MemoryBundleSnapshot,
    MemoryBundleImportOptions,
    MemoryBundleImportResult,
)
from ..errors import InvalidArgumentError, StoreWriteError
from ..storage.audit import AuditedMemoryStore
from ..storage.sqlite.store import SQLiteMemoryStore
from ..runtime.scope import resolve_namespace_filter


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _rewrite_scope(scope: str, rewrites: dict[str, str]) -> str:
    current = str(scope or "").strip()
    return str(rewrites.get(current, current))


def _rewrite_namespace(
    scope: str, namespace: MemoryNamespace | None, destination_scope: str
) -> MemoryNamespace | None:
    if namespace is None:
        return None
    values = resolve_namespace_filter(scope=scope, namespace=namespace).as_dict()
    for field in MemoryNamespace.from_scope(scope).as_dict():
        values.pop(field)
    return resolve_namespace_filter(scope=destination_scope, namespace=values or None)


def _require_destination(
    scope: str,
    namespace: MemoryNamespace | None,
    allowlist: list[MemoryNamespace],
) -> None:
    destination = resolve_namespace_filter(scope=scope, namespace=namespace)
    if not any(destination.matches(allowed) for allowed in allowlist):
        raise InvalidArgumentError("memory import destination is not authorized")


def _comparison_payload(value: MemoryRecord | MemoryCandidate) -> dict[str, Any]:
    payload = asdict(value)
    payload["meta"] = {
        key: item
        for key, item in payload["meta"].items()
        if key not in {"import_bundle_id", "imported_at", "import_source_instance"}
    }
    return payload


def _record_equal(left: MemoryRecord, right: MemoryRecord, *, ignore_id: bool) -> bool:
    left_dict = _comparison_payload(left)
    right_dict = _comparison_payload(right)
    if ignore_id:
        left_dict.pop("id", None)
        right_dict.pop("id", None)
    for payload in (left_dict, right_dict):
        payload["event_time"] = payload["event_time"] or payload["created_at"]
        if payload["key"] is not None:
            payload["key"] = payload["key"].strip()
    for key in (
        "created_at",
        "updated_at",
        "supersedes_id",
        "superseded_by_id",
        "supersession_reason",
        "last_hit_at",
    ):
        left_dict.pop(key, None)
        right_dict.pop(key, None)
    return left_dict == right_dict


def _candidate_equal(
    left: MemoryCandidate,
    right: MemoryCandidate,
    *,
    ignore_id: bool,
) -> bool:
    left_dict = _comparison_payload(left)
    right_dict = _comparison_payload(right)
    if ignore_id:
        left_dict.pop("candidate_id", None)
        right_dict.pop("candidate_id", None)
    for key in ("created_at", "updated_at", "session_id"):
        left_dict.pop(key, None)
        right_dict.pop(key, None)
    return left_dict == right_dict


class MemoryMerger:
    """Bundle import engine layered on top of `MemoryService`."""

    def __init__(self, service: Any) -> None:
        self._service = service
        self._store = service._store
        self._backend = (
            self._store._store
            if isinstance(self._store, AuditedMemoryStore)
            else self._store
        )
        self._active_transaction = False

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._active_transaction:
            yield
            return
        if not isinstance(self._backend, SQLiteMemoryStore):
            raise InvalidArgumentError(
                "atomic import requires the built-in SQLite backend"
            )
        committed = False
        stage = "database"
        audit = (
            self._store.import_events()
            if isinstance(self._store, AuditedMemoryStore)
            else nullcontext()
        )
        try:
            with audit:
                with self._backend.import_transaction() as changes:
                    self._active_transaction = True
                    try:
                        yield
                    finally:
                        self._active_transaction = False
                committed = True
                stage = "artifact_references"
                for action, owner_id, refs in changes:
                    if action == "add":
                        self._backend._add_artifact_refs(
                            owner_id=owner_id, ref_values=refs
                        )
                    else:
                        self._backend._remove_artifact_refs(
                            owner_id=owner_id, ref_values=refs
                        )
                stage = "audit"
        except (
            ArtifactCtlError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            if not committed:
                raise
            raise StoreWriteError(
                f"Memory database committed; external import work is incomplete: {stage}. "
                "Do not repeat the import.",
                details={"database_committed": True, "incomplete_stage": stage},
            ) from exc

    def import_snapshot(
        self,
        snapshot: MemoryBundleSnapshot,
        options: MemoryBundleImportOptions,
    ) -> MemoryBundleImportResult:
        if isinstance(self._backend, SQLiteMemoryStore):
            with self.transaction():
                return self._merge_snapshot(snapshot, options)
        return self._merge_snapshot(snapshot, options)

    def _merge_snapshot(
        self,
        snapshot: MemoryBundleSnapshot,
        options: MemoryBundleImportOptions,
    ) -> MemoryBundleImportResult:
        if options.trust_mode not in {"direct", "candidate"}:
            raise InvalidArgumentError("trust_mode must be 'direct' or 'candidate'")
        if options.conflict_mode not in {"skip", "supersede", "error"}:
            raise InvalidArgumentError(
                "conflict_mode must be 'skip', 'supersede', or 'error'"
            )
        if options.id_mode not in {"preserve", "regenerate"}:
            raise InvalidArgumentError("id_mode must be 'preserve' or 'regenerate'")
        manifest = dict(snapshot.manifest or {})
        bundle_id = str(manifest.get("bundle_id", "") or "")
        source_instance = manifest.get("source_instance", {})
        imported_at = _now_iso()

        source_ids = [record.id for record in snapshot.records]
        if len(set(source_ids)) != len(source_ids):
            raise InvalidArgumentError("bundle contains repeated record IDs")
        record_id_map = (
            {record.id: _new_id("mem") for record in snapshot.records}
            if options.trust_mode != "candidate" and options.id_mode == "regenerate"
            else {}
        )
        rewritten_records = [
            self._rewrite_record(
                record,
                options=options,
                id_map=record_id_map,
                bundle_id=bundle_id,
                source_instance=source_instance,
                imported_at=imported_at,
            )
            for record in snapshot.records
        ]
        self._validate_authority(snapshot, rewritten_records, options)

        if options.trust_mode == "candidate":
            return self._import_candidate_mode(
                rewritten_records=rewritten_records,
                bundle_id=bundle_id,
                imported_at=imported_at,
                snapshot=snapshot,
                options=options,
            )

        return self._import_direct_mode(
            snapshot=snapshot,
            rewritten_records=rewritten_records,
            record_id_map=record_id_map,
            bundle_id=bundle_id,
            source_instance=source_instance,
            imported_at=imported_at,
            options=options,
        )

    def _rewrite_record(
        self,
        record: MemoryRecord,
        *,
        options: MemoryBundleImportOptions,
        id_map: dict[str, str],
        bundle_id: str,
        source_instance: Any,
        imported_at: str,
    ) -> MemoryRecord:
        rewritten_meta = dict(record.meta or {})
        rewritten_meta.update(
            {
                "import_bundle_id": bundle_id,
                "imported_at": imported_at,
                "import_source_instance": source_instance,
            }
        )
        new_id = id_map.get(record.id, record.id)
        rewritten_scope = _rewrite_scope(record.scope, options.scope_rewrites)
        namespace = _rewrite_namespace(record.scope, record.namespace, rewritten_scope)
        return replace(
            record,
            id=new_id,
            scope=rewritten_scope,  # type: ignore[arg-type]
            namespace=namespace,
            meta=rewritten_meta,
            supersedes_id=id_map.get(record.supersedes_id, record.supersedes_id)
            if record.supersedes_id
            else None,
            superseded_by_id=id_map.get(
                record.superseded_by_id,
                record.superseded_by_id,
            )
            if record.superseded_by_id
            else None,
        )

    def _rewrite_candidate(
        self,
        candidate: MemoryCandidate,
        *,
        options: MemoryBundleImportOptions,
        bundle_id: str,
        source_instance: Any,
        imported_at: str,
    ) -> MemoryCandidate:
        candidate_id = (
            _new_id("cand")
            if options.id_mode == "regenerate"
            else candidate.candidate_id
        )
        rewritten_meta = dict(candidate.meta or {})
        rewritten_meta.update(
            {
                "import_bundle_id": bundle_id,
                "imported_at": imported_at,
                "import_source_instance": source_instance,
            }
        )
        scope = _rewrite_scope(candidate.proposed_scope, options.scope_rewrites)
        return replace(
            candidate,
            candidate_id=candidate_id,
            proposed_scope=scope,  # type: ignore[arg-type]
            namespace=_rewrite_namespace(
                candidate.proposed_scope, candidate.namespace, scope
            ),
            meta=rewritten_meta,
        )

    def _validate_authority(
        self,
        snapshot: MemoryBundleSnapshot,
        records: list[MemoryRecord],
        options: MemoryBundleImportOptions,
    ) -> None:
        allowlist = options.namespace_allowlist
        if allowlist is None:
            raise InvalidArgumentError(
                "memory import requires trusted destination authority"
            )
        for record in records:
            _require_destination(record.scope, record.namespace, allowlist)
        if options.trust_mode == "candidate":
            return
        if snapshot.provenance_traces:
            raise InvalidArgumentError(
                "unscoped provenance requires separate destination authority"
            )
        for record in records:
            held = self._store.get(record.id)
            if held is not None:
                _require_destination(held.scope, held.namespace, allowlist)
            if record.key:
                held = self._service.find_record_by_normalized_key(
                    scope=record.scope,
                    record_type=record.type,
                    normalized_key=record.key,
                )
                if held is not None:
                    _require_destination(held.scope, held.namespace, allowlist)
        for candidate in snapshot.candidates:
            scope = _rewrite_scope(candidate.proposed_scope, options.scope_rewrites)
            namespace = _rewrite_namespace(
                candidate.proposed_scope, candidate.namespace, scope
            )
            _require_destination(scope, namespace, allowlist)
            if options.id_mode == "preserve":
                held_candidate = self._store.candidate_get(candidate.candidate_id)
                if held_candidate is not None:
                    _require_destination(
                        held_candidate.proposed_scope,
                        held_candidate.namespace,
                        allowlist,
                    )
        incoming = {
            source.id: record for source, record in zip(snapshot.records, records)
        }
        self._validate_reference_authority(snapshot, incoming, options, allowlist)

    def _validate_reference_authority(
        self,
        snapshot: MemoryBundleSnapshot,
        incoming: dict[str, MemoryRecord],
        options: MemoryBundleImportOptions,
        allowlist: list[MemoryNamespace],
    ) -> None:
        incoming_endpoints = [
            endpoint
            for record in snapshot.records
            for endpoint in (record.supersedes_id, record.superseded_by_id)
            if endpoint is not None
        ]
        incoming_endpoints.extend(
            endpoint
            for relation in snapshot.relations
            for endpoint in (relation.source_record_id, relation.target_record_id)
        )
        incoming_endpoints.extend(item.record_id for item in snapshot.tier_transitions)
        for transition in snapshot.tier_transitions:
            scope = _rewrite_scope(transition.scope, options.scope_rewrites)
            _require_destination(scope, None, allowlist)
        held_endpoints: list[str] = []
        if options.id_mode == "preserve":
            relation_ids = {row.relation_id for row in snapshot.relations}
            if relation_ids:
                # Relation IDs are global; incoming endpoint lookups miss displaced owners.
                for record in self._store.list_all():
                    for relation in self._store.list_relations(record.id, limit=None):
                        if relation.relation_id in relation_ids:
                            held_endpoints.extend(
                                (relation.source_record_id, relation.target_record_id)
                            )
            transition_ids = {row.transition_id for row in snapshot.tier_transitions}
            if transition_ids:
                for transition in self._store.list_tier_transitions(limit=None):
                    if transition.transition_id in transition_ids:
                        _require_destination(transition.scope, None, allowlist)
                        held_endpoints.append(transition.record_id)
        for endpoint in incoming_endpoints:
            record = incoming.get(endpoint) or self._store.get(endpoint)
            if record is None:
                raise InvalidArgumentError("bundle reference endpoint is missing")
            _require_destination(record.scope, record.namespace, allowlist)
        for endpoint in held_endpoints:
            record = self._store.get(endpoint)
            if record is None:
                raise InvalidArgumentError("bundle reference endpoint is missing")
            _require_destination(record.scope, record.namespace, allowlist)

    def _rewrite_relation(
        self,
        relation: MemoryRelation,
        *,
        options: MemoryBundleImportOptions,
        record_id_map: dict[str, str],
    ) -> MemoryRelation | None:
        source_id = record_id_map.get(
            relation.source_record_id, relation.source_record_id
        )
        target_id = record_id_map.get(
            relation.target_record_id, relation.target_record_id
        )
        if not source_id or not target_id:
            return None
        relation_id = (
            _new_id("rel") if options.id_mode == "regenerate" else relation.relation_id
        )
        return replace(
            relation,
            relation_id=relation_id,
            source_record_id=source_id,
            target_record_id=target_id,
        )

    def _rewrite_tier_transition(
        self,
        transition: MemoryTierTransition,
        *,
        options: MemoryBundleImportOptions,
        record_id_map: dict[str, str],
    ) -> MemoryTierTransition | None:
        record_id = record_id_map.get(transition.record_id, transition.record_id)
        if not record_id:
            return None
        transition_id = (
            _new_id("mtt")
            if options.id_mode == "regenerate"
            else transition.transition_id
        )
        return replace(
            transition,
            transition_id=transition_id,
            record_id=record_id,
            scope=_rewrite_scope(transition.scope, options.scope_rewrites),  # type: ignore[arg-type]
        )

    def _import_candidate_mode(
        self,
        *,
        rewritten_records: list[MemoryRecord],
        bundle_id: str,
        imported_at: str,
        snapshot: MemoryBundleSnapshot,
        options: MemoryBundleImportOptions,
    ) -> MemoryBundleImportResult:
        staged_candidates = 0
        for record in rewritten_records:
            meta = dict(record.meta or {})
            meta.update(
                {
                    "import_source_record_id": record.id,
                    "import_source_scope": record.scope,
                }
            )
            candidate = MemoryCandidate(
                candidate_id=_new_id("cand"),
                session_id=f"import:{bundle_id or 'bundle'}",
                proposed_scope=record.scope,  # type: ignore[arg-type]
                namespace=record.namespace,
                type=record.type,
                content=record.content,
                tags=list(record.tags or []),
                entities=list(record.entities or []),
                source="imported",
                confidence=float(record.confidence or 0.5),
                evidence_refs=list(record.evidence_refs or []),
                key=record.key,
                title=record.title,
                meta=meta,
                created_at=imported_at,
                updated_at=imported_at,
            )
            if not options.dry_run:
                self._service.candidate_put(candidate)
            staged_candidates += 1
        skipped_sections = [
            name
            for name, payload in (
                ("candidates", snapshot.candidates),
                ("relations", snapshot.relations),
                ("tier_transitions", snapshot.tier_transitions),
                ("provenance_traces", snapshot.provenance_traces),
            )
            if payload
        ]
        return MemoryBundleImportResult(
            applied=not options.dry_run,
            trust_mode=options.trust_mode,
            conflict_mode=options.conflict_mode,
            id_mode="generated_candidates",
            staged_candidates=staged_candidates,
            skipped_sections=skipped_sections,
            rewrites=dict(options.scope_rewrites),
        )

    def _plan_records(
        self,
        snapshot: MemoryBundleSnapshot,
        rewritten_records: list[MemoryRecord],
        record_id_map: dict[str, str],
        options: MemoryBundleImportOptions,
    ) -> tuple[list[tuple[MemoryRecord, str | None]], int, list[dict[str, Any]]]:
        conflicts: list[dict[str, Any]] = []
        skipped_records = 0
        pending: list[tuple[MemoryRecord, str | None]] = []

        for source_record, record in zip(snapshot.records, rewritten_records):
            existing_exact = self._service._store.get(record.id)  # noqa: SLF001
            if existing_exact is not None and _record_equal(
                existing_exact,
                record,
                ignore_id=False,
            ):
                record_id_map[source_record.id] = existing_exact.id
                skipped_records += 1
                continue

            if (
                options.conflict_mode == "supersede"
                and existing_exact is not None
                and existing_exact.superseded_by_id is not None
            ):
                successor = self._store.get(existing_exact.superseded_by_id)
                if successor is not None and _record_equal(
                    successor, record, ignore_id=True
                ):
                    record_id_map[source_record.id] = successor.id
                    skipped_records += 1
                    continue

            existing_key = None
            if record.key and not record.is_deleted and not record.superseded_by_id:
                existing_key = self._service.find_record_by_normalized_key(
                    scope=record.scope,
                    record_type=record.type,
                    normalized_key=record.key,
                )
                if (
                    options.conflict_mode == "supersede"
                    and existing_exact is not None
                    and not existing_exact.is_deleted
                    and existing_key is not None
                    and existing_exact.id != existing_key.id
                ):
                    raise InvalidArgumentError(
                        "record ID and key identify different records"
                    )
                if existing_key is not None and _record_equal(
                    existing_key,
                    record,
                    ignore_id=True,
                ):
                    record_id_map[source_record.id] = existing_key.id
                    skipped_records += 1
                    continue

            conflict_reason = None
            conflict_target = None
            if existing_exact is not None:
                conflict_reason = "exact_id_conflict"
                conflict_target = existing_exact.id
            elif existing_key is not None and existing_key.id != record.id:
                conflict_reason = "normalized_key_conflict"
                conflict_target = existing_key.id

            if conflict_reason is not None and options.conflict_mode == "error":
                conflicts.append(
                    {
                        "record_id": source_record.id,
                        "target_id": conflict_target,
                        "reason": conflict_reason,
                    }
                )
                continue
            if conflict_reason is not None and options.conflict_mode == "skip":
                if conflict_target:
                    record_id_map[source_record.id] = conflict_target
                skipped_records += 1
                continue

            if existing_exact is not None and options.conflict_mode == "supersede":
                record_id_map[source_record.id] = _new_id("mem")
            else:
                record_id_map[source_record.id] = record.id
            previous = existing_key or existing_exact
            pending.append((source_record, previous.id if previous else None))

        return pending, skipped_records, conflicts

    def _validate_endpoints(
        self,
        snapshot: MemoryBundleSnapshot,
        records: list[tuple[MemoryRecord, str | None]],
        record_id_map: dict[str, str],
    ) -> None:
        final_ids = {record.id for record, _ in records}
        endpoints = [
            record_id_map.get(endpoint, endpoint)
            for record in snapshot.records
            for endpoint in (record.supersedes_id, record.superseded_by_id)
            if endpoint is not None
        ]
        endpoints.extend(
            record_id_map.get(endpoint, endpoint)
            for relation in snapshot.relations
            for endpoint in (relation.source_record_id, relation.target_record_id)
        )
        endpoints.extend(
            record_id_map.get(item.record_id, item.record_id)
            for item in snapshot.tier_transitions
        )
        for endpoint in endpoints:
            if not endpoint or (
                endpoint not in final_ids and self._store.get(endpoint) is None
            ):
                raise InvalidArgumentError("bundle reference endpoint is missing")

    def _import_direct_mode(
        self,
        *,
        snapshot: MemoryBundleSnapshot,
        rewritten_records: list[MemoryRecord],
        record_id_map: dict[str, str],
        bundle_id: str,
        source_instance: Any,
        imported_at: str,
        options: MemoryBundleImportOptions,
    ) -> MemoryBundleImportResult:
        pending, skipped_records, conflicts = self._plan_records(
            snapshot, rewritten_records, record_id_map, options
        )
        imported_records = 0
        if conflicts:
            return MemoryBundleImportResult(
                applied=False,
                trust_mode=options.trust_mode,
                conflict_mode=options.conflict_mode,
                id_mode=options.id_mode,
                skipped_records=skipped_records,
                conflicts=conflicts,
                rewrites=dict(options.scope_rewrites),
            )

        records = [
            (
                self._rewrite_record(
                    source,
                    options=options,
                    id_map=record_id_map,
                    bundle_id=bundle_id,
                    source_instance=source_instance,
                    imported_at=imported_at,
                ),
                previous_id,
            )
            for source, previous_id in pending
        ]
        self._validate_endpoints(snapshot, records, record_id_map)
        for record, previous_id in records:
            if not options.dry_run:
                if previous_id and isinstance(self._backend, SQLiteMemoryStore):
                    self._store.put_import_record(record, previous_id)
                else:
                    self._store.put(record)
                    if previous_id:
                        self._service.supersede_by_contradiction(
                            previous_id, record.id, reason="bundle_import"
                        )
            imported_records += 1

        imported_candidates = 0
        for candidate in snapshot.candidates:
            rewritten = self._rewrite_candidate(
                candidate,
                options=options,
                bundle_id=bundle_id,
                source_instance=source_instance,
                imported_at=imported_at,
            )
            existing = self._service._store.candidate_get(rewritten.candidate_id)  # noqa: SLF001
            if existing is not None and _candidate_equal(
                existing, rewritten, ignore_id=False
            ):
                continue
            if not options.dry_run:
                self._service.candidate_put(rewritten)
            imported_candidates += 1

        imported_relations = 0
        for relation in snapshot.relations:
            rewritten_relation = self._rewrite_relation(
                relation,
                options=options,
                record_id_map=record_id_map,
            )
            if rewritten_relation is None:
                continue
            if not options.dry_run:
                self._service._store.put_relation(rewritten_relation)  # noqa: SLF001
            imported_relations += 1

        imported_tier_transitions = 0
        for transition in snapshot.tier_transitions:
            rewritten_transition = self._rewrite_tier_transition(
                transition,
                options=options,
                record_id_map=record_id_map,
            )
            if rewritten_transition is None:
                continue
            if not options.dry_run:
                self._service.put_tier_transition(rewritten_transition)
            imported_tier_transitions += 1

        return MemoryBundleImportResult(
            applied=not options.dry_run,
            trust_mode=options.trust_mode,
            conflict_mode=options.conflict_mode,
            id_mode=options.id_mode,
            imported_records=imported_records,
            imported_candidates=imported_candidates,
            imported_relations=imported_relations,
            imported_tier_transitions=imported_tier_transitions,
            skipped_records=skipped_records,
            conflicts=conflicts,
            rewrites=dict(options.scope_rewrites),
        )


__all__ = ["MemoryMerger"]
