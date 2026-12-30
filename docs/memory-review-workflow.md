# Review Memory Changes Before Applying Them

Status: Current operator guidance

OpenMinion can export memory into a deterministic JSON review artifact, build a
no-write import plan, record an explicit human decision, and apply only the
approved unchanged plan.

## Source Of Truth

The configured memory database remains the durable source of truth. Review
JSON and Markdown files are evidence artifacts, not retrieval sources or a
second memory backend. Markdown is display-only and is never accepted by
`review plan` or `review apply`.

The low-level `memory export` and `memory import` commands retain the
`memory_bundle.v1` format. Imports now require explicit destination authority;
bundle contents, digests and reviewer names do not grant permission.

## Workflow

Export canonical JSON and an optional display companion:

```bash
memctl review export \
  --scope agent:source \
  --out ./memory-review.json \
  --markdown-out ./memory-review.md \
  --db ./source-memory.db
```

Inspect versions, digests, counts, and warnings without printing raw memory:

```bash
memctl review inspect --artifact ./memory-review.json
```

Plan against the current target without writing to it:

```bash
memctl review plan \
  --artifact ./memory-review.json \
  --out ./memory-plan.json \
  --scope-rewrite agent:source=agent:target \
  --allow-scope agent:target \
  --conflict error \
  --db ./target-memory.db
```

Record an explicit decision:

```bash
memctl review decide \
  --plan ./memory-plan.json \
  --out ./memory-receipt.json \
  --reviewer operator@example \
  --decision approve \
  --db ./target-memory.db
```

Apply the exact approved artifact and plan:

```bash
memctl review apply \
  --artifact ./memory-review.json \
  --plan ./memory-plan.json \
  --receipt ./memory-receipt.json \
  --db ./target-memory.db
```

## Safety And Recovery

Reviewed apply supports only OpenMinion's built-in SQLite backend. Planning
remains available for other backends, but apply fails before mutation.

Before SQLite apply, OpenMinion writes both a portable target bundle and a
consistent SQLite backup under:

```text
<generated-root>/memory-review/<plan-id>/
```

SQLite database changes share one transaction. A database-phase failure reports
`rollback_succeeded` after rolling back only this import's writes; it does not
restore the entire backup over unrelated changes. A failed rollback reports
`rollback_failed`; the backup remains available for operator recovery.

Artifact references and audit publication happen after database
commit. If that work fails, reviewed apply reports `external_import_incomplete`
with `database_committed: true` and the incomplete stage. The low-level importer
raises `StoreWriteError` with the same details. Neither route reports complete
success or claims database rollback. Inspect the committed database and repair
the reported external work before proceeding; do not repeat the whole import.
No automatic retry is performed.

Approval binds the artifact digest, plan digest, normalized import options, and
target fingerprint. Editing the JSON, changing options, changing target memory,
omitting the receipt, or using a rejected receipt fails before the first
mutation. The target fingerprint is checked again inside the SQLite write
transaction. Supersession and link references use final record IDs; missing
endpoints or repeated source record IDs are refused. These import changes do
not grant new destination-scope permissions or add atomicity to other backends.

## Destination Authority And Upgrade

An authorized local operator supplies repeatable `--allow-scope` arguments to
`memctl import` or `memctl review plan`. They describe allowed destinations
after scope rewrites. For example, a low-level import uses:

```bash
memctl import --bundle ./memory.tar.gz --allow-scope agent:target \
  --scope-rewrite agent:source=agent:target --db ./target-memory.db
```

Programmatic callers supply `MemoryBundleImportOptions.namespace_allowlist`
from trusted caller permissions. `None` refuses import because no authority was
supplied; `[]` permits no destination. Nonempty restrictions use conjunctive
namespace matching. Rewriting an agent or session scope retains other namespace
dimensions, such as tenant identity. A bundle cannot supply its own authority.

Checks cover incoming records and candidates, held IDs and keyed records,
supersession and relation endpoints, and both the declared scope and record
owner of a tier transition. A denied destination aborts the import before writes;
it is not a conflict to skip. Candidate mode checks the records it stages and
reports the other sections as skipped. Direct import refuses provenance traces
because they do not carry destination authority; export and offline inspection
of those traces remain available.

Plans use `memory_review_plan.v2` and preserve omitted, empty and nonempty
restrictions. Regenerate and approve older plans before applying them. An
approval never widens the supplied restriction.

SQLite and PostgreSQL store typed candidate namespaces in a nullable column.
Existing rows retain `None`; migration does not infer tenant or other authority
from session names. PostgreSQL record reads and writes also retain the existing
namespace column. Back up before upgrading. Do not resume older writers against
the upgraded database: they do not preserve candidate namespaces. Downgrading
the new schema refuses while any candidate namespace is present; use the
pre-upgrade backup for rollback.

## Audit Evidence

The memory audit database records `memory.review.*` events for export, plan,
decision, apply, failure, and rollback. Events contain identifiers, digests,
reviewer identity, counts, and reason codes. They do not contain raw memory
contents.

Review files are written with owner-only permissions where the platform
supports them. Keep them in an operator-controlled directory because the JSON
artifact itself contains the memory payload being reviewed.
