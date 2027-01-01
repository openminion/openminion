# OpenMinion API Compatibility

Status: active
Last updated: 2027-01-01

Purpose: record the supported public import roots and entrypoint compatibility
posture for `openminion`.

## Public Python import roots

### Root package

`openminion` is the primary public Python import root.

Current documented root exports:

1. `APIRuntime`
2. `Agent`
3. `AgentOutputValidationError`
4. `AgentRunResult`
5. `Handoff`
6. `MemoryBundle`
7. `OpenMinionConfig`
8. `ProviderError`
9. `subagent`
10. `tool`
11. `__version__`
12. `TurnTimeoutError`

These are defined in `src/openminion/__init__.py`.

### API package

`openminion.api` is also public for explicit runtime/API usage.

Current documented exports:

1. `APIRuntime`
2. `Agent`
3. `AgentOutputValidationError`
4. `AgentRunResult`
5. `Handoff`
6. `ProviderError`
7. `RuntimeTurnHandle`
8. `ToolCallSummary`
9. `TurnChunk`
10. `TurnError`
11. `TurnResponse`
12. `TurnTelemetry`
13. `dispatch_request`
14. `subagent`
15. `TurnTimeoutError`

These are defined in `src/openminion/api/__init__.py`.

### Plugin author package

`openminion.tools` is the narrow public authoring surface for local manifest
plugins. It exports the existing `Plugin`, `PluginContext`, tool-family
declarations, dependency declarations, `build_registrar`, and
`PLUGIN_MANIFEST_CONTRACT_VERSION`. It does not make
`openminion.modules.*` or `openminion.services.*` blanket public API.

The canonical external plugin is a local manifest plugin discovered through
`OPENMINION_PLUGIN_PATHS` and managed with `openminion plugins`. Its manifest
`contract_version` is `1`. Omitted values retain pre-contract compatibility as
version `1`; another value fails discovery before plugin code is loaded.
Contributed tool IDs must stay in the manifest namespace and still pass normal
exposure, policy, dependency, and approval enforcement.

The `openminion.modules.tool.runtime.plugins` entry-point registrar loader is
compatibility-only. `modules/tool/framework.py`, `plugin_api.py`,
`plugin_contract/`, `interfaces.py`, and `runtime/plugin.py` remain internal
owners; the public facade does not join them into another plugin system.

`Agent.run_stream()` remains the synchronous `Agent` call with a progress
callback. Applications that need an iterator, cancellation, or streamed
approval resolution use `APIRuntime.submit_turn()` and its
`RuntimeTurnHandle`. The handle exposes typed `TurnChunk` iteration, typed
`TurnResponse` resolution, cancellation, and approval decisions without a
second SDK runtime.

`Agent.run()` and `Agent.run_stream()` accept optional runtime-owned timeout,
approval-callback, and cancellation inputs. `AgentRunResult` includes the
canonical result ID plus copied metadata and stats. Structured Pydantic output
should be exact JSON; one schema-valid JSON object wrapped in
provider prose remains accepted for compatibility.

`Agent.run()` and `Agent.run_stream()` also accept an optional
keyword-only `thread_id`. A non-blank value is sent as the turn's
`inbound_metadata["thread_id"]`, so the runtime resumes that thread, for
example to answer a waiting confirmation; omitted or blank, the request is
unchanged. `AgentRunResult.thread_id` is the returned metadata's `thread_id`,
stripped, or `None`. It is the last dataclass field, so positional
construction keeps its meaning.

### Provider failures

After the configured retry budget is exhausted, `Agent.run()` and
`Agent.run_stream()` raise the public `ProviderError` for recognized provider
failures, including connection errors, authentication failures, rate limits,
and provider request timeouts. The exception retains `code`, `message`, and
`details`; provider request correlation is retained when available. This corrects
0.1.4 behavior that could return an error message as a completed answer.
Provider failure is reported before structured-output validation. Successful
`AgentRunResult` values are unchanged. Submitted-turn streaming and HTTP callers
continue to use their existing runtime error envelopes.

### Application turn contract

From `0.2`, when `exec.run` preflight finds no configured sandbox and host
execution is disabled, the brain tool adapter returns `needs_user` with the
existing `SANDBOX_UNAVAILABLE` error. Coding mode returns `waiting_user` and
retains its checkpoint instead of attempting model-driven command recovery.
Clients should display the operator guidance rather than retry automatically
or treat the turn as complete. This is not an approval request; a later turn
rechecks availability and still enforces the ordinary execution permissions.
Errors after a configured runner starts and ordinary command failures retain
their existing behavior.

`APIRuntime.submit_turn()` accepts the documented application fields in
`docs/building-agentic-applications.md`. The handle's stream schema is
`openminion.turn-stream.v1`. Known kinds are `status`, `approval`, and
`final_text`; additive fields and unknown kinds must be ignored. Sequences are
monotonic within one trace and event IDs identify one sequenced chunk.

An `idempotency_key` applies to one exact request. Exact reuse returns the
recorded result; conflicting reuse raises an error or returns the matching
structured transport error. It is not an application-record uniqueness or
external-effect guarantee. Active handles and stream reattachment remain
process-local. Persisted session/task records support later lookup and later
turns, not resurrection of an uncertain side effect.

```python
from openminion import ProviderError

try:
    result = agent.run("Hello")
except ProviderError as error:
    print(error.code, error.message)
```

### Turn deadlines and approval decisions (0.1.5)

`TurnTimeoutError` is the existing turn-deadline exception, now exported from
`openminion` and `openminion.api` as well as `openminion.api.turns`. It is distinct
from a provider request timeout reported by `ProviderError`. Its `__since__`
entry is `0.1.5`. The SDK error-handling example catches both errors.

Turn cancellation propagates through nested worker calls. After cancellation,
the runtime starts no further provider or tool work and does not append a late
assistant answer. Provider connect/read timeouts use the remaining turn budget.
A synchronous tool already executing cannot be forcibly stopped or its external
side effects undone; its late result cannot continue the cancelled turn.

For new executions from `0.2`, a genuine tool result returned
while cancellation settles is appended to its original canonical request.
Later turns that resume that conversation can read the result; the timed-out
turn remains failed and does not resume model work or repeat the effect.
Pending requests replay as `TOOL_RESULT_UNAVAILABLE` without a durable terminal
claim. A worker that never returns or exits without a result does not imply
success. Existing terminal events are immutable and are not repaired by this
change. Normal error redaction and storage write fences still apply.

`RuntimeTurnHandle.resolve_approval()` accepts `allow_once` and `deny`, with the
existing case/whitespace normalization. Invalid decisions now raise `ValueError`
listing those choices and leave the request pending for correction. A stale or
unknown approval ID still returns `False`. This API does not accept session or
permanent grants.

Functional `tool(fn, **options)` now preserves the same options as
`@tool(**options)`. Explicit SDK handoffs are exposed through temporary family
profiles; exposure does not waive policy confirmation. MCP approval risk levels
must be `low`, `medium`, or `high`; invalid values now raise `ConfigError` during
configuration loading instead of silently never matching.

## Public CLI/operator entrypoints

The following package-owned console scripts are part of the documented operator
surface:

1. `openminion`
2. `telemetryctl`
3. `opsctl`
4. `openminiond`
5. `openminion-tool`
6. `identityctl`
7. `openminion-controlplane`
8. `runtimectl`
9. `brainctl`
10. `memctl`
11. `sessctl`
12. `contextctl`
13. `ctxctl`
14. `agentregctl`
15. `artifactctl`
16. `openminion-controlplane-telegram`
17. `openminion-controlplane-slack`
18. `skill`
19. `skillctl`
20. `a2actl`
21. `rlmctl`
22. `retrievectl`
23. `policyctl`

The script names are defined in `pyproject.toml`.

`memctl list` and `memctl search` additively support the eight canonical
SophiaGraph namespace ID options. Existing scope-only invocations remain part
of the compatibility surface. Request details are documented in
`docs/memory-namespace-queries.md`.

Memory imports require caller-supplied destination restrictions; omitted
`namespace_allowlist` no longer means unrestricted access. CLI operators use
`--allow-scope`, and reviewed imports require a new `memory_review_plan.v2`
plan and approval. Direct provenance import is refused pending a separate
authority contract. See `docs/memory-review-workflow.md` for migration,
namespace persistence and rollback guidance. The bundle format stays v1.

The local HTTP API also exposes `POST /memory/records/list` and
`POST /memory/records/search`. These are operator query surfaces, not a
multi-tenant authentication or RBAC promise.

Remote active-work inspection uses the existing durable owners:

1. `GET /sessions/{session_id}/events` returns structural persisted session
   events after an optional `after_id` cursor without exposing event payloads.
2. `GET /sessions/{session_id}/messages` remains the persisted message and
   artifact-reference projection.
3. Task responses include session, event, message, turn-input, and live-stream
   links only when their required identifiers are present in task metadata.
4. `POST /v1/approvals/resume` applies an explicit typed approval decision to a
   live turn. Without a live handle it records a durable-only decision for the
   exact session, trace, and approval identity; that decision creates no grant,
   runs no tool, and does not resume the turn. Deny decisions create no grant.
5. `GET /v1/approvals/pending?session_id=...` lists unresolved, non-expired
   approval requests for one session from the configured session event store.
   `complete=false` means the bounded approval-event read did not reach the
   session high-water mark; callers must not treat the rows as full history.

The runtime approval producer writes bounded `approval.requested` and
`approval.resolved` session events with a canonical `approval:<id>:<phase>` key;
readers accept older rows that predate that key.

The HTTP server requires `runtime.ipc_token` when bound to a non-loopback host,
including when it is created through the Python server factory. Requests use
the existing `X-IPC-Token` header. Loopback development remains usable without
a token.

Remote use means placing this API behind an operator-owned trusted tunnel. The
package does not provide a hosted relay, TLS termination, or push service.
Persisted event polling resumes after the last returned `next_after_id` across
process restarts. Active-turn SSE reattachment works only while that turn and
process remain active; queued turn input is likewise process-local and does not
claim in-flight steering after a restart.

Delegated Sophiagraph access is an additive internal integration surface.
`SubagentRunContext.memory_posture` accepts the closed values `none` and
`read_only_bounded`; serialized string compatibility is retained. The
OpenMinion policy store remains authoritative for issue, use, expiry, and
revocation. Untrusted delegated callers never receive a raw Sophiagraph store.
This surface requires the package baseline `sophiagraph>=0.0.10`, which
contains the public `sophiagraph.access` import root and the namespace contracts
used by the current runtime.

Memory portability and model compatibility should consume public Sophiagraph
facades such as `sophiagraph.portability` and `sophiagraph.models`. The
Sophiagraph 0.x transition window keeps `_SCOPE_PATTERN` as a compatibility
alias, but new OpenMinion code should prefer `SCOPE_PATTERN`.

MCP server publication uses
`openminion.tools.mcp.server.build_runtime_published_tools()` for supported
runtime-backed catalogs. `build_contract_fixture_published_tools()` is only for
wire-shape tests, and `build_default_published_tools()` is a deprecated
compatibility alias for that fixture catalog.

## SQLite restore and migration safety

SQLite restore now uses in-place copying under exclusive SQLite access instead
of replacing a database pathname. Existing direct, module and CLI callers keep
their signatures. Stop database users first; contention and invalid snapshots
fail before copying. Corrupt target headers and missing targets with orphan
sidecars require explicit offline recovery. SQLite migrations now hold one write
transaction through schema changes, metadata and verification. Automatic rollback
undoes only that transaction; it never restores a snapshot over commits made after
the backup. Hooks must use the supplied connection without committing or rolling
it back. A hook that ends the transaction, or corruption that survives rollback,
raises `RecoveryError` with the original failure and retained snapshot location
for explicit offline recovery. `auto_rollback=False` continues to retain partial
migration changes on failure. No file-replacement fallback is provided.

Failure can leave a newly created empty target. A cleanup failure can also be
reported after the data copy has completed. Check the result and database contents,
not file existence, before resuming. Preserve recovery files and follow the
[SQLite recovery procedure](docs/runtime-database-upgrades.md#sqlite-restore-admission-unreleased).

## Non-promises

These import areas are real package owners, but they are not blanket public
stability promises:

1. `openminion.modules.*`
2. `openminion.services.*`
3. `openminion.tools.*`

Compatibility for those trees is narrower and should be documented surface by
surface instead of assumed from importability.

## Compatibility posture

Current project stage: `0.2.x` public preview. The release candidate is under
verification; a versioned source tree is not evidence of index publication.

Current public package line: the value of
`openminion.base.version.OPENMINION_VERSION`.

Compatibility expectations for the documented public surface:

1. root exports should change additively by preference,
2. removals or renames should be called out explicitly in release notes,
3. when feasible, package-level compatibility shims should be preferred over
   silent breakage,
4. internal tree moves do not by themselves create a public breaking change
   unless they affect a documented public symbol or command.

## 0.2.x compatibility contract

The `0.2.x` line retains the five patch-release compatibility rules below for
documented Python exports and CLI entrypoints. It does not remove public import
roots, rename console scripts, or claim `1.0` stability.

The release includes the documented SQLite transaction/recovery correction,
accepted SDK argument aliases, detached tool-envelope validation, retained late
tool results and execution-prerequisite outcomes. Cron selection compares stored
timestamps as UTC instants before limiting candidates; malformed active timestamps
refuse a poll without partial writes. It reads all enabled schedules with a due
timestamp and does not migrate them. See the changelog and
[database upgrade guidance](docs/runtime-database-upgrades.md) before upgrading.

Foreground command consent now binds prepared execution facts and refuses
changed facts before dispatch. Interactive execution and explicit broad grants
keep their existing contracts. Broader command-permission redesign, target
selection and PostgreSQL startup-concurrency expansion are not included. Long-duration autonomy,
provider-specific quality, signed native packaging and Desktop update acceptance
remain separately certified claims. Existing issue-specific release checks still
apply; a merged fix alone does not establish containing-package acceptance.

## 0.1.x compatibility contract

This records the preceding minor line; its patch-release rules continue in
`0.2.x` as stated above.

`0.1.0` is the first broadly usable source and CLI milestone. It is not a
`1.0` stability promise and does not certify Desktop binary distribution.

Within the `0.1.x` line:

1. documented root exports under `openminion` and `openminion.api` are not
   removed or renamed in a patch release,
2. documented console-script names and command paths are not removed or
   renamed in a patch release,
3. additions should remain backward compatible and new arguments should have
   defaults that preserve existing documented calls,
4. unavoidable breaking changes move to a later minor line and are called out
   in release notes and this file, and
5. fixes may correct behavior that contradicted the documented contract; the
   correction and migration impact must be stated in release notes.

The SDK no longer silently ignores decorated-tool or handoff registration when
an injected runtime lacks the canonical `ToolRegistry`, and it no longer
guesses noncanonical `text` or `reply` result keys. Both cases now fail at the
owning boundary. String tool names and canonical `body` results are unchanged.

The non-promises above remain internal in `0.1.x`. Long-duration autonomy,
provider-specific quality, signed native packaging, and public Desktop update
acceptance remain separately certified claims.
