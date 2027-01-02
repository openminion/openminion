# OpenMinion Changelog

Status: active
Last updated: 2026-12-30

This file tracks package-facing release notes for `openminion`.

## Unreleased

- Bind confirmation-required foreground commands to prepared execution facts.
  Refuse changed directories, environment, command settings or providers before
  dispatch. Local execution uses the approved shell and environment; Daytona
  consent binds its provider and creation settings and describes its remote
  directory as provider-assigned, without allocating before consent. Delayed
  replies without private preparation require fresh consent. Trusted direct
  confirmation, explicit broad grants and interactive execution retain their
  existing contracts. Credit @0xNexuz for the report and permission evidence.
  Refs #1352, #1086.

- The PostgreSQL memory store's `supersede_by_contradiction` now uses one
  stale-state check for the public path and the `expected_scope` path.
  Re-superseding an already-superseded record raises `InvalidArgumentError`
  instead of a raw `sqlalchemy.exc.IntegrityError`. The public path also now
  refuses a deleted or invalidated source or target with `InvalidArgumentError`
  and leaves the rows unchanged; before this change those four cases were
  accepted. The shared SQLite/PostgreSQL conformance tests cover both refusals,
  the four supported-state neighbors and unchanged rows (Refs #954).

## Current package line - 2026-12-09
- Select due cron jobs by their parsed UTC instant before applying the poll
  limit, including stored offsets and fractional seconds. Equal instants use
  job ID order. Early polling leaves future rows unchanged; malformed active
  timestamps fail the poll without partial queue writes. Selection reads all
  enabled schedules and does not migrate stored timestamps. Credit @faust-dark
  for the report and scheduling work. Refs #1329, #655, #701.

- Preserve genuine tool results returned after caller cancellation for later
  turns in the same conversation. Keep the timed-out turn failed, prevent late
  model continuation or automatic fallback, and retain completed siblings of
  an interrupted batch. Replay pending calls without claiming a terminal result;
  preserve immutable history and write fences. Credit @SannyDermawan for the
  cancellation/replay report. Refs #1330, #1164.

- Preserve accepted Pydantic argument contracts through SDK tool
  sanitizing and execution. Alias-only inputs remain usable; recursive checks
  follow only fields and nested values present in the actual `model_dump()`
  output, so excluded fields do not discard unrelated transformed values.
  When canonical dumps remain valid inputs, transformed values are retained
  without an extra validation pass.
  Credit to @Afar88. Refs #454, #1324.

- Include existing module-local Alembic configuration files in source and wheel
  packages, matching source-checkout discovery without changing migration
  execution or defaults. Refs #1396.

- Stop a coding attempt when `exec.run` preflight finds no configured sandbox
  and host execution is disabled. Preserve `SANDBOX_UNAVAILABLE`, saved work
  and the coding checkpoint while returning `waiting_user`; a later turn
  checks availability again. Configured-runner failures and command test
  failures retain their existing outcomes. Credit @nooon41. Refs #1372, #1379.

- Keep SQLite schema changes, metadata and verification in one migration
  transaction. Failed migrations roll back their own writes instead of restoring
  an older snapshot over another writer's committed data. Preserve recovery files
  for explicit offline recovery after out-of-transaction corruption or a hook
  that ends the transaction. Credit @aimanmalib for the storage reports and
  migration work. Refs #1323, #1223, #1271.

- Preserve caller arguments and the comparison snapshot when validating a
  tool-call envelope. Reject validator-induced changes before policy review,
  including nested mutation and mutation followed by rejection. Refs #1392, #1383.

- Preserve a future one-shot schedule when an early poll selects its stored
  timestamp. The existing UTC write path retains the due instant and
  microseconds, so it can still run after restart. This does not change
  mixed-timestamp ordering or migrate stored schedules. Credit @faust-dark
  for the report and scheduling work. Refs #1329, #655, #701.

- Send Ollama schema requests without a conflicting tool-call instruction.
  For the minimal agent or capability profile, let Ollama choose its thinking
  setting for structured output instead of forcing it off. Explicit off,
  detailed and per-request settings are unchanged.

- Reject malformed blockchain preparation references before selecting a
  transaction for approval. Empty requests still select the latest preparation
  in the current session.
- Unwrap a repeated tool name and arguments object before policy review only
  when the registered schema preserves the supplied inputs. Reject ambiguous
  wrappers instead of applying defaults. Preserve the published GWS `json`
  argument during dispatch with Pydantic 2.11 or later.

## Current package line - 2026-12-30

- Require an explicit `--sqlite <file>` for SQLite `storage verify` and
  `storage migrate`, including `--plan` and `--verify`. Omitted or empty paths
  now exit 1 before opening storage instead of selecting a file named
  `:memory:`. PostgreSQL selection and explicit filenames are unchanged; these
  commands operate on the supplied file, not the whole home.
  Credit @bilal-feroz for the report, proposal and regression scenarios.
  Refs #1322, #1098.

- Explain unresolved coding plan steps and retained verification evidence at
  budget closeout, keeping the plan resumable without claiming completion or
  executing more tools. Credit @nooon41 for the report. Refs #1373.

- Explain missing records, collection errors and remaining pages in offline
  AWS assessments. Coverage reflects only the supplied request. Collection
  origin and freshness remain unverified.

- Add `--summary` to `export security-report` and `export security-review`
  for local coverage and decision counts without private prose or identifiers.
  Full exports remain the default.

- Recheck missing SQLite session compatibility columns under the existing write
  transaction so competing stores do not add the same column twice. Preserve
  legacy rows, migration history and read-only access when repair is unnecessary.
  Credit @aimanmalib for the concurrent-startup report and migration work.
  Refs #1323, #1223, #1271.

- Reuse verified project Git push and tag receipts without sending the write
  again. Project reports now distinguish recorded GitHub successes from
  uncertain writes and hide explicit pull request keys.

- Allow manual exec-matrix verification of a published wheel, recording its
  artifact and installed imports while retaining the existing test list and
  normal source checks. Refs #1334.

- Invoke ambiguous tool handlers once with arguments first, preserving their
  failure instead of retrying with swapped arguments and repeating effects.
  Named context-first handlers retain their order; ambiguous external
  context-first handlers must use arguments-first order or name their context
  parameter `ctx`. Credit to @Tharun2075 for the report, proposal and controls.
  Refs #1331, #1150.

- Add registered command-route confirmation regression coverage and clarify
  executable allowlists, caller consent and host-isolation limits. Runtime
  permissions and target selection are unchanged. Credit @0xNexuz for the
  original report and policy evidence. Refs #1352, #1086.

- Leave malformed automatic memory extractions pending for authorized
  recovery instead of recording them as successful empty captures. An
  explicit empty list still completes without storing a candidate.

- Stop offering memory search, write and forget tools when
  `runtime.memory_enabled` is false. These tools require the disabled service.

- Preserve every segment of relative file-tool and Git paths, preventing a
  workspace-named child from being mistaken for its parent. Callers relying on
  the old stripped workspace prefix must use the unprefixed relative path or
  an allowed absolute path. Permission and containment rules remain unchanged.
  Credit to @cipoklean for the report and proposal. Refs #1328, #1196.

- Stop automatic retries of configured EVM submissions and reject mismatched
  transaction and receipt evidence. Check simulation observations for drift
  and allow local calldata and revert decoding without an RPC configuration.
  Add offline blockchain development guidance without adding wallet authority.
- Keep session commands and blockchain tool discovery usable without Web3.py.
  Enabled tools report the missing dependency before execution. The inspection
  tool now names the action for reading the chain ID and block height.

- Include saved project verification references in a security review export
  with `--project-task-id`. The original finding assessment stays unchanged.

- Replaying a completed project pull request, workflow dispatch or release
  now checks the saved receipt without re-entering the write handler. An
  uncertain pull-request creation stays pending until a unique match is found.
- Reject blank manual evidence and reviewer guidance. Keep the latest execution
  status in inspection and exclude private artifact paths from debug exports.
- Support separately approved draft pull requests with revision and content
  checks on creation and replay.

- Show unfinished prerequisites for project steps in session-scoped task
  views. Project reports distinguish confirmed Git pushes and tags from
  uncertain writes. Interrupted cycles retain effects
  recorded before the interruption, even when the checkpoint ID is unchanged.
- Connect session timeline entries to recorded decisions, approvals and
  provider attempts by ID. Hide policy prompt bodies and distinguish reported
  tool results from confirmed execution.

## 0.1.28 - 2026-12-28

- Recheck pending SQLite session migrations after acquiring the existing write
  transaction, so another store's committed migration is not applied twice.
  Preserve per-migration rollback and current-database behavior; broader concurrent
  startup remains separate. Credit to @aimanmalib. Refs #1323, #1223, #1271.

- Project repairs preserve unaffected work but require fresh completion of
  reopened steps in dependency order. Linked goals wait for verified results.
- Stopped or superseded parent runs cannot apply child changes. Previously
  issued artifacts without a current assignment require a new delegation.
- Compacted sessions separate current work from historical summaries and
  omit old confirmation prompts from newly built context.

- Memory imports require explicit trusted destination restrictions after scope
  rewrites and refuse unauthorized record, candidate and reference owners before
  writing. Reviewed imports require new v2 plans and approvals; direct unscoped
  provenance import is refused. Additive SQLite and PostgreSQL migrations retain
  candidate namespaces, and PostgreSQL record writes preserve namespaces already
  supported by its schema. Existing rows acquire no inferred authority
  (Refs #1326, #1138, #1208; related proposal #878).

- SQLite memory imports commit database changes atomically, preserve superseded
  record links through ID remapping, supersede exact-ID conflicts, and refuse
  conflicting record identities, missing endpoints or repeated
  source record IDs. Reviewed imports roll back their transaction without
  restoring over unrelated writes. External publication failures after commit
  report the committed database and incomplete stage; do not repeat the import
  (Refs #1327, #1138, #1208).

- Session context now keeps the newest matching tool results when the
  event limit is reached and displays them in their original order.

- SQLite CLI backups quote destination filenames so spaces, quotes and
  backslashes retain their literal meaning (Refs #1200, #1343).

- Memory bundle exports with `scopes=[]` and `include_candidates=True` now
  include candidates from all scopes, including scopes with no regular
  records. Explicit scope selection and candidate status handling are
  unchanged (Refs #1138, #1325).

- Session retention holds can be re-added after release, and adding an
  already-active hold is idempotent instead of raising a raw database
  integrity error. Reactivation preserves the original creation time and
  records the new activation in the event history; repeated release returns
  false without another event. PostgreSQL hold writes use the existing hold
  key, and nested record-store transactions retain the outer caller's commit
  or rollback boundary and exclude other callers until it ends
  (Refs #1301, #1320).
- File-backed session todo plans now persist LRU order across reopen,
  including read touches; a failed read-touch save is retried on the next
  read of that session instead of leaving the persisted order stale
  (Refs #1299).

- SQLite runtime migrations recheck a pending version after acquiring the
  database write transaction, avoiding duplicate schema or ledger writes by
  competing connections. Each migration keeps its own commit and failure
  boundary. Session migrations, WAL setup and module Alembic startup are
  unchanged (Refs #1223, #1271, #1323).

- `openminion storage verify` now reads the verification report's `ok`
  result: a SQLite file that opens but fails `PRAGMA quick_check` is reported
  as `failed` and exits 1 instead of `passed` and 0. Healthy files and files
  SQLite cannot read keep their results (Refs #1097, #1321).

- The exec-validation CI runner now invokes its selected tests and propagates
  their exit status instead of returning success without running them (Refs #1334).
- Exec session termination on Windows uses native process termination without
  looking up unavailable POSIX signals, including during timeout and cleanup.
  POSIX process-group signaling is unchanged (Refs #1334).
- Windows exec inherits native executable lookup settings and reads only
  available pipe output, so input, polling and timeout handling can proceed
  while a child is running. Windows command errors no longer receive POSIX
  toolchain-not-found classification; parser and host trust restrictions
  are unchanged (Refs #1334).

- Module storage restore verifies and reports the requested target database,
  including when it differs from the module's configured database. Later module
  operations retain their original database binding (Refs #1317).

- SQLite restore validates snapshots and restores in place under SQLite exclusive
  access, preserving committed data on interrupted copies and refusing contention
  without automatic retries. Invalid target headers and orphan sidecars require
  explicit offline recovery; automatic migration rollback reports that refusal
  with the retained snapshot. Failed creation may leave an empty target file;
  file existence does not mean restore succeeded (Refs #1318, #1200, #1059).

- The runtime client now preserves explicit tool dependencies when passing
  calls to the adaptive loop, so a failed prerequisite prevents dispatch.
  The legacy direct `AgentService` rejects a dependent batch in full instead
  of executing its calls independently.
- Parallel child calls now report usage to the parent turn. Orchestration
  checks the turn's cancellation signal before starting more work.
- Paired Telegram senders with `run.cancel` can send `/cancel current` to
  interrupt their own active turn in the same chat or topic. This is local
  to the running process. It does not stop a profile or undo completed work.
- Interrupted Brain calls retain the last returned provider receipt, including
  reported tokens and cost, without counting retries as additional logical calls.
- In adaptive turns, a tool with explicit dependencies waits for successful
  prerequisites. Do not mix control calls with dependency edges. Independent
  calls can still run. Cancellation stops new child work, not effects already
  in flight. Inspect completed results before resubmitting a write.
- New plan progress must respect prerequisites. Finishing a step alone no
  longer closes a linked goal. Saved histories remain readable.
- `/goal run` starts at zero turns and rejects `--project`. Its replay and
  scripted modes are simulations that can change saved state. Use
  `/project start` for actual project execution.

- Independent source reviewers can decide pending findings once more when
  the author supplies new evidence at the same revision.
- Invocation inspection shows usage by execution, keeps missing usage
  distinct from zero and links review receipts to their source reports.
  Cancelled tool calls now emit a terminal status.

- Export unreviewed source reports with `openminion export security-report`.
  Saved review exports include coverage and findings from each available revision.
- Task details show repair and follow-up references. Project reports show
  approved paths and the base revision. Invocation inspection preserves
  filtered tool receipts for security reports and reviews.

- `openminion export security-review --review-ref` prints a saved review as
  Markdown with decisions, suggested fixes and verification criteria.

- Invalid identity budget settings now report the configured path
  `context.identity_budget` and its affected fields (Refs #875).
- Tool CLI failures now preserve nonzero exit codes through `openminion-tool`
  and `python -m openminion.modules.tool`, without changing policy decisions.
- E2B command arguments retain shell quoting, and Modal commands forward the
  requested timeout. These adapter corrections do not establish live provider
  qualification or shared remote workspace support.
- Usage summaries retain reported zero cost even when all token counts are zero,
  without treating missing cost as free.
- Token reports label recorded-event coverage separately from unique provider
  calls, without changing usage totals or JSON fields.
- Failed Daytona session clear operations retain the session record for an explicit
  retry instead of losing its remote workspace identity.
- Failed Daytona session starts attempt workspace cleanup once, preserving the
  original error and reporting the workspace identity if cleanup also fails.
- Daytona root-lookup failures after allocation attempt cleanup once and retain
  ownership when deletion fails; no live-provider qualification is implied.
- Turn-cost reports include failed-response usage and supported token aliases,
  preserving unknowns and excluding matched status-only failure receipts.
- Documented first-match project instruction loading and the distinction
  between conversation rewind and index-based file restore.

## 0.1.27 - 2026-12-14

- Carry missing-plan outcomes through the Brain execution loop as typed results
  instead of matching error prose, so recovery and termination use the actual
  failure state.

- Clarify Cortensor Router session-id resolution and the limits of the doctor
  session check; session behavior is unchanged (Refs #1133).

- Clarify MCP tool publication include/exclude selection and the disabled
  boundary; publication behavior is unchanged (Refs #1005).

## 0.1.26 - 2026-12-09
- Task schedule, watch, and memory-consolidation confirmations distinguish
  ready, unavailable, and paused dispatch states before creating jobs.

- Identity startup and profile edits keep atomic YAML synchronization,
  file-scoped upserts, inherited profile refresh, and generated-lock integrity.

- MCP tool publication preserves exact scope, destructive posture, and
  idempotency, with standard annotations for outward consumers.

- The `--demo` help text and the getting-started guide now describe what the
  flag does: on a bare `openminion` launch it skips the setup checks and starts
  the interactive session; subcommands such as `run` ignore it and keep the
  configured provider. Runtime behaviour is unchanged (Refs #968).

- `build_timeline()` in `openminion.cli.presentation.session_timeline` now
  projects canonical durable `approval.requested` and `approval.resolved` events
  as `kind="approval"` entries (`actor="policy"`, distinguishing `pending`,
  `applied`, `denied`, `expired`, and `cancelled` facts with bounded `tool_name`
  and decision labels while keeping raw `consent_preview` and arguments out of
  summaries), preserving ordering, canonical event IDs, legacy
  `policy_confirmation_prompt` rows, and unrelated events (Refs #1029).

- Ollama setup can optionally list installed models from the chosen endpoint;
  manual model entry remains available. Readiness reports a configured Ollama
  provider as `unverified`, and setup provider JSON includes `api_format`
  (Refs #995).

- `openminion sessions continue --last` continues the most recent active
  session. `--agent` is optional and inferred from the session's
  `active_agent_id` when omitted; the explicit source path, `--target-session`,
  `--dry-run` and the continuation service are unchanged (Refs #947).

- `Agent` temporary tool registration now reuses an already-registered `ToolSpec`
  when it comes from the same `@openminion.tool` declaration (for example when a
  parent agent and its same-thread `Handoff` or `subagent` share a decorated tool
  on one `APIRuntime`, or when the tool was pre-registered on `APIRuntime.tools`),
  preserving temporary prompt visibility and policy risk scoping during the run
  without unregistering the outer registration on exit. Distinct tools colliding on
  the same runtime name still raise `ToolRuntimeError` and roll back newly added
  registrations.

- Security repairs advertise tools permitted for the parent or current child and
  reject unsupported calls before approval, including direct agent commands and
  confirmation replay. Readonly children cannot write or delegate; scoped
  implementation writes and generic delegation retain their existing permissions.
  Dispatch keeps its workspace, baseline and path checks.

- Preserve concurrently committed task metadata when entering and leaving a
  security-repair child scope. Cleanup removes only its own matching binding,
  preserving a newer child's binding (Refs #868).

- The SQLite memory store's `supersede_by_contradiction` now checks stale state
  once for the public path and the `expected_scope` path. Re-superseding an
  already-superseded record raises `InvalidArgumentError` instead of a raw
  `sqlite3.IntegrityError`. The public path also now refuses a deleted or
  invalidated source or target with `InvalidArgumentError` and leaves the records
  unchanged; before this change those four cases returned the new record and
  modified durable rows. The `expected_scope` replay and its consolidation error
  are unchanged, and the Postgres store is not covered by this change (Refs #950).

- `Agent.run` and `Agent.run_stream` accept `resume=True` to continue the
  session's latest resolved thread, parity with CLI `run --resume`. An
  explicit `thread_id` still takes precedence and a plain run still starts a
  new thread; pending-approval and replay handling on the resumed thread are
  unchanged (Refs #941).

## 0.1.25 - 2026-12-02

- The runtime manager kill switch persists typed `intervention_issued` records
  through the existing controlplane `cp_audit_events` store via a durable
  `AuditLog` adapter: one event per active trace plus one aggregate event for
  every kill, including when no traces are active. The brain `SafetyService.kill`
  persists one session/trace event, marked aggregate only when no session is
  supplied. Both writes are attempted best-effort: ordinary sink failures are
  logged and, for the manager, surfaced as a bounded runtime event without
  blocking the kill. Cancellation and other control-flow exceptions propagate
  only after kill state and cleanup complete. Records carry actor, target,
  trace/session, policy, redaction and immutable facts (Refs #913).

- Add `memctl consolidate --session-id ... --agent-id ... --target-scope agent:<agent-id>`
  to run one manual memory-consolidation cycle through the existing coordinator,
  eligibility checker, extraction, merge and write owners. It reports the
  eligibility reason and its manual-only gating contract, `--force` bypasses the
  manual idle/rate-limit thresholds and says so, and `--json` emits the typed
  cycle facts. No live rate-limit probe is supplied, each invocation uses a fresh
  in-memory state, and the manual marker is not durable, so repeated runs re-read
  the store, concurrent runs are not serialized end to end, and the scheduled
  `task.consolidate_memory` maintenance path is unchanged (Refs #915).

- Fail closed when the adaptive closure judge raises: the turn is marked `unverified`
  and stopped with `act_closure_unverified` instead of completing without a verdict;
  blocked outcomes keep their blocked result. The reason is a bounded structured code
  and exception type, not raw provider text. Inspect the closure judge before retrying
  because earlier tool side effects may exist (Refs #905).

- Remove `pyodide` from the selectable sandbox registry and from the
  `modules/runtime/sandboxes` and `services/runtime/sandboxes` package exports.
  `build_sandbox_adapter("pyodide")` now rejects it as an unknown sandbox. The explicit
  `modules.runtime.sandboxes.pyodide` adapter remains available for callers that
  intentionally accept its trust boundary; it runs Deno with `--allow-all`, is not an
  isolation sandbox, and must only receive trusted source. This change does not certify
  the remaining providers and does not make the explicit adapter safe for untrusted
  source (Refs #907).

- The runtime approval producer now writes bounded canonical
  `approval.requested` and `approval.resolved` session events with `agent_id`,
  `live`, and a deterministic `approval:<id>:<phase>` key, while readers keep
  accepting legacy rows without that key. `GET /v1/approvals/pending?session_id=...`
  reads the configured session store, lists unresolved and non-expired requests
  with their live status, and reports `complete=false` instead of silently
  truncating a large approval history. `POST /v1/approvals/resume` records a
  durable-only decision after a restart with `live=false`; that record creates
  no grant, runs no tool, and does not resume the turn (Refs #910).

- Add `openminion sessions timeline <session-id>` (alias `openminion session timeline`)
  and the `/timeline` slash command: a compact chronology built from the
  configured session store's messages, recorded tool results in the outbound
  message transcript (tool name, reported outcome, and an optional bounded
  error code; tool data, content, and error text are not included), approval
  prompts, agent switches, and recorded outcome and observation events, with
  `--limit` (default 500, maximum 5000) and `--json`; empty sessions exit 0
  (Refs #891).

- `CortensorProvider` now honors `tool_call_strategy` for fallback tool-call parsing
  when tools are declared (`supports_fallback_tool_calling(tool_call_strategy)`) instead
  of hardcoding `fallback_enabled=False`, and forwards
  `http_client_for_config(self._http_client, config)` in `openai_chat` mode so pooled
  HTTP connection reuse matches completion mode while preserving native tool-call
  precedence and `native`/no-tools behavior (Refs #862).

- Respect directory boundaries in `find`/`search` file globs: a single `*` no longer
  crosses a separator, `**` recurses to any depth, character classes and ranges match like
  `fnmatch` without matching `/`, and hidden, pruning and limit behaviour is unchanged
  (Refs #492).

- `openminion time <subcommand>` now works for all nine registered operations
  (`time.now`, `time.in_zone`, `time.convert`, `time.parse_iso`, `time.diff`,
  `time.format`, `time.start_of_day`, `time.end_of_day`, `time.next_cron`) on the
  default daemon route. One declaration in the `time` manifest drives both the direct
  tool schema lookup and the runtime-direct exposure mapping, so each name returns its
  own live parameters and executes under the existing `time` exposure boundary. An
  explicitly requested declared command that is not registered is refused instead of
  falling back to another candidate. The model-facing `time` tool remains `time.now`,
  no profiles or model-facing `time.*` aliases are added, and the schema route stays
  session-blind while inproc activations stay process-local (Refs #751).

- `SQLiteSessionStore(":memory:")` and `PostgresSessionStore(":memory:")` now remove
  only the temporary storage directory they created on `close()` (idempotently across
  repeated calls) and clean up owned resources (`_owned_temp_root`, owned default
  `artifactctl`, and owned SQLite `record_store`) when construction fails at any stage,
  without masking `close()` or initialization exceptions or deleting caller-supplied
  paths (Refs #857).

- A new request that is too long to seed verbatim as the task objective (over the
  12,000-character `TASK_CONTEXT_MAX_CHARS` bound, with no model-supplied
  `task_update`) now gets its own clarify decision instead of the generic
  `invalid_task_context_update` restate question: reason code
  `task_context_capacity_exceeded`, a `brain.task_context.rejected` event with that
  reason, and a question that states the request's length and the task-context limit
  for a verbatim seed. The bound, the task state left by the rejection and every other
  task-update validation reason are unchanged; nothing is truncated. Carrying the
  reason to response metadata and handling it before SDK output coercion are separate,
  held work (Refs #804).

- Security repair projects expose only their admitted delegation modes and reject
  unsupported delegation modes before requesting approval. Generic delegation and
  execution-time permission checks remain unchanged. Denied calls retain their
  acknowledgement message without becoming pending approvals or replay commands.
- `AgentProfileConfig.default_channel` and `_parse_agent_profiles` now default to
  `"console"` when the `default_channel` key is omitted (matching `openminion config init`
  so programmatic `APIRuntime.from_config(...)` turns succeed without specifying
  `default_channel`), while preserving explicitly supplied values (including empty or
  non-string inputs) unchanged (Refs #864).

- `_permission_finding` in `openminion doctor` and `run_security_validate` now skips
  POSIX `stat.S_IWOTH` world-writable warnings on Windows (`os.name == "nt"`), reporting
  an informational finding that Windows POSIX mode bits are not assessed and that this
  check does not inspect or verify Windows ACL safety, while preserving missing-path and
  POSIX world-writable diagnostics unchanged (Refs #863).

- `import_omx` and `export_omx` now confine table payload paths inside `omx_dir`
  (normalizing Windows separators while rejecting `..` escapes, absolute paths, and
  external symlinks), prepare quoted table/column SQL identifiers (`_quote_ident`),
  JSON object rows, verified `row_count` parity, and homogeneous row column sets in a
  single pre-write pass before destructive `DELETE`/insert work, refuse caller-owned
  active `target_record_store` transactions before writes while wrapping owned
  `target_record_store` imports in `record_store.transaction()`, refuse foreign-owned
  SQLite `application_id` targets for both owned and `module_application_id=0` bundles
  before writes while preserving `application_id` and `user_version` pragmas on fresh
  targets, and mark `RehydrateReport(success=False, error=...)` when post-import SQLite
  `run_verification` reports fatal findings (Refs #827).

- The ordinary brain tool caller now awaits an async `@tool` handler: `run_tool_spec`
  runs a returned coroutine through the existing `run_async_compat` bridge instead of
  shaping it as data, so the body executes once, the synchronous path and argument order
  are untouched, `ToolRuntimeError` and the `EXEC_ERROR`/event mapping are unchanged, and
  turn cancellation or an inherited turn deadline interrupt the await rather than only
  being checked before it. The shared execution-path fix is separate and already
  released; this closes the caller it did not cover (Refs #612).

- Scheduled local source findings can enter an explicitly approved, isolated
  repair project through the four `--security-*` launch arguments. Canonical
  review evidence, exact writable files, a failing baseline and independent child
  review bind the candidate; separate operator application and a fresh source
  follow-up remain required for resolution.

- Project-scoped skills can be bound to an explicit local repository at ingest.
  Admitted skills appear in that repository's runtime catalog and Focus details,
  with the same scope boundary on selection and resource reads. Discovery remains
  read-only, approval stays explicit, and cross-owner skill IDs are rejected.

- The PostgreSQL pool options are emitted as the factory's own `pool_size` and
  `pool_max_overflow`, so `storage.postgres_pool_min` / `postgres_pool_max` reach the pool
  instead of being silently dropped, with the 5 retained / 15 total default preserved
  (Refs #667).

- `RepoMapCache.refresh` now preserves `root`-relative symbol paths across nested
  subdirectories via `AstRepoMapBuilder.parse_file` (falling back to a single
  `builder.parse(root)` pass for protocol-only `RepoMapBuilder` implementations),
  binds cached symbol reuse to the `root` that produced those relative paths across
  both in-memory refreshes and `save_to` / `load_from` round-trips, and re-parses
  legacy hash-only, malformed, root-changed, or version-changed cache entries instead
  of returning empty or stale-root symbol maps (Refs #825).


## Current package line - 2026-11-21

- The file family gains `file.mkdir` and `file.copy`: `file.mkdir` creates a
  directory (missing parents only with `parents`) and reports whether it created it,
  and `file.copy` copies one file's contents to a destination path, creating its
  parents as `file.write` does and refusing an existing destination unless `overwrite`
  is set. Both are write-scoped, blocked under read-only mode, resolved through the
  existing workspace containment, and rejected by the memory backend. (Refs #813)


- `purge_soft_deleted` (`run_gc` / `memctl gc`) now reuses the canonical SQLite
  (`expiry_clause` + `expiry_bind_params`) and PostgreSQL (`EXPIRY_CLAUSE`) instant
  predicates (`NOT <expiry_clause>`) instead of comparing `expires_at < now` as text,
  so future negative-offset expiries and calendar-/clock-invalid or non-expiry values
  are preserved while expired positive-offset, `Z`-suffixed, naive-UTC, and
  exact-boundary instants are physically purged on both backends without altering
  supersession protection or candidate/artifact-edge cleanup (Refs #824).

- The context manifest and the `context.manifest.created` payload now carry the context-budget stage's identity
  outcome as counts, `identity_budget = {truncated, cap_tokens, used_tokens}` (that stage's own estimates for the
  rendered identity, including caller `instructions`; never the text, and not the earlier renderer or the final
  request). Older manifests leave the fields `None` and still emit `identity_budget: {}`, so an unmeasured identity
  is not reported as untruncated. No budget, cap or permission behaviour changes. (Refs #811)

- The shared `PromptBlockKind` literal now includes `self_awareness` and `memory`,
  `segments_to_messages` merges `cache_invalidation_refs` across combined system
  segments in a bucket, and brain runtime context assembly forwards `self_awareness`
  hints to the context service without dropping them, so rendered `self_awareness`
  and `memory` system segments pass LLM request adaptation and `Agent.run` before
  the final user `turn_input` while keeping bucket ordering, roles, cache/provenance
  metadata, secret redaction, and budget caps intact (Refs #483).

- `memctl` now derives the default configuration when the implicit default
  `memory.yaml` is absent, instead of failing with `FileNotFoundError` on a fresh
  home where nothing has created the file. The derivation covers the CLI's own
  default invocation only: it does not open or imply any other configured runtime
  memory store. An explicit path or `MEMCTL_CONFIG` naming a missing file still
  fails, and a present file is parsed exactly as before (Refs #805).

- PostgreSQL runtime and in-place module schema ownership checks now verify base-schema
  storage engine tables (`core_events`, `core_sidecar_rows`, `sidecar_ingest_log`) before
  any DDL runs, refusing foreign or unowned base-schema engine tables without adding
  columns, and concurrent first-start `CREATE SCHEMA` collisions (`pg_namespace_nspname_index`
  `UniqueViolation` or `DuplicateSchema`) now roll back and report `"Nothing was written"` —
  raising `SchemaOwnershipError` during runtime module-schema creation and returning a failed
  `MigrationReport` (`rolled_back=True`) from `MigrationRunner` — while preserving existing
  schema histories, no-adoption/no-repair behavior, and later-start recovery (Refs #446).


- Memory retrieval honours `expires_at`: search, listing and entity lookups skip expired
  records instead of serving them until someone runs `memory gc`, on both SQLite and
  PostgreSQL. Expiry is compared as an instant, so a stored offset does not by itself change
  readability, and stored values are read exactly as the caller supplied them (Refs #677).


- A tool result that the policy/budget producers stamped with an explicit denial fact
  (`denial_source` `policy`/`budget`, `blocked_kind` `policy_denied`/`approval_required`) now records
  `state="denied"`; each fact is read and compared on its own, so a non-string value falls back to
  `error` instead of raising, and the legacy reason-code/error-code branches are unchanged (Refs #639).

- `KubernetesTransport.run` now validates the closed exec stream's terminal `returncode`
  at the result-read boundary and raises a chained `RuntimeError` when the status frame
  is missing or malformed instead of inventing exit code `0` or letting `WSClient`
  parsing errors (`TypeError`, `KeyError`, `IndexError`, `ValueError`, `yaml.YAMLError`)
  escape an active `OpsService` attempt unfinished (`remote_outcome="unknown"`).
  (Refs #654)

- `SsmTransport.run` now validates AWS `send_command` `CommandId`, documented
  `get_command_invocation` `Status` / `StatusDetails` values, and integer terminal
  `ResponseCode` facts at the transport boundary — preserving real `ResponseCode=-1`
  sentinels on `Cancelled`/`Cancelling`/`TimedOut` (`remote_outcome="unknown"`),
  routing missing/malformed payloads plus contradictory (`Success` with non-zero code,
  `Failed` with `ResponseCode=0`) or unobserved (`Failed` with `ResponseCode=-1`, such
  as `StatusDetails="Undeliverable"` or `"Terminated"`) outcomes through the `RuntimeError`
  unknown-outcome boundary instead of fabricating exit codes or leaving dispatched
  `OpsService` attempts unfinished, and normalizing `None` output streams to `""`.
  (Refs #823)


- The turn's tool-result projection now records a security event only for a real policy decision:
  it keeps the producer's `blocked_kind`/`denial_source`, recognises the concrete legacy decision
  codes (`require_approval`, `confirm_required`, `approval_denied`, `policy_denied`,
  `tool_exposure_denied`; `approval_denied` keeps the `policy_denied` event it already had) and
  records nothing for an ordinary tool failure — including a
  `tool_budget`-prefixed code, which keeps its budget metadata but no longer implies a denial
  (Refs #478).

- `/model setup` now includes the redacted connection review summary inside the
  `Save and use this connection now?` overlay prompt instead of buffering it into the
  post-command slash console, so Connection, API format, Model, Base URL, Credential,
  Config, and the unchanged current-agent-default notice are visible before confirmation
  or cancellation (Refs #707).


- Cached reads inside one adaptive loop are now dropped when a tool call could have changed the tree: a known
  file writer invalidates by path containment (a cached read of `.` or `src` covers the files below it, and a
  failed or timed-out write still counts, because a write can fail after touching the file), any other tool has
  unknown reach and clears the cache, and only a pre-dispatch denial (`blocked`, `needs_user`) leaves it intact.
  Paths are read from the tool schemas' own keys (`path`, `file_path`, `filename`, `destination`, `target`).
  (Refs #783)

- `BlobStoreFS._resolve_path` now resolves digest strings via `_owned_payload_paths`, so
  `exists`, `open`, `stat`, `verify`, and `path_for` ignore unrelated shard files that
  merely share a digest prefix (such as `<digest>backup` or `<digest>-backup`) both
  before and after `delete`, while preserving legacy owned siblings, caller-owned
  `BlobRef` paths, shard-local lookup/deletion, and first-write metadata idempotency.
  (Refs #484)

- `prepare_transaction` and `send_transaction` now validate `eth.get_transaction_count(sender, "pending")`
  at the chain-read boundary (`_pending_nonce`) so boolean, floating-point, `null`, negative,
  or non-integer RPC nonce observations fail immediately with structured `RPC_UNAVAILABLE`
  (`{"operation": "chain_read"}`) before gas estimation, simulation, or transaction submission,
  while preserving valid zero and positive Web3 integer nonces, canonical decimal serialization,
  persisted preparation digests, and one-time send authorization. (Refs #663)

- The freshness classifier is skipped only for the explicit `tool <name>` request form. Verb phrasing — including
  `use the time tool to get now`, which previously took the shortcut — is classified again, because punctuation or a
  dotted token cannot distinguish a real invocation from prose such as `use file.read documentation to explain its
  latest behavior`. (Refs #784)

- Interrupted or timed-out turns now close unresolved canonical `tool.call.requested` events
  in that turn scope with bounded `tool.call.blocked` records (`TURN_TIMEOUT` or
  `TURN_INTERRUPTED`) while preserving the original failure, existing telemetry/research
  lifecycle cleanup, concurrent terminal winners, structural-only redaction, and late-worker
  cancellation checks so later runs on the session do not fail `validate_tool_transcript`;
  when transcript recovery itself hits a SQLite, PostgreSQL/SQLAlchemy, or session-storage
  error, it records bounded `error_type` and `closed` diagnostics without copying raw
  exception text or replacing an active turn failure. (Refs #797)

- `diff_session_branches` now hashes session-independent structural projections via
  `_stable_ref` (`summary_short`, `summary_long`, `base_ref`, `delta_refs` for `summary`
  and `state_ref`, `state_inline` for `working_state`) instead of `session_id`, version,
  or row timestamps, `carry_forward_branch_fields` preserves `base_ref`, `delta_refs`,
  child-local summary refresh semantics (`based_on_seq=0`), and `state_inline=None` while
  rejecting empty or non-sequence `fields` inputs with
  `SessionBranchCarryForwardDeniedError` before child creation, and both entrypoints
  raise `SessionBranchError` when a referenced session does not exist (Refs #826).

- The agent loop's stall rule now counts consecutive failures: a productive batch clears
  the no-progress counter, so two intermittent failures spread across a turn no longer end it
  while work is still getting done (Refs #679).

- Provider retries now respect a `Retry-After` hint (seconds or HTTP-date) on retryable
  errors. A route is retried only after its hinted delay, and only when the turn has a
  deadline with enough time left; otherwise the route's error is returned without
  waiting, so an eligible configured fallback can run. The rule covers the inner retries
  and the agent's entry retry loop, which no longer resends to a route before its hint.
  Missing, malformed, zero or past hints keep the existing backoff, and attempt limits are
  unchanged (Refs #717).

- `action_result_to_tool_message` now attaches bounded `truncation` metadata (`field_count`,
  capped per-field `kept`/`total` bounds across string, sequence, mapping and depth limits, plus
  canonical CAS `artifact_refs` or `file_module` `path` reference hints when present on the
  result) to serialized tool messages whenever compaction truncates `summary`, `outputs`,
  `error.message` or `error.details`. Untruncated ordinary, error, approval and file-path
  screenshot payloads remain unchanged; truncated error or approval payloads record the same
  bounded `truncation` facts while keeping `tool_status` and `tool_error` intact; browser
  screenshots keep their separate `ImageContentPart` vision attachment path; and any attached
  `artifact_refs` or `path` values are reference hints only rather than a guarantee of later
  retrieval. (Refs #790)

- `enforce_url_policy` and `CoreHttpFetchProvider` redirect resolution (`join_redirect_url`)
  now reject embedded whitespace or ASCII control characters, malformed bracketed IPv6 URLs,
  non-numeric or out-of-range TCP ports, and port `0` with `INVALID_URL` before SSRF DNS
  resolution or `urllib.request` connection setup, while preserving outer whitespace
  trimming, percent-encoded paths, empty trailing port colons, valid ports `1..65535`, and
  existing SSRF checks (Refs #821).

- `AgentOutputValidationError` now reports why a recovered JSON object failed: when a reply
  wraps a JSON object in prose and that object fails schema validation, the error carries that
  object's `ValidationError` (for example the missing field) instead of the raw text's
  `json_invalid` error. Non-JSON replies keep their parse error, and `raw_text` is unchanged
  (Refs #803).


## Current package line - 2026-11-17

- The Playwright browser provider now creates its artifact directories (downloads,
  screenshots, PDFs, traces) on the first `instance_start` instead of at construction,
  so unused browser artifact directory creation no longer blocks runtime startup;
  errors creating the required directories still surface on instance start, before
  the browser launches, with the existing paths and containment check unchanged.
  (Refs #769)

- A turn whose accepted answer was truncated or filtered now reports the provider's
  termination (`finish_reason: length`, `content_filter`, …) instead of an unconditional
  `stop`, and keeps `stop` when the answer was replaced (Refs #602).


- `openminion config diff <file>` shows what importing that file would change: per-leaf added, removed and changed values for the merge mode (or `--replace` for `config import --force`), with `--json` and exit code 1 when the config would differ, and no write in any case. The comparison is of the config the parser resolves (stored file plus environment overrides); credential values and URL passwords are redacted, so a secret-only change is reported without its value. (Refs #767)

- Bare `openminion replay`, with no subcommand, now exits 2 with a usage line naming
  `replay_command` instead of raising `AttributeError: 'Namespace' object has no attribute
  'task_db'` from the group handler; the group requires one of `checkpoints`, `replay`,
  `compare`, `rewind` or `branch`, and every existing subcommand invocation is unchanged.
  (Refs #752)

- `resolve_database_path` now treats a literal empty `storage.path` (`""`) like an
  omitted value (`<data_root>/state/openminion.db`) instead of resolving to the
  `data_root` directory and failing SQLite bootstrap, while keeping filenames
  containing whitespace, explicit relative/absolute/`Path` values, and data-root
  containment unchanged (Refs #766).

- Configuration compatibility guidance now identifies accepted but inert
  `self_improvement.max_applied_notes` and `self_improvement.min_token_overlap`
  settings, explains the effective six-note context limit, and recommends leaving
  both settings unset (Refs #779).

## Current package line - 2026-11-15

- MiniMax's OpenAI-compatible profile now targets MiniMax-M3.1-Flash and preserves
  `reasoning_content` across provider normalization, tool rounds, and recovered tool
  calls without changing reasoning behavior for other providers.

- OpenAI-compatible providers now honor the configured maximum output-token cap while
  preserving explicit per-request limits, so deployments can bound generated output
  without overriding a caller's narrower request.

- Brain finalization continues through the existing answer and quality-ratchet owners.
  The experimental terminal read-result shortcut was removed after its frozen live
  candidate failed the exact-output acceptance check.

- `_tool_result_from_payload` now normalizes Pydantic `BaseModel` values across direct
  results, nested collections, and `error.details` payloads with `model_dump(mode="json")`
  so `ToolExecutionBatch.to_metadata_payload()` and tool-result summaries emit JSON
  without altering tool-envelope fields or ordinary mapping-key serialization.

- The README's Python `Agent` snippet now declares `lookup_order` as
  `@tool(min_scope="READ_ONLY", idempotent=True)`, matching
  `examples/sdk/tool_agent.py`: the bare `@tool` was classified as a write with
  unknown reversibility, so under the default action policy the snippet ended at
  a confirmation prompt instead of the answer. The `tool()` docstring and
  `docs/runtime-surfaces.md` now describe how `min_scope`, `idempotent` and
  `dangerous` map to approval; `tags` and `capabilities` do not declare risk.
  Policy behavior is unchanged (Refs #745).

- `docs/turn-budgets.md` now documents automatic fact extraction: the supported
  top-level `brain.auto_fact_extraction` switch and its six defaults, model
  selection from the effective agent profile, the auxiliary structured call it
  adds when it runs, and the conditions that skip it. It also notes that an
  `auto_fact_extraction` key under `agents.<id>` currently has no effect.
  Behavior is unchanged (Refs #746).

## Current package line - 2026-11-13

- `examples/sdk/delegation.py --mode handoff --approval deny` now reports a denial only
  when the run actually ended at the handoff confirmation; an ordinary answer with no
  confirmation is printed unchanged, and the pause guidance is no longer shown after a
  denial. Pause, allow_once and the approval callback are unchanged (Refs #526).

- `build_delegate_tool` now dumps Pydantic `BaseModel` outputs from `Handoff` target
  agents with `model_dump(mode="json")` so delegated structured results serialize cleanly
  in `ToolExecutionBatch.to_metadata_payload()` while leaving non-model outputs and run
  metadata unchanged.

- `daemon start` now creates the `state/` and `logs/` parents under the storage
  private-directory contract instead of the process umask: the startup owner made them
  first at 0755, so the later storage helper preserved them and the daemon database and
  its WAL stayed reachable through a world-readable directory. A caller-owned directory
  keeps its own mode (Refs #618).

- The published wheel and sdist now carry the approval criteria resources: the four
  `modules/brain/runtime/approval/criteria/*.md` files were present in the release tree
  but omitted from both artifacts, so the exported `default_criteria_registry()` raised
  `FileNotFoundError` for `git_reset_hard.md` in an installed environment. They are now
  declared as package data (Refs #678).

- Cancelling an active turn while waiting on tool or sidecar approval now aborts
  execution instead of falling through the operator-denial path and racing gateway
  persistence as `completed`: stream and inline approval callbacks propagate
  turn cancellation immediately, pending canonical confirmations settle as denied
  without running the tool, and gateway outbound persistence checks cancellation
  before writing a successful terminal run state (Refs #527).

## Current package line - 2026-11-09

- Added session-scoped delegated-task inspection for Desktop, including safe job
  structure, observability identifiers, and a payload-redacted A2A timeline.
- Preserve explicit cancelled turns across the daemon and runtime manager so
  Desktop's stop-and-run-next flow advances the retained queue instead of
  entering failure repair, while deadline timeouts remain failed turns.
- Approval for a destructive invocation is bound to the exact once-grant payload and
  consumed exactly once: a second `check_command` for the same command requires a new
  confirmation, and the exhaustion assertion is back in the integration test so the
  binding cannot regress silently (Refs #642).

- `/model setup` now shows the provider list inside its own prompt instead of printing
  it to the console first: the overlay takes the screen before the prompt appears, so the
  numbered menu was never visible and the connection had to be chosen from memory. The
  menu is repeated when an entry is rejected (Refs #707).

- A provider factory no longer substitutes `echo` when the config names no usable
  default agent: a missing or unknown `default_agent` in a multi-agent catalog now
  raises the canonical `UnknownProfileError` from `build_provider` and
  `build_runtime_llm_handle` instead of silently building echo. A single-agent
  catalog, an explicitly selected default and an echo agent keep working, and an
  empty catalog still resolves to echo (Refs #650).

- Document that `modules/brain/runtime/approval` has no in-tree production caller:
  the policy confirmation flow remains the owner of destructive-action approval, and
  the approval helper's `enabled` flag defaults to false (Refs #678).
- A same-session context rebuild now treats the rendered `gateway_system_context` as
  pack identity: the runtime cache lookup key and `pack_version` include the stripped
  gateway context, so changing that input returns the newly rendered bytes instead of
  the previous pack's cached bytes (Refs #644).
- Slack Socket Mode keeps an import-time fault out of its install guidance: only a
  `ModuleNotFoundError` that names `slack_sdk` itself and leaves no resolvable spec
  raises `MissingSlackSocketDependency` with the extra name, while a fault raised
  inside an installed SDK - its own `__init__` or a dependency it imports - propagates
  as itself. HTTP mode and injected-client paths are untouched (Refs #651).
- A malformed plan `criterion_ids` value is now rejected instead of defaulted: an
  explicitly supplied `false`, `{}` or `null` reaches `TaskPlan` validation and emits
  `task_plan.invalid_trailer`, where the truthiness default silently turned it into an
  empty criteria list and the plan was accepted. The field stays an optional array — no
  null is accepted — and an absent key or `[]` still declares with no criteria
  (Refs #649).

- `subagent()` now populates `SubagentRunContext.tool_allowlist` from the child
  `Agent`'s resolved tool names (`tuple(child.tools)`) instead of raw `tools`
  items, so `@tool`-decorated callables work in `subagent(parent, tools=[...])`
  without raising `TypeError` when inbound metadata is projected (Refs #703).

- `write_decision_memory` and `_stage_tool_outcome_candidate` now read
  `runner._memory_write_allowed_for_turn` directly instead of defaulting a
  missing attribute to `True` via `getattr`, while preserving `BrainRunner`'s
  standalone constructor default and per-turn service policy evaluation
  (Refs #647).

- A malformed MCP `tools/call` arguments value is no longer treated as an omitted
  one: only an absent field defaults to an empty object, so a supplied `null`, `false`,
  `0`, `""` or `[]` now returns `-32602` without invoking the tool instead of running it
  as if nothing had been passed. Omitted and empty-object calls, and the separation
  between invalid requests and tool-level failures, are unchanged (Refs #658).



- A truncated tool result now tells the model that its output is partial: the tool
  message carries `truncated`, `returned_length` and `total_length` when the result was
  actually truncated, and carries nothing extra otherwise (Refs #675).



- The env-guard validator now fails on a rule whose path no longer exists, and the
  fourteen stale rules behind that check are removed so a re-created path cannot
  inherit an old allowance (Refs #668).



- New storage directories are created private (0700) before any database, sidecar or
  log is written, so the 0644 files SQLite creates are not readable by other users; an
  existing directory keeps its own mode (Refs #618).
- Report failures that reach the terminal renderer as one scriptable line instead of a
  traceback: exit 1 with an `INTERNAL_ERROR` envelope (`--json`) or a single stderr
  line, and the verbose verbosity source — the flag, `OPENMINION_VERBOSITY` or the saved
  preference — re-raises so the traceback stays available. `ConfigError`, `RuntimeError`
  and `KeyError` keep their existing exit-2 handling at every verbosity, startup before
  dispatch is unchanged, and programming errors such as `TypeError` keep their
  traceback. SIGINT/SIGTERM cancel the
  one-shot `run` command immediately (exit 130/143) instead of waiting for an in-flight
  provider thread. The handlers belong to the process entry points — the `openminion`
  console script and `python -m openminion` — so an imported `main()` never takes a
  host's signals or its cleanup, even for `run` (Refs #629).



- `daemon stop` now verifies the recorded PID before signalling it: the process must
  carry the exact `-m openminion.daemon serve` launch form with matching `--config`,
  `--pid-file`, `--host` and `--port`, and the PID file must still name it on a final
  reread, the process executable must still be a Python launcher, and missing,
  unreadable, duplicated or contradictory identity is refused without a signal
  (Refs #616).

- File tools reject non-string `path` values instead of stringifying them: an
  integer, list or object path is now `invalid_arguments`/`type_mismatch` rather
  than a `NOT_FOUND` lookup of `str(value)` (Refs #666).





- `daemon start` now reports a child that exited before answering separately from a
  live timeout: the observed exit code, the requested endpoint and the log path (or
  that no log file was written), instead of always blaming a health timeout
  (Refs #617).

- Scope synchronous A2A retries by the declared sender, destination, method,
  and session. Reusing a key with different arguments returns
  `IDEMPOTENCY_CONFLICT` (HTTP 409). Matching legacy call records also return
  a conflict because they lack the sender and argument binding. The handler
  is not dispatched in either case (Refs #670).

- Strengthen developer safeguards for brain and core changes: detect reverse
  dependency imports across supported static import forms and run policy,
  closure, replay and steering contracts in the fast regression suite.

- Pass current-turn steering to the closure judge in the order it was applied,
  preserving the rest of the user's request when the judge revises the final
  answer (Refs #661).

## Current package line - 2026-11-06

- Carry user corrections into the final answer and retries when the agent
  detects repeated tool calls (Refs #660).

- Document the handoff approval pause in `examples/sdk/delegation.py` and the
  SDK examples README. A handoff without an `approval_callback` returns the
  policy prompt (`respond_kind` `policy_confirmation_prompt`), not the target's
  answer; the example's `--approval` flag now shows the pause plus explicit
  allow/deny operator decisions, where denial keeps the target from running
  (Refs #526).

- Declare `lookup_order` in `examples/sdk/tool_agent.py` as a read-only,
  idempotent tool. Since 0.1.11 the bare `@tool` was classified as
  `write`/unknown reversibility, so the example stopped at a confirmation
  prompt under the default action policy (#464). Approval logic and the
  unknown-risk default are unchanged.

- Carry user corrections into the answer and any answer-only retry when the tool
  budget runs out. Apply corrections in order and preserve unchanged request
  requirements (Refs #659).

- Keep synchronous A2A call reservations exclusive even after they age past
  the recovery threshold. A repeated key returns `OUTCOME_UNKNOWN` when an old
  reservation has no receipt or the result could not be published. Reconcile
  the downstream effect before reissuing the call with a new key.

- Recover one identical transient safe read and one guarded file overwrite after
  a contradictory complete readback. Preserve duplicate suppression after a
  successful write with LF, CRLF or CR content, recheck permissions and budgets,
  and refuse stale replacement preconditions.

- Preserve runtime-tool schema definitions when adding task updates. Include
  tool schemas and structured messages in task request budget checks, bound
  explicit output limits by the remaining allowance, and debit each returned
  entry retry. Preserve unset output limits and plain text answers; require a
  valid task update before executing an uncommitted change. Reserve required
  task context and schemas before trimming optional entry context.

- Carry bounded, revisioned task conditions through clarification and execution
  (Refs #529). Entry can return user-grounded condition deltas alongside its
  existing action; unchanged conditions survive, corrections overwrite their
  keys, and explicit replacement detaches the previous local workflow. Preserve
  pending-question context for short answers, retain state across restarts, and
  stop execution on invalid updates or insufficient context capacity. Reuse the
  execution context owner and canonical tool replay without duplicate tool-event
  excerpts. Source tests do not establish live-model semantic accuracy or
  installed-package verification.

- Honour `runtime.agent_loop_tool_result_max_chars`: the setting was declared and
  range-checked but never read, so inline tool output was always framed at the
  hardcoded 8192-character threshold. The configured value now drives it, so the
  4000 default takes effect for existing configurations; raise the setting to 8192
  to keep the previous threshold (Refs #604).

- Reconcile research child budget consumption before allocating the next pass,
  and include their terminal tool results in the turn's tool/error statistics.
  Preserve isolated child state and settle consumption on partial, failed and
  cancelled execution; resumed findings do not charge completed work again.
  Whole-turn LLM response reporting continues to use the existing canonical
  event projection introduced by #596 (Refs #531, Refs #542).

- Document `file.read`'s numeric arguments (character offset, default and maximum
  length) and return `next_offset` plus a continuation hint when a read is
  truncated, so following a large file no longer means deriving the window by hand
  (Refs #605).

- Retain a completed research child's answer ahead of raw tool-output prefixes,
  with the existing source URLs and evidence references. Use a successful
  action summary when the completed message is empty and usable tool evidence
  exists. Keep partial-child evidence salvage and the 200/800-character prompt
  projections unchanged (Refs #543).

- Require a subcommand for `openminion status` and `openminion service`: a bare
  group now prints that group's usage and exits 2 instead of falling through to
  the no-handler interactive/onboarding route (Refs #591).

- Check Focus terminal layout against one screen-and-cursor snapshot so resize
  repaint fragments cannot invalidate an already accepted test frame. Preserve
  the compositor assertions and existing wait limits (Refs #610).

- Await async `@tool` handlers in the shared execution path: an `async def` tool
  registered successfully but was never awaited, so callers received a coroutine
  object instead of the handler's return value (Refs #612).

- Make identity `clear_cache` prefix matching case-sensitive, so it no longer deletes other agents' snippets through a case-insensitive `LIKE`. (Refs #485)

- Forward the query string on POST requests, so query-parameter POST routes resolve their parameters. (Refs #486)

- Accept `pattern` as an alias for `file.search`'s `query`, matching the argument
  name `file.find` uses, and say in the description that it is a content search
  rather than a glob (Refs #606).

- Expand cron day-of-week ranges before normalizing Sunday-as-7, so ranges that contain Sunday parse correctly. (Refs #488)

- Honour the root `--session` value for one-shot `run`: the subcommand declared
  its own `--session` with a default, which overwrote the root value so
  `openminion --session <id> run ...` silently ran in `cli-run` (Refs #593).

- `daemon stop` now names the resolved endpoint and the expected PID-file path when
  the endpoint answers but no PID file exists, states that nothing was signalled,
  and still exits 1 instead of a bare reachable-without-PID line (Refs #592).

- Describe `--dir` accurately: it selects the interactive workspace and the
  one-shot `run` tool root, and the root-option form must precede the command
  (Refs #594).

## Current package line - 2026-11-04

- Add a reviewed learning lifecycle that can retain successful substantive
  work, author a procedure, evaluate transfer separately, and admit or roll
  back an exact agent-scoped version. Application remains pending until an
  operator admits it, and the available source support does not establish a
  live learning-benefit claim.

- Add finite read-only recurring security assessments with visible consumed
  and remaining attempts, separate latest-attempt and last-successful evidence,
  and exact-task pause and resume controls. Source support is available, but
  the composed live lifecycle has not completed acceptance and does not provide
  unlimited monitoring, autonomous repair, or security certification.

- Account for LLM responses across a whole turn, including reflection, action,
  judgment, and continuation steps, in public stats and persisted usage facts.
  Preserve reported cache usage and missing-usage coverage, and prevent call-event
  replay from counting tokens twice (Refs #516). Child tool-result accounting and
  research budget settlement remain separate (#531, #542).

- Ratchet `skip`/`skipif`/`xfail` markers in the test suite against a per-file
  baseline, so silencing a case becomes a counted, reviewed change: adding a
  marker fails the build, and a literal conditional skip turned unconditional
  fails even when the total is unchanged. Only literal marker forms are
  classified; the count records which markers apply, not whether a case runs
  (see `CODE_QUALITY.md`).

- Log the identity-profile fallback at `DEBUG` instead of `WARNING`: a missing
  identity profile is the default state, so a stock install no longer warns on
  every single turn (Refs #572).

- Run one-shot `run` turns with the caller's working directory as the tool
  workspace root when `runtime.tool_workspace_root` is unset, so file tools see
  the files the user is working on; an explicit `--dir` overrides a configured
  root (Refs #575).

- Treat a `4xx` daemon response as the definitive answer instead of falling back
  to the in-process runtime, so a rejected or failed tool call is neither executed
  twice nor replaced by a locally produced error (Refs #574).

- Make `openminion run` acknowledge delivery of its returned one-shot reply, so a
  follow-up `run --session <id>` executes the new input instead of replaying the
  settled first turn; continuing that thread still requires `--resume` (Refs #556).

- Parse porcelain v2 rename/copy records without the rename score and old-path suffix, keeping the destination path (including spaces). (Refs #491)

- Reject unsupported arithmetic in `calculate_expression` — zero to a negative power and complex-valued results now use the structured `INVALID_ARGUMENT` path instead of raising raw exceptions. (Refs #490)

- Support positional-only parameters in `@tool` handlers, so a function with a positional-only argument no longer crashes during argument binding. (Refs #474)

- Record the memory-consolidation marker only when the review resolved every
  candidate with a terminal decision (keep/promote/discard) and nothing was
  deferred or failed to write. A cycle that deferred any candidate, or whose
  writes partly failed, leaves `last_consolidation_state_hash` untouched, so
  those still-`proposed` candidates stay eligible for the next consolidation
  cycle instead of being blocked as already consolidated. Such a cycle still
  reports the terminal writes it did make (`PARTIALLY_CONSOLIDATED`) rather than
  claiming nothing was consolidated (Refs #477).

- Normalize raw SQLite bm25 scores in the correct direction, so a stronger match scores higher instead of lower. (Refs #479)

- Keep runtime migration 14 portable to SQLite older than 3.33: the
  join-sequence backfill now uses a correlated subquery instead of
  `UPDATE ... FROM`, preserving the per-session `(joined_at, id)` numbering on
  SQLite and PostgreSQL (Refs #564).

- Write provider settings to one place: `config init` no longer emits a duplicate
  `system.providers` mirror, so editing the top-level `providers` block takes
  effect on the next load. Older system-only configs and deliberate mixed input
  keep their existing load precedence (Refs #566).

- Keep the Focus PTY test emulator cursor aligned with rows clipped during resize,
  preventing stale composer copies during split redraws. Runtime rendering and
  the existing layout assertions are unchanged (Refs #569).

## Current package line - 2026-11-01

- Recognize Ubuntu 26.04's system coreutils directory for allowlisted host
  commands. Commands such as `whoami` resolve through `/usr/bin` symlinks to
  `/usr/lib/cargo/bin/coreutils`; that specific directory is now trusted by
  default. Executable-name restrictions, resolved-target checks, host-execution
  enablement, approvals and explicit trusted-directory overrides still apply
  (Refs #557).

- Honor `since_ts`/`until_ts` in the in-memory audit store. `MemoryAuditStore`
  ignored the time-window filters when listing audit records; it now filters
  by `since_ts` and `until_ts` the same way the SQLite store does (Refs #489).

- Add interactive session naming: `/rename <name>` sets the active session's
  runtime name (its `name` metadata field), and `openminion --resume "<name>"`
  (alias `-c`) resumes the session with that name, scoped to the current agent
  and directory with most-recent duplicate ordering. This runtime name is
  distinct from the standalone `sessctl` session `title` field, which lives in
  a separate session store.

- Reject duplicate Handoff resolved names when an agent is built or a delegate
  family is compiled, so two handoffs resolving to the same name fail with an
  actionable message instead of a `profile_id values must be unique` error at
  registration time (Refs #476).

- Resolve reasoning-effort support by the execution route actually selected.
  The direct OpenAI/Anthropic/Groq/Cerebras/OpenRouter adapters never carry the
  effort in their request payloads, so they no longer claim `supported=true`
  for it; the llmctl bridge and the ollama adapter (which maps the effort to an
  explicit `think` flag) still do, and echo is never labeled as transmitted
  effort (Refs #481).

- Close the call-owned storage probe on every health service exit so the
  probe's storage handle is released on all exit paths (Refs #487).

- Make the filesystem blob store's repeated put of the same bytes idempotent:
  `put_bytes` and `put_file` reuse the existing representation and preserve its
  first-write metadata, and `gc` evicts every owned payload of an evicted
  digest together with its metadata sidecar so the digest is not left reachable
  through a sibling representation, accounts for eviction at the same digest
  unit it deletes at, and ignores unrelated files that merely share a digest's
  hash prefix (Refs #484).

- Add a cross-machine A2A HTTP transport with mandatory token auth. The new
  `HTTPTransport` client and stdlib `A2AHTTPServer`/`serve_a2a` server let two
  OpenMinion machines call each other's agents over HTTP, and `a2actl serve`
  (with `--host`/`--port`/`--token`, generating a secret when omitted) plus
  `a2actl call --url ... --token ...` expose it from the CLI. The server binds
  to `127.0.0.1` by default, requires a non-empty `Bearer` token on every
  endpoint, and serves a Google-A2A-style agent card at
  `/.well-known/agent.json`. This is an OpenMinion custom endpoint transport
  (its `/a2a/...` endpoints speak OpenMinion's own `Envelope` JSON), not a
  complete interoperable Google A2A protocol server; `a2actl serve` only
  registers the built-in `agent.echo`/`agent.worker` demo agents, which do not
  demonstrate cross-machine calls to configured application agents. Error
  code/message/details are preserved across the wire. See
  `docs/a2a-remote.md`.

- Keep native structured-output instructions limited to formatting so research
  synthesis can answer from supplied evidence. Preserve forced `submit_output`,
  schema validation, and caller-owned routing/judgment contracts (Refs #530).

- Give the first two decision turns the normal `2,200`-token context-pack
  target instead of the former `1,500`-token target. This leaves more room for
  the user's initial request, instructions and early clarification without
  changing later-turn scaling, completion budgets, provider output limits or
  saved agent profiles.

- Stage no `tool_outcome` memory candidate for an outcome classified as
  `policy_denied`. When the user denied a tool call, or the call was still
  waiting for the user's confirmation, the brain staged a `policy_denied`
  `tool_outcome` candidate in agent scope whose content and metadata held the
  call's arguments, also when the agent's memory policy allowed the write. No
  candidate is now staged for any `policy_denied` outcome: an ask-user command
  returned for a tool call, such as the user's denial, a pending confirmation
  or a policy denial, and a tool result with status `needs_user` or
  `blocked`, which includes a tool that ran and returned
  `requires_user_takeover`. Failure, timeout and allowlisted success
  candidates, the turn's `memory.write` answer and the policy and approval
  events are unchanged (Refs #524).

- Give each PostgreSQL module its own schema, and refuse a layout whose
  ownership is not proven before any table is written. Runtime storage and
  every module wrote into the one schema the configured URL selects, so they
  shared `alembic_version` and `om_meta`, and `CREATE TABLE IF NOT EXISTS`
  let one owner adopt another's `sessions`, `events`, `idempotency_keys`,
  `memory_records`, `migrations` or `agents`. Runtime storage keeps that
  schema; each module now uses `<base>__<module id>`, created inside its
  migration transaction (or, for a store without Alembic, in its own
  transaction before its first table), on a connection that keeps the URL's
  options and adds `-c search_path`. A module whose history is already in the
  base schema, such as a dedicated PostgreSQL memory database, stays there
  with no move or stamp. A table counts as an owner's only when that owner's
  ledger is recorded in the schema and the table exactly matches one listed
  for that ledger in `postgres_histories.json`, which was measured from every
  published release and this code. An existing `<base>__<module id>` is used
  only when it is empty or holds the module's proven history; one with tables
  but no ledger of the module, such as a first start stopped before
  `om_meta`, is refused. A shared or unknown layout, for example
  the A2A audit store on the runtime URL, or memory first and then runtime
  storage, is refused with a message that names its tables, for the owners
  that use them only. Upgrade: run `openminion storage migrate --backend
  postgres` before the module stores start, and connect the module stores
  directly or through a pooler that passes the `options` startup parameter.
  `docs/runtime-database-upgrades.md` gives the details and the operator's
  relocation steps (Refs #446).

- Document the upgrade for memory consolidation jobs from packages before
  0.1.15. Since 0.1.15 the daemon runs a job as memory consolidation only when
  its task record has the `memory_consolidation` kind that
  `task.consolidate_memory` stores. A job created by `task.consolidate_memory`
  of a package before 0.1.15, or any job with the reserved payload and no such
  record, fails its first run with the provenance message, without a turn or
  capture recovery, and is paused. `docs/runtime-database-upgrades.md` now
  describes how to inspect those jobs, cancel or pause each one before
  creating its replacement through `task.consolidate_memory`, and check that
  the old job is not enabled and the replacement is, for the same agent; that
  jobs created by 0.1.15 or later keep running next to the replacements and
  are not replaced on later upgrades; that the raw cron API rejects the
  reserved payload; and that pending capture intents are kept and recovered as
  before. New tests create the job through the tool's handler and run it
  through the daemon's scheduler, whose own task manager reads the stored kind
  (Refs #456).

- Let `Agent.run()` and `Agent.run_stream()` answer a waiting confirmation.
  A second `run()` after "Policy confirmation required." started a new thread,
  so the reply did not reach the tool call waiting on the first one. Both
  methods now accept an optional `thread_id` that sends the turn to that
  thread, and `AgentRunResult.thread_id` returns the turn's thread. Omitted or
  blank, it changes nothing (Refs #541).

- Order the `memory` and `self_awareness` context segments before
  `turn_input` so that recalled memories and the self model render ahead of
  the final user input (Refs #483).

- Honour `Field` defaults and `default_factory` declared inside `Annotated`
  (e.g. `x: Annotated[int, Field(default=5)]` or
  `x: Annotated[list[int], Field(default_factory=list)]`) when a `@tool`
  argument has no Python default, while still preserving `Field` defaults,
  `default_factory`, aliases and constraints declared as the argument's Python
  default (e.g. `x: int = Field(default=7, alias="external", ge=1)` or
  `x: list[int] = Field(default_factory=list)`) (Refs #475).

- Apply the recent-window mode budget bias (respond halving / act -120) only
  once. The recent-window trimmer read the already-biased budget and applied
  the mode adjustment a second time, halving the respond budget or subtracting
  120 tokens from the act budget again; it now reads the biased budget
  directly, so the adjustment lands exactly once (Refs #482).

## Current package line - 2026-10-29

- Ask the agent's `memory.write` authorization before a turn captures memory.
  A turn's auto fact extraction and its capture bundle write ran without a
  policy decision, so with an identity hard constraint such as `NEVER write
  memory records` an ordinary turn still wrote its candidate, receipt and
  `memory.capture.result`, while pending-capture recovery was refused for the
  same capture. The brain bridge now asks once per turn, with the check and
  internal actor that recovery uses and the turn's channel, session and root
  turn. When the write is not allowed, including when it needs approval, the
  turn makes no extraction request, writes nothing for its capture and asks no
  approval for it, and its reply is unchanged. Its intent stays pending with
  `CAPTURE_RECOVERY_UNAUTHORIZED`, and recovery commits it once the write is
  allowed. A diagnostic turn (`openminion agent-check` and the turn smoke
  check of `openminion doctor`), whose capture is disabled, no longer makes
  the extraction request whose result it never wrote (Refs #448).

- Close what a failed `APIRuntime` start built. When a start step raised,
  what the start had already built stayed open: the runtime storage (its
  SQLite connection, or the PostgreSQL connection pool and its pool-health
  emitter thread), the telemetry store, the module databases and the
  services. The caller got the original error, but those objects stayed open
  until a garbage collection freed them, and the PostgreSQL pool and emitter
  not even then. Each step of the start now closes what it built with the
  existing closes and re-raises the original error, also when one of those
  closes fails. Once the runtime object exists, a later failure closes it
  with `APIRuntime.close()`, which also stops a runtime manager that already
  started. A successful start hands the same objects to the runtime as
  before (Refs #447).
- Find the compress module's migrations in `openminion storage migrate`.
  Migration discovery looked for a module's storage package as
  `openminion.modules.<id>.storage`, but the compress package is
  `openminion.modules.context.compress.storage`, so `storage migrate --module
  compress` and compress's own `run_migrations` failed with `Alembic
  configuration missing` on SQLite and PostgreSQL and wrote nothing.
  Discovery's map of nested module packages now lists compress, as it lists
  `authoring` and `commerce`, and compress migrates to `0001_baseline` with
  its tables. The compress migration and discovery for other modules are
  unchanged (Refs #493).

- Skip a turn's decision record and tool outcome candidate when the agent's
  `memory.write` is not allowed. The brain wrote a `decision` record for every
  routed turn and staged a `tool_outcome` candidate for a refused tool call,
  with the call's arguments, without asking the memory policy, so with an
  identity hard constraint such as `NEVER write memory records` a refused
  `memory.write` call still left its content in the memory candidates. Both
  writes now use the turn's `memory.write` answer, which the brain bridge asks
  on every turn, including scheduled consolidation and diagnostic turns. When
  it is not `allow`, including when it needs approval, the decision record is
  skipped (`brain.decision_memory.skipped`, `memory_write_not_authorized`) and
  no candidate is staged. The working state keeps the decision metadata, and
  nothing asks for approval for these writes (Refs #496).
- Keep a room's selected active agent a participant when the selection runs
  at the same time as a leave of that agent on another connection.
  `set_active_agent` checked that the agent was an active participant and
  then wrote `active_agent_id` in a separate statement, outside the
  session-row lock that joins and leaves take, so a leave (`/kick`) could
  commit between the two and the selection (`/activate`) then stored an agent
  that had left. The selection now reads the agent's membership after taking
  that lock and writes the active agent in the same transaction. A leave
  during a selection waits for it to commit and then runs its fallback; a
  selection during a leave waits for it and is refused with the existing
  `Agent ... is not an active participant` error. The errors and the
  returned session are unchanged (Refs #495).
- Migrate the `controlplane` and `telemetry` modules on PostgreSQL. Their
  `0001_baseline` revisions applied SQLite's `INTEGER PRIMARY KEY
  AUTOINCREMENT` on every dialect, so `openminion storage migrate --backend
  postgres --module controlplane` and `--module telemetry` failed with a
  syntax error and wrote nothing. On PostgreSQL they now create the column
  types the modules' PostgreSQL stores already use: `SERIAL PRIMARY KEY` ids
  and a `DOUBLE PRECISION` telemetry timestamp. Tables the stores created
  before the migration are kept with their rows; an existing table whose id
  or timestamp has another type stops the upgrade with an error naming the
  column, and nothing is written. The controlplane store also opens a
  database the baseline created, where it failed with a duplicate
  `next_attempt_at` column, on SQLite too. The SQLite DDL and the revisions
  are unchanged (Refs #494).

## Current package line - 2026-10-28

- Start `APIRuntime` with PostgreSQL runtime storage (`storage.backend:
  postgres`). The start read the runtime record store's SQLite connection for
  every backend and failed with `runtime record_store does not expose sqlite
  connection`, so commands such as `openminion room create` exited with a
  startup error. `APIRuntime.storage_connection`, and the compatibility
  wrapper's `OpenMinionRuntime.storage`, are now the SQLite connection on
  SQLite, unchanged, and `None` for other backends; sessions and rooms go
  through `runtime.sessions` on either backend. A SQLite record store without
  a connection still fails the start with the same error. What is covered on
  PostgreSQL is listed in `docs/runtime-database-upgrades.md` (Refs #437).
- Report the migration error in `openminion storage migrate` entries. When a
  module's `MigrationReport` failed, its entry had status `error` but no
  message, and the text output printed only `FAIL <module>`. The entry now
  carries the report's `error`, and the text line prints it after the module
  id. The `applied` list is left out: it read a field that `MigrationReport`
  does not have, so it was always empty. Exit status is unchanged (Refs
  #446).
- Keep a room's active agent when a first agent join runs at the same time as
  another join, an explicit selection or a leave on another connection. The
  join read the room after its participant row had committed and, when the
  room had no active agent, wrote its agent as active in a separate
  statement. A second join could then replace the first activation, a join
  could overwrite a `set_active_agent` selection (`/activate`), and a join
  whose agent left meanwhile (`/kick`) stored that agent as active. The join
  now reads and writes the active agent in its participant transaction, under
  the session-row lock that joins and leaves already take, with the same
  empty or blank check. The first activation a join commits stays until a
  selection or a leave changes it, and a selection or leave made during a
  join waits for it to commit, then applies. The active agent is still not
  guaranteed to be the earliest join. Legacy owner records still activate no
  agent (Refs #393).

- Stop pending-capture recovery from calling the extraction model for an
  intent that the current memory store cannot commit. After the identity and
  authorization checks, recovery asks the memory owners whether the store can
  commit an atomic capture bundle (`supports_capture_bundles()`, the existing
  method check, now readable without a write). With a backend without
  `apply_capture_bundle`, such as `reference-sqlite`, each intent stays pending
  with its counts and `CAPTURE_RECOVERY_UNSUPPORTED` diagnostic, and no source
  message is read and no extraction request is made; before, every memory
  consolidation run extracted again for each pending intent up to its
  `batch_limit`. The same intents are recovered once the agent uses a store
  that can commit them. Under the audit wrapper, a store without the method,
  such as the in-memory store, is now reported the same way; before, recovery
  extracted and then raised `AttributeError`. A memory API without the new
  predicate keeps the previous order, and the bundle write and its errors are
  unchanged (Refs #449).

- Preserve scheduler-owned memory-consolidation context through runtime ingress
  and gateway prompts, reject raw cron creation of reserved consolidation
  payloads, and pause unverifiable legacy jobs with clear recreation guidance.
- Report the configured telemetry exporter posture consistently, including
  empty and error states, and connect invocation telemetry to current and recent
  token usage without exposing content by default.
- Harden MCP interoperability by refreshing tool definitions once after a
  protocol header mismatch, enforcing the 1 MiB SSE event boundary, and
  validating the official Python SDK 2.3.0 client/server paths.
- Close artifact lifecycle gaps by validating retention inputs, normalizing
  alias expiry, preserving historical cleanup, and carrying the existing
  retrieval controller through durable tool ingestion with per-item failure
  isolation.
- Complete task lifecycle controls across Focus, CLI, and API with canonical
  policy, run-now, scheduler status, bounded history, deterministic one-shot
  behavior, and trusted cron/watch metadata. Live MiniMax acceptance confirmed
  material-change watch delivery without runtime-owned semantic parsing.
- Add opt-in isolated source, image, AWS snapshot, and local web/API security
  assessments with bounded recurring evidence, SARIF export, exact finding
  comparisons, cancellation, expiry, revision limits, and canonical closure
  verdicts. Remote, cloud, and login assessment remain outside this release.

## Current package line - 2026-10-27

- Document what `openminion storage backup` covers in a SQLite runtime home.
  The command snapshots one file and refuses the module databases that carry
  their own `application_id` (artifact, authored tools, brain, identity,
  memory, policy, retrieve, skill and telemetry). The upgrade guide now lists
  the files of a default runtime home with the command's result for each,
  and backs up the refused ones with SQLite's backup API while every writer
  is stopped. For a rollback it checks each backup first, then moves each
  database aside together with its `-journal`, `-wal` and `-shm` before it
  puts the backups in place, so a companion left by a writer that did not
  finish is neither applied to a restored file nor deleted. It also states
  where the brain working state gets `turn_evidence` and
  `turn_evidence_trace_id`: the typed save adds them, while the turn-start
  reset rewrites the stored state with its existing keys, so the first row a
  runtime turn writes after the upgrade can lack both. The working state
  lives in the brain's session store, not in the runtime database
  (`docs/runtime-database-upgrades.md`, Refs #452, #419).

- Accept the canonical `time.now` tool's `utc` timestamp as exact-date
  evidence. Current-date answers that successfully called the time tool no
  longer fail the freshness verifier after receiving a grounded timestamp.
- Close what a runtime memory assembly build obtained when the build fails
  partway. The artifact store, and the memory store with its audit sink for
  the built-in backend, are closed once each through their current owner,
  and the build's own error reaches the caller even when a close fails. A
  PostgreSQL memory store disposes its engine instead of keeping a server
  connection. Successful builds hand both to the assembly as before
  (Refs #390).
- Pass validated Pydantic-model and dataclass arguments to `@tool` functions
  as instances instead of plain dicts. The decorator handler called
  `model_dump()` on the validated arguments, so a tool typed `span: Range`
  received a `dict` and failed with `AttributeError`. The handler now
  validates mappings with the tool's args model, accepting both declared
  aliases and canonical field names, and passes the validated field values;
  defaults and `Annotated` constraints apply and invalid mappings raise
  `ValidationError`. With Pydantic before 2.11, a nested model that declares
  aliases is accepted by alias only. This changes the decorator handler
  only: the shared built-in tool mapping contract is unchanged, so a normal
  SDK `Agent.run` call with an aliased argument, top-level or nested, is
  still rejected before the handler runs, as it is without this change. That
  runtime alias bug is tracked in #454 (Refs #435).
- Make `python -m openminion.modules.storage` exit with the status that
  storagectl's `main()` returns, as `python -m openminion.modules.storage.cli`
  already does. A command that prints `"ok": false` and returns 2, such as
  `pool-stats` without a PostgreSQL URL, now exits 2 instead of 0. The
  printed output is unchanged, and a command that raises still exits 1
  (Refs #450, #412).

## Current package line - 2026-10-26 update

- Raise the default tool budgets for longer real-world tasks to 160 calls per
  run, 80 calls per tool, 320 weighted tool-cost units, and 64 adaptive tool
  calls. Explicit saved limits and independent client timeouts remain
  unchanged (Refs #438).
- Check an entry step's text answer against the turn's typed freshness
  obligations before it ends the turn, as a judge's closing answer is
  checked. The respond route now finalizes the entry text with
  `final_close_message`: an answer whose evidence meets the obligations is
  kept unchanged, and one without the required live-data or exact-date
  evidence becomes the existing freshness-failure message, with the
  verifier's reasons in the freshness diagnostics. This covers a first entry
  step that answers in text and a continuation step after the judge or the
  closure freshness guard continues the turn. A continuation's evidence is
  the action result the turn's execution handed to it: the working state
  keeps it with the turn's trace id (`turn_evidence`,
  `turn_evidence_trace_id`), so a lookup that would satisfy a direct close
  also satisfies the continuation's text, and a result from another turn is
  not evidence. Every working state saved from this version on contains both
  fields, and a runtime from before it rejects such a state: upgrade every
  process that shares the runtime state together and roll back only with the
  matching pre-upgrade backup (`docs/runtime-database-upgrades.md`). A state
  saved before this version loads with neither field set. Clarify questions,
  other respond decisions and the tool/judge path are unchanged (Refs #419).
- Make `storagectl restore` leave the target equal to the snapshot. storagectl
  now dispatches `restore` before it builds its `StorageEngine`, as it already
  does for `pool-stats`, `dr-drill` and `a2a-archive-old`, so its SQLite record
  store no longer holds a connection open on the database file that the
  restore replaces. On native Windows the restore failed with
  `PermissionError`; on Linux a restore onto a new path reported `ok` but left
  a database without most of the snapshot's tables. The restore's validation,
  progress reporting, JSON output and errors are unchanged (Refs #412).
- Let memory consolidation cron runs recover pending terminal capture intents
  and then submit their scheduled turn. The cron executor passed the agent
  service's keyword-only capture candidate extractor to the recovery's
  positional callback, with the runtime session store as its session API, so
  every consolidation run with a pending intent failed with `TypeError` before
  its turn. A small adapter at the cron call site now calls the extractor by
  keyword with the brain session API that the agent's runner uses for turns.
  Recovery authorization, capture identity, the capture bundle write and the
  pending/unsupported accounting are unchanged (Refs #420).
- Let `memctl inspect` run without `--scope`, or with an empty one, as the
  command intends: it inspects with the default inspection identifiers and
  reports stats for every scope, instead of exiting with a traceback from the
  scope parser. A non-empty invalid scope is now reported as
  `Error: invalid scope: ...` on stderr with exit code 1, as `memctl search`
  and `memctl list` report one, before the memory service opens. JSON and
  human output report the same normalized scope (Refs #413).
- Let `memctl gc` purge soft-deleted records with a PostgreSQL memory store.
  memctl runs gc on the `AuditedMemoryStore` it builds, and
  `purge_soft_deleted` chose its SQL by the wrapper's type, so a PostgreSQL
  store took the SQLite branch and the command exited with
  `'PostgresMemoryStore' object has no attribute '_connect'` after the
  retention pass. The purge now runs on the store the wrapper holds, using
  the one-level wrapper resolution the retention helpers use since #392,
  which moves into the purge module. The purge SQL, auditing and errors are
  unchanged (Refs #401).

## Current package line - 2026-10-26

- Keep research incomplete when synthesis fails or returns a blank answer,
  even when sources were collected. Retain checkpoint evidence for resumption
  and project-owned incomplete status; record exception types without provider
  response bodies.
- Give tool calls that a provider returns without ids a full-UUID batch
  prefix (`call_<uuid>_<n>`) instead of a bare `call_<n>`. Tool transcript
  events are keyed by turn and call id, so two id-less response batches in the
  same turn (for example Ollama with the default `fallback` tool strategy
  after the closure gate sends the turn back through entry) both produced
  `call_1` and failed the turn with `session event idempotency conflict`.
  Provider-supplied ids and batch order are unchanged, and replaying an
  already-normalized call stays idempotent (#410).

- Let SDK turns complete with an external memory backend that does not
  implement atomic capture bundles, such as the bundled `reference-sqlite`
  adapter. The backend adapter now reports the missing optional
  `apply_capture_bundle` with the existing `CaptureRecoveryUnsupportedError`
  instead of raising `NotImplementedError` out of `Agent.run`, so the turn's
  capture intent stays pending with `CAPTURE_RECOVERY_UNSUPPORTED`, as it does
  for the local JSONL memory adapter. Backends that implement the method are
  called as before, and their errors still propagate (Refs #397).
- Select run events with a case-sensitive `run.` type prefix in
  `list_session_runs` and `list_session_run_events` on SQLite, as on
  PostgreSQL and as the thread lifecycle, the invocation terminal and every
  runtime writer already do. SQLite `LIKE` matched the prefix
  case-insensitively, so on SQLite an event stored with a `RUN.` or `Run.`
  type was counted in run listings, run event lists and the run status shown
  by the runs API, `openminion status` and owner diagnostics; it no longer
  is. No runtime writer emits such a type; it can come from the generic
  event append APIs or an import. The state is still read from the type
  suffix in any case (`run.COMPLETED` is completed), stored events are not
  changed, and the generic `list_events` and `count_events` prefix filters
  are unchanged (Refs #396).
- Close the memory store and audit database that a `memctl` command opens
  when the command ends, whether it succeeds or fails. The command's service
  now owns the store and audit sink it creates and closes them once, through
  the command's Click context; a service built by the factory outside a
  command is closed by its caller with `close()`. The audit database used to
  stay open until garbage collection, so an in-process caller on Windows
  (such as typer's `CliRunner`) could not rename or delete it (Refs #403).
- Keep a turn's freshness contract, obligations and diagnostics on an entry
  step that has no new user input and no valid typed `freshness` contract,
  such as the continuation step after the closure freshness guard turns a
  close into a continue. The step used to replace them with the classifier's
  default for empty input, which dropped the exact-date, live-data and
  sources obligations the guard was enforcing. A valid typed contract still
  replaces them, new user input is still classified, and a first step with
  neither keeps the default. The step emits `brain.freshness.entry_fallback`
  with reason `retained_turn_contract` (Refs #395).
- Report the deepest key history in `memctl inspect` (`history_summary` with
  `--json`, the `Deepest history` line otherwise) for the SQLite store that
  memctl wraps in its audited store; it was always missing there. A store
  without that summary, such as PostgreSQL, and a database without keyed
  history still report none (#402).
- Let PostgreSQL memory retention and purge remove records and candidates
  that carry evidence. The shared evidence decoder now keeps the list that
  PostgreSQL returns for the JSONB `evidence_json` column, instead of parsing
  its Python text form, so confidence decay, summary retention, scope
  capacity, stale insight eviction and the purge of soft-deleted records and
  promoted or rejected candidates no longer fail with `JSONDecodeError` on an
  item with evidence, and remove its artifact refs. SQLite JSON text, empty
  values and `None` decode as before (#400).
- Close the SQLite connections that twelve storage and API runtime tests open
  themselves, and the API runtime one of them builds, before the test removes
  its temporary directory or restores the database, so these tests pass on
  native Windows as they do on Linux. Test-only; no package behaviour changes
  (#408).
- Resolve postponed (`from __future__ import annotations`) and quoted
  annotations on `@openminion.tool` functions in their own module, keeping
  `Annotated` field descriptions and constraints. Only argument annotations
  exposed in the args schema are evaluated (return, `self`/`cls` and
  `*args`/`**kwargs` annotations are left alone), and decoration fails with a
  clear `TypeError` when an exposed argument annotation cannot be resolved.
- Keep room participants that join with the same timestamp in join order, with
  a per-session join sequence that runtime migration 14 adds on SQLite and
  Postgres. `list_participants`, and the agent selected when the active agent
  leaves, no longer depend on random participant row ids. A participant added
  again while active keeps its place and join time; one that leaves and
  rejoins takes a new place after every earlier join. Explicit active-agent
  selection is unchanged. On upgrade, existing participants keep the order
  they listed in before, so participants that already share a timestamp keep
  their row id order (#364).
- Upgrade note for runtime migration 14 (#364): as for migration 13, upgrade
  every process that shares a runtime database together, keep a pre-upgrade
  backup, and do not run a binary from before this change against the
  upgraded database. An older writer stores no join place: the first
  participant it adds to a session after the upgrade lists before other joins
  with the same timestamp, adding a second one to that session fails, and a
  participant it rejoins keeps its earlier place.
- Report an internal brain runtime failure (the state machine's `fatal_error`
  path, such as a tool returning a value that cannot be JSON-serialized) as
  `run_state="failed"` on `AgentRunResult` and in the persisted run, instead of
  `"completed"`. The existing structured `error_code`, `error_message` and
  `error_details` stay in the result metadata. Recoverable tool errors that the
  brain answers without a fatal transition still complete (Refs #384).
- Close the runtime memory assembly with the `external` memory backend
  provider: the memory service closes the external backend it owns once,
  through a new `BackendMemoryStoreAdapter.close()` that does nothing for a
  backend without `close()` or one it does not own, and the assembly then
  closes its artifact store. Before, the close raised `AttributeError` and left
  the artifact store open. With this provider the assembly also no longer
  creates the memory store and audit sink that only the built-in backend uses,
  so a PostgreSQL `memory.store` setting opens no engine and an unusable
  `memory.store` setting no longer fails the build (#388).
- Apply memory retention in the runtime session lifecycle with a PostgreSQL
  memory store. The lifecycle hands the retention helpers the runtime's
  `AuditedMemoryStore`, so confidence decay, summary compression and deletion,
  per-scope capacity and stale insight eviction took the SQLite path and failed
  with `'PostgresMemoryStore' object has no attribute '_connect'`: no retention
  was applied, every turn logged `memory.session_lifecycle failed`, and the
  first-turn summary compression failed silently. The helpers now run on the
  store behind the audit wrapper, as they already did with SQLite, and the
  lifecycle completes once per session (#392).
- Close the memory store, audit sink and artifact store that the bootstrap
  memory fallback creates. When `build_gateway_service` builds the agent memory
  itself, `GatewayService.close()` now closes it once, and the adapter that
  `build_agent_memory_service` returns gets a `close()` that closes the runtime
  memory assembly behind it once, keeping the scheduler boundary. Before, the
  assembly was dropped and nothing could close them. An `agent_memory` passed
  to the gateway service stays borrowed, and the SDK runtime's memory gateway
  still closes nothing itself (#389).
- Session metadata filters work on PostgreSQL.
  `list_sessions(metadata_filter=...)`, which ACP `session/list` and Focus
  directory sessions use, emitted SQLite's `json_extract` and failed there.
  Runtime migration 15 adds `session_metadata_strings`: one row for each
  top-level member of a session's stored metadata whose value is a string,
  written by the session store in the same transaction as every session
  insert, metadata update and delete, on SQLite and PostgreSQL. The migration
  backfills existing sessions in batches inside its transaction, reading each
  stored `metadata_json` with `json.loads`, so metadata PostgreSQL cannot parse
  (NaN, Infinity, an escaped NUL or a lone surrogate) is covered; stored
  metadata is not changed, and a session whose metadata is not JSON rolls the
  migration back and is named in the error. On PostgreSQL a filter selects a
  session whose stored metadata, as `SessionRecord.metadata` reads it, has a
  top-level member named exactly as the key whose value is a string equal to
  the filter value. Names and values are literal; numbers, booleans, null,
  objects and arrays never match; and at most `limit` sessions are read.
  `list_sessions` still sends a false filter value (`None`, `0`, `False`, an
  empty container) as `""`, so `{"surface": None}` matches an empty string as
  before; PostgreSQL raises `TypeError` for any other filter value that is not
  a string, where SQLite compares it as an SQL value. SQLite keeps its
  `json_extract` reader, so the backends still differ where it reads more
  than a literal top-level string: keys as JSON paths, objects and arrays by
  their minified text, version-dependent escaped keys and NaN documents, and
  the first of two members with one name. A `SessionStore` built directly on a
  `RecordStorePostgres` now uses the PostgreSQL reader: the SQL comes from the
  record store's type, with no SQLite default. See
  `docs/runtime-database-upgrades.md` (#369).
- Upgrade note for runtime migration 15 (#369): stop every process that writes
  the runtime database, keep a pre-upgrade backup, upgrade all of them
  together, and never run a binary from before this change against the
  migrated database. Rolling back requires restoring the matching pre-upgrade
  backup. An older writer does not maintain `session_metadata_strings`: a
  session it creates has no rows, so a PostgreSQL metadata filter misses it,
  and a session whose metadata it changes keeps the rows of its earlier
  metadata, so a filter can return it for a value it no longer has (a stale
  match) or miss it for its new value.
- Let a parsed memory config select the `remote` store backend.
  `resolve_memory_backend` now reads the `StoreConfig` fields that
  `load_config` fills (`remote_endpoint`, `remote_timeout_seconds`,
  `remote_max_retries`) from a `MemctlConfig` or its `store`, so `memctl` with
  a `store.backend: remote` config file no longer fails with
  `remote backend requires remote.endpoint`. The configured timeout and retries
  are kept, including `max_retries: 0`. A nested `remote` mapping in a
  dictionary config still takes precedence as a whole, with its defaults
  unchanged (#391).

## Current package line - 2026-10-24

- Preserve deterministic session-message and transcript-event ordering when
  timestamps tie, including stable compaction boundaries across storage
  upgrades.
- Reconstruct run status and lifecycle state beyond the first 2,000 events
  with bounded SQLite and PostgreSQL queries.
- Require declared risk metadata for temporary SDK and handoff tools, and
  prevent denied tools from starting delegated work.
- Fail fast when shared-runtime handoff tools are registered across threads,
  while releasing the registration lock after marker failures.
- Close runtime-owned memory stores and audit sinks exactly once without
  closing borrowed resources.
- Release SQLite connections immediately after migrations and OMX imports so
  Windows callers can rename or remove database files without waiting for
  garbage collection.
- Runtime migration 13 requires every process sharing a database to upgrade
  together. Stop all writers and retain a pre-upgrade backup; mixed-version
  writers and downgrade-in-place are not supported.

## Current package line - 2026-10-22

- Keep SDK follow-up turns on the active session, reject conflicting explicit
  agent selection, and scope identity and artifact stores to configured runtime
  roots.
- Preserve typed provider failures after tool execution and retain every Gemini
  system instruction when translating OpenAI-compatible requests.
- Require model-authored closure verdicts with rendered tool evidence so
  completion decisions remain inspectable and provider-owned.
- Ingest Markdown-first skills under their declared identity, expose pending
  versions, and resolve scheduled-task time zones on Windows.
- Add independent security-finding review and repair workflows with deterministic
  live harnesses and local closeout coverage.
- Order runtime session events by insertion sequence, validate malformed plan
  declarations, retire completed project checkpoints, and keep deleted cron
  history out of active task reconciliation.
- Close runtime-owned memory artifact stores exactly once while preserving
  borrowed-store ownership and scheduler shutdown behavior.

## Current package line - 2026-10-20

- Count canonical empty-scope memories in global introspection so global scope
  reports include every visible memory record.
- Add deterministic and live goal-only coding acceptance to the hosted E2E
  gate, including long-coding handoff and repair-progress coverage.

## Current package line - 2026-10-19

- Add complete scheduled-task operations, including update, run-now, pause,
  resume, delete, history, retry, incident controls, durable attempt fencing,
  daemon continuity, and execution telemetry.
- Support live MCP configuration reload, validated registry updates, rollback,
  lifecycle cleanup, and OAuth login without weakening the existing tool and
  approval contracts.
- Preserve learned-skill admission, save, reuse, denial, evidence, and
  PostgreSQL behavior across CLI, Focus, and durable runtime paths.
- Improve long-horizon memory retrieval, continuity, introspection, and
  ContextCtl fallback health while keeping memory facts and trust diagnostics
  truthful.
- Keep long-running project handoffs, provider failures, approval recovery,
  resumed work, and overlapping turns isolated to their owning session and
  project.
- Preserve canonical tool identity, call ID, status, and error code in recent
  tool activity and debug timelines.
- Stream tool-call lifecycle status through ACP without copying raw tool input
  or output into progress updates.
- Publish declared MCP output schemas and return successful runtime-tool results
  as both JSON text and validated `structuredContent`.
- Preserve canonical identity-verification results and complete rendering
  across terminal, Focus, and runtime inspection surfaces.
- Scope telemetry to the active session, keep token events ordered, and omit
  prompt and tool prose from default diagnostics.
- Tighten artifact reference ownership, deletion, and orphan cleanup while
  preserving lifecycle evidence across CLI and runtime adapters.
- Strengthen terminal confirmations and Focus PTY behavior for permission
  recovery, queued prompts, multiline paste, resize, and repeated approvals.
- Recover invalid project-entry controls, keep inactive-tool activation
  available during direct tool sequences, and accept provider-emitted JSON
  boolean strings without masking malformed tool requests.

## Current package line - 2026-10-15

- Preserve exact-action details in terminal and streamed approval previews,
  including transaction recipient, value, fees and preparation digest (#270).

- Honor explicit empty SDK tool lists while preserving default tools and explicit
  handoffs; delegated turns retain the narrower caller allowlist (#269).
- Deliver action-policy confirmations through SDK callbacks and submitted-turn
  approval events, retaining one-shot grants and cancellation checks (#270).
- Keep queued Focus prompts behind ordinary approval-denial tool results while
  preserving terminal denials for one-time actions.

- Keep MCP CLI configuration aligned with the SDK's project-scoped default,
  enable approval events for submitted SDK turns, and pin the public
  `TurnTimeoutError` introduction to 0.1.5.
- Report the resolved configuration path after MCP commands write changes.

## Current package line - 2026-10-14

- Expose decorated tools passed through `Agent(tools=...)` to the model while
  keeping temporary exposure profiles scoped to each run and collision-free.
- Preserve complete string and falsey tool results, and surface typed provider
  failures after retry exhaustion instead of reporting successful completion.
- Roll back partial tool-family registrations and revoke removed exposure
  profiles without disturbing pre-existing tools or permissions.
- Restore approval-replay tool history from the canonical session transcript
  so failed-command recovery keeps the original tool context.
- Propagate turn cancellation into worker calls and bound provider I/O by the
  remaining deadline; stop subsequent work and late assistant persistence (#258).
- Settle pending asynchronous work when a turn exits so cancelled or timed-out
  operations cannot leak into later runtime work.
- Preserve functional tool-decorator options and expose explicitly supplied
  handoff tools through the existing temporary profile lifecycle (#259, #257).
- Export the existing `TurnTimeoutError` and handle it in the SDK error example
  (#260). Invalid streamed approval decisions now raise `ValueError`; valid
  decisions remain `allow_once` and `deny` (#261).
- Reject MCP approval risk levels outside `low`, `medium`, and `high` (#262).

## Current package line - 2026-10-12

- Generalize approval-bound blockchain operations with atomic, session-safe
  preparations, durable lifecycle facts, and optional read-only child-agent
  delegation for research and resolution.
- Preserve exact agent and session delegation scope across CLI and Desktop
  requests while retaining unscoped CLI defaults.
- Fix child-workspace path handling, detect unavailable sandbox execution before
  approval, and preserve canonical terminal outcomes when later provider work
  fails.
- Classify bounded network diagnostics as read-only, turn command allowlist
  misses into exact approval requests, preserve denylist and install blocks,
  and stop cleanly after denial.
- Make file trash recoverable through Send2Trash; fail without deletion when
  recovery is unavailable, including the memory backend.
- Preserve original bytes on invalid UTF-8 writes and edits, and retain newline
  sequences outside edited spans.
- Return accurate large-file line ranges and search completeness, and honor
  search-root-relative globs. A range starting beyond EOF now fails explicitly.
- Preserve non-secret configuration settings during export while removing
  credential headers and nested channel secrets.
- Preflight patch hunks before mutation, handle grep patterns beginning with a
  dash and filenames containing colons, and enforce descendant read policies
  across code search, maps, indexes and symbol discovery.
- Request complete unsigned cross-platform runtime binaries after final PyPI
  releases and require public checksum readback while stable binary promotion
  remains protected by signing and qualification gates.

## Current package line - 2026-10-08

- Compose commerce order care through authored skills and the existing task and
  tool runtime while preserving exact approvals, persistence, migration history,
  replay safety, and uncertain-result recovery.
- Converge four permission postures across configuration, Focus, runtime policy,
  and status reporting, with automatic read-only approval and durable,
  revocable session grants.
- Generalize tool exposure and confirmation ownership without adding a parallel
  registry or weakening authorization for writes and external effects.
- Add discovery-only blockchain configuration plus researched-contract
  resolution and an approval-bound, durable transaction lifecycle with typed
  transport evidence and race-safe recovery.
- Harden browser, code, policy, confirmation replay, and Focus smoke paths found
  during provider-backed MiniMax validation.

## Current package line - 2026-10-07

- Type the existing submitted-turn stream and result lifecycle, including
  cancellation and approval resolution, without adding another SDK runtime.
- Expose existing timeout, approval, cancellation, result metadata, and usage
  facts through the public Agent facade and ship PEP 561 typing metadata.
- Fail clearly when decorated tools lack the canonical runtime registry or a
  runtime omits its canonical response body; preserve `0.1.x` support for one
  schema-valid JSON object wrapped in provider prose.
- Retain opt-in successful workflow observations in the existing Skill store
  and expose read-only authoring readiness without changing skill activation or
  model-owned selection.
- Preserve delegated artifact verification, complete structured tool evidence,
  durable blockchain preparations, exact approval identity, and reliable Focus
  prompt submission and completion behavior.
- Add a config-disabled commerce order lifecycle foundation with exact
  one-time approvals, durable submit-once recovery, tracking, cancellation,
  return and refund preparation, typed handoff, and deterministic evidence.
  Production commerce remains unavailable until a provider passes sandbox and
  release gates.

## Current package line - 2026-10-06

- Harden the public Agent SDK with decorated-tool support, isolated sessions,
  project and profile configuration, typed provider failures, deterministic
  cleanup, and reliable structured-output decoding.
- Unify web search and fetch provider defaults, fallback ordering, and runtime
  readiness reporting while preserving explicit provider requests.
- Keep scheduled-task creation and task inventory on the same canonical task
  manager so newly created schedules remain visible to CLI and Desktop users.

## 0.1 - 2026-10-05

- Establish the `0.1.x` compatibility contract for documented root Python
  exports, console scripts, and CLI command paths.
- Add credential-free web search fallbacks while keeping configured provider
  credentials out of model-visible request arguments.
- Improve evidence-backed itinerary research with explicit provider readiness,
  source preservation, same-session follow-ups, and truthful incomplete
  outcomes.
- Keep multiline paste in one Focus draft and make slash-command submission
  follow the same readiness and completion checks as ordinary prompts.
- Stabilize API shutdown ordering, optional runtime startup imports, and
  provider-free execution in isolated checkouts.
- Require clean wheel and source-distribution installation checks on Linux,
  macOS, and Windows before publication.

## Current package line - 2026-09-21

- Streamline provider onboarding and remote sandbox startup while preserving
  explicit provider configuration and SDK transport boundaries.
- Preserve collaborative task-plan continuity across Focus room restarts,
  checkpoints, transcript recovery, and resumed execution.
- Retain durable replay proof for learned-skill proposals, including exact
  evidence and inspection records across storage and delivery.
- Keep packaged Windows console handling active through lifecycle and PID-file
  cleanup so foreground daemon shutdown completes deterministically.

## Prior package line - 2026-09-21

- Complete graceful shutdown for the packaged Windows daemon through native
  console events, including deterministic PID-file cleanup.

## Prior package line - 2026-09-21

- Strengthen long-running coding projects with durable workspace-bound
  handoffs, plan and verifier continuity, and reliable recovery through Focus.
- Add collaborative Focus rooms with authorized task delegation, non-waking
  peer notes, typed handbacks, and restart-safe completion behavior.
- Preserve proof-bound learned skills and authored-tool drafts with deduplicated
  evidence, truthful trust diagnostics, and exact inspection records.
- Run remote sandbox work through the official Daytona SDK transport and
  support authored tools in those remote environments.
- Verify binary runtime publication independently and handle graceful OpenMinion
  daemon shutdown correctly on Windows.

## Prior package line - 2026-09-18

- Add approval-gated long-running coding projects from Focus with typed
  proposals before durable execution.
- Preserve success criteria through planning, checkpoints, verification,
  repair, delegated review, restart and reporting.
- Add project status, inspection, pause, resume and cancellation controls,
  with additive task API progress reporting.
- Activate explicitly requested tools before dispatch while keeping semantic
  tool selection model-owned, and preserve repeated write approval behavior.
- Refine Focus project and terminal presentation and strengthen independent
  Focus and model-neutral tool evidence gates.

## Prior package line - 2026-09-18

- Keep published runtime feed and immutable record JSON compatible with the
  single-version-owner guard, while continuing to reject duplicate live
  version literals in source, scripts and unrelated release files.
- Add regression coverage for the precise metadata path exception and retain
  protected publication, pinned-record hashes and merge-commit ancestry.

## Prior package line - 2026-09-17

- Raised shared execution defaults to 100 tool calls per run, 50 calls per
  tool, 200 weighted tool-cost units, 100 loop steps and a 300-second brain
  turn budget. JSON parsing and standalone policy now use the same defaults.
  Explicit saved limits remain unchanged; mode-specific and client timeouts
  still apply independently.

## Prior package line - 2026-09-13

- Improved ContextCtl memory continuity across session start, active work,
  prior-session artifacts, and selected-record attribution.
- Strengthened long-running project execution with durable plan, revision,
  recovery, verifier, and terminal-outcome lineage across resumed work.
- Added configurable per-turn usage reporting, recent token history,
  privacy-safe telemetry export, and trace diagnostics.
- Improved provider and model setup, contextual slash-command help, terminal
  status transitions, and bounded tool-result presentation.
- Added relative one-time schedules with aligned scheduler readiness and
  lifecycle behavior across interactive and background execution.
- Added typed delegated artifact review bound to immutable digests and
  verifier references.
- Hardened fresh-context handling, sidecar recovery, repository instruction
  boundaries, active-checkout execution, and telemetry shutdown.

## Prior package line - 2026-09-08

- Added explicit interactive session closure and aligned close, release, and
  resume lifecycle behavior across terminal, ACP, API, gateway, and cached
  agent-service paths.
- Improved memory and context evidence so active artifacts, final-use
  attribution, runtime traces, and resumed sessions retain the same authority.
- Enforced vault-scoped Obsidian graph navigation, preserved explicit graph
  source priority, and clarified copyable typed record identifiers.
- Hardened artifact access by rejecting inactive records, bounding rendered
  views, and keeping summary hashes out of artifact references.
- Improved local daemon setup while preserving the package ownership boundary
  between OpenMinion and separately distributed clients.
- Added manifest-backed critical regression gates and stabilized provider-free
  CLI, MCP, and standalone E2E proofs.

## Prior package line - 2026-09-07

- Added an Obsidian vault graph workflow that composes SophiaGraph document
  sources and PragmaGraph repository sources through typed, attributable graph
  query, neighborhood, refresh, and viewer operations.
- Added restart-safe remote session event inspection, task activity links, and
  typed approval resume while requiring authentication for non-loopback API
  binds.
- Added digest-pinned offline plugin installation with staged validation,
  collision checks, explicit config declarations, and exact rollback of failed
  installs.
- Completed scheduled-task lifecycle support across CLI, API, daemon, cron,
  durable coordination, health reporting, and resumed execution.
- Improved first-run continuity, provider setup, and Focus model connections
  while preserving configured model identity across setup and runtime.
- Restored context recall and final-use attribution without duplicating memory
  effects during replay, and aligned memory access across runtime services.
- Unified agent identity activation and storage paths so runtime, CLI, and
  service boundaries retain the same effective identity.
- Hardened artifact ingestion, aliases, retention, views, and lifecycle cleanup
  with durable ownership and safer context handoffs.
- Made SQLite snapshot backup names collision-safe, closed snapshot handles
  deterministically, and made daemon PID discovery and shutdown portable.
- Tightened tool, plugin, MCP, telemetry, path-policy, and provider-registration
  boundaries while preserving public runtime behavior.
- Preserved room agent identity through interactive startup and kept
  participant-attributed transcript styling consistent across streamed and
  stored room messages.

## Prior package line - 2026-09-05
- Added approval-bound repository delivery across Git remotes, pull request
  updates and merges, workflow dispatches, check inspection, and GitHub
  releases, including preflight validation and uncertain-effect reconciliation.
- Persisted project plans, repository lifecycle state, tool scopes, terminal
  outcomes, and scheduled check continuations across pauses and resumed work.
- Bound delegated review to artifact digests and durable child dispositions so
  corrected artifacts retain auditable review evidence.
- Added portable skill-bundle admission and authoring support plus a reviewed
  repository-delivery procedure with explicit stop rules.
- Consolidated interactive Focus onto the canonical terminal renderer, added
  root `--version` and repeatable `--add-dir`, and made workspace trust and
  transient grants explicit.
- Strengthened memory retention, final-use attribution, replay suppression,
  corrupt-shape rejection, and truthful recall paths.
- Hardened tool, plugin, extension, and MCP ownership boundaries while adding
  exact Python symbol ranges and clearer protocol and operator behavior.
- Added typed social-signal watches with bounded fetching, durable scheduled
  execution, and visible delivery outcomes.
- Added read-only security audit reports and completed bounded blockchain
  diagnostics and explicit approval flows while preserving the optional
  dependency boundary for bare package installs.
- Improved provider retry enforcement, pairing and session status, token and
  provider telemetry, CPU measurement, and bounded Focus history.

## Earlier package line - 2026-09-02

- Added durable human-agent Focus rooms with explicit participant roles,
  multi-agent routing, direct addressing, participant controls, attributed
  streaming, persisted transcripts, and interruption support.
- Added agent-scoped model connection catalogs and model selection commands
  while preserving configured defaults through setup and runtime handoffs.
- Reduced CLI startup and renderer weight through lazy presentation imports,
  optional Textual and figure dependencies, and packaged Textual styles.
- Hardened delegated and A2A execution with idempotent concurrent starts,
  cancellation safety, stale-work recovery, durable results, and isolated
  per-turn tool and scope state.
- Expanded correlated provider, HTTP, TUI, and request-response trace artifacts
  and strengthened long-running smoke and verification reliability.
- Restored formatter enforcement and aligned service typing and method-size
  quality ratchets with the formatted release candidate.

## Earlier package line - 2026-09-01

- Generalized authenticated active-turn status and streaming contracts with
  bounded history, redaction, terminal controls, and durable interruption
  evidence across API, daemon, Focus, and autonomy surfaces.
- Hardened deterministic deep-work execution with explicit evidence contracts,
  resumable checkpoints, read-only review composition, and reliable tool,
  verification, and complex-workflow closeout behavior.
- Strengthened memory capture and recall with atomic capture bundles, explicit
  retrieval eligibility, surfaced evidence, session continuity, and aligned
  SQLite and PostgreSQL persistence paths.
- Added scoped per-agent command grants, structured host inventory and
  execution contracts, and validated external skill bundles while preserving
  existing tool and skill ownership boundaries.
- Added a bounded blockchain inspection, preparation, and transaction lifecycle
  with explicit financial authorization, secret bridging, persistent
  confirmations, and local certification coverage.

## Earlier package line - 2026-08-29

- Preserved typed project-turn and provider failures across CLI, runtime, cron,
  checkpoint, and resume boundaries so verification cannot mask failed work.
- Carried failed verifier output into later project cycles and resumed processes
  so repair uses the durable failure evidence.
- Preserved active plan-step progress when a running plan is redeclared and
  aligned project-cycle claim windows with configured turn and verifier limits.
- Preserved provider, service, and model identity in canonical LLM lifecycle
  events, including native Ollama profiles.
- Strengthened provider-session and sustained-autonomy certification harnesses
  with effective identity, durable lineage, bounded redacted reports, and
  restart evidence without claiming unfinished long-duration certification.

## Earlier package line - 2026-08-27

- Hardened agent-loop recovery with durable failed-turn outcomes, bounded tool
  and finalization recovery, and clearer terminal evidence.
- Strengthened delegated and A2A execution with explicit child contracts,
  idempotent job ownership, normalized asynchronous lifecycle results, and
  accurate child budget accounting.
- Improved memory recall precision, weak-result abstention, capture assurance,
  context disclosure, usage attribution, and connection lifecycle handling.
- Added a shared public status-message catalog while preserving detailed
  technical output and responsive Focus delegation flows.
- Expanded resilience, autonomy, and package-quality certification across
  runtime continuity, control-plane polling, release gates, and regression
  coverage.

## Historical package line - 2026-07-12

- Added typed SophiaGraph namespace filters to existing `memctl` list/search
  commands and local memory-record HTTP routes.
- Preserved all eight namespace dimensions in the integrated SQLite store and
  retained permanent legacy scope compatibility.
- Documented the local-operator security boundary and deterministic namespace
  smoke coverage.

## 0.0.1 - 2026-06-23

### Initial public preview release

- Added package-local public docs and release-readiness references.
- Hardened first-run CLI behavior for `verify smoke` and default config output.
- Aligned package metadata, root exports, examples, and release-sensitive tests
  to the public package line `0.0.1`.
- Reconfirmed package-local release proof with targeted metadata/version tests,
  root import smoke, `ruff check .`, `make lint`, `python -m compileall
  examples`, and local wheel/sdist builds.

### Notes

- The project is still in public preview and under active development.
- This entry establishes the initial public `0.0.1` package line.
