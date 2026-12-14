# OpenMinion Runtime Surfaces

Status: active
Last updated: 2026-11-21

Purpose: give developers one package-local map of the public `openminion`
surfaces and when to use each one.

## Primary surfaces

### 1. Interactive CLI

Use:

1. `openminion`
2. `python -m openminion`

Best for:

1. interactive local operator use,
2. tool-using conversational work,
3. terminal-first workflows.

Notes:

1. the default invocation launches the sole interactive terminal renderer on a TTY,
2. piped input executes one request without mounting an interactive renderer,
3. legacy `focus`, `chat`, `tui`, and `dashboard` command names are retired and rejected,
4. startup creates a fresh session unless `--session <id>` is provided,
5. `openminion room` creates and manages local human-agent room sessions; use
   the returned room ID with `--session` to enter that room in the interactive
   CLI.

### 2. Python library API

Use:

1. `import openminion`
2. `from openminion import Agent, ProviderError, tool`
3. `from openminion.api import APIRuntime, Agent, RuntimeTurnHandle, TurnChunk, TurnResponse`

Best for:

1. embedding OpenMinion into Python applications,
2. direct runtime composition,
3. explicit turn execution from code,
4. typed tool/handoff integration.

`Agent` owns an isolated session by default. Pass `session_id` to the
constructor or to `run()` when an application already owns the continuity key.
Pass `config_path` for a project-owned config and `agent_id` to select a
configured profile. Agent calls return their result to Python without console
delivery, and `AgentRunResult.session_id` exposes the resolved continuity key.
`Agent` also supports `with Agent(...) as agent:` for deterministic cleanup.
`Agent` closes only the runtime it created: `close()` and the context manager
release an agent-owned `APIRuntime`, while a runtime passed in as `runtime=`
stays open because the caller that built it owns it. The library API does not
start or stop the CLI daemon. That daemon is a separate shared process managed
through `openminion daemon start`, `openminion daemon status` and
`openminion daemon stop`, and every client connected to it shares it. A home is
safe to remove only once no daemon serves it: if an application points
`OPENMINION_HOME` at a throwaway home, stop that daemon with
`openminion daemon stop` first, using the same config and home selection the
daemon was started with (`--config`, `--home-root`/`--data-root`, or
`OPENMINION_HOME`/`OPENMINION_DATA_ROOT`).
`session_id` scopes storage and lookup; it does not by itself resume a thread.
Without `thread_id` or `resume=True`, `Agent.run()` and `run_stream()` start a
new thread in that session. Pass `resume=True` to continue the session's latest
resolved thread (parity with CLI `run --resume`), or pass an earlier result's
`thread_id` to continue that thread. An explicit `thread_id` takes precedence
over `resume=True`. SDK releases that have no `resume` parameter on
`Agent.run()` continue a thread only through `thread_id` or the CLI `--resume`
flag.
`tools=None` keeps the configured default tool exposure; `tools=[]` disables
application and orchestration tools for the turn. Explicit `handoffs` add their
transfer tools to the list. Forced tool requests do not override an empty
allowlist. Internal structured-output schemas may still be used for runtime
reasoning; they cannot dispatch application tools.
Its `run_stream()` method is a synchronous turn with a progress callback. For
iterator streaming, cancellation, or explicit approval resolution, call
`APIRuntime.submit_turn()` and use the returned `RuntimeTurnHandle`.
`examples/sdk/submitted_stream.py` shows that lifecycle using public imports.
For an application boundary, identity mapping, stream semantics, restart
limits, and plugin guidance, see `docs/building-agentic-applications.md`.

`Agent.run()` and callback-progress `run_stream()` accept optional
`timeout_seconds`, `approval_callback`, and `cancel_event` controls already
owned by runtime ingress. Their results expose the canonical result ID,
metadata, and stats alongside the existing output and continuity fields.
Turn `stats` report observed LLM calls and provider-reported input, output, and
cache-read tokens across reflection, entry, action, and judgment, including
continuation steps in the same run. These totals also populate response
metadata and persisted outbound-message stats. Canonical call events support
the detailed token-usage view; replaying the same call event does not add usage
again. Action-loop subtotals are not added to those events.

Calls count logical client requests, not their transport retry attempts. A
structured-output correction that makes another request is another call.
Known usage survives rejected empty responses and response-policy failures.
Unreported usage, including usage from failed transport attempts, is unknown;
zero in a numeric summary is not proof of zero billing. The response metadata's
`llm_usage_coverage` records reported, missing, and invalid token dimensions.
When event facts are unavailable, legacy action totals and inference counts
remain a fallback, with counts labeled `unknown` rather than a guessed phase.
This reporting does not settle child execution budgets or aggregate child tool
results; those are separate from LLM usage observations.

Action-policy confirmations reach `approval_callback` before tool execution.
Returning true grants that invocation once; false or a callback failure prevents
execution. Without a callback, the interactive confirmation flow remains in
place. Submitted turns deliver the same request through approval stream events
and persist bounded `approval.requested` and `approval.resolved` session events
with a canonical `approval:<id>:<phase>` key. A durable-only resume after the
live handle is gone records the decision with `live=false`; it creates no grant,
runs no tool, and does not resume the turn. Readers keep accepting legacy
approval rows without the canonical key, and a pending read reports
`complete=false` when its bounded event scan does not reach the session
high-water mark.

Which `@tool` functions get a confirmation depends on how they are declared.
Under the default action policy:

- a bare `@tool` is a local write with unknown reversibility, so it is
  confirmed before it runs;
- `@tool(min_scope="READ_ONLY", idempotent=True)` is a read with no side
  effects and runs without confirmation, as in `examples/sdk/tool_agent.py`.
  Explicit denials, sensitive-target handling and operator policy still apply;
- `idempotent=True` alone still leaves a write, which is confirmed;
- `dangerous=True` is destructive and irreversible, and requires confirmation
  unless a matching grant or an explicit policy rule resolves it first;
- `tags` and `capabilities` do not declare risk.

The docstring of `openminion.tool` lists the full mapping.

In that flow the turn ends with `respond_kind` `policy_confirmation_prompt` in
its metadata, and the call waits on the turn's thread. A later `run()` without
a thread starts a new thread, so it does not answer the confirmation. To answer
it, pass the earlier result's `thread_id` to `run()` or `run_stream()`: the
runtime then resumes that thread. Omitted or blank, `thread_id` changes
nothing. A thread id from another session does not answer that session's
confirmation, and with `approval_callback` the callback still decides.

```python
first = agent.run("Remember that I write code in Iosevka 14.")
if first.metadata.get("respond_kind") == "policy_confirmation_prompt":
    # Answer the confirmation on the thread that is waiting for it.
    answer = agent.run("yes", thread_id=first.thread_id)
```

Stable exported root symbols are recorded in `API_COMPATIBILITY.md`.
Advanced turn lifecycle types are exported from `openminion.api` rather than
added to the root package.

### 3. API runtime / server surface

Use:

1. `openminion.api.APIRuntime`
2. `openminion.api.dispatch_request`

Best for:

1. local HTTP-serving integration,
2. request/response adaptation,
3. runtime composition that should stay outside the interactive CLI.

### 4. Companion operator CLIs

Use when you need narrower subsystem control:

1. `telemetryctl`
2. `opsctl`
3. `openminiond`
4. `openminion-tool`
5. `identityctl`
6. `openminion-controlplane`
7. `runtimectl`
8. `brainctl`
9. `memctl`
10. `sessctl`
11. `contextctl` / `ctxctl`
12. `agentregctl`
13. `artifactctl`
14. `openminion-controlplane-telegram`
15. `openminion-controlplane-slack`
16. `skill` / `skillctl`
17. `a2actl`
18. `rlmctl`
19. `retrievectl`
20. `policyctl`

Best for:

1. deterministic operator workflows,
2. subsystem inspection,
3. explicit local maintenance flows.

### 5. Visual graph inspection

Use:

1. `openminion graph status`
2. `openminion graph view --current`
3. `openminion graph view --brain third --provider <name>`
4. `/graph` inside the interactive CLI for copyable viewer commands

Best for:

1. checking whether the visual graph lens is ready before opening it,
2. opening the current second-brain memory graph in the shared GraphFakos viewer,
3. opening configured third-brain provider graphs when they expose a viewer
   envelope or a PragmaGraph snapshot,
4. inspecting nodes, relationships, provenance, citations, and provider status,
5. embedding a provider-neutral graph lens in a host app without importing
   OpenMinion internals.

Notes:

1. install `openminion[viewer]` to include GraphFakos and PragmaGraph snapshot
   support,
2. the visual surface is a lens over current graph state, not a memory backend
   or graph indexer,
3. `openminion graph status --json` reports GraphFakos availability, the
   second-brain memory database path, active third-brain providers, visual
   readiness, diagnostic codes, empty-memory guidance, and suggested next
   commands,
4. `openminion graph view --dry-run --json` builds the selected graph and
   returns counts, filters, facets, provider details, empty-state metadata, and
   a viewer-manifest summary without starting the local browser viewer,
5. `openminion graph view --html-out viewer.html` writes a static visual page
   for inspection or sharing,
6. `openminion graph view --current --agent <id>` and
   `openminion graph view --current --session <id>` narrow the second-brain
   view to one memory scope,
7. `openminion graph view --current --node-kind fact`, `--edge-kind`, `--tag`,
   `--source`, `--min-score`, and `--evidence-filter` expose GraphFakos viewer
   filters from the OpenMinion CLI,
8. served local viewers route workbench forms through GraphFakos'
   provider-neutral action handler, while the current Sophiagraph second-brain
   lens returns explicit unsupported/provider-owned statuses for durable writes,
9. served second-brain viewers can stream GraphFakos live `snapshot_reset`
   patches through the local `/api/live` event stream when Sophiagraph memory
   changes; static HTML and JSON probes refresh by rerunning the same viewer
   command,
10. see `docs/graph-viewer.md` and `examples/graph-viewer/` for a copyable
   third-brain provider envelope.

### 6. ACP and published MCP

Use `openminion acp` for a local Agent Client Protocol connection. ACP sends
assistant text plus tool-call lifecycle updates (`in_progress`, `completed`,
or `failed`). Tool arguments and tool output are not copied into those progress
updates; approvals continue through ACP's permission request.

When `runtime.mcp_publish` is enabled, `openminion mcp serve` publishes the
allowed runtime tools over MCP. Published tools declare input and output
schemas. Successful calls return the same JSON object as a text content block
and as `structuredContent`; output that does not match the declared schema is
returned as an MCP tool error.

`include_tools` and `exclude_tools` are `fnmatch` patterns over runtime tool
names. An omitted or empty `include_tools` places no include restriction, the
same as `["*"]`, so every eligible runtime tool is published; list patterns such
as `["time.*"]` to publish only selected tools. `exclude_tools` is applied after
`include_tools` and wins. Publication is off while `enabled` is false, whatever
the lists contain. Tools that require a policy-service confirmation are never
published, and published calls keep the runtime's normal tool policy.

### 7. Model inspection

`openminion models` is a read-only view over the configured agents and provider
settings. `models list` prints one row per configured provider/model pair.
Named model connections own a profile's route when present; the legacy provider
route is used only for profiles without named connections, matching the
agent/model connection catalog. `models list --local` narrows the view to local
providers. `models show <model>` accepts a profile id, `provider:model`, or a
unique model name, and `models compare <a> <b> --require tools,vision` marks row
differences and exits 1 when either model does not declare a required
capability. The JSON list uses
`{"schema": "openminion.models.v1", "models": [...]}`.

Curated facts are keyed by `provider:model` exactly. A model name alone is not
provenance, so a local Ollama deployment with a hosted model's spelling does not
inherit that hosted deployment's limits, costs or capabilities. Only reviewed
provider/model pairs have curated values; everything else is `n/a` in the table
and `null` in JSON. Unknown capability facts are not rendered as false and do
not satisfy `--require`. `auth_ref` records that a credential reference is
configured; it does not prove that a credential exists, is valid or is usable,
and the reference value is never printed. The command never calls a provider;
`--all`, `--check` and discovery are later slices.

The curated values are catalog facts, not effective deployment facts: they
describe the reviewed public provider/model offering, not the limits, prices or
capabilities of a particular configured endpoint, account, cached model or
Ollama build. Each curated entry records its public source URL and review date
in `modules/llm/setup_catalog.py`; the source owner updates it when a reviewed
provider publishes a change, and a deployment that differs from the curated
offering must not be inferred from these values. Freshness and endpoint
verification remain later work.

## Example surfaces

The package-owned `examples/` tree is part of the public teaching surface:

1. `examples/starter/provider.py`
2. `examples/starter/channel.py`
3. `examples/starter/hello.py`
4. `examples/starter/tool.py`
5. `examples/starter/hello.manifest.json`
6. `examples/starter/quickstart.py`
7. `examples/agents/hello/`
8. `examples/skills/hello/`
9. `examples/modules/sample/`

The root `openminion` and `openminion.api` imports used by these examples are
public package surfaces. Extension examples mirror the current scaffold output;
their narrower deep imports are maintained teaching contracts for the pre-1.0
line, not stability promises for the rest of their package trees.

## Not blanket public

Importable does not automatically mean stable public API.

Treat these trees as internal/package-owned unless a narrower doc says
otherwise:

1. `openminion.modules.*`
2. `openminion.services.*`
3. `openminion.tools.*`
4. `tests/`
5. `scripts/`

One example worth naming: `openminion.modules.brain.runtime.approval` exports
`gate_destructive_action` and `LLMActionApprovalVerifier`, but no in-tree production
caller constructs or calls them, and its `enabled` flag defaults to false. That
absence covers this repository only — external importers are not observable here,
which is why the exports are retained rather than removed.
Destructive-action approval is owned by the policy confirmation flow, which holds
the confirmation, grant and replay contracts. The approval package is available
code, not the gate that judges a destructive action today.
