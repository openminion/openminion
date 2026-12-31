# Long-Horizon Project Worker

Status: alpha

OpenMinion includes an early project-worker layer for longer objectives that
need checkpoints, operator controls, permission and budget state, validation
evidence, and final reports.

This is not a finished unattended-autonomy claim. It is a measurable substrate
for long-horizon work that is still being expanded through tests, pilots, and
capability-specific proof.

## What It Provides

1. Project-run projection over existing autonomy and task lifecycle records.
2. Objective, evidence, resume, operator-decision, capability, and metric refs.
3. Checkpoint, restart/resume, and duplicate-active-worker protection.
4. Structured cycle records with evidence and validation refs.
5. Operator controls through Focus and the autonomy CLI.
6. Permission grants and budget-policy state for longer runs.
7. Capability matrices that expose missing or deferred capabilities.
8. Project reports with metrics, outcome classification, proof refs, safety
   notes, and UX notes.
9. Local and optional live E2E harnesses for project-worker scenarios.

## Runtime budget configuration

Long work passes through several independently enforced limits. A minimal
profile inherits the shared defaults: 100 agent-loop steps, 160 brain tool
calls, 100,000 total LLM tokens, and 300 seconds per brain turn. Tool policy
also allows 160 calls per run, 80 calls per tool, and 320 weighted cost units.
Adaptive loops allow up to 64 tool calls per loop. The first limit reached
stops that turn or tool run.

Configure the shared limits with `runtime.agent_loop_max_steps`,
`runtime.brain_turn_timeout_seconds`, and
`security.tool_policy.max_calls_per_run`, `max_calls_per_tool`, and
`max_budget_cost_per_run`.

Set `runtime.session_context_token_budget` to control how much prior session
context is retained. It does not change the 100,000-token turn allowance.
Provider profiles may set a larger `runtime.chat_turn_timeout_seconds` when
their latency requires it.

These environment values override the brain defaults for a process:

- `OPENMINION_BRAIN_MAX_TICKS`
- `OPENMINION_BRAIN_MAX_TOOL_CALLS`
- `OPENMINION_BRAIN_MAX_A2A_CALLS`
- `OPENMINION_BRAIN_MAX_TOTAL_LLM_TOKENS`
- `OPENMINION_BRAIN_MAX_ELAPSED_MS`

Explicit values remain authoritative, including lower limits. Security policy,
provider retry, autonomous continuation, and project-worker budgets still
apply separately; raising one ceiling does not bypass the others.

## Starting work versus simulating a goal

Use `/project start --goal <text> --repository <path> --verify-command <command>`
to launch project work. Inspect the target repository and verification command
first. `/goal run <goal-id>` records an active run at zero turns. It does not
start a worker. The goal command rejects `--project`.

Both `--replay` and the scripted `--live` option simulate supplied outcomes.
Use a disposable session and goal: a simulation can replace an active run,
change goal state and persist ledger or proof records. Those records are
not evidence of actual project execution.

## Current Proof Shape

The current alpha proof uses deterministic compressed pilots, a validation-only
2-hour certification support check, and a live interactive CLI smoke proof:

1. a 30-minute local fixture,
2. a 2-hour coding/research fixture,
3. a 24-hour restart/resume fixture,
4. a 72-hour multi-day fixture,
5. a 2-hour interim certification manifest/report check that proves the
   certification path can validate and write a support report, but is not a
   certification pass,
6. a live provider-backed interactive tools scenario when credentials and quota are
   available.

The compressed pilots prove reporting, restart/resume, operator-control,
permission, failure-recovery, and verification-gate behavior without waiting
for real elapsed time.

The interim certification check is support evidence only. It does not replace
the real elapsed 8-hour research and 24-hour code-bearing certification pilots.

## Repeating a Git publication

For a project branch or tag push, a matching saved success returns the recorded
result without pushing again or spending another grant. A timeout after sending
can leave publication uncertain. Check the destination ref and, for a tag, its
peeled target. Only an exact readback can confirm an interrupted publication.
Preserve the checkpoint if evidence is missing or conflicts. Do not retry
with a different key or ref to bypass a stop.

## Repeating a GitHub action

For project PR creation, update and merge, workflow dispatch and release
creation, repeat the original action with the same inputs and key. OpenMinion
checks current policy and the saved receipt. A completed replay returns the
recorded result, not a fresh claim about GitHub. It does not spend another
grant or send the write again.

If a write may have reached GitHub, a repeat can reconcile an exact match.
An empty, ambiguous or incomplete lookup is not proof that the write failed.
Keep the checkpoint and inspect the repository and run history before taking
further action. Do the same for missing or conflicting receipts. Do not clear
history or change the open-PR key to bypass the check: a new key names a
different action. A known refusal still requires current authorization to retry.

## Overlapping cycles and interrupted writes

For workers sharing one local task database, one cycle owns a project at
a time. A competing wake cannot borrow that ownership. Pause lets the
current cycle finish and stops the next one. Cancellation blocks new
publications and verification commands; it cannot recall an action already
admitted. An in-flight result can still be recorded for its original pending
action without restarting the project.

For Git pushes, remote tag publication and the five GitHub writes above,
OpenMinion saves the pending action and spends its grant together before
entering the handler. A pending record does **not** prove the request was
sent. If the worker stops, check project status and the remote operation.
Status reads do not query the provider. Repeating the same action explicitly
can confirm an exact match; an inconclusive lookup leaves it pending without
another send or a refund. Only a known refusal can start a fresh authorized
attempt. A project denial also blocks recovery through the tool.

Stop old workers before upgrading. Do not share a database between old and
new workers. To roll back, pause work, let admitted calls settle and preserve
the database. Reconcile unresolved actions before restarting. An older
worker cannot enforce these ownership checks.

## Claim Boundary

The project-worker path is suitable for alpha testing and contributor
iteration. Do not treat it as a finished "give it any complex task and walk
away for days" product claim yet.

Before that claim is made, OpenMinion needs real elapsed 8-hour and 24-hour
certification pilots, a later multi-day pilot for multi-day claims, and
capability-specific proof for the user-facing surfaces involved in the
objective.

## Running Local Project-Worker Checks

In Focus, a plain coding request can produce a structured project proposal.
Approval shows its goal, success criteria, repository, verification commands,
permission profile, and limits. Only explicit approval queues the project;
ordinary chat replies do not approve it. The proposal retains the current
permission profile and must have a usable verifier before work starts.

Use `/project status [RUN_ID]` or `/project show RUN_ID` to inspect a project.
The report compares saved actions and receipts for branch and tag pushes,
pull request creation, updates and merges, workflow dispatches and releases.
Completed means the checkpoint supports a past success, not that the remote
is unchanged. Verify uncertain writes at the destination before taking action.
Reading status does not contact the remote, resume work or use an approval.

Use `/project pause RUN_ID`, then `/project redirect RUN_ID --direction TEXT`,
to change the next cycle's direction. Redirect requires a paused project and
is rejected while an active cycle claim remains; retry it after pause reaches
the checkpoint boundary. Use `/project resume RUN_ID` or
`/project cancel RUN_ID` to continue or stop it within its owning session and
agent. Pause takes effect at the next cycle boundary, not as an immediate
process kill. Resume keeps the run and checkpoint identity and reuses a valid
linked wake. Status without an ID is available only when the session has a
single project.

Task API responses include an additive `project_report` for project tasks,
using the same report owner as Focus. Existing task fields remain unchanged.
The provider-free composition test covers approval, verifier failure, linked
repair, independent child review and parent acceptance, and a fresh-process
restart. This does not establish live model quality or elapsed-hour reliability.

From the package root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python3.11 tests/e2e/runners/run_project_worker_e2e.py list
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python3.11 tests/e2e/runners/run_project_worker_e2e.py local
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python3.11 tests/e2e/runners/run_project_worker_e2e.py pilot
```

To regenerate compressed pilot artifacts:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python3.11 tests/e2e/runners/run_project_worker_e2e.py pilot-artifacts
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python3.11 tests/e2e/runners/run_project_worker_e2e.py soak-artifacts
```

Live interactive CLI scenarios require provider credentials and quota. Local tests should
remain useful even when live-provider proof is unavailable.
