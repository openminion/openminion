# OpenMinion Testing And Validation

Status: active
Last updated: 2026-10-18

Purpose: give package users and maintainers one package-local reference for the
basic validation commands that prove `openminion` installs and runs correctly.

## Install baseline

OpenMinion currently expects:

1. Python 3.11 or newer
2. a recent `pip` that supports PEP 660 editable installs

Recommended local setup from the package root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make dev-install
```

Use a separate `.venv` for each checkout that installs OpenMinion. A worktree
may reuse another environment for read-only validation with `PYTHONPATH=src`,
but must not install into that shared environment. The canonical
`make dev-install` target rejects a symlinked `.venv` and repairs an editable
binding that points at a different checkout.

Use `make run-local ARGS="..."` when execution must be anchored to the current
checkout. The target launches `python -m openminion` with the checkout's `src`
first, independent of editable-install metadata.

## First-user smoke flow

The smallest public CLI proof uses the offline `echo` provider and a temporary
config.

Important: global CLI flags such as `--config`, `--home-root`, and
`--data-root` belong before the subcommand.

From the package root:

```bash
tmpdir="$(mktemp -d)"
export OPENMINION_HOME="$tmpdir/home"
export OPENMINION_DATA_ROOT="$OPENMINION_HOME/.openminion"
mkdir -p "$OPENMINION_HOME"

python3.11 -m openminion --config "$tmpdir/config.json" config init --provider echo --force
python3.11 -m openminion --config "$tmpdir/config.json" verify smoke
python3.11 -m openminion --config "$tmpdir/config.json" doctor --json
python3.11 -m openminion --config "$tmpdir/config.json" agent --message "hello"
```

Expected outcomes:

1. `config init` writes a usable config
2. `verify smoke` reports `verify: OK`
3. `doctor --json` returns `"ok": true` in `summary`
4. `agent --message "hello"` returns a provider response without a traceback

## Package validation gates

Run from the package root:

```bash
.venv/bin/python3.11 -m ruff check .
make lint
```

Run the provider-free pull-request sequence with:

```bash
make ci-check
```

This composes `workflow-check`, `format-check`, `lint`, `test-critical`,
`test-ci`, and `test-e2e-ci`. The fast critical slice gives early coverage
across turn execution, session continuity, memory, tools, tasks, delegation,
scheduling, and the production policy adapter's confirmation/grant behavior.
It also runs architecture boundaries, closure-judge verdicts, confirmation
replay, steering at budget/repeated-tool closeout, and durable session replay.
Its package-owned inventory is
`tests/ci/critical-path.tsv`; add a fast representative test there only when a
new critical workflow needs early feedback. `test-ci` remains the authoritative
provider-free suite. It excludes live, external-service, Postgres,
package-integration, benchmark, E2E, and slow markers. `make test` and
`make check` remain broader local commands and are not interchangeable with
the pull-request selection.

The import-boundary check in `make lint` parses static Python imports, including
root, relative, aliased, lazy and type-only imports. It rejects reverse module
and service dependencies without treating examples in comments or strings as
imports. It does not analyze dynamic imports or prove behavioral equivalence.
Brain and core changes still require caller-level review and focused positive
and negative regression evidence under [Code Quality and Hygiene](../CODE_QUALITY.md#brain-and-core-behavior).

`make lint` also runs the test-suite skip ratchet
(`scripts/validate/test_skip_budget.py`), which keeps `skip`/`skipif`/`xfail` markers
countable per file, and records which markers statically apply. It is a static
count, not evidence that a case runs:
`CODE_QUALITY.md` section 7 lists the marker forms it understands, the reason each
baseline row must record, and the lower-only `--emit-baseline` workflow.

GitHub runs these deterministic workflows for pushes and pull requests on both
`dev` and `main`. Release publication remains limited to `main`, tags, and
explicit dispatch. A workflow appearing in GitHub does not by itself mean the
repository currently requires that check for merge.

## Published exec validation

To check a released wheel, manually run **Exec Validation OS Matrix** with its
`version` input set to the exact published version to verify. It installs
that version from PyPI and runs the existing exec test list on Linux, macOS and
Windows. The logs record the artifact URL and digest, installed version and import
location; source imports and test failures fail the job. This does not publish a
package. An empty version, a push or a PR keeps the normal source-test path.
Use a test revision compatible with the selected package and record both
revisions; a passing source job is not installed-package evidence.

## Focus regression confidence

The `focus-e2e` Actions job runs `make test-e2e-ci` independently of the package
suite. It includes provider-free terminal, approval, permission-policy, and
queue journeys alongside Focus runner/assertion/provider-report controls; an
earlier job failure does not suppress this evidence. A separate
`focus-pty-macos` job checks the existing slash-menu, top-down layout/resize,
and multiline-paste cases on macOS. These are PTY checks, not native
Terminal.app coverage. Required merge checks remain a repository setting,
verified separately from workflow presence.

The PTY harness uses a non-reflowing `pyte` screen. Shrinking its height clips
top rows; the harness moves the cursor with those rows and refreshes the visible
snapshot before notifying the child. Split erase/redraw controls cover both
shrink and subsequent expansion without relaxing the composer cursor assertion.

The independent `telemetry-collector-e2e` job runs
`make test-telemetry-collector-ci` against the digest-pinned OpenTelemetry
Collector. It proves the public live-export probe plus real OTLP traces, metrics,
and logs, then retains the Collector files as workflow artifacts. Docker is
required for this target; an unavailable daemon fails instead of skipping the
proof.

For an authorized real-provider baseline, the existing runner selects exactly
four cases: an exact final reply, active type-ahead in the inline composer,
a correlated current-time acquisition, and durable memory recall in a distinct
session.
From the package root with a configured MiniMax key in the environment:

```bash
export OPENMINION_CLI_FOCUS_E2E_CONFIG="$PWD/tests/e2e/fixtures/focus/minimax-baseline.json"
export OPENMINION_CLI_FOCUS_E2E_AGENT=minimax-m2-7
export OPENMINION_CLI_FOCUS_E2E_RUNNER_TIMEOUT_SECONDS=480
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py baseline-live
```

The fixture contains no key and applies explicit call/time limits. The four
cases use read-only permissions and no host execution or auto-approval.
The current public Focus surface has no time-only profile allowlist; the
baseline rejects successful unrelated tool calls and does not claim to change
runtime tool exposure. This smoke qualifies response, tool dispatch, and
cross-session memory only; coding, research, approval, recovery, and long work
need their existing suites.

The manual-only `Focus live validation` workflow runs only on the default branch
and uses the `focus-live-validation` environment's MiniMax secret. Its daily
schedule remains disabled until a manual acceptance and reviewed schedule
activation. Missing prerequisites, skipped or missing cases, unexpected passes,
incomplete reports and ambiguous failures cannot qualify the baseline. Reports
record source/config/corpus identity and counts; unknown usage is not zero.
Uploaded evidence contains the sanitized summary and safe JUnit outcomes,
excluding private provider traces and raw assertion/log content.
Dependency-installation or hard job termination can leave runner evidence
unavailable; record that workflow failure as inconclusive. The OpenAI-compatible
configuration has no output-token cap field, so its reported limit and unavailable
usage remain unknown rather than a promised spending cap.

Provider-session certification now emits v2 with an `inconclusive` classification
for insufficient cause evidence. Historical v1 reports remain readable; a failed
live task or timeout alone does not establish an introduced code regression.
Keep failed attempts and compare accepted/candidate revisions under matching
inputs before changing a baseline. Never automatically widen tolerances or
promote the latest successful run to an accepted baseline.

## Focused regression tests

The public first-user path is protected by targeted CLI regression tests under
`tests/`.

Example focused run:

```bash
.venv/bin/python3.11 -m pytest -q \
  tests/test_verify_command.py \
  tests/test_config_command.py \
  tests/test_public_first_run_cli.py
```

Graph viewer hardening is covered by:

```bash
.venv/bin/python3.11 -m pytest -q tests/context/knowledge/test_viewer.py
```

That slice checks second-brain memory rendering, third-brain provider-envelope
rendering, GraphFakos provider conformance, static HTML generation, and an
optional Chromium render smoke when Playwright browser binaries are available.

### Offline runtime-turn evidence

A runtime turn can be exercised end to end without a live provider by
pointing the runtime at a scripted OpenAI-compatible server on loopback and
driving a real `Agent.run` turn with a registered tool forced. That fixture
is test evidence only: it is not a live-provider check and it does not prove
anything about an installed package beyond the checkout under test.

Assert effects, not transport. A completed run state only says the turn
finished; it is not proof the requested action happened or that the answer
is right. The turn-level contracts worth pinning are:

- a denied or still-pending tool call has no persisted tool effect:
  the handler never runs, no record or `tool_outcome` candidate is
  staged for it, and a pending call leaves exactly one confirmation
  prompt (session and approval facts may still persist);
- an approved call runs exactly once and its persisted record exists;
- the final answer follows the closure judge: a `purpose: judge` request
  reached the provider, the runtime recorded the judge call in the turn's
  `llm_call_counts_by_purpose`, and the returned text is the judged answer.

Approvals in such tests are explicit test callbacks that approve or deny;
nothing auto-approves. The runtime test family owns this evidence:
`tests/runtime/test_turn_capture_authorization.py` holds the scripted
provider fixture, `tests/runtime/test_turn_denied_call_outcome.py` covers
the denied, pending, and executed-call outcomes, and
`tests/runtime/test_turn_approved_call_closure_judge.py` observes the
closure judge on an approved turn.

## Broader runtime checks

For package-release or integration-owner validation, use:

1. `RELEASING.md` for the compact release checklist
2. `tests/e2e/runners/` for committed end-to-end runners
3. the maintainer workflow docs for broader integration and tracking flows

## Interactive CLI PTY smoke

The interactive CLI has a reusable PTY-based E2E harness under
`tests/e2e/cli/focus/`. It is intended for maintainer and contributor
validation of the interactive surface a person actually uses: launch, prompt
readiness, slash commands, live turns, tool turns, and opt-in complex workflows.

Run the deterministic local slice from the package root:

```bash
PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py local
```

Run the first-run onboarding PTY slice without a provider request:

```bash
PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py onboarding
```

The onboarding slice uses temporary config/data roots and covers the bare
command, existing-config import, hosted and local choices, safe cancellation,
owner-only persistence, and handoff into Focus.

Run the live setup-to-first-task proof only with explicit quota authorization:

```bash
OPENMINION_LIVE_CLI_FOCUS_E2E=1 \
MINIMAX_API_KEY=... \
PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py onboarding-live
```

This live suite verifies the bounded provider check, enters Focus, and completes
one model-backed first task through the MiniMax preset. It must not be
used without explicit authorization for the provider credential and quota.

Before release, run the deterministic Tier A coding-harness journey gate:

```bash
PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py tier-a
```

This gate covers approval, session grants, keyboard-interrupt handling, and an
isolated code edit/diff/validation/rollback journey. Run `codex-first-local`
when the claim also needs a real PTY queue and approval journey. Live MiniMax
smoke remains separate evidence for provider behavior and must not replace
these deterministic gates.

Run live MiniMax interactive CLI smoke when a compatible config and credentials are
available:

```bash
OPENMINION_CLI_FOCUS_E2E_CONFIG=/path/to/config.json \
OPENMINION_CLI_FOCUS_E2E_AGENT=minimax-m2-7 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py live
```

Run only the separately gated deep/complex research scenarios:

```bash
OPENMINION_CLI_FOCUS_E2E_CONFIG=/path/to/config.json \
OPENMINION_CLI_FOCUS_E2E_AGENT=minimax-m2-7 \
OPENMINION_LIVE_CLI_FOCUS_COMPLEX_E2E=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py research
```

Run only the separately gated deep/complex/long coding scenarios:

```bash
OPENMINION_CLI_FOCUS_E2E_CONFIG=/path/to/config.json \
OPENMINION_CLI_FOCUS_E2E_AGENT=minimax-m2-7 \
OPENMINION_LIVE_CLI_FOCUS_COMPLEX_E2E=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py coding
```

Run the full complex/deep matrix:

```bash
OPENMINION_CLI_FOCUS_E2E_CONFIG=/path/to/config.json \
OPENMINION_CLI_FOCUS_E2E_AGENT=minimax-m2-7 \
OPENMINION_LIVE_CLI_FOCUS_COMPLEX_E2E=1 \
.venv/bin/python3.11 tests/e2e/runners/run_cli_focus_e2e.py complex
```

The complex slice is intentionally not part of routine local validation. It can
consume provider quota and exercises longer tasks such as deep-research,
complex research synthesis, long-running research, deep coding, complex coding,
and long scratch-directory coding flows.
