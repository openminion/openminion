# OpenMinion Code Quality and Hygiene

This is the public contributor version of the project's code-quality rules.
It applies to maintainers, external contributors and coding agents, to new
changes and to reviews of code already merged.

The short version:

1. keep ownership clear,
2. keep code explicit,
3. keep structure predictable,
4. keep comments minimal,
5. and prove the change with validation.

## 1. Prefer one truthful owner

Do not scatter shared behavior across random files.

Use the nearest clear owner:

1. tunables in `config.py`
2. shared fixed values in `constants.py`
3. shared path/root rules in path-owner helpers
4. shared cross-cutting helpers in their canonical owner module

Avoid:

1. duplicate helpers
2. repeated magic literals
3. ad hoc wrappers
4. "just for this file" copies of shared logic

For each new layer, fallback or retry, identify the caller or failure it serves.
Prefer the existing owner when it can satisfy that case directly. Keep validation
where external data enters and preserve permission, compatibility, replay and
cleanup guarantees. If a second check serves the same contract, show what
can change between the two checks. Apply this review to the final diff before
merging, including maintainer PRs.

### Minimum usable code

Trace the actual callers, supported inputs and failure paths before choosing
the implementation. First ask whether the code is needed, then check the
existing owner, standard library, platform and existing dependencies. Prefer
a direct call or one small helper when it meets the same contract. Add a new
layer only for a current requirement, not an imagined future consumer.

Reject unused modes and extension points, pass-through wrappers, duplicate
validation, silent defaults that hide invalid state, blanket exception handling
and retries that hide failures. A retry needs a defined transient failure,
a bound and an idempotency or recovery contract. An internal typed path should
rely on its owner's contract unless state can change between checks.

Necessary defenses remain required: validate untrusted input and preserve
permissions, data integrity, compatibility, persistence, replay, resource
cleanup and observable failures. Fewer lines are not an improvement if they
remove one of those guarantees or make the flow harder to understand.

### Required self-review before submission

Before opening a PR for review, and after each revision, complete a minimum
usable code sweep of the changed files. This is required for contributors,
maintainers and agents alike. A draft may expose an unresolved question; mark
it clearly instead of presenting the work as ready. Review quality is judged
by the problem solved, preserved contracts and evidence, not PR volume or LOC.

1. **Confirm the need and owner.** State the supported failure or requested
   behavior, trace the actual caller to its existing owner, and separate the
   intended change from behavior that must stay unchanged. Resolve changes to
   public contracts, defaults, permissions or model-owned decisions with the
   maintainer before implementing a different policy.
2. **Read every changed file in context.** Review the complete final diff and
   each new delta, including source, tests, scripts and documentation. Apply
   the minimum usable code rule above to every added abstraction, dependency,
   mode, fallback, retry and repeated check. Remove speculative structure and
   redundant commentary; retain necessary boundaries and rationale. Do not
   split a function or add a wrapper merely to evade a size ceiling.
   Check every changed identifier against the [owner's naming conventions](#4-keep-names-and-layout-honest),
   including variables, parameters and test fixtures, and cite the owner
   examples used when naming or structure is disputed.
3. **Prove the affected path.** For a behavior fix, exercise the actual caller
   and failure boundary, with a positive case, the reported failure and relevant
   unchanged neighbors. Show that the regression control detects the old
   defect, or explain why a direct before/after run is unavailable. Reuse
   existing fixtures and controls; do not build a test framework for one case.
   Include permissions, isolation, persistence/rollback, replay, cancellation
   and cleanup where affected, including callers outside the owner's folder.
4. **Check the deliverable.** Run the applicable gates below. Keep assertions
   and quality limits intact; retries, new skips/xfails and raised ceilings do
   not resolve failures. Check public commands and behavior claims against
   source. Put new release notes under Unreleased, preserve existing history,
   and use non-closing issue references when published acceptance is pending.
5. **Record a short, verifiable result.** In the PR, identify the reviewed head
   and base, changed files or coherent file groups, caller/contract evidence,
   and anything deliberately deferred. Explain why any non-obvious new layer
   or defense remains. List exact validation results and checks not run;
   distinguish local, hosted, installed-package and live-provider evidence.
   A small PR needs only a few concrete bullets, not another report framework.

A normal feature or fix reviews its changed files and affected callers; it
must not claim a repository-wide cleanup. Broad cleanup claims additionally
require the [live inventory and per-file ledger](#8-for-broad-cleanup-work-start-from-the-live-file-list).
After a rebase or revision, update the description and review the new delta;
label earlier runs with their original revisions rather than calling them
current validation. Request review only when remaining gaps are explicit.

Contributor self-review and peer endorsements are inputs to maintainer review,
not approval or proof that a finding is resolved. Reviewers independently check
the source and evidence. Neither checked boxes nor green CI waive a concrete
quality or behavior finding.

## 2. Code should explain itself

Write code so names, types, and structure do most of the explaining.

Rules:

1. every source file should start with a short factual top-of-file explainer
2. inside the file, commentary should be minimal
3. prefer no comment over obvious restatement
4. keep only short notes for real invariants, boundaries, policy, or compatibility

Avoid:

1. long narrative docstrings
2. section-banner comments
3. helper-history prose
4. comments that just paraphrase the code
5. the same explanation repeated in a function docstring, inline comment and test

Before submitting a PR, read every added or changed comment and docstring in
context. If removing it loses no information beyond the names, types and code,
remove it. Simplify unclear code before adding a walkthrough. Keep one concise
explanation beside the owner when a constraint is genuinely non-obvious.

Apply this review to tests and scripts too: keep the regression condition or surprising
oracle, but remove narration of setup, calls and assertions that already read
clearly. Preserve public API/tool descriptions consumed by users or models,
license notices, required directives, and useful safety or compatibility notes.
Those are contracts, not comment-count targets.

Reviewers should point to the exact redundant text and the code it repeats.
Passing lint or CI does not replace this readability review. For debt already
merged, check current `dev` and existing reports before opening one bounded
cleanup issue; keep unrelated cleanup out of a feature PR.

## 3. Keep runtime behavior structural, not speculative

Runtime code should enforce structure, policy, and safety. It should not guess meaning that belongs to model prompts or typed contracts.

Avoid:

1. keyword heuristics deciding intent
2. phrase matching as hidden routing logic
3. local semantic scoring when the owner should be explicit data or model output
4. free-form fallback interpretation that silently changes behavior

Prefer:

1. typed fields
2. explicit contracts
3. canonical registries
4. clear owner boundaries

## 4. Keep names and layout honest

Use the established project vocabulary and conventions for variables,
parameters, attributes, functions, methods, classes, types, constants, modules,
files, folders, fixtures, and tests. Personal preferences do not establish a
new convention. Read the canonical owner guidance and representative current
definitions and callers before choosing a name.

Match the owner's terminology, spelling, casing, singular/plural meaning,
units, and public/private treatment. Python uses `snake_case` for variables,
parameters, functions and methods, `PascalCase` for classes, and
`UPPER_SNAKE_CASE` for constants, subject to the actual framework or external
contract. Do not invent synonyms, abbreviations, prefixes, or suffixes for an
already named concept. Name genuinely new concepts precisely within the same
conventions. Canonical guidance takes precedence over incidental legacy code;
resolve conflicting owner examples before spreading the inconsistency.

Reviewers must identify the exact identifier, governing convention or owner
example, and correction. A verified mismatch blocks approval and merge, even
for a local variable. CI and peer endorsements do not waive naming, structure,
formatting, comment, or docstring requirements. Apply this bar equally to
contributors, maintainers, and agents; do not substitute a word blacklist or
subjective preference for owner evidence.

Before correcting an existing name, trace keyword arguments, imports,
registries, reflection, serialization, and persistence as applicable. Preserve
public and external names until a compatibility migration is explicitly
accepted. Naming cleanup must not silently change behavior.

Rules:

1. remove stale names instead of letting them linger
2. avoid legacy alias surfaces unless they are temporary and intentional
3. do not create generic junk-drawer files like `utils.py`
4. keep files in the package area that truthfully owns them

If a module only exists for compatibility, make that explicit and plan its removal.

## 5. Keep generated artifacts out of the source tree

Generated, test, and runtime artifacts should go under the canonical OpenMinion runtime roots, not random repo-root folders.

Do not introduce:

1. stray repo-root artifact directories
2. hidden local output conventions
3. one-off file roots that bypass the shared path owners

## 6. Keep changes focused

Make small, reviewable changes.

Good practice:

1. one clear purpose per PR
2. update tests near the change
3. avoid unrelated refactors in the same patch
4. record any discovered adjacent cleanup debt instead of sneaking in a broad rewrite

## 7. Validate before calling work done

Before closing work, run the project gates from `openminion/`:

```bash
.venv/bin/python3.11 -m ruff check .
make lint
```

If your change touches behavior, also run the smallest focused tests that actually prove the change.

The test suite has its own ceiling: `scripts/validate/test_skip_budget.py` counts
`skip`/`skipif`/`xfail` markers per file and fails when a file gains one or when a
baselined count drops without `--emit-baseline`. It reads markers written on a test
or class, in a module-level `pytestmark` list, and inside
`pytest.param(..., marks=...)`.

A marker counts as unconditional when it statically applies to every run: `skip`, a
bare `pytest.mark.<kind>`, a marker with no conditions at all (`skipif()`), and a
`skipif`/`xfail` where any condition is a truthy literal. `condition=` overrides
positional arguments; otherwise every positional condition is considered and one
applying is enough. Boolean and numeric literals count directly; a string condition
counts only when it parses to a single literal, because pytest evaluates condition
strings as expressions.

The budget records which markers apply, not whether a case executes. Names, calls,
operator forms and non-literal strings are never evaluated, so they stay conditional
in the count whatever they evaluate to. An applied `xfail` may still run the test
(`run=False` prevents execution once the condition applies), and an indirect form
(a shared decorator, a `marks=` list assembled at runtime) is invisible to a static
scan. A file that cannot be parsed is reported as a scan error instead of
being counted as marker-free. Each baseline row carries an authored reason; `--emit-baseline` lowers
existing rows only and refuses new ones, so adding a marker means writing down why it
exists and defending it in review.

Committed numeric debt baselines are ceilings, not quality scores. Their
normal checks are read-only. When an existing owner improves, use that
validator's explicit `--emit-baseline` command to record only the lower value;
normal update commands reject increases, mixed increases, and new debt owners.

Use `make ci-check` for the provider-free pull-request sequence. It runs
workflow syntax, formatting, lint, the fast critical-path tests, the full
provider-free suite, and the bounded provider-free E2E slice. Keep live
providers, external services, Postgres, package integrations, benchmarks, and
slow suites in their existing integration or release lanes.

Public validator catalog:

1. `docs/testing-and-validation.md`

## 8. For broad cleanup work, start from the live file list

If you are claiming a family-wide or repo-wide cleanup, do not work from memory or a hand-picked subset.

Start from the live tree:

From the package root:

```bash
rg --files src/openminion -g '*.py' | sort
```

Then:

1. freeze the file list you used
2. sweep against that exact list
3. rerun the same sweep after edits
4. keep temporary ledgers and scan outputs in a temporary directory outside
   the tracked package tree

For file-by-file cleanup claims, also:

1. keep a per-file ledger
2. use explicit dispositions:
   1. `trim`
   2. `keep`
   3. `defer-owned:<tracker>`
   4. `defer-later:<reason>`
3. keep the remaining-file count explicit until it reaches zero

Keep source, tests and scripts inventories separate when their proof differs.
For each file, record the exact revision, callers checked, finding or keep
rationale, disposition and validation. Work in bounded tranches and update
the ledger and remaining count after each one. Refresh the inventory and
affected validation if the code changes during review.

For source simplification, record before/after LOC; revert a claimed reduction
that is LOC-neutral or harder to read. Preserve test assertions, negative
controls and coverage intent; do not add skips, xfails, waits or retries to
make a failing check pass. Record unchanged failures as baseline evidence.
Preserve scripts' exit codes, machine-readable output and operator clarity.
Deferred work must name its owner or reason and remain visible; deferral is
not completed cleanup.

## 9. Reduce complexity truthfully

OpenMinion now treats complexity, readability, and LOC reduction as first-class
cleanup work, not as an ad hoc side effect of random refactors.

Preferred mechanisms:

1. per-file, per-class, and per-method precision review
2. helper centralization by domain owner
3. plugin-family runtime simplification where scaffolding repeats
4. regrowth rebaseline lanes for files that have grown materially
5. feasibility or decision lanes when the target has product-scope tradeoffs

Do not:

1. cut lines blindly,
2. move logic into harder-to-follow indirection just to shrink a file,
3. claim a giant parent cleanup wave is finished while it still quietly owns a
   large unresolved backlog.

If a large cleanup lane becomes too broad, the honest pattern is:

1. land the bounded trims that are safe now,
2. route the remaining backlog to explicit child or leaf owners,
3. close the parent only when its remaining-file count is zero.

## 10. When in doubt, choose clarity over cleverness

The project prefers:

1. explicit owners over convenience
2. small truthful surfaces over broad magical ones
3. maintainable structure over short-term shortcuts

If a change makes the code harder to place, reason about, validate, or delete later, it is probably the wrong shape.

## 11. Review evidence and merged code

Review the complete final diff and every new delta, including rebases and
maintainer changes. Record the exact head, checked callers and supported
failure paths, findings, disposition and validation in the PR review or linked
ledger. Ask for the smaller change in the existing owner when it satisfies the
same contract. Block approval and merge while a substantiated finding remains;
green CI is not a substitute for this review. Recheck the live target, head,
integration and required checks before merging.

Apply the same rules to merged code, but first verify that the candidate still
exists on current `dev`. Reuse existing findings and active owners, record
resolved or obsolete candidates, and open only bounded follow-up work backed
by current caller or failure evidence. Do not reopen obsolete PRs, repeat
closed audits, duplicate issues or take over an active contributor's branch.
An old PR review is not proof that today's surviving code was checked.
Include identifier and convention review in that current-source check. Correct
verified surviving deviations through a new bounded, validated PR; retain the
original commits and historical validation. Closed-unmerged code needs proof
that an equivalent implementation survives before assigning a correction.

### Brain and core behavior

Avoid unnecessary changes to brain decisions, prompts, orchestration, stopping
conditions, state transitions and their shared owners. Cleanup is not a reason
to change behavior. Trace affected callers and record which behavior must remain
unchanged; a necessary bug fix must name its intended difference. Prove that
difference and the neighboring unchanged behavior with focused positive and
negative controls, including permission, replay and cancellation paths where
affected. Block merge when the behavioral impact is unresolved. Structural
validators and green tests support this review; they do not replace it.

Brain/core fixes require explicitly accepted scope and design before approval
or merge. Follow the existing owner's architecture, control/data flow patterns,
names, formatting, and concise commentary. A bug report or successful test does
not authorize a redesign, a personal convention, or a change to model/runtime
decision ownership. Resolve every substantiated deviation before merging.
