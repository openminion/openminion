# OpenMinion Package Docs

Status: public preview

This directory is the package-local documentation root for standalone
`openminion`. The broader website at <https://www.openminion.com/docs/> is the
friendlier operator and contributor manual; this folder stays close to the
package source and release surface.

## Start Here

| If you want to... | Read |
| --- | --- |
| Install the package from source and run local checks | [`getting-started.md`](getting-started.md) |
| Understand supported CLI, Python, API, gateway, and runtime surfaces | [`runtime-surfaces.md`](runtime-surfaces.md) |
| Build a product-shaped application on the public SDK | [`building-agentic-applications.md`](building-agentic-applications.md) |
| Operate local diagnostics, status, evidence, and runtime tools | [`system-operations.md`](system-operations.md) |
| Run bounded local Semgrep and Trivy audits | [`security-scanning.md`](security-scanning.md) |
| Check and set up external tool dependencies | [`tool-dependency-readiness.md`](tool-dependency-readiness.md) |
| Validate a source checkout or release candidate | [`testing-and-validation.md`](testing-and-validation.md) |
| See which claims are safe to make publicly | [`standalone-claim-alignment.md`](standalone-claim-alignment.md) and [`certification-readiness-matrix.md`](certification-readiness-matrix.md) |
| Find where code belongs before contributing | [`source-tree-owner-map.md`](source-tree-owner-map.md) |

## Runtime And Operator Topics

- [`terminal-surfaces.md`](terminal-surfaces.md): canonical terminal product,
  retired dashboard areas, and resource-command boundaries.
- [`session-timeline.md`](session-timeline.md): the compact `sessions timeline`
  command and `/timeline` slash, their message, reported tool result, approval,
  and recorded outcome sources, and the entire `session` alias scope.
- [`runtime-database-upgrades.md`](runtime-database-upgrades.md): coordinated
  upgrades for runtime migrations that add derived data and for new brain
  working state fields, backup and rollback of every database in a SQLite
  runtime home, replacing memory consolidation jobs from earlier packages,
  and session metadata filter behavior on SQLite and PostgreSQL.
- [`memory-namespace-queries.md`](memory-namespace-queries.md): typed memory
  list/search filters across `memctl` and the local HTTP API.
- [`memory-review-workflow.md`](memory-review-workflow.md): digest-bound
  review-before-apply, SQLite rollback, and audit evidence for memory changes.
- [`graph-viewer.md`](graph-viewer.md): second-brain memory and third-brain
  provider graph inspection through GraphFakos.
- Live turn control: pause, resume and redirect queued or running turns through
  `openminion runs` and `GET/POST /v1/turns/{trace_id}`; live-only, at the
  adaptive loop's model boundary, with no terminal or restart-safe resume
  ([`runtime-surfaces.md`](runtime-surfaces.md)).
- [`turn-budgets.md`](turn-budgets.md): turn limits, context-pack targets,
  token cost, and the automatic fact-extraction call.
- [`retry-and-redispatch.md`](retry-and-redispatch.md): the three retry layers,
  the `retryable` versus `idempotent` split, and which tools may be redispatched.
- [`provider-capabilities.md`](provider-capabilities.md): explicit provider
  capability facts, request requirements, and deterministic pre-call routing.
- [`configuration-compatibility.md`](configuration-compatibility.md): settings
  that are accepted and preserved but no longer change behaviour, and where the
  effective limit is owned — starting with the two inert `self_improvement`
  note fields.
- [`security-scanning.md`](security-scanning.md): bounded local Semgrep and
  Trivy setup, exposure, evidence, and safety limits.
- [`tool-dependency-readiness.md`](tool-dependency-readiness.md): explicit
  readiness checks and operator-owned setup for external tool binaries.
- [`long-horizon-project-worker.md`](long-horizon-project-worker.md):
  checkpointed, operator-visible project-worker primitives and claim
  boundaries.
- [`skill-maintenance.md`](skill-maintenance.md): maintainer note for the
  current skill lifecycle, admission, and design boundaries.
- [`guides/verified-learning-and-responsibility.md`](guides/verified-learning-and-responsibility.md):
  reviewed procedures, independent transfer measurement, exact-version admission,
  and finite security-assessment responsibility.

## Contributor And Quality Topics

- [`engineering-patterns.md`](engineering-patterns.md): package-local owner
  boundaries and engineering conventions.
- [`code-quality-enforcement.md`](code-quality-enforcement.md): public quality
  gates and validation expectations.
- [`pre-authoring-code-simplicity-and-readability-guideline.md`](pre-authoring-code-simplicity-and-readability-guideline.md):
  how to keep new code readable before cleanup is needed.

- [`selected-images.md`](selected-images.md): explicit image selection and native/separate-reader configuration.

## Package Boundaries

`README.md`, `API_COMPATIBILITY.md`, `RELEASING.md`, and this docs directory are
public package guidance. `examples/` is the runnable teaching surface.

`tests/` and `scripts/` are proof, validation, and operator tooling. They are
important for contributors, but they are not the supported import API.

## Public Package Stance

The current public preview contract is a local-first agent runtime with:

1. the canonical interactive CLI and one-shot `run` path,
2. a Python API rooted at `openminion` and `openminion.api`,
3. package-owned tool registration/decorator support,
4. package-owned config and portability helpers,
5. explicit runtime entrypoints for agent turns, API runtime composition, and
   local operator workflows,
6. local human-agent rooms with explicit participants and routing,
7. checkpointed, operator-visible project-worker primitives with explicit
   proof and claim boundaries,
8. dependency readiness, security scanning, and telemetry inspection through
   bounded operator surfaces.
