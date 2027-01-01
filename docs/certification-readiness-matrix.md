# OpenMinion Certification Readiness Matrix

Status: active
Last updated: 2027-01-01

Purpose: summarize the current proof posture for the public `openminion`
package surface.

## Matrix

| Capability area | Public surface | Current proof | Current posture |
| --- | --- | --- | --- |
| install metadata | package metadata, Python version, console scripts | `pyproject.toml`, `README.md`, targeted metadata/version tests, `python -m build --sdist --wheel` producing artifacts with the canonical `OPENMINION_VERSION` | alpha-ready |
| root Python API | `import openminion` plus documented root exports | `src/openminion/__init__.py`, API compatibility doc, root import smoke proving `__version__ == OPENMINION_VERSION` | alpha-ready |
| API runtime composition | `openminion.api.APIRuntime` and root `APIRuntime` export | `src/openminion/api/__init__.py`, API/runtime tests, package-local `ruff check .` and `make lint` | alpha-ready |
| agent wrapper surface | `openminion.Agent`, `AgentOutputValidationError`, `AgentRunResult`, `Handoff`, `subagent` | root exports, agent/handoff tests, targeted package regression suite | alpha-ready |
| CLI entrypoint | `openminion` console script and module run path | `pyproject.toml`, README quickstart, CLI smoke gate, package-local lint/validator flows | alpha-ready |
| operator companion CLIs | runtime, telemetry, operations, identity, context, task, artifact, retrieval, policy, skill, and channel entry points declared in `pyproject.toml` | package metadata, package-local lint, CLI documentation validation, and public-surface/layout validators | alpha-ready |
| examples | hello examples, quickstart, identity bundle, `sample` module | `examples/`, `tests/examples/test_examples.py`, sample CLI and skill-fixture tests, plus compile and lint checks | alpha-ready |
| package docs | README, docs entrypoint, compatibility/release/source-boundary refs | `README.md`, `docs/`, `API_COMPATIBILITY.md`, `RELEASING.md`, current canonical-version package proof | alpha-ready |
| long-horizon project worker | `docs/long-horizon-project-worker.md`, project-worker E2E runner, autonomy reports | deterministic contracts and compressed pilots pass; full 8-hour and 24-hour real-elapsed certification pilots remain pending | alpha substrate, not certification-ready |
| deep technical work | Focus, typed plans, exact tools, checkpoints, delegation, and verifier-backed project reports | deterministic mechanics pass; live model/provider readiness remains bounded to the exact campaign and evidence corpus tested | bounded supervised, claim-gated |
| memory/context usefulness | memory records, session/context surfaces, scorecard references | deterministic persistence, retrieval, attribution, and session-continuity proof exists; live provider-backed usefulness remains separately claim-gated | alpha substrate, claim-gated |
| `0.1` source/CLI milestone | documented Python and CLI compatibility contract plus release acceptance | the golden release candidate passed the bounded live MiniMax gate, independent TestPyPI wheel install, and all six hosted wheel/sdist OS lanes | source/CLI milestone accepted |
| `0.2` source/CLI candidate | compatibility, migration, scheduling and cancellation corrections in the changelog | exact candidate package checks, official TestPyPI installs, six hosted wheel/sdist OS lanes and bounded live confidence are required; previous release evidence is historical | release verification pending |

## Remaining preview caveats

These are still true even when the public package surface is documented:

1. deep internal imports are not blanket stable,
2. CLI flags and internal subcommand implementation details can still evolve in
   alpha as long as docs and public boundaries stay honest,
3. the repo contains broader runtime, validator, and integration surfaces than
   the narrow public package contract.
4. durable local records are not the same as certified long-running autonomy or
   provider-backed memory/context usefulness.
5. validation-only interim reports and compressed pilots are support evidence;
   they do not replace real elapsed certification pilots.
6. deterministic deep-work mechanics do not certify a model profile; the
   complete live corpus and its external verifier must pass before a bounded
   supervised readiness claim.

## Current package note

The package-local public release line is the value of
`openminion.base.version.OPENMINION_VERSION`.
As of 2026-10-05, deterministic proof covers:

1. targeted package metadata and version tests,
2. root import smoke,
3. package-local `ruff check .`,
4. package-local `make lint`,
5. fresh-demo quickstart and identity example smokes,
6. plugin discovery, tool execution, sample CLI, and skill ingest checks,
7. `python -m compileall examples`,
8. local wheel and sdist build generation, and
9. hosted source-install first-run checks on Linux, macOS and Windows.

The release workflow now requires the same built wheel and sdist to pass clean
install, public imports, bootstrap, readiness and session-resume smoke on all
three operating systems. Those six lanes become evidence only when the exact
RC/final Release run passes; workflow configuration alone is not a pass.
