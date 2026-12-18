# OpenMinion Engineering Patterns

Status: active
Last updated: 2026-12-04

Purpose: give public contributors one package-local summary of the engineering
patterns that shape `openminion` changes.

## Core rule

Prefer single-owner, explicitly named, typed surfaces over repeated literals,
ad hoc wrappers, or hidden cross-module coupling.

Before adding new code, use the minimum useful code ladder:

1. remove the need for the code if it is unnecessary,
2. reuse an existing OpenMinion owner when one exists,
3. prefer standard-library, platform, or existing dependency behavior when it
   keeps the path readable,
4. use a direct call or one small helper before adding a larger abstraction.

The ladder is not code golf. Preserve validation, security, policy,
audit/replay/telemetry, provider/tool contracts, and public behavior.

## The main owner split

Use this source-tree ladder when deciding where code belongs:

1. `api/` owns API runtime composition and request dispatch.
2. `base/` owns foundational contracts and shared primitives.
3. `cli/` owns command-line entrypoints and interactive UX.
4. `modules/` owns feature and subsystem packages.
5. `services/` owns cross-owner runtime orchestration.
6. `tools/` owns the tool runtime host and package-owned tool families.

## Shared-owner rules

1. Shared constants should live in their canonical owner rather than being
   repeated inline.
2. Operator-tunable values should live in config owners rather than being
   hardcoded at call sites.
3. Compatibility wrappers should stay thin and temporary.
4. Public roots should stay small and intentional; deep imports are not a
   blanket public promise.

## Runtime-boundary rules

1. Keep runtime behavior explicit and typed.
2. Prefer registries and documented seams over implicit discovery.
3. Avoid local semantic guesswork when the contract should stay structural or
   LLM-owned.
4. Keep feature owners in their subsystem rather than growing new root-level
   generic helpers.

## Cleanup and refactor rules

1. Preserve ownership clarity over blind line-count reduction.
2. Characterize behavior before collapsing non-trivial structure.
3. Prefer focused, reviewable refactors over broad mixed-purpose rewrites.
4. Keep temporary sweep artifacts in a temporary directory outside the tracked
   package tree.
5. Fix repeated symptoms at the shared owner instead of copying small
   workarounds across callers.

## Comments and review

Follow the [identifier and layout conventions](../CODE_QUALITY.md#4-keep-names-and-layout-honest)
for variables, parameters, functions, classes, and all other names. Use the
canonical owner's vocabulary and patterns; personal conventions and green CI
do not waive a verified mismatch.

Use names, types and direct structure to explain the code. Internal comments
and helper docstrings are optional; keep concise rationale for non-obvious
constraints instead of narrating operations or repeating an explanation across
source and tests. Preserve short module explainers and public contracts.
Apply the [comment review rule](../CODE_QUALITY.md#2-code-should-explain-itself)
to the final PR diff; automated checks do not replace this review.

## Use with

Read this doc together with:

1. [`code-quality-enforcement.md`](code-quality-enforcement.md)
2. [`getting-started.md`](getting-started.md)
3. [`source-tree-owner-map.md`](source-tree-owner-map.md)

These package-local docs are the public-facing contributor summaries and are
sufficient to understand the package contract.
