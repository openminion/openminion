- **Problem & Goal:** Automated treasury and B2B payout workflows often process payment batches without checking HR rosters, purchase orders, payout destination hashes, or local deliverable files before generating clearance receipts.
- **Submission & Artifacts:** Adds `examples/clearpay_minion/README.md` documenting ClearPay Minion (`ramanarolla1-source/clearpay-minion`), a local-first receipt-generation example built on `openminion` `0.1.26` with a 2:09 demo walkthrough (`https://youtu.be/CnlbHSM8MEU`) and bounded contributor observations.

### Self-review evidence
- Reviewed head and base: `ramanarolla1-source:main` against `openminion:dev`.
- Changed files or groups, actual caller/owner, naming/pattern examples followed, and contracts preserved: Added `examples/clearpay_minion/README.md` only; no core SDK modules, CLI entrypoints, or runtime contracts modified.
- Simplicity findings resolved; rationale for any non-obvious retained layer or defense: Docs-only showcase entry linking to the standalone external repository (`ramanarolla1-source/clearpay-minion`) to keep the core repository diff minimal.
- Regression control and relevant unchanged neighbors; limitations or deferred work: Core Python unit/e2e test suites were not rerun locally because no `.py` files were added or modified in `openminion/openminion`.

### Validation
- `openminion doctor` -> passed environment and provider diagnostics on `openminion` `0.1.26` (Python on Windows `win32`).
- `python disbursement_gate.py examples/enterprise_batch --mode batch --offline --auto-approve` -> deterministic local replay completed (`PARTIAL_HOLD`, `$7,200.00` cleared, `$11,000.00` held), writing `CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md`.
- `python disbursement_gate.py examples/enterprise_batch --mode batch` -> contributor-reported live `openminion.Agent` run against Gemini OpenAI-compatible endpoint (`gemini-2.5-flash`) generated local receipt artifacts (`CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md`, committed in `ramanarolla1-source/clearpay-minion`).

### Contributor review
- [x] I completed the required self-review on the full final diff and each new delta, including comments/docstrings in source, tests and scripts.
- [x] I used the smallest clear change in the existing owner, justified new structure or defenses against actual callers/failures, and preserved affected behavior and boundary contracts.
- [x] Every changed name, including variables, parameters, functions, classes and tests, follows the established owner conventions; brain/core scope and design are explicitly accepted where applicable.
- [x] My controls exercise the affected path; I did not weaken assertions, add skips/xfails, retry failures or raise quality ceilings to obtain a green result.
- [x] I updated affected public guidance and release notes, kept unrelated cleanup out, and labelled historical evidence accurately.
- [x] For a broad cleanup claim, I linked the live inventory, per-file dispositions and remaining work; otherwise I explained why it does not apply.
