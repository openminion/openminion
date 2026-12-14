# ClearPay Minion — Pre-Settlement Verification & Compliance Gate

- **Public Source Repository:** https://github.com/ramanarolla1-source/clearpay-minion
- **Demo Video (2:09):** https://youtu.be/CnlbHSM8MEU
- **SDK Version Tested:** `openminion` `0.1.26` (Python on Windows `win32`)

---

### 1. OpenMinion SDK Workflow Explanation
ClearPay Minion enforces pre-settlement compliance rules across employee payroll runs, B2B vendor invoices, and autonomous `x402` disbursements before funds are released:
1. **Deterministic Evidence Collection (`@tool` with `min_scope="READ_ONLY"`):** `inspect_payroll_packet` and `inspect_invoice_packet` audit HR rosters (`hr_roster.json`), payroll runs (`payroll_run.json`), purchase orders (`purchase_orders.json`), invoices (`invoices.json`), and local deliverable artifacts, isolating flagged items (`PARTIAL_HOLD` / `FULL_HOLD`) from valid disbursements (`CLEARED_FOR_SETTLEMENT`).
2. **Modular Domain Policy (`skills/payroll_and_b2b_clearance/SKILL.md`):** Encodes HR roster continuity, over-15% overtime approval thresholds, bank/wallet destination hash checks, and three-way PO/invoice/deliverable matching separately from runtime code.
3. **Policy-Grounded Synthesis (`openminion.Agent`):** Runs an isolated `Agent` session (`config_path=".openminion/agents.json"`, `agent_id="default"`, `tools=[]`) to convert the SHA-256 hashed audit ledger into an executive compliance report (`CLEARANCE-RECEIPT.md`).
4. **Human-in-the-Loop Approval Gate:** Requires explicit operator sign-off (`[y/N]`) before writing `CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md`.

---

### 2. Working Example (`examples/enterprise_batch`)
Running `python disbursement_gate.py examples/enterprise_batch --mode batch` evaluates a 5-line enterprise payout packet (`$18,200.00` total):
- **Cleared (`$7,200.00`):** `PAY-001` (`$4,800.00` with approved overtime ref `OT-2026-88`) and `INV-501` (`$2,400.00` backed by `deliverables/kinetix_audit_report.md`).
- **Held (`$11,000.00`):** `PAY-002` (payout account hash mismatch), `PAY-003` (`TERMINATED` employee status), and `INV-502` (missing deliverable `deliverables/missing_dataset.parquet`).
- **Committed Output Artifacts:** `CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md` (Evidence SHA-256: `c87a7e206933caa16e52f86ba2c37ef30706d9d81a71d35417ca2508d2c12c41`).

---

### 3. Building Blocks Tested (Used, Worked, Did Not)
- **What Worked Well:**
  - `@tool(min_scope="READ_ONLY", idempotent=True, tags=...)` cleanly scoped local file auditing and metadata tagging.
  - `openminion.Agent` with explicit `config_path`, `agent_id`, `session_id`, and `tools=[]` reliably synthesized structured Markdown reports from local JSON ledgers.
  - `openminion doctor` quickly surfaced provider/environment health and paired cleanly with `--offline` deterministic replay.
- **What Did Not Work Out-of-the-Box:**
  - Attaching `@tool` schemas during synthesis turns against OpenAI-compatible Gemini endpoints (`/v1beta/openai/`) caused raw JSON `tool_calls` leakage in assistant text output.
  - `openminion config init` / schema validation allowed `providers` to pass `openminion doctor` while `Agent` startup failed when `agents` was empty.
  - Modules using `from __future__ import annotations` failed `@tool` runtime type-hint introspection.

---

### 4. What We Learned & Actionable Product Feedback (with Repros)

#### Bug / DX Finding 1: Raw JSON `tool_calls` Leakage on OpenAI-Compatible Endpoints
- **Steps to Reproduce:**
  1. Configure `providers.openai` in `.openminion/agents.json` pointing to an OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`) with `model: "gemini-2.5-flash"`.
  2. Instantiate `Agent(..., tools=[inspect_payroll_packet])` and prompt the agent to summarize a local ledger.
- **Expected Behavior:** The SDK either executes the structured tool call via the provider adapter or returns clean final narrative text.
- **Actual Behavior:** The model emits raw JSON `{"tool_calls": [...]}` blocks inside plain-text assistant responses instead of invoking the Python function.
- **Safe Evidence & Workaround:** Decoupled deterministic `READ_ONLY` `@tool` execution in Python from a dedicated `Agent(..., tools=[])` synthesis turn (`disbursement_gate.py`).
- **Actionable Recommendation:** Add a native `google` / `gemini` provider adapter or a fallback parser in the OpenAI adapter that detects fenced JSON tool-call blocks.

#### Bug / DX Finding 2: Config Schema Coupling Between `openminion doctor` and `Agent` Bootstrap
- **Steps to Reproduce:**
  1. Populate `providers.openai` in `.openminion/agents.json` without defining a non-empty `agents` dictionary.
  2. Run `openminion doctor`, then instantiate `Agent(config_path=".openminion/agents.json", agent_id="default")`.
- **Expected Behavior:** `openminion doctor` flags the missing `agents` catalog before runtime, or `openminion config init` scaffolds both `providers` and `agents` together.
- **Actual Behavior:** `openminion doctor` passes provider checks, while `Agent(...)` raises `ConfigValidationError: OpenMinionConfig.agents is empty`.
- **Actionable Recommendation:** Validate `agents` non-emptiness inside `openminion doctor` and scaffold a `"default"` agent profile automatically during config initialization.

#### DX Finding 3: Windows (`win32`) Permission Diagnostics Parity
- **Steps to Reproduce:** Run `openminion doctor` on Windows 10/11 (`win32`).
- **Expected Behavior:** Equivalent local file ownership/ACL posture checks on `.openminion/agents.json`, `state`, and `memory`.
- **Actual Behavior:** POSIX mode-bit checks are skipped on `win32`.
- **Actionable Recommendation:** Add native Windows user-SID / `icacls` read/write permission checks so Windows developers receive the same security diagnostics as Linux/macOS users.
