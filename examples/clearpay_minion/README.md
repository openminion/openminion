# ClearPay Minion — Pre-Settlement Verification & Compliance Gate

- **Immutable Repository Snapshot:** https://github.com/ramanarolla1-source/clearpay-minion/tree/a051be35ff1c27a2fea9eeed9cfa6fcb559ec45562c4c9fea77361193e5352d5
- **Immutable Receipt JSON Artifact:** https://github.com/ramanarolla1-source/clearpay-minion/blob/a051be35ff1c27a2fea9eeed9cfa6fcb559ec45562c4c9fea77361193e5352d5/CLEARANCE-RECEIPT.json
- **Immutable Receipt Markdown Artifact:** https://github.com/ramanarolla1-source/clearpay-minion/blob/a051be35ff1c27a2fea9eeed9cfa6fcb559ec45562c4c9fea77361193e5352d5/CLEARANCE-RECEIPT.md
- **Artifact Run Provenance:** The committed `CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md` files reflect the `--offline` deterministic replay output (run-mode provenance is not separately attested in the artifact headers, and the SHA-256 packet digest verifies input fixture integrity rather than external model execution).
- **Demo Video (2:09):** https://youtu.be/CnlbHSM8MEU
- **SDK Version Tested:** `openminion` `0.1.26` (Python on Windows `win32`)

---

### 1. OpenMinion SDK Workflow Overview
ClearPay Minion evaluates employee payroll runs and B2B vendor invoice packets locally before writing clearance receipt artifacts:
1. **Deterministic Evidence Collection (`@tool` with `min_scope="READ_ONLY"`):** `inspect_payroll_packet` and `inspect_invoice_packet` audit local JSON fixtures (`hr_roster.json`, `payroll_run.json`, `purchase_orders.json`, `invoices.json`, and local deliverable files), classifying items as `PARTIAL_HOLD`, `FULL_HOLD`, or `CLEARED_FOR_SETTLEMENT` in a local audit report.
2. **Modular Domain Policy (`skills/payroll_and_b2b_clearance/SKILL.md`):** Defines HR roster continuity, over-15% overtime approval checks, payout destination hash checks, and three-way PO/invoice/deliverable matching separately from Python runtime code.
3. **Report Synthesis (`--offline` Replay vs. `openminion.Agent`):**
   - **Deterministic `--offline` mode:** Generates `CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md` locally without external model calls.
   - **Contributor-reported live `Agent` mode:** Runs an isolated `openminion.Agent` session (`config_path=".openminion/agents.json"`, `agent_id="default"`, `tools=[]`) to format the hashed audit ledger into `CLEARANCE-RECEIPT.md`.
4. **Approval Gate (`[y/N]` Default / `--auto-approve`):** Interactive operator confirmation (`[y/N]`) is the default behavior before writing local receipt files (`CLEARANCE-RECEIPT.json` and `CLEARANCE-RECEIPT.md`), and can be bypassed with `--auto-approve` for non-interactive batch runs.

---

### 2. Working Example (`examples/enterprise_batch`)
Running `python disbursement_gate.py examples/enterprise_batch --mode batch --offline` evaluates a 5-line enterprise payout packet ($18,200.00 total) and writes local receipt artifacts:
- **Cleared ($7,200.00):** `PAY-001` ($4,800.00 with approved overtime ref `OT-2026-88`) and `INV-501` ($2,400.00 backed by `deliverables/kinetix_audit_report.md`).
- **Held ($11,000.00):** `PAY-002` (payout account hash mismatch), `PAY-003` (`TERMINATED` employee status), and `INV-502` (missing deliverable `deliverables/missing_dataset.parquet`).
- **Input Packet Digest:** Evidence SHA-256 `c87a7e206933caa16e52f86ba2c37ef30706d9d81a71d35417ca2508d2c12c41` (verifies input packet integrity only; does not prove live model execution).

---

### 3. Building Blocks Used
- `@tool(min_scope="READ_ONLY", idempotent=True, tags=...)` for read-only local fixture auditing and metadata tagging.
- `openminion.Agent` configured with explicit `config_path`, `agent_id`, `session_id`, and `tools=[]` for narrative report formatting.
- `openminion doctor` for environment/provider diagnostics alongside `--offline` deterministic local execution.

---

### 4. Contributor-Attributed Bounded Observations (`openminion` `0.1.26`, Windows `win32`)
*(Single-environment contributor observations on `openminion` `0.1.26` under Windows `win32`; not established general SDK defects.)*

#### Observation 1: Assistant Text Output with `@tool` Schemas on Gemini OpenAI-Compatible Endpoint
- **Configuration:** `providers.openai` in `.openminion/agents.json` configured with `base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"` and `model: "gemini-2.5-flash"`, with `Agent(..., tools=[inspect_payroll_packet])`.
- **Observed Behavior:** Rather than invoking the Python function through the OpenAI adapter, the assistant response returned fenced JSON text (`{"tool_calls": [...]}`) in plain text output.
- **Local Mitigation in Example:** Separated deterministic `READ_ONLY` Python audit execution from an `Agent(..., tools=[])` synthesis call (`disbursement_gate.py`).

#### Observation 2: `openminion doctor` vs. `Agent` Startup When `agents` Map Is Empty
- **Configuration:** `.openminion/agents.json` containing a valid `providers.openai` entry and an empty `agents: {}` dictionary.
- **Observed Behavior:** `openminion doctor` completed provider checks without error, while instantiating `Agent(config_path=".openminion/agents.json", agent_id="default")` raised `ConfigValidationError: OpenMinionConfig.agents is empty`.

#### Observation 3: `@tool` Runtime Type-Hint Inspection with `from __future__ import annotations`
- **Configuration:** Python module defining `@tool`-decorated functions with `from __future__ import annotations` enabled under Python on `win32`.
- **Observed Behavior:** Decorator registration failed during runtime type-hint inspection when annotations were postponed as strings; removing `from __future__ import annotations` in the tool module allowed registration to succeed.
