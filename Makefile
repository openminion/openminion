REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
OPENMINION_EVAL_ROOT ?= $(REPO_ROOT)/.deps/openminion-eval
VENV := $(REPO_ROOT)/.venv
DEV_STAMP := $(VENV)/.baseline-tools-installed
PYTHON := $(VENV)/bin/python3.11
PIP := $(PYTHON) -m pip
PRE_COMMIT := $(PYTHON) -m pre_commit
PYTEST := $(PYTHON) -m pytest
RUFF := $(PYTHON) -m ruff
BROWSER_TOOL_FAMILY_VALIDATOR ?= $(REPO_ROOT)/../docs/scripts/validate_browser_tool_family_contract.py
CRITICAL_TEST_MANIFEST := $(REPO_ROOT)/tests/ci/critical-path.tsv
CRITICAL_TESTS := $(shell \
	awk -F '\t' 'NR > 1 && NF == 2 {print "$(REPO_ROOT)/" $$2}' \
	"$(CRITICAL_TEST_MANIFEST)" \
)

# I-17 (2026-06-02): parallel `validate-patterns` job count. Defaults to the
# host CPU count (capped at 8 to keep output readable on big servers).
# Override via `make JOBS=N lint`. Single-process behavior is preserved with
# `make JOBS=1 lint`.
JOBS ?= $(shell n=$$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4); if [ "$$n" -gt 8 ]; then echo 8; else echo "$$n"; fi)

# I-17: pure-script validators that take no special arguments. Each becomes
# a `_vp-<name>` phony target so `make -j N validate-patterns` runs them
# concurrently. Validators with non-standard CLI args (e.g.
# `direct_env_calls --fail-on-violation`) get their own explicit
# target below.
VALIDATE_PATTERN_MODULES := \
	validate.env_config_centralization \
	validate.import_boundaries \
	validate.config_manager_usage \
	validate.config_shape \
	validate.data_root_defaults \
	validate.logging_control_plane \
	validate.contract_literals \
	validate.execution_complexity \
	validate.helper_duplicates \
	validate.config_constants \
	validate.init_loc \
	validate.max_file_loc \
	validate.schema_classes \
	validate.telemetry_event_catalog \
	validate.module_typed_raises \
	validate.tool_selection_scoring_contract \
	validate.self_improvement_contract \
	validate.recovery_pipeline_contract \
	validate.runner_delegates \
	validate.pydantic_extra_allow_audit \
	validate.termination_reason_vocabulary \
	validate.runtime_step_ownership \
	validate.no_source_e2e_artifact_refs \
	validate.services_layout \
	validate.memory_boundary \
	validate.base_charter \
	validate.openminion_root_layout \
	validate.modules_shape \
	validate.module_cycles \
	validate.public_surface \
	validate.api_layout \
	validate.tools_layout \
	validate.cli_layout \
	validate.openminion_eval_layout \
	validate.no_raw_control_value_strings \
	validate.asyncio_run_boundary \
	validate.artifact_locations \
	validate.path_structure_hygiene \
	validate.prompt_literals \
	validate.method_loc \
	validate.broad_exception \
	validate.filename_underscore_hygiene \
	validate.type_ignore_hygiene \
	validate.test_skip_budget

# Compatibility mirror for tests and simple file-existence audits. Keep these
# entries aligned with VALIDATE_PATTERN_MODULES, but expressed as repo-relative
# script paths under scripts/.
VALIDATE_PATTERN_SCRIPTS := \
	validate/env_config_centralization \
	validate/import_boundaries \
	validate/config_manager_usage \
	validate/config_shape \
	validate/data_root_defaults \
	validate/logging_control_plane \
	validate/contract_literals \
	validate/execution_complexity \
	validate/helper_duplicates \
	validate/config_constants \
	validate/init_loc \
	validate/max_file_loc \
	validate/schema_classes \
	validate/telemetry_event_catalog \
	validate/module_typed_raises \
	validate/tool_selection_scoring_contract \
	validate/self_improvement_contract \
	validate/recovery_pipeline_contract \
	validate/runner_delegates \
	validate/pydantic_extra_allow_audit \
	validate/termination_reason_vocabulary \
	validate/runtime_step_ownership \
	validate/no_source_e2e_artifact_refs \
	validate/services_layout \
	validate/memory_boundary \
	validate/base_charter \
	validate/openminion_root_layout \
	validate/modules_shape \
	validate/module_cycles \
	validate/public_surface \
	validate/api_layout \
	validate/tools_layout \
	validate/cli_layout \
	validate/openminion_eval_layout \
	validate/no_raw_control_value_strings \
	validate/asyncio_run_boundary \
	validate/artifact_locations \
	validate/path_structure_hygiene \
	validate/prompt_literals \
	validate/method_loc \
	validate/broad_exception \
	validate/filename_underscore_hygiene \
	validate/type_ignore_hygiene \
	validate/test_skip_budget

_VP_TARGETS := $(addprefix _vp-, $(VALIDATE_PATTERN_MODULES)) _vp-validate.direct_env_calls _vp-direct-env-calls

.PHONY: help venv dev-install run-local hooks-install hooks-run fix format format-check workflow-check lint lint-advisory validate-patterns typecheck typecheck-strict test test-critical test-ci test-surface-parity test-e2e-ci test-telemetry-collector-ci ci-check bench check release-check eval $(_VP_TARGETS)

help:
	@printf '%s\n' \
		'Targets:' \
		'  make dev-install   Create/update .venv and install OpenMinion with dev extras' \
		'  make run-local     Run this checkout source; pass CLI arguments with ARGS="..."' \
		'  make hooks-install Install pre-commit and commit-msg hooks into .git/hooks' \
		'  make hooks-run     Run pre-commit across the OpenMinion repo' \
		'  make fix           Apply local Ruff formatting and autofixes' \
		'  make format        Run Ruff formatter' \
		'  make format-check  Check formatting without changing files' \
		'  make workflow-check Validate GitHub workflows with the pinned actionlint hook' \
		'  make lint          Run Ruff plus blocking repo validation scripts (incl. typecheck)' \
		'                     - I-17: validate-patterns runs in parallel via JOBS=$(JOBS).' \
		'                       Override with `make JOBS=N lint` or force serial with JOBS=1.' \
		'  make lint-advisory Run the current warn-only control-value validator' \
		'  make typecheck     Run mypy over the configured scope (see pyproject [tool.mypy])' \
		'  make typecheck-strict Run typecheck + reject any new bare `# type: ignore`' \
		'  make eval          G-06: run the 5 starter EvalCases via openminion-eval' \
		'                     Override category: make eval ARGS="--category coding"' \
		'  make test          Run the OpenMinion pytest suite (excluding benchmarks)' \
		'  make test-critical Run the fast cross-component regression suite' \
		'  make test-surface-parity Run the cross-surface CLI/SDK/HTTP parity harness' \
		'  make test-ci       Run the provider-free Python 3.11 pull-request suite' \
		'  make test-e2e-ci   Run the bounded provider-free E2E regression slice' \
		'  make test-telemetry-collector-ci Run the required OTLP Collector transport proof' \
		'  make ci-check      Run workflow, format, lint, critical, provider-free, and E2E gates' \
		'  make bench         Run storage benchmark regression harness' \
		'  make check         Run format-check, lint, and test' \
		'  make release-check Build distribution artifacts and validate package metadata'

venv:
	@test -x "$(PYTHON)" || python3.11 -m venv "$(VENV)"

$(DEV_STAMP): pyproject.toml | venv
	@if [ -L "$(VENV)" ]; then \
		printf '%s\n' \
			'Refusing to install through a shared .venv symlink.' \
			'Create a checkout-local .venv before running make dev-install.' >&2; \
		exit 1; \
	fi
	$(PIP) install --upgrade pip setuptools wheel
	cd "$(REPO_ROOT)" && $(PIP) install -e ".[dev]"
	@touch "$(DEV_STAMP)"

dev-install: $(DEV_STAMP)
	@if [ -L "$(VENV)" ]; then \
		printf '%s\n' \
			'Refusing to install through a shared .venv symlink.' \
			'Create a checkout-local .venv before running make dev-install.' >&2; \
		exit 1; \
	fi
	@expected="$(REPO_ROOT)/src/openminion"; \
	actual="$$( $(PYTHON) -c 'from pathlib import Path; import openminion; print(Path(openminion.__file__).resolve().parent)' 2>/dev/null || true )"; \
	if [ "$$actual" != "$$expected" ]; then \
		printf 'Rebinding OpenMinion development install to %s\n' "$$expected"; \
		cd "$(REPO_ROOT)" && $(PIP) install -e ".[dev]"; \
		touch "$(DEV_STAMP)"; \
	else \
		printf 'OpenMinion development install: %s\n' "$$actual"; \
	fi

run-local: venv
	PYTHONPATH="$(REPO_ROOT)/src$${PYTHONPATH:+:$${PYTHONPATH}}" \
		$(PYTHON) -m openminion $(ARGS)

hooks-install: $(DEV_STAMP)
	$(PRE_COMMIT) install --install-hooks --hook-type pre-commit --hook-type commit-msg

hooks-run: $(DEV_STAMP)
	$(PRE_COMMIT) run --all-files

fix: $(DEV_STAMP)
	$(RUFF) format "$(REPO_ROOT)"
	$(RUFF) check --fix "$(REPO_ROOT)"

format: $(DEV_STAMP)
	$(RUFF) format "$(REPO_ROOT)"

format-check: $(DEV_STAMP)
	$(RUFF) format --check "$(REPO_ROOT)"

workflow-check: $(DEV_STAMP)
	$(PRE_COMMIT) run actionlint --all-files
	$(PYTHON) scripts/validate/action_pins.py

lint: $(DEV_STAMP)
	$(RUFF) check "$(REPO_ROOT)"
	$(MAKE) -j $(JOBS) validate-patterns
	$(PYTHON) scripts/validate/controlplane_delivery.py
	$(PYTHON) scripts/validate/webhook_secret.py
	@if [ -f "$(BROWSER_TOOL_FAMILY_VALIDATOR)" ]; then \
		$(PYTHON) "$(BROWSER_TOOL_FAMILY_VALIDATOR)" --root "$(REPO_ROOT)/.."; \
	else \
		echo "Skipping workspace browser tool-family contract validator (not present in standalone checkout)."; \
	fi
	$(MAKE) typecheck

typecheck: $(DEV_STAMP)
	cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.validate.mypy_error_budget

# G-06 (2026-06-06): proxy to the openminion-eval `make eval` target. Override
# `OPENMINION_EVAL_ROOT` when the eval package lives outside the package-local
# `.deps/openminion-eval` checkout path.
eval:
	@eval_root="$(OPENMINION_EVAL_ROOT)"; \
	if [ ! -d "$$eval_root" ]; then \
		fallback_root="$$(cd "$(REPO_ROOT)/.." && pwd)/openminion-eval"; \
		if [ -d "$$fallback_root" ]; then \
			eval_root="$$fallback_root"; \
		fi; \
	fi; \
	test -d "$$eval_root" || { \
		echo "error: openminion-eval checkout not found: $(OPENMINION_EVAL_ROOT)"; \
		echo "set OPENMINION_EVAL_ROOT=/path/to/openminion-eval"; \
		exit 1; \
	}; \
	$(MAKE) -C "$$eval_root" eval ARGS="$(ARGS)"

typecheck-strict: typecheck
	cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.validate.type_ignore_hygiene --strict

lint-advisory: $(DEV_STAMP)
	cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.validate.control_value_constants
	cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.validate.passthrough
	cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.validate.type_ignore_hygiene --baseline

# I-17 (2026-06-02): each validator runs as its own phony target so
# `make -j N validate-patterns` parallelizes execution.
$(addprefix _vp-, $(VALIDATE_PATTERN_MODULES)): _vp-%: $(DEV_STAMP)
	@cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.$*

_vp-validate.direct_env_calls: $(DEV_STAMP)
	@cd "$(REPO_ROOT)" && $(PYTHON) -m scripts.validate.direct_env_calls --fail-on-violation

_vp-direct-env-calls: _vp-validate.direct_env_calls

validate-patterns: $(_VP_TARGETS)

test: $(DEV_STAMP)
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q -m "not benchmark" "$(REPO_ROOT)/tests"

test-critical: $(DEV_STAMP)
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q $(CRITICAL_TESTS)

test-ci: $(DEV_STAMP)
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q -m "not benchmark and not e2e and not postgres and not memory_eval_benchmark and not mcp_live and not package_integration and not telegram_live and not slack_live and not slow and not surface_parity" "$(REPO_ROOT)/tests"

test-surface-parity: $(DEV_STAMP)
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q -m surface_parity "$(REPO_ROOT)/tests/parity"

test-e2e-ci: $(DEV_STAMP)
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_local.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_codex_first_flow.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_permission_policy_convergence.py" \
		"$(REPO_ROOT)/tests/e2e/project_worker/test_completion.py" \
		"$(REPO_ROOT)/tests/e2e/project_worker/test_security_remediation.py" \
		"$(REPO_ROOT)/tests/e2e/security_lab/test_fixture.py" \
		"$(REPO_ROOT)/tests/e2e/test_memory_capture_recall_reliability.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_memory_observation.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_memory_campaign_preflight.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_memory_continuity_acceptance.py" \
		"$(REPO_ROOT)/tests/e2e/test_tool_transcript_continuity.py" \
		"$(REPO_ROOT)/tests/e2e/test_project_learning_instruction_loop.py" \
		"$(REPO_ROOT)/tests/e2e/test_cli_focus_e2e_runner.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_simple_input_project.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_runner_summary.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_harness_assertions.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_skill_catalog_oracles.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_skill_repository_oracles.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/harness/test_pty.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_security_harnesses.py" \
		"$(REPO_ROOT)/tests/e2e/skill_learning/test_verified_transfer.py" \
		"$(REPO_ROOT)/tests/e2e/skill_learning/test_workflow_learning_pipeline.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/test_goal_only.py" \
		"$(REPO_ROOT)/tests/e2e/cli/focus/harness/test_provider_session_resilience.py"

test-telemetry-collector-ci: $(DEV_STAMP)
	docker info >/dev/null
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q \
		"$(REPO_ROOT)/tests/e2e/telemetry/test_export_probe_collector.py::test_live_export_probe_reaches_pinned_collector" \
		"$(REPO_ROOT)/tests/e2e/telemetry/test_otlp_http_transport.py::test_otlp_http_routes_traces_metrics_and_logs"

ci-check: format-check workflow-check lint test-critical test-ci test-e2e-ci

bench: $(DEV_STAMP)
	PYTHONPATH="$(REPO_ROOT)/src" \
	$(PYTEST) -q "$(REPO_ROOT)/tests/storage/benchmarks" -m benchmark -s

check: format-check workflow-check lint test

release-check: $(DEV_STAMP)
	cd "$(REPO_ROOT)" && $(PYTHON) -m build
	cd "$(REPO_ROOT)" && $(PYTHON) -m twine check dist/openminion-*.whl dist/openminion-*.tar.gz
