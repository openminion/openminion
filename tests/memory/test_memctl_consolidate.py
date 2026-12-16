"""`memctl consolidate` over the real cycle, SQLite store and audit sink.

The model provider factory is replaced with a controlled client. Every other
owner is the command's real path: the canonical memctl app, the memory config
loader, the memory service, the SQLite store and its audit sink, and
`run_consolidation_cycle`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from openminion.base.config import AgentProfileConfig, OpenMinionConfig, save_config
from openminion.modules.llm.providers import factory as llm_factory
from openminion.modules.llm.providers.contracts import ProviderError
from openminion.modules.llm.providers.factory import RuntimeLLMHandle
from openminion.modules.llm.schemas import LLMResponse
from openminion.modules.memory import cli as memory_cli
from openminion.modules.memory.models import MemoryCandidate, MemoryRecord
from openminion.modules.memory.runtime.consolidation.coordinator import (
    MAINTENANCE_MODULE_STATE_KEY,
)
from openminion.modules.memory.storage import default_memory_audit_db_path
from openminion.modules.memory.storage.base import ListQueryOptions
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore

TARGET_SCOPE = "agent:agent-1"


def _config_path(home_root: Path) -> Path:
    return home_root / ".openminion" / "agents.json"


@pytest.fixture(autouse=True)
def isolated_openminion_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_root = tmp_path / "home"
    monkeypatch.setenv("OPENMINION_HOME", str(home_root))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("OPENMINION_GENERATED_ROOT", str(tmp_path / "generated"))
    save_config(
        OpenMinionConfig(
            agents={"agent": AgentProfileConfig(name="agent", provider="echo")},
            default_agent="agent",
        ),
        str(_config_path(home_root)),
    )


class _MergeClient:
    def __init__(
        self,
        decisions: list[dict[str, str]],
        *,
        responses: list[list[dict[str, str]]] | None = None,
    ) -> None:
        self._responses = (
            list(responses) if responses is not None else [list(decisions)]
        )
        self.calls = 0
        self.models: list[str] = []
        self.closed = 0
        self.llmctl = SimpleNamespace(close=self._close)

    def _close(self) -> None:
        self.closed += 1

    def complete(
        self,
        messages: Any,
        tools: Any = None,
        **overrides: Any,
    ) -> LLMResponse:
        del messages, tools
        requested_model = str(overrides.get("model") or "test-primary")
        decisions = self._responses[min(self.calls, len(self._responses) - 1)]
        self.models.append(requested_model)
        self.calls += 1
        return LLMResponse(
            ok=True,
            provider="echo",
            model=requested_model,
            output_text="reviewed",
            memory_consolidation={"decisions": list(decisions)},
            assistant_messages=[],
            tool_calls=[],
        )


def _install_model(
    monkeypatch: pytest.MonkeyPatch,
    decisions: list[dict[str, str]],
    *,
    responses: list[list[dict[str, str]]] | None = None,
    model: str = "test-primary",
) -> _MergeClient:
    client = _MergeClient(decisions, responses=responses)
    handle = RuntimeLLMHandle(name="openai", model=model, client=client)
    monkeypatch.setattr(
        llm_factory,
        "build_runtime_llm_handle",
        lambda _config, _logger: handle,
    )
    return client


def _candidate(
    candidate_id: str,
    *,
    session_id: str = "session-1",
    agent_id: str = "agent-1",
    age_hours: float = 7.0,
) -> MemoryCandidate:
    stamp = (datetime.now(UTC) - timedelta(hours=age_hours)).isoformat()
    return MemoryCandidate(
        candidate_id=candidate_id,
        session_id=session_id,
        proposed_scope=f"agent:{agent_id}",
        type="fact",
        title=f"title-{candidate_id}",
        content={"text": f"content-{candidate_id}"},
        source="validated",
        confidence=0.7,
        created_at=stamp,
        updated_at=stamp,
    )


def _seed(db_path: Path, candidates: list[MemoryCandidate]) -> None:
    store = SQLiteMemoryStore(db_path)
    try:
        for candidate in candidates:
            store.candidate_put(candidate)
    finally:
        store.close()


def _reset_candidate(db_path: Path, candidate: MemoryCandidate) -> None:
    store = SQLiteMemoryStore(db_path)
    try:
        store.candidate_delete(candidate.candidate_id)
        store.candidate_put(candidate)
    finally:
        store.close()


def _candidate_status(db_path: Path, candidate_id: str) -> str:
    store = SQLiteMemoryStore(db_path)
    try:
        candidate = store.candidate_get(candidate_id)
        assert candidate is not None
        return str(candidate.status)
    finally:
        store.close()


def _records(db_path: Path) -> list[MemoryRecord]:
    service = memory_cli._get_service(str(db_path))
    try:
        return service.list(ListQueryOptions(scopes=[TARGET_SCOPE]))
    finally:
        service.close()


def _audit_event_types(db_path: Path) -> list[str]:
    audit_path = default_memory_audit_db_path(db_path)
    assert audit_path.exists()
    with closing(sqlite3.connect(audit_path)) as conn:
        rows = conn.execute(
            "SELECT event_type FROM memory_audit_events ORDER BY timestamp"
        ).fetchall()
    return [str(row[0]) for row in rows]


def _consolidate(*args: str):
    return CliRunner().invoke(memory_cli._build_app(), ["consolidate", *args])


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _rendered(result: Any) -> str:
    stderr = getattr(result, "stderr", None)
    if not isinstance(stderr, str):
        stderr_bytes = getattr(result, "stderr_bytes", b"")
        stderr = (
            bytes(stderr_bytes).decode("utf-8", errors="replace")
            if isinstance(stderr_bytes, (bytes, bytearray))
            else ""
        )
    return _ANSI_ESCAPE.sub("", result.output + stderr)


def _base_args(db_path: Path) -> list[str]:
    return [
        "--session-id",
        "session-1",
        "--agent-id",
        "agent-1",
        "--target-scope",
        TARGET_SCOPE,
        "--db",
        str(db_path),
    ]


def test_consolidate_runs_the_cycle_and_writes_through_the_sqlite_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 0, result.output
    assert "Consolidation: OK" in result.output
    assert "eligibility: OK" in result.output
    assert "writes: promoted=1" in result.output
    assert "gating: manual only" in result.output
    assert "no live rate-limit probe" in result.output
    assert "manual marker: in-memory only" in result.output
    assert client.calls == 1
    assert client.models == ["test-primary"]
    assert client.closed == 1
    assert _candidate_status(db_path, "cand-1") == "promoted"
    records = _records(db_path)
    assert len(records) == 1
    assert records[0].scope == TARGET_SCOPE
    assert "memory.candidate.promote" in _audit_event_types(db_path)


def test_consolidate_json_emits_typed_cycle_facts_and_model_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    result = _consolidate(*_base_args(db_path), "--model", "gpt-custom", "--json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["reason_code"] == "OK"
    assert payload["applied"] is True
    assert payload["model"] == "gpt-custom"
    assert payload["session_id"] == "session-1"
    assert payload["agent_id"] == "agent-1"
    assert payload["target_scope"] == TARGET_SCOPE
    assert payload["turn_id"] == "manual"
    assert payload["gate_bypassed_reason"] is None
    assert payload["manual_marker"] == "in-memory"
    assert payload["manual_gating"] == "fresh-in-memory"
    assert payload["rate_limit_probe"] == "unavailable"
    assert payload["maintenance_path"] == "unchanged"
    assert payload["write_result"]["promoted_count"] == 1
    assert client.models == ["gpt-custom"]


def test_ineligible_without_force_reports_reason_and_does_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1", age_hours=0.0)])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 1, result.output
    assert "Consolidation: IDLE_GATE_NOT_MET" in result.output
    assert "eligibility: IDLE_GATE_NOT_MET" in result.output
    assert "hint: rerun with --force" in result.output
    assert client.calls == 0
    assert client.closed == 0
    assert _candidate_status(db_path, "cand-1") == "proposed"
    assert _records(db_path) == []
    assert not default_memory_audit_db_path(db_path).exists()


def test_force_bypasses_only_the_idle_gate_and_runs_the_same_write_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1", age_hours=0.0)])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    result = _consolidate(*_base_args(db_path), "--force")

    assert result.exit_code == 0, result.output
    assert (
        "bypassed manual idle/rate-limit gate "
        "(IDLE_GATE_NOT_MET; no live rate-limit probe)"
    ) in result.output
    assert "eligibility: OK" in result.output
    assert "writes: promoted=1" in result.output
    assert client.calls == 1
    assert _candidate_status(db_path, "cand-1") == "promoted"
    assert len(_records(db_path)) == 1


def test_force_does_not_bypass_the_no_candidates_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [])
    client = _install_model(monkeypatch, [])

    result = _consolidate(*_base_args(db_path), "--force")

    assert result.exit_code == 1, result.output
    assert "Consolidation: NO_RECENT_ROLLOUT" in result.output
    assert "force: no manual idle/rate-limit bypass was needed" in result.output
    assert "no proposed candidates for session=session-1 agent=agent-1" in (
        result.output
    )
    assert client.calls == 0


@pytest.mark.parametrize("seed_other_identity", [False, True])
def test_unknown_identity_reports_no_candidates_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed_other_identity: bool,
) -> None:
    db_path = tmp_path / "memory.db"
    if seed_other_identity:
        _seed(
            db_path,
            [_candidate("cand-other", session_id="session-2", agent_id="agent-2")],
        )
    else:
        _seed(db_path, [])
    client = _install_model(monkeypatch, [])

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 1, result.output
    assert "Consolidation: NO_RECENT_ROLLOUT" in result.output
    assert "session=session-1 agent=agent-1" in result.output
    assert client.calls == 0
    assert _records(db_path) == []
    if seed_other_identity:
        assert _candidate_status(db_path, "cand-other") == "proposed"


def test_unsupported_target_scope_fails_before_reading_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _install_model(monkeypatch, [])

    result = _consolidate(
        "--session-id",
        "session-1",
        "--agent-id",
        "agent-1",
        "--target-scope",
        "agent:agent-2",
        "--db",
        str(db_path),
    )

    assert result.exit_code == 2, result.output
    assert "--target-scope must be 'agent:agent-1'" in result.output
    assert client.calls == 0
    assert _candidate_status(db_path, "cand-1") == "proposed"


def test_missing_target_scope_is_a_usage_error(tmp_path: Path) -> None:
    result = _consolidate(
        "--session-id",
        "session-1",
        "--agent-id",
        "agent-1",
        "--db",
        str(tmp_path / "memory.db"),
    )

    assert result.exit_code == 2, result.output
    rendered = _rendered(result)
    assert "Missing option" in rendered
    assert "--target-scope" in rendered


def test_empty_model_override_is_rejected(tmp_path: Path) -> None:
    result = _consolidate(*_base_args(tmp_path / "memory.db"), "--model", "   ")

    assert result.exit_code == 2, result.output
    assert "--model must be non-empty" in result.output


def test_no_configured_model_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    handle = RuntimeLLMHandle(name="openai", model="", client=_MergeClient([]))
    monkeypatch.setattr(
        llm_factory,
        "build_runtime_llm_handle",
        lambda _config, _logger: handle,
    )

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 2, result.output
    assert "no consolidation model configured" in result.output
    assert _candidate_status(db_path, "cand-1") == "proposed"


def test_provider_model_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])

    def unavailable(_config: Any, _logger: Any) -> RuntimeLLMHandle:
        raise ProviderError("OpenAI provider selected but API key is missing")

    monkeypatch.setattr(llm_factory, "build_runtime_llm_handle", unavailable)

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 2, result.output
    assert "consolidation model unavailable" in result.output
    assert "API key is missing" in result.output
    assert _candidate_status(db_path, "cand-1") == "proposed"


def test_partial_consolidation_exits_nonzero_and_reports_deferred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1"), _candidate("cand-2")])
    _install_model(
        monkeypatch,
        [
            {"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"},
            {"candidate_id": "cand-2", "action": "defer", "reasoning": "more evidence"},
        ],
    )

    result = _consolidate(*_base_args(db_path), "--json")

    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["reason_code"] == "PARTIALLY_CONSOLIDATED"
    assert payload["applied"] is True
    assert payload["write_result"]["promoted_count"] == 1
    assert payload["write_result"]["deferred_count"] == 1
    assert payload["marker_result"] is None
    assert _candidate_status(db_path, "cand-1") == "promoted"
    assert _candidate_status(db_path, "cand-2") == "proposed"


def test_store_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )
    broken_path = tmp_path / "not-a-database"
    broken_path.mkdir()

    result = _consolidate(*_base_args(broken_path))

    assert result.exit_code == 1, result.output
    assert "memory store unavailable" in result.output


def test_manual_marker_is_not_durable_and_does_not_suppress_a_later_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    candidate = _candidate("cand-1")
    _seed(db_path, [candidate])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    first = _consolidate(*_base_args(db_path))
    assert first.exit_code == 0, first.output
    assert "manual marker: in-memory only" in first.output

    store = SQLiteMemoryStore(db_path)
    try:
        stored = store.candidate_get("cand-1")
        assert stored is not None
        assert MAINTENANCE_MODULE_STATE_KEY not in stored.meta
    finally:
        store.close()
    assert all(
        MAINTENANCE_MODULE_STATE_KEY not in record.meta for record in _records(db_path)
    )

    _reset_candidate(db_path, candidate)
    second = _consolidate(*_base_args(db_path))

    assert second.exit_code == 0, second.output
    assert "Consolidation: OK" in second.output
    assert client.calls == 2


def test_missing_configuration_is_reported_before_provider_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_path(tmp_path / "home").unlink()
    built: list[object] = []

    def build(*_args: Any, **_kwargs: Any) -> RuntimeLLMHandle:
        built.append(object())
        raise AssertionError("provider must not be built without configuration")

    monkeypatch.setattr(llm_factory, "build_runtime_llm_handle", build)

    result = _consolidate(*_base_args(tmp_path / "memory.db"))

    rendered = _rendered(result)
    assert result.exit_code == 1, rendered
    assert "cannot load configuration" in rendered
    assert "config file not found" in rendered
    assert built == []


def test_invalid_configuration_is_reported_before_provider_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_path(tmp_path / "home").write_text("{not json", encoding="utf-8")
    built: list[object] = []

    def build(*_args: Any, **_kwargs: Any) -> RuntimeLLMHandle:
        built.append(object())
        raise AssertionError("provider must not be built from invalid configuration")

    monkeypatch.setattr(llm_factory, "build_runtime_llm_handle", build)

    result = _consolidate(*_base_args(tmp_path / "memory.db"))

    rendered = _rendered(result)
    assert result.exit_code == 1, rendered
    assert "cannot load configuration" in rendered
    assert "Invalid JSON" in rendered
    assert built == []


def test_store_read_failure_is_reported_instead_of_no_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    def broken_candidate_list(_store: Any, _options: Any) -> list[Any]:
        raise RuntimeError("candidate read exploded")

    monkeypatch.setattr(SQLiteMemoryStore, "candidate_list", broken_candidate_list)

    result = _consolidate(*_base_args(db_path))

    rendered = _rendered(result)
    assert result.exit_code == 1, rendered
    assert "memory store read failed [STORE_READ_FAILED]" in rendered
    assert "candidate read exploded" in rendered
    assert "NO_RECENT_ROLLOUT" not in rendered
    assert client.calls == 0
    assert _candidate_status(db_path, "cand-1") == "proposed"


def test_repeated_keep_runs_are_independent_and_call_the_model_each_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "keep", "reasoning": "represented"}],
    )

    first = _consolidate(*_base_args(db_path))
    second = _consolidate(*_base_args(db_path))

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert "Consolidation: OK" in first.output
    assert "Consolidation: OK" in second.output
    assert "ALREADY_CONSOLIDATED" not in second.output
    assert "gating: manual only" in second.output
    assert client.calls == 2
    assert _candidate_status(db_path, "cand-1") == "proposed"
    assert _records(db_path) == []


def test_partial_write_is_reconsidered_on_the_next_manual_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1"), _candidate("cand-2")])
    client = _install_model(
        monkeypatch,
        [],
        responses=[
            [
                {"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"},
                {"candidate_id": "cand-2", "action": "defer", "reasoning": "evidence"},
            ],
            [
                {
                    "candidate_id": "cand-2",
                    "action": "promote",
                    "reasoning": "now durable",
                },
            ],
        ],
    )

    first = _consolidate(*_base_args(db_path), "--json")
    assert first.exit_code == 1, first.output
    first_payload = json.loads(first.stdout)
    assert first_payload["reason_code"] == "PARTIALLY_CONSOLIDATED"
    assert first_payload["write_result"]["deferred_count"] == 1
    assert _candidate_status(db_path, "cand-2") == "proposed"

    old_stamp = (datetime.now(UTC) - timedelta(hours=7)).isoformat()
    store = SQLiteMemoryStore(db_path)
    try:
        store.candidate_update("cand-2", {"updated_at": old_stamp})
    finally:
        store.close()

    second = _consolidate(*_base_args(db_path), "--json")
    assert second.exit_code == 0, second.output
    second_payload = json.loads(second.stdout)
    assert second_payload["reason_code"] == "OK"
    assert second_payload["write_result"]["promoted_count"] == 1
    assert _candidate_status(db_path, "cand-1") == "promoted"
    assert _candidate_status(db_path, "cand-2") == "promoted"
    assert client.calls == 2


def _install_missing_key(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Provider factory that behaves like a configured provider with no API key."""
    built: list[str] = []

    def unavailable(_config: Any, _logger: Any) -> RuntimeLLMHandle:
        built.append("attempted")
        raise ProviderError("OpenRouter provider selected but API key is missing")

    monkeypatch.setattr(llm_factory, "build_runtime_llm_handle", unavailable)
    return built


@pytest.mark.parametrize(
    ("candidates", "reason"),
    [
        ([], "NO_RECENT_ROLLOUT"),
        ([_candidate("cand-1", age_hours=0.0)], "IDLE_GATE_NOT_MET"),
    ],
)
def test_idle_run_without_a_model_key_reports_the_gate_not_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidates: list[MemoryCandidate],
    reason: str,
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, candidates)
    built = _install_missing_key(monkeypatch)

    result = _consolidate(*_base_args(db_path), "--json")

    rendered = _rendered(result)
    assert result.exit_code == 1, rendered
    payload = json.loads(result.stdout)
    assert payload["reason_code"] == reason
    assert payload["eligibility_reason_code"] == reason
    assert payload["applied"] is False
    assert payload["model"] is None
    assert "model unavailable" not in rendered
    assert built == []


def test_idle_human_output_says_no_model_was_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [])
    _install_missing_key(monkeypatch)

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 1, result.output
    assert "Consolidation: NO_RECENT_ROLLOUT" in result.output
    assert "model: not resolved (no eligible work)" in result.output


def test_eligible_run_without_a_model_key_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    built = _install_missing_key(monkeypatch)

    result = _consolidate(*_base_args(db_path))

    assert result.exit_code == 2, result.output
    assert "consolidation model unavailable" in result.output
    assert "API key is missing" in result.output
    assert built == ["attempted"]
    assert _candidate_status(db_path, "cand-1") == "proposed"


def test_force_admits_idle_work_and_then_requires_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1", age_hours=0.0)])
    built = _install_missing_key(monkeypatch)

    result = _consolidate(*_base_args(db_path), "--force")

    assert result.exit_code == 2, result.output
    assert "consolidation model unavailable" in result.output
    assert built == ["attempted"]
    assert _candidate_status(db_path, "cand-1") == "proposed"


def test_force_without_candidates_needs_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [])
    built = _install_missing_key(monkeypatch)

    result = _consolidate(*_base_args(db_path), "--force")

    assert result.exit_code == 1, result.output
    assert "Consolidation: NO_RECENT_ROLLOUT" in result.output
    assert "force: no manual idle/rate-limit bypass was needed" in result.output
    assert built == []


def test_scope_mismatch_is_rejected_before_store_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    built = _install_missing_key(monkeypatch)

    result = _consolidate(
        "--session-id",
        "session-1",
        "--agent-id",
        "agent-1",
        "--target-scope",
        "agent:agent-2",
        "--db",
        str(db_path),
        "--force",
    )

    assert result.exit_code == 2, result.output
    assert "--target-scope must be 'agent:agent-1'" in result.output
    assert built == []


def test_store_errors_are_reported_without_a_model_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _install_missing_key(monkeypatch)
    broken_path = tmp_path / "not-a-database"
    broken_path.mkdir()

    unavailable = _consolidate(*_base_args(broken_path))
    assert unavailable.exit_code == 1, unavailable.output
    assert "memory store unavailable" in unavailable.output

    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])

    def broken_candidate_list(_store: Any, _options: Any) -> list[Any]:
        raise RuntimeError("candidate read exploded")

    monkeypatch.setattr(SQLiteMemoryStore, "candidate_list", broken_candidate_list)
    read_failed = _consolidate(*_base_args(db_path))
    rendered = _rendered(read_failed)
    assert read_failed.exit_code == 1, rendered
    assert "memory store read failed [STORE_READ_FAILED]" in rendered
    assert "model unavailable" not in rendered
    assert built == []


def test_admitted_run_builds_and_closes_the_model_handle_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1", age_hours=0.0)])
    client = _install_model(
        monkeypatch,
        [{"candidate_id": "cand-1", "action": "keep", "reasoning": "not yet"}],
    )

    result = _consolidate(*_base_args(db_path), "--force")

    assert result.exit_code == 0, result.output
    assert client.calls == 1
    assert client.closed == 1


def _refresh_candidate_while_building_the_model(
    monkeypatch: pytest.MonkeyPatch,
    db_path: Path,
    candidate_id: str,
    decisions: list[dict[str, str]],
) -> _MergeClient:
    """Make the preflight-admitted candidate recent during handle construction."""
    client = _MergeClient(decisions)
    handle = RuntimeLLMHandle(name="openai", model="test-primary", client=client)

    def build(_config: Any, _logger: Any) -> RuntimeLLMHandle:
        _reset_candidate(db_path, _candidate(candidate_id, age_hours=0.0))
        return handle

    monkeypatch.setattr(llm_factory, "build_runtime_llm_handle", build)
    return client


def test_force_still_bypasses_a_gate_that_appears_after_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _refresh_candidate_while_building_the_model(
        monkeypatch,
        db_path,
        "cand-1",
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    result = _consolidate(*_base_args(db_path), "--force", "--json")

    assert result.exit_code == 0, _rendered(result)
    payload = json.loads(result.stdout)
    assert payload["reason_code"] == "OK"
    assert payload["gate_bypassed_reason"] == "IDLE_GATE_NOT_MET"
    assert client.calls == 1
    assert client.closed == 1
    assert _candidate_status(db_path, "cand-1") == "promoted"


def test_without_force_a_gate_that_appears_after_preflight_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, [_candidate("cand-1")])
    client = _refresh_candidate_while_building_the_model(
        monkeypatch,
        db_path,
        "cand-1",
        [{"candidate_id": "cand-1", "action": "promote", "reasoning": "durable"}],
    )

    result = _consolidate(*_base_args(db_path), "--json")

    assert result.exit_code == 1, _rendered(result)
    payload = json.loads(result.stdout)
    assert payload["reason_code"] == "IDLE_GATE_NOT_MET"
    assert payload["gate_bypassed_reason"] is None
    assert client.calls == 0
    assert client.closed == 1
    assert _candidate_status(db_path, "cand-1") == "proposed"
