"""`memctl consolidate` over the real cycle, SQLite store and audit sink.

The model provider factory is replaced with a controlled client. Every other
owner is the command's real path: the canonical memctl app, the memory config
loader, the memory service, the SQLite store and its audit sink, and
`run_consolidation_cycle`.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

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


@pytest.fixture(autouse=True)
def isolated_openminion_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("OPENMINION_GENERATED_ROOT", str(tmp_path / "generated"))


class _MergeClient:
    def __init__(self, decisions: list[dict[str, str]]) -> None:
        self._decisions = list(decisions)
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
        self.models.append(requested_model)
        self.calls += 1
        return LLMResponse(
            ok=True,
            provider="echo",
            model=requested_model,
            output_text="reviewed",
            memory_consolidation={"decisions": list(self._decisions)},
            assistant_messages=[],
            tool_calls=[],
        )


def _install_model(
    monkeypatch: pytest.MonkeyPatch,
    decisions: list[dict[str, str]],
    *,
    model: str = "test-primary",
) -> _MergeClient:
    client = _MergeClient(decisions)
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
    assert client.closed == 1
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
    assert "bypassed idle/rate-limit gate (IDLE_GATE_NOT_MET)" in result.output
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
    assert "force: no idle/rate-limit bypass was needed" in result.output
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
    assert "--target-scope" in result.output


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


def test_memory_cli_file_stays_under_the_1000_line_ceiling() -> None:
    lines = Path(memory_cli.__file__).read_text(encoding="utf-8").splitlines()

    assert len(lines) < 1000
