from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.base.memory_scope import scope_value, session_scope
from openminion.modules.memory.config import from_base_config
from openminion.modules.memory.errors import InvalidArgumentError
from openminion.modules.memory.models import MemoryScope
from openminion.modules.memory.service import MemoryService
from openminion.modules.memory.storage.base import ListQueryOptions
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore
from openminion.services.agent.memory.gateway_adapter import (
    MemoryServiceGatewayAdapter,
)

# A session id an application would choose for itself: `app:owner/repo`.
# The slash is outside the memory-scope character set.
SESSION_ID = "triage-minion:openminion/openminion"
MAPPED_SCOPE = "session:triage-minion:openminion_openminion.8d27e98df740337e"


@pytest.mark.parametrize(
    "session_id",
    [
        "plain-session",
        "my_session",
        "triage-minion:openminion",
        "owner.repo.v1",
        "run-2026-12-05T042622Z",
    ],
)
def test_session_scopes_the_grammar_accepts_are_unchanged(session_id: str) -> None:
    assert session_scope(session_id) == f"session:{session_id}"
    assert MemoryScope.parse(session_scope(session_id)).value == session_id


@pytest.mark.parametrize(
    "session_id",
    ["owner/repo", "with space", "café", "user@example.com", "a/b "],
)
def test_other_session_ids_map_to_a_parseable_scope(session_id: str) -> None:
    scope = session_scope(session_id)

    assert MemoryScope.parse(scope).is_session
    assert scope_value(scope.split(":", 1)[1]) == scope.split(":", 1)[1]


def test_mapping_is_stable_and_unique() -> None:
    assert session_scope(SESSION_ID) == MAPPED_SCOPE
    # The readable prefix alone would make these collide.
    assert session_scope("a/b") != session_scope("a b")
    assert session_scope("a/b") != session_scope("a_b")


def test_a_mapped_scope_never_collides_with_a_plain_one() -> None:
    assert session_scope("a/b").split(":", 1)[1] != "a_b"
    assert session_scope("a_b") == "session:a_b"


def test_an_empty_session_id_still_fails_to_form_a_scope() -> None:
    with pytest.raises(InvalidArgumentError):
        MemoryScope.parse(session_scope(""))


def _memory_config():
    cfg = from_base_config(
        base_config=OpenMinionConfig(),
        home_root=Path("/tmp/openminion-home"),
        data_root=Path("/tmp/openminion-data"),
    )
    return replace(
        cfg,
        candidate_learning=replace(
            cfg.candidate_learning,
            auto_extract_enabled=False,
            auto_extract_notify=False,
        ),
    )


def _adapter(tmp_path: Path) -> tuple[MemoryService, MemoryServiceGatewayAdapter]:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    service = MemoryService(store=store)
    adapter = MemoryServiceGatewayAdapter(
        service,
        agent_id="triage-agent",
        memory_config=_memory_config(),
        capsule_max_chars=2400,
    )
    return service, adapter


def test_session_id_outside_the_scope_charset_keeps_memory_available(
    tmp_path: Path,
) -> None:
    service, adapter = _adapter(tmp_path)
    adapter.record_turn(
        session_id=SESSION_ID,
        run_id="run-1",
        request_id="req-1",
        channel="console",
        target="go",
        user_message="remember: the staging deploy uses port 8081",
        assistant_message="Noted.",
    )

    capsule, meta = adapter.build_context_with_metadata(
        session_id=SESSION_ID,
        user_message="which port does staging deploy use?",
    )

    assert meta["memory_context_status"] == "healthy"
    assert "8081" in capsule
    records = service.list(ListQueryOptions(scopes=[MAPPED_SCOPE], limit=10))
    assert any("8081" in str(getattr(record, "content", "")) for record in records)
