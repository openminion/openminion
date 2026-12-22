from __future__ import annotations

from typing import Any

from openminion.cli.commands.status.session_store import resolve_status_session_id


class _Store:
    def __init__(self, session_ids: list[str]) -> None:
        self._session_ids = list(session_ids)

    def get_session(self, session_id: str) -> Any:
        return {"session_id": session_id} if session_id in self._session_ids else None

    def list_sessions(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return [{"session_id": item} for item in self._session_ids[:limit]]


class _ExactOnlyStore:
    def get_session(self, session_id: str) -> Any:
        return {"session_id": session_id} if session_id == "exact" else None


def test_resolve_status_session_id_maps_runtime_id_to_brain_conversation() -> None:
    store = _Store(
        [
            "probe-session::conv:probe-session:new",
            "probe-session::conv:probe-session:old",
            "other::conv:other:1",
        ]
    )

    assert (
        resolve_status_session_id(store, "probe-session")
        == "probe-session::conv:probe-session:new"
    )


def test_resolve_status_session_id_preserves_exact_and_unknown_ids() -> None:
    store = _Store(["probe-session::conv:probe-session:abc"])

    assert (
        resolve_status_session_id(store, "probe-session::conv:probe-session:abc")
        == "probe-session::conv:probe-session:abc"
    )
    assert resolve_status_session_id(store, "missing") == "missing"


def test_resolve_status_session_id_handles_missing_discovery_api_and_blank() -> None:
    store = _ExactOnlyStore()

    assert resolve_status_session_id(store, "exact") == "exact"
    assert resolve_status_session_id(store, "runtime-session") == "runtime-session"
    assert resolve_status_session_id(store, "") == ""
