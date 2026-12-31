from collections.abc import Mapping
from typing import Any

from openminion.base.config import OpenMinionConfig
from openminion.cli.config import load_cli_manager_from_args
from openminion.modules.brain.paths import resolve_brain_sessions_db_path
from openminion.modules.session.runtime.factory import build_module_session_store
from openminion.modules.storage.engine import StorageEngineConfig
from openminion.modules.storage.runtime.sqlite import resolve_database_path


def resolve_status_session_id(store: Any, session_id: str) -> str:
    """Resolve a user-facing runtime session id to its brain conversation id.

    `sessions` and `status runs` read the runtime store under the user-facing
    id, while diagnostics read the brain store keyed as
    ``<session_id>::conv:<conversation>``. Keep exact matches (including
    internal ids) and otherwise map to the most recently updated backing
    conversation.
    """
    requested = str(session_id or "").strip()
    if not requested:
        return ""
    get_session = getattr(store, "get_session", None)
    if callable(get_session) and get_session(requested) is not None:
        return requested
    list_sessions = getattr(store, "list_sessions", None)
    if not callable(list_sessions):
        return requested
    prefix = f"{requested}::conv:"
    try:
        rows = list_sessions(limit=10_000)
    except TypeError:
        return requested
    for row in rows or []:
        if isinstance(row, Mapping):
            candidate = str(row.get("session_id") or row.get("id") or "").strip()
        else:
            candidate = str(
                getattr(row, "session_id", None) or getattr(row, "id", "") or ""
            ).strip()
        if candidate.startswith(prefix):
            return candidate
    return requested


def build_status_session_store(args: Any, config: OpenMinionConfig) -> Any:
    manager = load_cli_manager_from_args(args)
    storage_env = manager.env.snapshot()
    storage_env.setdefault("OPENMINION_HOME", str(manager.home_root))
    storage_env.setdefault("OPENMINION_DATA_ROOT", str(manager.data_root))
    storage_path = resolve_database_path(config.storage.path, env=storage_env)
    session_path = resolve_brain_sessions_db_path(storage_path=storage_path)
    return build_module_session_store(
        config=StorageEngineConfig(
            root_dir=session_path.parent,
            sqlite_path=session_path,
            fallback_root=session_path.parent,
            record_backend=config.storage.record_backend(),
            record_backend_options=config.storage.record_backend_options(),
        ),
        database_path=session_path,
        env=manager.env,
    )


__all__ = ["build_status_session_store", "resolve_status_session_id"]
