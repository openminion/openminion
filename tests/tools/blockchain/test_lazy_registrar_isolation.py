from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from openminion.base.config.runtime.tools import (
    BlockchainToolRuntimeConfig,
    ToolRuntimeConfig,
)
from openminion.modules.tool.bootstrap import build_runtime_bootstrap

_REPO_SRC = str(Path(__file__).resolve().parents[3] / "src")

_BLOCK_WEB3_PRELUDE = """
import importlib.abc
import sys

class _BlockWeb3(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "web3" or fullname.startswith("web3."):
            raise ModuleNotFoundError("No module named 'web3'", name="web3")
        return None

sys.meta_path.insert(0, _BlockWeb3())
sys.modules.pop("web3", None)
"""


def _run_without_web3(script: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else _REPO_SRC
    )
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_WEB3_PRELUDE + "\n" + script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_sessctl_help_succeeds_without_web3() -> None:
    proc = _run_without_web3(
        """
from openminion.modules.session.cli import main
try:
    main(["--help"])
except SystemExit as exc:
    raise SystemExit(exc.code)
"""
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage: sessctl" in proc.stdout


def test_sessctl_list_and_retention_purge_succeed_without_web3(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    proc = _run_without_web3(
        f"""
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
from pathlib import Path
from unittest.mock import MagicMock

from openminion.base.config.env import EnvironmentConfig
from openminion.modules.session.cli import main
from openminion.modules.session.retention import (
    SessionRetentionPolicy,
    SessionRetentionService,
)
from openminion.modules.session.storage import SQLiteSessionStore
from openminion.tools.blockchain.preparations import purge_blockchain_session_records

root = Path({str(tmp_path)!r})
data_root = root / ".openminion"

assert main(["--home-root", str(root), "--data-root", str(data_root), "init"]) == 0
assert main(["--home-root", str(root), "--data-root", str(data_root), "list-sessions"]) == 0
assert main(["--home-root", str(root), "--data-root", str(data_root), "retention-dry-run"]) == 0

db_path = data_root / "session" / "sessions.db"
store = SQLiteSessionStore(str(db_path), artifactctl=MagicMock())
sid = store.create_session(session_id="sess-no-web3")
store.append_turn(sid, "user", "hello")
old_ts = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
store._record_store.update_rows(
    "sessions",
    {{"session_id": sid}},
    {{"updated_at": old_ts, "status": "closed"}},
)

env_cfg = EnvironmentConfig(
    values={{
        "OPENMINION_HOME": str(root),
        "OPENMINION_DATA_ROOT": str(data_root),
    }}
)
session_key = hashlib.sha256(sid.encode()).hexdigest()
record_root = data_root / "blockchain" / "sessions" / session_key
record_root.mkdir(parents=True, exist_ok=True)
(record_root / "latest.json").write_text("{{}}", encoding="utf-8")
assert record_root.exists()

service = SessionRetentionService(
    store,
    purge_session_records=partial(purge_blockchain_session_records, env=env_cfg),
)
plan = service.dry_run(
    policy=SessionRetentionPolicy(
        inactivity_ttl_seconds=1,
        closed_retention_seconds=1,
    )
)
result = service.purge(plan)
assert result["purged_session_count"] == 1
assert not record_root.exists()
print("PURGE_OK")
"""
    )
    assert proc.returncode == 0, proc.stderr
    assert "PURGE_OK" in proc.stdout


def test_accessing_blockchain_registrar_without_web3_raises_module_not_found() -> None:
    proc = _run_without_web3(
        """
import openminion.tools.blockchain as blockchain_pkg

assert "REGISTRAR" in blockchain_pkg.__all__
try:
    _ = blockchain_pkg.REGISTRAR
except ModuleNotFoundError as exc:
    assert exc.name == "web3"
    print("RAISED_MODULE_NOT_FOUND")
else:
    raise AssertionError("Expected ModuleNotFoundError when accessing REGISTRAR")
"""
    )
    assert proc.returncode == 0, proc.stderr
    assert "RAISED_MODULE_NOT_FOUND" in proc.stdout


def test_blockchain_registrar_discovery_works_when_web3_available(
    monkeypatch, tmp_path: Path
) -> None:
    if "web3" not in sys.modules:
        try:
            import web3  # noqa: F401
        except ModuleNotFoundError:
            fake_web3 = ModuleType("web3")
            fake_web3.Web3 = type("Web3", (), {})
            fake_exceptions = ModuleType("web3.exceptions")
            fake_exceptions.Web3Exception = Exception
            monkeypatch.setitem(sys.modules, "web3", fake_web3)
            monkeypatch.setitem(sys.modules, "web3.exceptions", fake_exceptions)

    import openminion.tools.blockchain as blockchain_pkg

    registrar = blockchain_pkg.REGISTRAR
    assert registrar is not None

    cfg = SimpleNamespace(
        runtime=SimpleNamespace(
            tools=ToolRuntimeConfig(
                blockchain=BlockchainToolRuntimeConfig(
                    enabled=True,
                    rpc_url="http://127.0.0.1:8545",
                    chain_id=31337,
                )
            )
        ),
        mcp_servers=None,
        tool_selection=None,
    )
    bootstrap = build_runtime_bootstrap(
        config=cfg,
        workspace_root=tmp_path,
        run_root=tmp_path / "run",
        strict=False,
    )
    assert {
        name for name in bootstrap.registry.list() if name.startswith("blockchain.")
    } == {
        "blockchain.debug",
        "blockchain.inspect",
        "blockchain.resolve_contract",
        "blockchain.prepare_transaction",
        "blockchain.send_transaction",
    }
