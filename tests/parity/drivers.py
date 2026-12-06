"""Parity drivers for the cross-surface harness.

Each driver owns a temporary home and data root and receives the same echo
provider config content (only the storage path differs so the stores stay
isolated). CLI runs one ``python -m openminion`` subprocess per command; SDK and
HTTP stay in-process against the public runtime surfaces. HTTP hosting reuses
the same handler class the shipped server builds; no production import changes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import quote
from urllib.request import Request, urlopen

from openminion import Agent, AgentRunResult
from openminion.api.queries import list_session_messages
from openminion.api.runtime import APIRuntime
from openminion.api.server import build_api_server
from openminion.base.config import OpenMinionConfig, save_config
from tests._csc_fixtures import _csc_install_default_agent

DEFAULT_CHANNEL = "console"
_CLI_TIMEOUT_S = 180
_HTTP_TIMEOUT_S = 180


class UnsupportedSurface(RuntimeError):
    """Raised when a surface does not expose a requested parity fact."""


@dataclass(frozen=True)
class TurnObservation:
    """One completed run as reported by a surface."""

    ok: bool
    session_id: str
    agent: str
    run_state: str
    final_text: str


@dataclass(frozen=True)
class MessageObservation:
    """One persisted session message as reported by a surface."""

    session_id: str
    role: str
    content: str


@dataclass(frozen=True)
class SessionSummaryObservation:
    """Lifecycle summary for one session, where the surface exposes it."""

    session_id: str
    status: str
    agent: str
    message_count: int


def _driver_roots(root: Path) -> tuple[Path, Path, Path]:
    home_root = root / "home"
    data_root = root / "data"
    home_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    config_path = root / "agents.json"
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    config.runtime.log_level = "ERROR"
    config.runtime.process_mode = "single-process"
    config.runtime.daemon_auto_start = False
    config.storage.path = str(data_root / "state" / "parity.db")
    save_config(config, str(config_path))
    return home_root, data_root, config_path


class ParityDriver(Protocol):
    """One surface driver for the shared parity scenario."""

    name: str

    def __enter__(self) -> "ParityDriver": ...

    def __exit__(self, *_exc_info: object) -> None: ...

    def run_turn(self, prompt: str, *, session_id: str) -> TurnObservation: ...

    def messages(self, session_id: str) -> list[MessageObservation]: ...

    def session_count(self) -> int: ...

    def session_summary(self, session_id: str) -> SessionSummaryObservation: ...

    def config_payload(self) -> dict[str, Any]: ...


class _TemporaryDriver:
    """Own one temporary config, home root and data root pair."""

    name = ""

    def __init__(self, root: Path) -> None:
        self._home_root, self._data_root, self._config_path = _driver_roots(root)

    def config_payload(self) -> dict[str, Any]:
        """Return the saved config for the same-content assertion."""
        return cast(
            dict[str, Any], json.loads(self._config_path.read_text(encoding="utf-8"))
        )


class CliDriver(_TemporaryDriver):
    """Drive one temporary CLI install through ``python -m openminion``."""

    name = "cli"

    def __enter__(self) -> "CliDriver":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        return None

    def _invoke(self, argv: list[str]) -> Any:
        env = dict(os.environ)
        env["OPENMINION_HOME"] = str(self._home_root)
        env["OPENMINION_DATA_ROOT"] = str(self._data_root)
        env["NO_COLOR"] = "1"
        # The subprocess must import the checkout under test, not whatever
        # editable install the surrounding environment happens to resolve.
        repo_src = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = os.pathsep.join(
            [repo_src] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "openminion",
                "--config",
                str(self._config_path),
                *argv,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=_CLI_TIMEOUT_S,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"CLI {' '.join(argv)} exited {completed.returncode}: "
                f"{completed.stderr.strip()[-800:]}"
            )
        return json.loads(completed.stdout)

    def run_turn(self, prompt: str, *, session_id: str) -> TurnObservation:
        payload = self._invoke(
            [
                "run",
                prompt,
                "--session",
                session_id,
                "--runtime-source",
                "inproc",
                "--json",
            ]
        )
        turn = payload["turn"]
        return TurnObservation(
            ok=bool(payload.get("ok")),
            session_id=str(turn.get("session_id", "")),
            agent=str(turn.get("agent_id", "")),
            run_state=str(turn.get("run_state", "")),
            final_text=str(turn.get("body", "")),
        )

    def messages(self, session_id: str) -> list[MessageObservation]:
        # CLI has no `sessions messages` verb; its message view is the timeline
        # summary, which truncates at 160 chars and collapses whitespace. The
        # parity fixture keeps messages short, so the projection stays exact.
        payload = self._invoke(["sessions", "timeline", session_id, "--json"])
        entries = payload.get("entries") or []
        return [
            MessageObservation(
                session_id=str(payload.get("session_id", "")),
                role=str(entry.get("actor", "")),
                content=str(entry.get("summary", "")),
            )
            for entry in entries
            if entry.get("kind") == "message"
        ]

    def session_count(self) -> int:
        payload = self._invoke(["sessions", "list", "--json"])
        return len(payload)

    def session_summary(self, session_id: str) -> SessionSummaryObservation:
        payload = self._invoke(["sessions", "show", session_id, "--json"])
        return SessionSummaryObservation(
            session_id=str(payload.get("id", "")),
            status=str(payload.get("status", "")),
            agent=str(payload.get("agent", "")),
            message_count=int(payload.get("turns", 0)),
        )


class SdkDriver(_TemporaryDriver):
    """Drive the public Python runtime: ``APIRuntime`` plus ``Agent``."""

    name = "sdk"

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self._runtime: APIRuntime | None = None

    def __enter__(self) -> "SdkDriver":
        self._runtime = APIRuntime.from_config_path(
            str(self._config_path),
            home_root=self._home_root,
            data_root=self._data_root,
        )
        return self

    def __exit__(self, *_exc_info: object) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    def _require_runtime(self) -> APIRuntime:
        if self._runtime is None:
            raise RuntimeError("SDK driver is not started")
        return self._runtime

    def run_turn(self, prompt: str, *, session_id: str) -> TurnObservation:
        agent: Agent[str, str] = Agent(runtime=self._require_runtime())
        result: AgentRunResult[str] = agent.run(
            prompt,
            session_id=session_id,
            timeout_seconds=_CLI_TIMEOUT_S,
        )
        metadata = dict(result.metadata or {})
        return TurnObservation(
            ok=bool(result.text),
            session_id=str(result.session_id or metadata.get("session_id", "")),
            agent=str(metadata.get("agent", "")),
            run_state=str(result.run_state or metadata.get("run_state", "")),
            final_text=result.text,
        )

    def messages(self, session_id: str) -> list[MessageObservation]:
        payload = list_session_messages(
            None,
            session_id=session_id,
            runtime=self._require_runtime(),
        )
        session_id_value = str((payload.get("session") or {}).get("id", ""))
        return [
            MessageObservation(
                session_id=str(item.get("session_id") or session_id_value),
                role=str(item.get("role", "")),
                content=str(item.get("body", "")),
            )
            for item in payload.get("messages") or []
        ]

    def session_count(self) -> int:
        raise UnsupportedSurface(
            "SDK has no public session list query; only runtime-internal "
            "runtime.sessions.list_sessions exposes it."
        )

    def session_summary(self, session_id: str) -> SessionSummaryObservation:
        raise UnsupportedSurface(
            "SDK has no public single-session summary query; only the internal "
            "runtime.sessions store exposes the row."
        )


class HttpDriver(_TemporaryDriver):
    """Drive the real loopback API server on an ephemeral port."""

    name = "http"

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._base_url = ""

    def __enter__(self) -> "HttpDriver":
        self._server = build_api_server(
            str(self._config_path),
            "127.0.0.1",
            0,
            home_root=self._home_root,
            data_root=self._data_root,
        )
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._base_url = f"http://127.0.0.1:{self._server.server_port}"
        return self

    def __exit__(self, *_exc_info: object) -> None:
        try:
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
            if self._thread is not None:
                self._thread.join(timeout=10)
        finally:
            self._server = None
            self._thread = None

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(
            self._base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=_HTTP_TIMEOUT_S) as response:
                return json.loads(response.read())
        except Exception as exc:  # noqa: BLE001 - propagated with the surface detail
            raise RuntimeError(f"HTTP {method} {path} failed: {exc}") from exc

    def run_turn(self, prompt: str, *, session_id: str) -> TurnObservation:
        payload = self._request(
            "POST",
            "/v1/turn",
            # Default delivery keeps the second turn a real turn: with
            # deliver=false the runtime replays the pending outbound response,
            # while CLI and SDK execute the second turn (reported as a gap).
            {"message": prompt, "session_id": session_id},
        )
        turn = payload["turn"]
        metadata = dict(turn.get("metadata") or {})
        return TurnObservation(
            ok=bool(payload.get("ok")),
            session_id=str(
                (payload.get("meta") or {}).get("session_id")
                or metadata.get("session_id", "")
            ),
            agent=str(metadata.get("agent", "")),
            run_state=str(metadata.get("run_state", "")),
            final_text=str(turn.get("final_text", "")),
        )

    def messages(self, session_id: str) -> list[MessageObservation]:
        payload = self._request(
            "GET",
            f"/sessions/{quote(session_id, safe='')}/messages",
        )
        session_id_value = str((payload.get("session") or {}).get("id", ""))
        return [
            MessageObservation(
                session_id=str(item.get("session_id") or session_id_value),
                role=str(item.get("role", "")),
                content=str(item.get("body", "")),
            )
            for item in payload.get("messages") or []
        ]

    def session_count(self) -> int:
        raise UnsupportedSurface(
            "HTTP has no session list route; only /sessions/{id}/messages, "
            "/events and /runs are exposed."
        )

    def session_summary(self, session_id: str) -> SessionSummaryObservation:
        raise UnsupportedSurface(
            "HTTP has no single-session summary route; the session object only "
            "travels inside the messages payload."
        )
