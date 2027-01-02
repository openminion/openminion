"""Stdio transport reads on the polled path, used where select() rejects pipes."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import select
import signal
import sys
import threading
import time
from typing import Any

import pytest

from openminion.base.config.mcp import MCPServerConfig
from openminion.tools.mcp import transport as transport_module
from openminion.tools.mcp.transport import (
    MCPServerUnavailableError,
    MCPTimeoutError,
    StdioMCPTransport,
)

_SERVER = """
import json, os, subprocess, sys, time

def write(text):
    sys.stdout.write(text)
    sys.stdout.flush()

for line in sys.stdin:
    message = json.loads(line)
    method = message["method"]
    if method == "never":
        continue
    result = {"echo": method}
    if method == "spawn":
        result["descendant"] = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=sys.stdout,
            stderr=subprocess.DEVNULL,
        ).pid
    body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\\n"
    if method == "split":
        write(body[:7])
        time.sleep(0.3)
        body = body[7:]
    write(body)
    if method == "exit":
        break
    if method == "close-stdout":
        os.close(1)
        for _ in sys.stdin:
            pass
"""


@pytest.fixture
def transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[StdioMCPTransport]:
    if os.name != "nt":
        monkeypatch.setattr(transport_module, "_stdout_needs_polling", lambda: True)
        monkeypatch.setattr(
            transport_module,
            "_pipe_read_is_ready",
            lambda fd: bool(select.select([fd], [], [], 0)[0]),
        )
    script = tmp_path / "server.py"
    script.write_text(_SERVER, encoding="utf-8")
    transport = StdioMCPTransport(
        MCPServerConfig(
            name="polled", command=[sys.executable, str(script)], trusted=True
        )
    )
    yield transport
    transport.close()


def _request(
    transport: StdioMCPTransport, method: str, *, timeout_seconds: float = 10
) -> dict[str, Any]:
    return transport.request(method=method, params={}, timeout_seconds=timeout_seconds)


def test_polled_stdout_round_trips_across_restart(transport: StdioMCPTransport) -> None:
    for _ in range(2):
        assert _request(transport, "ping")["echo"] == "ping"
        assert _request(transport, "split")["echo"] == "split"
        transport.close()


def test_polled_stdout_routes_concurrent_responses(
    transport: StdioMCPTransport,
) -> None:
    methods = [f"call-{index}" for index in range(20)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(lambda method: _request(transport, method), methods)
        )
    assert [result["echo"] for result in results] == methods


def test_polled_stdout_keeps_the_deadline(transport: StdioMCPTransport) -> None:
    transport.start()
    started = time.monotonic()
    with pytest.raises(MCPTimeoutError):
        _request(transport, "never", timeout_seconds=0.5)
    assert 0.5 <= time.monotonic() - started < 2


@pytest.mark.parametrize("method", ["exit", "close-stdout"])
def test_polled_stdout_reports_eof_without_waiting(
    transport: StdioMCPTransport, method: str
) -> None:
    _request(transport, method)
    for _ in range(2):
        started = time.monotonic()
        # request() would restart a server that exited, so read directly.
        with pytest.raises(MCPServerUnavailableError):
            transport._read_message(deadline=started + 5)
        assert time.monotonic() - started < 2


def test_close_retains_no_reader_when_a_descendant_holds_stdout(
    transport: StdioMCPTransport,
) -> None:
    threads = set(threading.enumerate())
    descendants = []
    try:
        for _ in range(2):
            descendants.append(_request(transport, "spawn")["descendant"])
            transport.close()
            assert set(threading.enumerate()) <= threads
    finally:
        for pid in descendants:
            os.kill(pid, signal.SIGTERM)
