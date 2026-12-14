"""The stdio transport's thread-based stdout reader (used on Windows, where select() rejects pipes)."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from openminion.base.config.mcp import MCPServerConfig
from openminion.tools.mcp import transport as transport_module
from openminion.tools.mcp.transport import (
    MCPServerUnavailableError,
    MCPTimeoutError,
    StdioMCPTransport,
)

_ECHO_SERVER = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "never":
        continue
    if "id" in msg:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"echo": msg["method"]}}) + "\\n")
        sys.stdout.flush()
    if msg.get("method") == "exit":
        break
"""


@pytest.fixture
def reader_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport_module, "_stdout_needs_reader_thread", lambda: True)


def _transport(tmp_path: Path) -> StdioMCPTransport:
    script = tmp_path / "echo_server.py"
    script.write_text(_ECHO_SERVER, encoding="utf-8")
    return StdioMCPTransport(
        MCPServerConfig(
            name="Echo", command=[sys.executable, str(script)], trusted=True
        )
    )


def test_reader_thread_round_trips_requests(
    tmp_path: Path, reader_thread: None
) -> None:
    transport = _transport(tmp_path)
    transport.start()
    try:
        assert transport._stdout_queue is not None
        assert (
            transport.request(method="ping", params={}, timeout_seconds=10)["echo"]
            == "ping"
        )
        assert (
            transport.request(method="tools/list", params={}, timeout_seconds=10)[
                "echo"
            ]
            == "tools/list"
        )
    finally:
        transport.close()
    assert transport._stdout_thread is None


def test_reader_thread_keeps_the_timeout(tmp_path: Path, reader_thread: None) -> None:
    transport = _transport(tmp_path)
    transport.start()
    try:
        with pytest.raises(MCPTimeoutError):
            transport.request(method="never", params={}, timeout_seconds=0.5)
    finally:
        transport.close()


def test_reader_thread_reports_a_closed_stdout(
    tmp_path: Path, reader_thread: None
) -> None:
    transport = _transport(tmp_path)
    transport.start()
    try:
        transport.request(method="exit", params={}, timeout_seconds=10)
        with pytest.raises(MCPServerUnavailableError):
            transport.request(method="ping", params={}, timeout_seconds=5)
    finally:
        transport.close()


_SPLIT_SERVER = """
import json, os, sys, time
closed = False
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg or closed:
        continue
    body = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"echo": msg["method"]}}) + "\\n"
    if msg.get("method") == "split":
        sys.stdout.write(body[:7])
        sys.stdout.flush()
        time.sleep(0.3)
        sys.stdout.write(body[7:])
    else:
        sys.stdout.write(body)
    sys.stdout.flush()
    if msg.get("method") == "close-stdout":
        closed = True
        sys.stdout.close()
        try:
            os.close(1)
        except OSError:
            pass
"""


def _server_transport(tmp_path: Path, source: str, name: str) -> StdioMCPTransport:
    script = tmp_path / f"{name}.py"
    script.write_text(source, encoding="utf-8")
    return StdioMCPTransport(
        MCPServerConfig(name=name, command=[sys.executable, str(script)], trusted=True)
    )


def test_reader_thread_reassembles_a_frame_split_across_reads(
    tmp_path: Path, reader_thread: None
) -> None:
    transport = _server_transport(tmp_path, _SPLIT_SERVER, "Split")
    transport.start()
    try:
        assert (
            transport.request(method="split", params={}, timeout_seconds=10)["echo"]
            == "split"
        )
        assert (
            transport.request(method="ping", params={}, timeout_seconds=10)["echo"]
            == "ping"
        )
    finally:
        transport.close()


def test_reader_thread_end_of_stdout_stays_final(
    tmp_path: Path, reader_thread: None
) -> None:
    transport = _server_transport(tmp_path, _SPLIT_SERVER, "Closer")
    transport.start()
    try:
        transport.request(method="close-stdout", params={}, timeout_seconds=10)
        # The server is still running with its stdout closed: every later read reports the closed pipe
        # at once instead of waiting for the timeout.
        for _ in range(2):
            started = time.monotonic()
            with pytest.raises(MCPServerUnavailableError):
                transport.request(method="ping", params={}, timeout_seconds=5)
            assert time.monotonic() - started < 2
    finally:
        transport.close()


def test_reader_thread_restarts_with_a_fresh_reader(
    tmp_path: Path, reader_thread: None
) -> None:
    transport = _transport(tmp_path)
    transport.start()
    first = transport._stdout_thread
    assert (
        transport.request(method="ping", params={}, timeout_seconds=10)["echo"]
        == "ping"
    )
    transport.close()
    assert first is not None and not first.is_alive()
    transport.start()
    try:
        assert transport._stdout_thread is not first
        assert (
            transport.request(method="ping", params={}, timeout_seconds=10)["echo"]
            == "ping"
        )
    finally:
        transport.close()


def test_reader_thread_buffer_is_bounded_and_stops_when_full(tmp_path: Path) -> None:
    flood = tmp_path / "flood.py"
    flood.write_text(
        "import sys, time\nsys.stdout.write('x' * (4 * 1024 * 1024))\nsys.stdout.flush()\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, str(flood)],
        stdout=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        bufsize=0,
    )
    sink: queue.Queue[bytes | OSError] = queue.Queue(
        maxsize=transport_module._STDOUT_QUEUE_CHUNKS
    )
    stop = threading.Event()
    pump = threading.Thread(
        target=StdioMCPTransport._pump_stdout, args=(process, sink, stop), daemon=True
    )
    try:
        pump.start()
        deadline = time.monotonic() + 10
        while not sink.full() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sink.full()
        time.sleep(0.3)
        assert sink.qsize() == transport_module._STDOUT_QUEUE_CHUNKS
        stop.set()
        pump.join(timeout=2)
        assert not pump.is_alive()
    finally:
        process.kill()
        process.wait(timeout=5)
