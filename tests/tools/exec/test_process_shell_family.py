from __future__ import annotations

import io
import signal
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

import openminion.tools.exec.process as process
from openminion.tools.exec.process import ShellFamily


def test_select_shell_windows_prefers_powershell(monkeypatch) -> None:
    monkeypatch.setattr(process, "_is_windows_platform", lambda: True)

    def _fake_which(candidate: str) -> str | None:
        if candidate == "pwsh":
            return r"C:\Program Files\PowerShell\7\pwsh.exe"
        return None

    monkeypatch.setattr(process.shutil, "which", _fake_which)

    argv, shell_family = process._select_shell("echo hi")

    assert shell_family == ShellFamily.POWERSHELL
    assert argv == [
        r"C:\Program Files\PowerShell\7\pwsh.exe",
        "-NoLogo",
        "-NoProfile",
        "-Command",
        "echo hi",
    ]


def test_select_shell_windows_falls_back_to_cmd(monkeypatch) -> None:
    monkeypatch.setattr(process, "_is_windows_platform", lambda: True)
    monkeypatch.setattr(process.shutil, "which", lambda _candidate: None)

    argv, shell_family = process._select_shell("echo hi")

    assert shell_family == ShellFamily.CMD
    assert argv == ["cmd.exe", "/c", "echo hi"]


def test_resolve_shell_family_uses_selector(monkeypatch) -> None:
    monkeypatch.setattr(
        process,
        "_select_shell",
        lambda _command: (["dummy"], ShellFamily.CMD),
    )

    assert process.resolve_shell_family() == ShellFamily.CMD


@pytest.fixture
def session():
    child = Mock(spec=subprocess.Popen)
    child.pid = 12345
    child.poll.return_value = None
    return process.SessionRecord(
        session_id="session",
        agent_id="agent",
        command="echo hi",
        cwd=".",
        host="gateway",
        shell_family="powershell",
        use_pty=False,
        timeout_s=60,
        started_at_unix=time.time(),
        deadline_unix=time.time() + 60,
        process=child,
    )


@pytest.mark.parametrize("signal_name", ["TERM", "KILL", "SIGKILL", "INT", "unknown"])
def test_windows_termination_does_not_resolve_posix_signals(
    monkeypatch, session, signal_name
):
    monkeypatch.setattr(process, "_is_windows_platform", lambda: True)
    monkeypatch.delattr(process.signal, "SIGKILL", raising=False)
    manager = process.ProcessManager()

    manager._terminate_locked(session, signal_name=signal_name)

    session.process.terminate.assert_called_once_with()
    session.process.send_signal.assert_not_called()
    session.process.kill.assert_not_called()
    assert session.killed is True


@pytest.mark.parametrize("group_error", [None, ProcessLookupError()])
def test_posix_termination_preserves_group_signal(monkeypatch, session, group_error):
    monkeypatch.setattr(process, "_is_windows_platform", lambda: False)
    resolve_signal = Mock(return_value=signal.SIGTERM)
    monkeypatch.setattr(process, "_resolve_signal", resolve_signal)
    killpg = Mock(side_effect=group_error)
    monkeypatch.setattr(process.os, "killpg", killpg, raising=False)
    manager = process.ProcessManager()

    manager._terminate_locked(session, signal_name="TERM")

    resolve_signal.assert_called_once_with("TERM")
    killpg.assert_called_once_with(session.process.pid, signal.SIGTERM)
    if group_error is None:
        session.process.send_signal.assert_not_called()
    else:
        session.process.send_signal.assert_called_once_with(signal.SIGTERM)
    session.process.terminate.assert_not_called()
    assert session.killed is True


@pytest.mark.parametrize("operation", ["kill", "timeout", "reset"])
def test_windows_session_cleanup_without_sigkill(monkeypatch, session, operation):
    monkeypatch.setattr(process, "_is_windows_platform", lambda: True)
    monkeypatch.delattr(process.signal, "SIGKILL", raising=False)
    child = session.process
    child.terminate.side_effect = lambda: setattr(child.poll, "return_value", 1)
    stream = io.BytesIO()
    session.stdin_pipe = stream
    manager = process.ProcessManager()
    manager._sessions[session.session_id] = session

    if operation == "reset":
        manager._reset_for_tests()
        assert manager._sessions == {}
    elif operation == "timeout":
        session.deadline_unix = 0
        assert manager.snapshot(session_id="session", agent_id="agent") is session
        assert session.timed_out is True
    else:
        assert manager.kill(
            session_id="session", agent_id="other", signal_name="KILL"
        ) == (
            False,
            "session not found",
            None,
        )
        child.terminate.assert_not_called()
        ok, message, entry = manager.kill(
            session_id="session", agent_id="agent", signal_name="KILL"
        )
        assert (ok, message, entry) == (True, "session terminated", session)
        assert manager.clear(session_id="session", agent_id="agent") == (
            True,
            "session cleared",
        )
    child.terminate.assert_called_once_with()
    assert stream.closed
    assert session.stdin_pipe is None
    assert session.process is None
    assert session.killed


def test_reset_terminates_native_child_and_closes_stdin(session):
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    session.process = child
    session.stdin_pipe = child.stdin
    manager = process.ProcessManager()
    manager._sessions[session.session_id] = session
    try:
        manager._reset_for_tests()
        assert child.wait(timeout=3) != 0
        assert child.stdin.closed
        assert manager._sessions == {}
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)


@pytest.mark.parametrize("windows", [False, True])
def test_process_environment_preserves_windows_lookup_and_overlay(monkeypatch, windows):
    monkeypatch.setattr(process, "_is_windows_platform", lambda: windows)
    monkeypatch.setenv("SystemRoot", "system-root")
    monkeypatch.setenv("PATHEXT", ".EXE;.CMD")
    monkeypatch.setenv("SSH_AUTH_SOCK", "agent-socket")
    monkeypatch.setenv("UNRELATED_SECRET", "not-inherited")
    monkeypatch.delenv("OPENMINION_SUBPROCESS_ENV_ALLOW", raising=False)
    monkeypatch.setattr(
        process, "_select_shell", lambda command: (["shell", command], ShellFamily.CMD)
    )
    child = Mock(stdin=None, stdout=None, stderr=None)
    child.poll.return_value = 0
    popen = Mock(return_value=child)
    monkeypatch.setattr(process.subprocess, "Popen", popen)
    manager = process.ProcessManager()

    for overlay in ({}, {"PATHEXT": ".EXE"}, {"pathext": ".EXE"}):
        manager.start(
            agent_id="agent",
            command="echo hi",
            cwd=".",
            env=overlay,
            use_pty=False,
            timeout_s=5,
            host="gateway",
        )
        environment = popen.call_args.kwargs["env"]
        assert environment.get("SystemRoot") == ("system-root" if windows else None)
        lookup_keys = [key for key in environment if key.upper() == "PATHEXT"]
        assert len(lookup_keys) == int(windows or bool(overlay))
        if lookup_keys:
            assert environment[lookup_keys[0]] == (".EXE" if overlay else ".EXE;.CMD")
        assert "SSH_AUTH_SOCK" not in environment
        assert "UNRELATED_SECRET" not in environment


def test_process_pipes_do_not_block_input_or_lose_output(monkeypatch, tmp_path):
    code = (
        "import os, sys, threading\n"
        "timer = threading.Timer(5, lambda: os._exit(2))\n"
        "timer.start()\n"
        "sys.stdout.buffer.write(b'ready\\n')\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.buffer.write(b'waiting\\n')\n"
        "sys.stderr.buffer.flush()\n"
        "line = sys.stdin.buffer.readline()\n"
        "sys.stdout.buffer.write(line)\n"
        "sys.stdout.buffer.flush()\n"
        "timer.cancel()\n"
    )
    monkeypatch.setattr(
        process,
        "_select_shell",
        lambda _command: ([sys.executable, "-c", code], ShellFamily.UNKNOWN),
    )
    manager = process.ProcessManager()
    try:
        entry = manager.start(
            agent_id="agent",
            command="probe",
            cwd=str(tmp_path),
            env={},
            use_pty=False,
            timeout_s=10,
            host="gateway",
        )
        assert entry.exit_code is None
        ok, _message = manager.send_input(
            session_id=entry.session_id, agent_id="agent", payload=b"finish\n"
        )
        assert ok
        assert manager.wait(
            session_id=entry.session_id, agent_id="agent", wait_seconds=3
        )
        assert entry.exit_code == 0
        assert bytes(entry.stdout_buffer) == b"ready\nfinish\n"
        assert bytes(entry.stderr_buffer) == b"waiting\n"
        assert entry.process is None
        assert entry.stdin_pipe is None
        assert entry.stdout_pipe is None
        assert entry.stderr_pipe is None
    finally:
        manager._reset_for_tests()
