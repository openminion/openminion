"""Run local development tests in a disposable macOS sandbox."""

import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


_SANDBOX = "/usr/bin/sandbox-exec"
_PROFILE = """
(version 1)
(deny default)
(allow process-exec process-fork sysctl-read file-read-metadata file-map-executable)
(allow file-read*
    (literal "/") (literal "/dev/random") (literal "/dev/urandom")
    (subpath "/System") (subpath "/bin") (subpath "/usr/bin")
    (subpath "/usr/lib") (subpath "/usr/share")
    (subpath "/opt/homebrew/Cellar") (subpath "/opt/homebrew/opt")
    (subpath (param "VENV"))
    (literal (param "REPO"))
    (subpath (string-append (param "REPO") "/src"))
    (subpath (string-append (param "REPO") "/tests")))
(allow file-read* file-write* (literal "/dev/null") (subpath (param "ROOT")))
"""


def run_isolated_development(
    root: Path, script: str
) -> subprocess.CompletedProcess[str]:
    repo = Path(__file__).resolve().parents[2]
    root = root.resolve()
    home = root / "home"
    home.mkdir(parents=True)
    sentinel = repo / "pyproject.toml"
    with socket.create_server(("127.0.0.1", 0)) as listener:
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2):
            listener.accept()[0].close()
        return subprocess.run(
            [
                _SANDBOX,
                "-D",
                f"ROOT={root}",
                "-D",
                f"REPO={repo}",
                "-D",
                f"VENV={sys.prefix}",
                "-p",
                _PROFILE,
                sys.executable,
                "-BPc",
                "from tests.task.development import check_isolation\n"
                "check_isolation()\n" + script,
                str(sentinel),
                str(address[1]),
            ],
            cwd=root,
            env={
                "HOME": str(home),
                "TMPDIR": str(home),
                "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
                "PYTHONPATH": os.pathsep.join((str(repo / "src"), str(repo))),
            },
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )


def check_isolation() -> None:
    sentinel, port = sys.argv[1:]
    assert "DEVELOPMENT_SENTINEL" not in os.environ
    assert "SSH_AUTH_SOCK" not in os.environ
    assert "OPENMINION_TOOL_EXEC_ENABLE_HOST_EXEC" not in os.environ
    with pytest.raises(PermissionError):
        Path(sentinel).read_bytes()
    with pytest.raises(PermissionError), socket.socket() as client:
        client.settimeout(2)
        client.connect(("127.0.0.1", int(port)))


if __name__ == "__main__":
    check_isolation()
    print("access denied")
