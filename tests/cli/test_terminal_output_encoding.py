"""Tests for the process-owned CLI terminal encoding boundary."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import TextIO, cast

import pytest

from openminion.cli import main as cli_main
from openminion.cli.presentation.json_output import print_json_payload


class _ControlledTextStream(io.TextIOWrapper):
    def __init__(self, *, encoding: str, is_tty: bool, errors: str = "strict") -> None:
        self._raw_buffer = io.BytesIO()
        super().__init__(
            self._raw_buffer,
            encoding=encoding,
            errors=errors,
            newline="\n",
            write_through=True,
        )
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty

    def captured_bytes(self) -> bytes:
        self.flush()
        return self._raw_buffer.getvalue()


class _NoReconfigureStream:
    def __init__(self, *, is_tty: bool = True) -> None:
        self._is_tty = is_tty
        self.encoding = "cp936"
        self.errors = "strict"
        self.chunks: list[str] = []

    def isatty(self) -> bool:
        return self._is_tty

    def write(self, data: str) -> int:
        self.chunks.append(data)
        return len(data)

    def flush(self) -> None:
        return None


class _RaisingReconfigureStream(_NoReconfigureStream):
    def reconfigure(self, **kwargs: object) -> None:
        del kwargs
        raise AttributeError("reconfigure unsupported")


class _PartialPrefixFailStream:
    """Controlled stream that records a partial prefix before raising UnicodeEncodeError."""

    encoding = ""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.write_calls = 0

    def write(self, data: str) -> int:
        self.write_calls += 1
        self.chunks.append(data[:8])
        raise UnicodeEncodeError("cp936", data, 8, 9, "illegal multibyte sequence")


def _mock_parser(
    *,
    handler: object | None,
    json_flag: bool = False,
    jsonl_flag: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        parse_args=lambda argv: SimpleNamespace(
            command="version" if handler is not None else None,
            json=json_flag,
            jsonl=jsonl_flag,
            verbosity="normal",
            handler=handler,
        ),
        exit=lambda status=2, message="": (_ for _ in ()).throw(SystemExit(status)),
        print_help=lambda: None,
    )


def test_tty_restricted_codec_reconfigures_stdout_and_stderr_when_process_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    for codec in ("cp936", "cp1252"):
        out = _ControlledTextStream(encoding=codec, is_tty=True)
        err = _ControlledTextStream(encoding=codec, is_tty=True)
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)

        def _fake_handler(args: object) -> int:
            del args
            print("Status: Variação mensal 🚀")
            print("Stderr: 🚀", file=sys.stderr)
            return 0

        monkeypatch.setattr(
            cli_main, "build_parser", lambda: _mock_parser(handler=_fake_handler)
        )
        assert cli_main.main(["version"], owns_process=True) == 0
        assert out.errors == "strict"
        assert err.errors == "strict"
        decoded_out = out.captured_bytes().decode(codec, errors="replace")
        decoded_err = err.captured_bytes().decode(codec, errors="replace")
        assert "Status:" in decoded_out and "?" in decoded_out
        assert "Stderr:" in decoded_err and "?" in decoded_err


def test_non_tty_piped_stream_and_embedded_calls_stay_strict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    piped = _ControlledTextStream(encoding="cp936", is_tty=False)
    monkeypatch.setattr(sys, "stdout", piped)

    def _pipe_handler(args: object) -> int:
        del args
        print("echo test 🚀")
        return 0

    monkeypatch.setattr(
        cli_main, "build_parser", lambda: _mock_parser(handler=_pipe_handler)
    )
    assert cli_main.main(["version"], owns_process=True) == 1
    assert piped.errors == "strict"
    assert "UnicodeEncodeError" in capsys.readouterr().err

    tty = _ControlledTextStream(encoding="cp936", is_tty=True)
    monkeypatch.setattr(sys, "stdout", tty)
    assert cli_main.main(["version"], owns_process=False) == 1
    assert tty.errors == "strict"
    assert "UnicodeEncodeError" in capsys.readouterr().err


def test_mixed_tty_stdout_and_piped_stderr_only_relaxes_tty_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    tty_out = _ControlledTextStream(encoding="cp936", is_tty=True)
    piped_err = _ControlledTextStream(encoding="cp936", is_tty=False)
    monkeypatch.setattr(sys, "stdout", tty_out)
    monkeypatch.setattr(sys, "stderr", piped_err)

    observed_errors: list[tuple[str | None, str | None]] = []

    def _mixed_handler(args: object) -> int:
        del args
        observed_errors.append((sys.stdout.errors, sys.stderr.errors))
        print("Mixed TTY stdout 🚀")
        return 0

    monkeypatch.setattr(
        cli_main, "build_parser", lambda: _mock_parser(handler=_mixed_handler)
    )
    assert cli_main.main(["version"], owns_process=True) == 0
    assert observed_errors == [("replace", "strict")]
    assert tty_out.errors == "strict"
    assert piped_err.errors == "strict"


def test_explicit_operator_encoding_and_pythonutf8_zero_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONIOENCODING", "cp936:strict")
    tty_cp936 = _ControlledTextStream(encoding="cp936", is_tty=True)
    monkeypatch.setattr(sys, "stdout", tty_cp936)

    seen: list[tuple[str | None, str | None]] = []

    def _handler(args: object) -> int:
        del args
        seen.append((sys.stdout.encoding, sys.stdout.errors))
        return 0

    monkeypatch.setattr(
        cli_main, "build_parser", lambda: _mock_parser(handler=_handler)
    )
    assert cli_main.main(["version"], owns_process=True) == 0
    assert seen[-1][1] == "strict"

    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setenv("PYTHONUTF8", "1")
    assert cli_main.main(["version"], owns_process=True) == 0
    assert seen[-1][1] == "strict"

    monkeypatch.setenv("PYTHONUTF8", "0")

    def _emoji_handler(args: object) -> int:
        del args
        seen.append((sys.stdout.encoding, sys.stdout.errors))
        print("PYUTF8=0 🚀")
        return 0

    monkeypatch.setattr(
        cli_main, "build_parser", lambda: _mock_parser(handler=_emoji_handler)
    )
    assert cli_main.main(["version"], owns_process=True) == 0
    assert seen[-1][1] == "replace"
    assert tty_cp936.errors == "strict"
    assert "PYUTF8=0 ?" in tty_cp936.captured_bytes().decode("cp936", errors="replace")

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    for utf8_name in ("utf-8", "utf8"):
        tty_utf8 = _ControlledTextStream(encoding=utf8_name, is_tty=True)
        monkeypatch.setattr(sys, "stdout", tty_utf8)
        assert cli_main.main(["version"], owns_process=True) == 0
        assert seen[-1][1] == "strict"


def test_bare_no_handler_parse_args_and_error_paths_preserve_boundary_and_jsonl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    out = _ControlledTextStream(encoding="cp936", is_tty=True)
    err = _ControlledTextStream(encoding="cp936", is_tty=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    with pytest.raises(SystemExit) as parse_exc:
        cli_main.main(["🚀"], owns_process=True)
    assert parse_exc.value.code == 2
    assert err.errors == "strict"
    assert "invalid choice: '?'" in err.captured_bytes().decode(
        "cp936", errors="replace"
    )

    observed_no_handler: list[str | None] = []

    def _fake_no_handler(*args: object) -> int:
        del args
        observed_no_handler.append(sys.stdout.errors)
        print("Interactive TUI 🚀")
        return 0

    monkeypatch.setattr(cli_main, "_run_no_handler", _fake_no_handler)
    monkeypatch.setattr(cli_main, "build_parser", lambda: _mock_parser(handler=None))
    assert cli_main.main([], owns_process=True) == 0
    assert observed_no_handler == ["replace"]
    assert out.errors == "strict"

    def _boom(args: object) -> int:
        del args
        raise ValueError("boom 🚀")

    monkeypatch.setattr(cli_main, "build_parser", lambda: _mock_parser(handler=_boom))
    assert cli_main.main(["version"], owns_process=True) == 1
    assert "boom ?" in err.captured_bytes().decode("cp936", errors="replace")
    assert err.errors == "strict"

    jsonl_out = _ControlledTextStream(encoding="cp936", is_tty=False)
    monkeypatch.setattr(sys, "stdout", jsonl_out)
    monkeypatch.setattr(
        cli_main, "build_parser", lambda: _mock_parser(handler=_boom, jsonl_flag=True)
    )
    assert cli_main.main(["version", "--jsonl"], owns_process=True) == 1
    raw_lines = jsonl_out.captured_bytes().decode("cp936").splitlines()
    assert len(raw_lines) == 1
    assert json.loads(raw_lines[0])["error"]["message"] == "ValueError: boom 🚀"


def test_stream_without_reconfigure_or_raising_attribute_error_degrades_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    for fake_stream in (
        _NoReconfigureStream(is_tty=True),
        _RaisingReconfigureStream(is_tty=True),
    ):
        monkeypatch.setattr(sys, "stdout", fake_stream)
        monkeypatch.setattr(sys, "stderr", _NoReconfigureStream(is_tty=True))
        monkeypatch.setattr(
            cli_main, "build_parser", lambda: _mock_parser(handler=lambda _args: 0)
        )
        assert cli_main.main(["version"], owns_process=True) == 0


def test_json_output_lossless_across_error_policies_and_no_second_write() -> None:
    payload = {"ok": True, "reply": "Variação mensal 🚀"}

    for err_policy in ("strict", "replace", "ignore"):
        stream = _ControlledTextStream(
            encoding="cp936", is_tty=False, errors=err_policy
        )
        print_json_payload(payload, stream=stream)
        raw = stream.captured_bytes().decode("cp936")
        assert json.loads(raw) == payload
        assert "\\ud83d\\ude80" in raw.lower()

    for utf8_name in ("utf-8", "utf8"):
        for err_policy in ("strict", "replace"):
            utf_stream = _ControlledTextStream(
                encoding=utf8_name, is_tty=False, errors=err_policy
            )
            print_json_payload(payload, stream=utf_stream)
            raw_utf = utf_stream.captured_bytes().decode("utf-8")
            assert json.loads(raw_utf) == payload
            assert "🚀" in raw_utf

    partial = _PartialPrefixFailStream()
    with pytest.raises(UnicodeEncodeError):
        print_json_payload(payload, stream=cast(TextIO, partial))
    assert partial.write_calls == 1
    assert len(partial.chunks) == 1

    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)
    proc = subprocess.run(
        [sys.executable, "-m", "openminion", "--no-interactive", "version", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0
    parsed = json.loads(proc.stdout)
    assert parsed.get("version") or parsed.get("openminion_version")
