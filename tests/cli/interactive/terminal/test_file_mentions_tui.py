# ruff: noqa: S101
from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace

from prompt_toolkit.document import Document
from rich.console import Console

from openminion.cli.interactive.terminal import shell as terminal_shell
from openminion.cli.interactive.terminal.composer import TerminalComposer
from openminion.cli.interactive.terminal.status_line import TerminalStatusLine
from openminion.cli.interactive.terminal.transcript import TerminalTranscript
from openminion.services.runtime.turn_input import TurnInputQueue


def _composer(tmp_path: Path) -> TerminalComposer:
    return TerminalComposer(
        slash_commands=["/help"], working_dir=str(tmp_path), workspace_roots=(tmp_path,)
    )


def test_completer_lists_only_workspace_roots_with_relative_paths(
    tmp_path: Path,
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "my file.py").write_text("y = 2\n", encoding="utf-8")
    composer = _composer(tmp_path)
    completions = list(
        composer._completer.get_completions(
            Document(text="@src/a"), complete_event=None
        )
    )
    assert [item.text for item in completions] == ["@src/app.py"]
    quoted = list(
        composer._completer.get_completions(
            Document(text="@src/my"), complete_event=None
        )
    )
    assert [item.text for item in quoted] == ['@"src/my file.py"']
    assert (
        list(
            composer._completer.get_completions(
                Document(text="a@b.com"), complete_event=None
            )
        )
        == []
    )


def _loop(tmp_path: Path, *, output: io.StringIO):
    captured: list[str] = []

    class _Composer:
        image_paths: list[str] = []

    async def _start_turn(text: str, **kwargs: object) -> None:
        captured.append(text)

    console = Console(file=output, force_terminal=False, width=200)
    transcript = TerminalTranscript(console, plain_spinner=True)
    loop = terminal_shell._TerminalFocusLoop(
        runtime=SimpleNamespace(
            api_runtime=SimpleNamespace(turn_input_queue=TurnInputQueue()),
            added_workspace_roots=(),
        ),
        console=console,
        transcript=transcript,
        status_line=TerminalStatusLine(),
        composer=_Composer(),
        overlay=object(),
        working_dir=str(tmp_path),
        custom_commands={},
    )
    loop.start_read_task = lambda: None  # type: ignore[method-assign]
    loop.start_turn = _start_turn  # type: ignore[method-assign]
    return loop, captured


def test_submit_expands_mention_and_renders_attached_line(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    output = io.StringIO()
    loop, captured = _loop(tmp_path, output=output)
    asyncio.run(loop.handle_idle_input("@src/app.py"))
    assert len(captured) == 1
    sent = captured[0]
    assert "@src/app.py" not in sent
    assert "Referenced files:\n- src/app.py" in sent
    assert "print('hi')" in sent
    assert "Attached: src/app.py" in output.getvalue()


def test_outside_workspace_blocks_and_reports_system_error(tmp_path: Path) -> None:
    output = io.StringIO()
    loop, captured = _loop(tmp_path, output=output)
    asyncio.run(loop.handle_idle_input("@/etc/passwd"))
    assert captured == []
    assert "outside_workspace" in output.getvalue()
    assert loop.transcript._messages[-1].kind.value == "system"


def test_missing_mention_stays_literal(tmp_path: Path) -> None:
    output = io.StringIO()
    loop, captured = _loop(tmp_path, output=output)
    asyncio.run(loop.handle_idle_input("@missing"))
    assert captured == ["@missing"]
    assert "Attached:" not in output.getvalue()
