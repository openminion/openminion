from openminion.cli.transport.images import configure_images
import asyncio
from collections.abc import Callable
import logging
import sys
from pathlib import Path
from typing import Any, cast

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - POSIX-only terminal interrupt support.
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]
from rich.console import Console
from rich.text import Text
from openminion.cli.presentation.animation import AnimationResolution
from .mention_submit import (
    prepare_submission as _prepare_submission,
    workspace_roots_for as _workspace_roots_for,
)
from openminion.cli.presentation.models import ChatMessage, MessageKind
from openminion.cli.presentation.queue import (
    is_queue_command,
    queue_preserved_after_interrupt_notice,
    queue_run_next_empty_notice,
    queue_run_next_notice,
    queued_message_notice,
)
from openminion.modules.runtime.sync import run_async_compat
from openminion.modules.telemetry.trace.phase_timing import mark_active_chat_first_text
from openminion.cli.status import PhaseStatusController
from openminion.services.runtime.turn_input import (
    TurnInputQueue,
    TurnInputQueueEntry,
    TurnInputQueueError,
    TurnInputQueueStatus,
)
from ..composer import TerminalComposer
from ..overlays import TerminalOverlayPresenter
from ..prompt_output import build_prompt_safe_terminal_writer
from ..status_line import TerminalStatusLine
from ..transcript import TerminalTranscript
from .labels import _runtime_label
from .approval import build_terminal_approval_callback as _build_approval_callback
from . import progress as _progress
from .progress import _route_durable_activity_event, _finalize_turn_status_line
from .queue_control import (
    apply_queue_command,
    enqueue_entry,
    reserve_next_entry,
    terminalize_entry,
)
from .interrupts import (
    EscapeInterruptWatcher,
    confirm_terminal_exit as _confirm_terminal_exit,
    run_interruptible_agent_turn,
    start_escape_interrupt_watcher as _start_escape_interrupt_watcher,
)
from .startup import (
    build_terminal_console as _build_terminal_console,
    cancel_startup_notice as _cancel_startup_notice,
    configured_editor as _configured_editor,
    push_greeter as _push_greeter,
    schedule_startup_notice as _schedule_startup_notice,
    show_response_time_enabled as _show_response_time_enabled,
)
from .session_paths import (
    discover_custom_commands_for as _discover_custom_commands_for,
    focus_history_path as _focus_history_path,
)
from .slash_output import (
    PROMPT_SAFE_OUTPUT_SLASHES,
    handle_prompt_safe_output_slash,
)
from .actions import (
    _build_ctrl_o_handler,
    _handle_slash,
    _run_shell_escape,
    _SLASH_COMMANDS,
)
from .permissions import (
    cycle_permission_mode as _cycle_permission_mode,
    initialize_permission_status as _initialize_permission_status,
    runtime_action_policy_mode as _runtime_action_policy_mode,
    runtime_permission_mode as _runtime_permission_mode,
)
from .sessions import run_room_turn_if_bound, runtime_message_stream
from .timing import push_phase_timing_report_if_enabled
from .renderers import (
    _render_cost_snapshot as _render_cost_snapshot,
    _render_mcp_status as _render_mcp_status,
    _render_model_status as _render_model_status,
    _render_sessions_list as _render_sessions_list,
    _render_status_block as _render_status_block,
    _render_tools_list as _render_tools_list,
)
from openminion.cli.presentation.styles import StyleToken
from openminion.cli.presentation.markers import token_rich_style
from openminion.cli.presentation.slash_commands import (
    canonical_slash_command,
    contextual_slash_help,
    slash_completion_catalog,
    slash_command_runs_while_busy,
)
from openminion.cli.presentation.visible_parity import statusline_label

_LOGGER = logging.getLogger(__name__)
_TYPEAHEAD_REOPEN_DELAY_SECONDS = 0.05
_PROMPT_REPLAY_DEDUP_WINDOW_SECONDS = 0.35
_EscapeInterruptWatcher = EscapeInterruptWatcher


def run_terminal_focus(
    runtime: Any,
    *,
    working_dir: str | None = None,
    agent: str | None = None,
    session: str | None = None,
    plain_spinner: bool = False,
    verbosity: str = "normal",
    progress: str = "full",
    animation: AnimationResolution | None = None,
    startup_notice: Callable[[], str] | None = None,
) -> int:
    try:
        return run_async_compat(
            _run_terminal_focus_async(
                runtime,
                working_dir=working_dir or str(Path.cwd().resolve(strict=False)),
                agent=agent,
                session=session,
                plain_spinner=plain_spinner,
                verbosity=verbosity,
                progress=progress,
                animation=animation,
                startup_notice=startup_notice,
            )
        )
    except KeyboardInterrupt:
        return 0


async def _handle_slash_input(
    text: str,
    *,
    runtime: Any,
    console: Console,
    transcript: TerminalTranscript,
    overlay: TerminalOverlayPresenter,
    status_line: TerminalStatusLine,
    working_dir: str,
    custom_commands: dict,
    approval_callback: Callable[..., Any] | None = None,
) -> bool:
    """Dispatch a slash command and return whether the shell should exit."""
    help_output = contextual_slash_help(text, custom_commands, width=console.width)
    if help_output is not None:
        transcript.push_message(
            ChatMessage(kind=MessageKind.SYSTEM, sender="system", body=help_output)
        )
        return False
    text = canonical_slash_command(text)
    parts = text.split(maxsplit=1)
    cmd_name = parts[0]
    slash_arg = parts[1] if len(parts) > 1 else ""
    if cmd_name in _SLASH_COMMANDS:
        if cmd_name in PROMPT_SAFE_OUTPUT_SLASHES:
            return await handle_prompt_safe_output_slash(
                text,
                slash_handler=_handle_slash,
                runtime=runtime,
                console=console,
                transcript=transcript,
                overlay=overlay,
                status_line=status_line,
                working_dir=working_dir,
                approval_callback=approval_callback,
            )
        return await _handle_slash(
            text,
            runtime=runtime,
            console=console,
            transcript=transcript,
            overlay=overlay,
            status_line=status_line,
            working_dir=working_dir,
            approval_callback=approval_callback,
        )
    if cmd_name in custom_commands:
        from openminion.cli.presentation.custom_commands import render_command

        rendered = render_command(
            custom_commands[cmd_name],
            arg_string=slash_arg,
            working_dir=Path(working_dir) if working_dir else None,
        )
        transcript.push_message(
            ChatMessage(kind=MessageKind.USER, sender="you", body=rendered),
            render=False,
        )
        await _run_interruptible_agent_turn(
            text=rendered,
            runtime=runtime,
            transcript=transcript,
            status_line=status_line,
            approval_callback=_build_approval_callback(
                overlay=overlay,
                runtime=runtime,
            ),
        )
        return False
    return await handle_prompt_safe_output_slash(
        text,
        slash_handler=_handle_slash,
        runtime=runtime,
        console=console,
        transcript=transcript,
        overlay=overlay,
        status_line=status_line,
        working_dir=working_dir,
        approval_callback=approval_callback,
    )


class _TerminalFocusLoop:
    def __init__(
        self,
        *,
        runtime: Any,
        console: Console,
        transcript: TerminalTranscript,
        status_line: TerminalStatusLine,
        composer: TerminalComposer,
        overlay: TerminalOverlayPresenter,
        working_dir: str,
        custom_commands: dict[str, Any],
        startup_notice_task: asyncio.Task[str] | None = None,
    ) -> None:
        self.runtime = runtime
        self.console = console
        self.transcript = transcript
        self.status_line = status_line
        self.composer = composer
        self.overlay = overlay
        self.working_dir = working_dir
        self.custom_commands = custom_commands
        self.startup_notice_task = startup_notice_task
        self.turn_input_queue = cast(
            TurnInputQueue, runtime.api_runtime.turn_input_queue
        )
        self.active_turn_task: asyncio.Task[bool] | None = None
        self.active_queue_id: str | None = None
        self.read_task: asyncio.Task[str] | None = None
        self.exit_after_turn = False
        self.turn_cancel_requested = False
        self.queue_auto_drain_paused = False
        self.run_next_after_interrupt = False
        self.active_turn_text = ""
        self.active_image_paths: list[str] = []
        self.active_turn_started_at = 0.0

    def refresh_status_line(self, *, state: str = "idle") -> None:
        self.status_line.set_state(
            agent=str(getattr(self.runtime, "agent_id", "") or ""),
            cwd=self.working_dir,
            model=_runtime_label(self.runtime),
            permission_mode=_runtime_permission_mode(self.runtime),
            action_policy_mode=_runtime_action_policy_mode(self.runtime),
            custom=statusline_label(self.runtime),
            queued_count=len(self._queued_entries()),
            state=state,
        )

    def _queued_entries(self) -> list[TurnInputQueueEntry]:
        return cast(
            list[TurnInputQueueEntry],
            self.turn_input_queue.list_entries(
                session_id=self.runtime.session_id,
                agent_id=self.runtime.agent_id,
                statuses={TurnInputQueueStatus.QUEUED},
            ),
        )

    def _push_queue_error(self, exc: TurnInputQueueError) -> None:
        self.transcript.push_message(
            ChatMessage(
                kind=MessageKind.ERROR,
                sender="error",
                body=f"{exc.code}: {exc}",
            )
        )

    def start_read_task(
        self,
        *,
        delay_seconds: float = 0.0,
    ) -> None:
        if self.read_task is not None and not self.read_task.done():
            return
        if delay_seconds <= 0:
            self.read_task = asyncio.create_task(self.composer.read_line())
            return
        self.read_task = asyncio.create_task(self._read_line_after_delay(delay_seconds))

    async def _read_line_after_delay(self, delay_seconds: float) -> str:
        await asyncio.sleep(delay_seconds)
        return await self.composer.read_line()

    async def cancel_read_task(self) -> None:
        task = self.read_task
        self.read_task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, EOFError, KeyboardInterrupt):
            pass

    def request_turn_interrupt(self) -> None:
        if self.active_turn_task is None or self.active_turn_task.done():
            return
        self.turn_cancel_requested = True
        self.active_turn_task.cancel()

    def _push_system_message(self, body: str) -> None:
        self.transcript.push_message(
            ChatMessage(kind=MessageKind.SYSTEM, sender="system", body=body)
        )

    async def handle_queue_command(self, text: str) -> None:
        try:
            result = apply_queue_command(
                text,
                queue=self.turn_input_queue,
                sessions=self.runtime.api_runtime.sessions,
                session_id=self.runtime.session_id,
                agent_id=self.runtime.agent_id,
            )
        except TurnInputQueueError as exc:
            self._push_queue_error(exc)
            self.refresh_status_line(
                state="responding" if self.active_turn_task is not None else "idle"
            )
            return
        if result.kind == "run_next":
            await self._run_next_queued_turn()
            return
        if result.reset_pause:
            self.queue_auto_drain_paused = False
            self.run_next_after_interrupt = False
        self._push_system_message(result.message)
        self.refresh_status_line(
            state="responding" if self.active_turn_task is not None else "idle"
        )

    async def _run_next_queued_turn(self) -> None:
        if not self._queued_entries():
            self._push_system_message(queue_run_next_empty_notice())
            return
        if self.active_turn_task is not None and not self.active_turn_task.done():
            self.queue_auto_drain_paused = False
            self.run_next_after_interrupt = True
            self.turn_cancel_requested = True
            self.active_turn_task.cancel()
            return
        self.queue_auto_drain_paused = False
        await self._start_next_queued_turn()

    async def _start_next_queued_turn(self) -> bool:
        try:
            running = reserve_next_entry(
                queue=self.turn_input_queue,
                sessions=self.runtime.api_runtime.sessions,
                session_id=self.runtime.session_id,
                agent_id=self.runtime.agent_id,
            )
            if running is None:
                return False
        except TurnInputQueueError as exc:
            self._push_queue_error(exc)
            return False
        self.active_queue_id = running.queue_id
        self._push_system_message(queue_run_next_notice(running.text))
        self.refresh_status_line(state="responding")
        await self.start_turn(running.text, request_id=running.trace_id)
        return True

    def _finish_active_queue_entry(self, status: TurnInputQueueStatus) -> None:
        queue_id = self.active_queue_id
        self.active_queue_id = None
        if queue_id is None:
            return
        try:
            terminalize_entry(
                queue=self.turn_input_queue,
                sessions=self.runtime.api_runtime.sessions,
                queue_id=queue_id,
                status=status,
            )
        except TurnInputQueueError as exc:
            self._push_queue_error(exc)
            return

    async def start_turn(
        self,
        text: str,
        *,
        request_id: str | None = None,
        image_paths: list[str] | None = None,
    ) -> None:
        self.active_image_paths = list(image_paths or [])
        self.active_turn_text = str(text or "")
        self.active_turn_started_at = asyncio.get_running_loop().time()
        self.active_turn_task = asyncio.create_task(
            _run_agent_turn(
                text=text,
                runtime=self.runtime,
                transcript=self.transcript,
                status_line=self.status_line,
                request_id=request_id,
                image_paths=self.active_image_paths,
                approval_callback=_build_approval_callback(
                    overlay=self.overlay,
                    runtime=self.runtime,
                    pause_prompt=self.cancel_read_task,
                    resume_prompt=self.start_read_task,
                ),
                invalidate_prompt=getattr(self.composer, "invalidate", None),
            )
        )
        if callable(getattr(self.composer, "set_busy", None)):
            self.composer.set_busy(True)
        self.refresh_status_line(state="responding")
        self.start_read_task(delay_seconds=_TYPEAHEAD_REOPEN_DELAY_SECONDS)

    async def handle_busy_input(self, text: str) -> None:
        if (
            text == self.active_turn_text
            and asyncio.get_running_loop().time() - self.active_turn_started_at
            <= _PROMPT_REPLAY_DEDUP_WINDOW_SECONDS
        ):
            return
        self.transcript.render_user_input(text)
        if text in ("/exit", "/quit"):
            self.exit_after_turn = True
            self._push_system_message("Exit requested after the current turn finishes.")
            return
        if is_queue_command(text):
            await self.handle_queue_command(text)
            return
        if text.startswith("/") and slash_command_runs_while_busy(text):
            await _handle_slash_input(
                text,
                runtime=self.runtime,
                console=self.console,
                transcript=self.transcript,
                overlay=self.overlay,
                status_line=self.status_line,
                working_dir=self.working_dir,
                custom_commands=self.custom_commands,
            )
            return
        if text.startswith("/") or text.startswith("!"):
            self._push_system_message(
                "Commands are unavailable while a turn is running. "
                "Use `/queue` for queued prompts, wait for the reply, "
                "or press Esc to interrupt."
            )
            return
        if self.composer.image_paths:
            self.composer.prefill_draft(text)
            self._push_system_message(
                "Your images remain in the draft. Wait for this turn before sending."
            )
            return
        try:
            enqueue_entry(
                queue=self.turn_input_queue,
                sessions=self.runtime.api_runtime.sessions,
                session_id=self.runtime.session_id,
                agent_id=self.runtime.agent_id,
                text=text,
            )
        except TurnInputQueueError as exc:
            self._push_queue_error(exc)
            self.refresh_status_line(state="responding")
            return
        self.transcript.push_message(
            ChatMessage(kind=MessageKind.USER, sender="you", body=text),
            render=False,
        )
        self.queue_auto_drain_paused = False
        self._push_system_message(queued_message_notice(len(self._queued_entries())))
        self.refresh_status_line(state="responding")

    async def handle_turn_completion(self) -> int | None:
        finished_turn = self.active_turn_task
        self.active_turn_task = None
        if finished_turn is None:
            return None
        terminal_status = TurnInputQueueStatus.COMPLETED
        try:
            turn_succeeded = await finished_turn
            if turn_succeeded and self.composer.image_paths == self.active_image_paths:
                self.composer.image_paths.clear()
            if not turn_succeeded:
                terminal_status = TurnInputQueueStatus.FAILED
        except asyncio.CancelledError:
            terminal_status = TurnInputQueueStatus.CANCELLED
            if self.turn_cancel_requested:
                queued_entries = self._queued_entries()
                if queued_entries and not self.run_next_after_interrupt:
                    self.queue_auto_drain_paused = True
                    self._push_system_message(
                        queue_preserved_after_interrupt_notice(len(queued_entries))
                    )
                else:
                    self._push_system_message("Interrupted current turn.")
            else:
                raise
        finally:
            self._finish_active_queue_entry(terminal_status)
            self.turn_cancel_requested = False
            run_next = self.run_next_after_interrupt
            self.run_next_after_interrupt = False
            queued_next = (
                bool(self._queued_entries())
                and not self.exit_after_turn
                and not self.queue_auto_drain_paused
            )
            if callable(getattr(self.composer, "set_busy", None)) and not queued_next:
                self.composer.set_busy(False)
            self.refresh_status_line(state="responding" if queued_next else "idle")
        if self.exit_after_turn:
            self.console.print(Text("(exit)", style=token_rich_style(StyleToken.MUTED)))
            return 0
        if self._queued_entries() and (run_next or not self.queue_auto_drain_paused):
            await self._start_next_queued_turn()
        return None

    async def handle_idle_input(self, text: str) -> int | None:
        if text in ("/exit", "/quit"):
            return 0
        self.transcript.render_user_input(text)
        try:
            if is_queue_command(text):
                await self.handle_queue_command(text)
                self.start_read_task()
                return None
            if text == "/image" or text.startswith("/image "):
                try:
                    self._push_system_message(
                        configure_images(
                            self.runtime, text.removeprefix("/image mode ")
                        )
                        if text.startswith("/image mode ")
                        else self.composer.manage_images(
                            text, working_dir=self.working_dir
                        )
                    )
                except (ValueError, OSError) as exc:
                    self._push_system_message(str(exc))
                self.start_read_task()
                return None
            if text == "/editor":
                draft = await self.composer.edit_draft("")
                if draft is not None:
                    self.composer.prefill_draft(draft)
                    self._push_system_message(
                        "Editor draft loaded for review; press Enter to submit it."
                    )
                self.start_read_task()
                return None
            if text.startswith("/"):
                should_exit = await _handle_slash_input(
                    text,
                    runtime=self.runtime,
                    console=self.console,
                    transcript=self.transcript,
                    overlay=self.overlay,
                    status_line=self.status_line,
                    working_dir=self.working_dir,
                    custom_commands=self.custom_commands,
                    approval_callback=_build_approval_callback(
                        overlay=self.overlay,
                        runtime=self.runtime,
                        pause_prompt=self.cancel_read_task,
                    ),
                )
                if should_exit:
                    return 0
                self.start_read_task()
                return None
            if text.startswith("!"):
                await _run_shell_escape(
                    command=text[1:].strip(),
                    console=self.console,
                    transcript=self.transcript,
                    working_dir=self.working_dir,
                )
                self.start_read_task()
                return None
            expanded, mention_error = _prepare_submission(
                text,
                runtime=self.runtime,
                working_dir=self.working_dir,
                transcript=self.transcript,
            )
            if expanded is None:
                self._push_system_message(mention_error)
                self.start_read_task()
                return None
            self.transcript.push_message(
                ChatMessage(kind=MessageKind.USER, sender="you", body=text),
                render=False,
            )
            await self.start_turn(expanded, image_paths=list(self.composer.image_paths))
        except KeyboardInterrupt:
            if await _confirm_terminal_exit(console=self.console, overlay=self.overlay):
                self.console.print(
                    Text("(exit)", style=token_rich_style(StyleToken.MUTED))
                )
                return 0
            self.start_read_task()
        return None

    async def handle_read_completion(self) -> int | None:
        finished_read = self.read_task
        self.read_task = None
        if finished_read is None:
            return None
        try:
            text = await finished_read
        except EOFError:
            if self.active_turn_task is not None:
                self.exit_after_turn = True
                self.transcript.push_message(
                    ChatMessage(
                        kind=MessageKind.SYSTEM,
                        sender="system",
                        body="Exit requested after the current turn finishes.",
                    )
                )
                return None
            self.console.print(Text("(exit)", style=token_rich_style(StyleToken.MUTED)))
            return 0
        except KeyboardInterrupt:
            if await _confirm_terminal_exit(console=self.console, overlay=self.overlay):
                self.console.print(
                    Text("(exit)", style=token_rich_style(StyleToken.MUTED))
                )
                return 0
            self.start_read_task()
            return None
        notice_task = self.startup_notice_task
        if notice_task is not None and notice_task.done():
            self.startup_notice_task = None
            if notice := notice_task.result():
                self._push_system_message(notice)
        text = (text or "").strip()
        if not text and not self.composer.image_paths:
            self.start_read_task()
            return None
        if text == "?":
            text = "/help"
        if self.active_turn_task is not None:
            await self.handle_busy_input(text)
            self.start_read_task()
            return None
        return await self.handle_idle_input(text)

    async def run(self) -> int:
        self.refresh_status_line()
        self.start_read_task()
        while True:
            wait_set = {
                task
                for task in (self.read_task, self.active_turn_task)
                if task is not None
            }
            if not wait_set:
                return 0
            done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
            turn_done = (
                self.active_turn_task is not None and self.active_turn_task in done
            )
            read_done = self.read_task is not None and self.read_task in done
            if turn_done:
                result = await self.handle_turn_completion()
                if result is not None:
                    return result
            if read_done:
                result = await self.handle_read_completion()
                if result is not None:
                    return result


async def _run_terminal_focus_async(
    runtime: Any,
    *,
    working_dir: str,
    agent: str | None,
    session: str | None,
    plain_spinner: bool = False,
    verbosity: str = "normal",
    progress: str = "full",
    animation: AnimationResolution | None = None,
    startup_notice: Callable[[], str] | None = None,
) -> int:
    console = _build_terminal_console(Console)
    transcript = TerminalTranscript(
        console,
        plain_spinner=plain_spinner,
        verbosity=verbosity,
        show_response_time=_show_response_time_enabled(),
        usage_provider=runtime.token_usage_snapshot,
        usage_display=runtime.turn_usage_display,
    )
    status_line = TerminalStatusLine()

    if not sys.stdin.isatty():
        return await _run_one_shot_stdin(
            runtime=runtime,
            console=console,
            transcript=transcript,
            working_dir=working_dir,
        )
    handle_ctrl_o = _build_ctrl_o_handler(transcript=transcript, console=console)
    custom_commands = _discover_custom_commands_for(
        runtime=runtime, working_dir=working_dir
    )

    def handle_shift_tab() -> None:
        _cycle_permission_mode(
            runtime=runtime,
            console=console,
            status_line=status_line,
            announce=False,
        )

    composer = TerminalComposer(
        slash_commands=slash_completion_catalog(custom_commands).keys(),
        bottom_toolbar=status_line.bottom_toolbar,
        active_status=status_line.active_status,
        history_file=_focus_history_path(runtime),
        on_ctrl_o=handle_ctrl_o,
        on_shift_tab=handle_shift_tab,
        on_escape=lambda: None,
        editor_command=_configured_editor(runtime),
        on_editor_error=lambda message: console.print(
            Text(f"(editor: {message})", style=token_rich_style(StyleToken.ERROR))
        ),
        working_dir=working_dir,
        workspace_roots=_workspace_roots_for(runtime, working_dir),
        animation=animation,
        progress=progress,
    )
    if callable(invalidate := getattr(composer, "invalidate", None)):
        status_line.set_refresh_callback(invalidate)
        status_line.set_activity_callback(composer.set_activity)
    terminal_writer = build_prompt_safe_terminal_writer(
        console=console,
        prompt_session=composer.prompt_session,
    )
    transcript.set_terminal_writer(terminal_writer)
    overlay = TerminalOverlayPresenter(console=console)
    _push_greeter(console, runtime=runtime, working_dir=working_dir)
    _initialize_permission_status(runtime, status_line, console)
    startup_notice_task = _schedule_startup_notice(startup_notice)
    loop = _TerminalFocusLoop(
        runtime=runtime,
        console=console,
        transcript=transcript,
        status_line=status_line,
        composer=composer,
        overlay=overlay,
        working_dir=working_dir,
        custom_commands=custom_commands,
        startup_notice_task=startup_notice_task,
    )
    composer._on_escape = loop.request_turn_interrupt
    try:
        return await loop.run()
    finally:
        await loop.cancel_read_task()
        _cancel_startup_notice(startup_notice_task)


async def _run_one_shot_stdin(
    *,
    runtime: Any,
    console: Console,
    transcript: TerminalTranscript,
    working_dir: str,
) -> int:
    text = sys.stdin.read().strip()
    if not text:
        console.print(
            Text(
                "openminion: empty stdin; nothing to ask. Either run "
                "interactively or pipe a prompt.",
                style=token_rich_style(StyleToken.ERROR),
            )
        )
        return 1
    transcript.push_message(ChatMessage(kind=MessageKind.USER, sender="you", body=text))
    try:
        await _run_agent_turn(
            text=text,
            runtime=runtime,
            transcript=transcript,
            status_line=None,
        )
    except Exception as exc:
        console.print(
            Text(
                f"openminion: error — {exc}",
                style=token_rich_style(StyleToken.ERROR),
            )
        )
        return 1
    return 0


def _build_turn_progress_callback(
    *,
    transcript: TerminalTranscript,
    handle: Any | None = None,
    status_controller: Any | None = None,
    status_line: TerminalStatusLine | None = None,
    invalidate_prompt: Callable[[], None] | None = None,
):
    def _set_turn_status(label: str, status_key: str = "working") -> None:
        _progress.apply_turn_progress_status(
            handle=handle,
            status_line=status_line,
            invalidate_prompt=invalidate_prompt,
            label=label,
            status_key=status_key,
        )

    def _handle_progress(payload: dict[str, Any]) -> None:
        kind = _progress.normalize_progress_kind(payload)
        if kind == "tool_started":
            transcript.handle_tool_started(payload)
            label = _progress.tool_progress_status_label(payload, pending=True)
            _set_turn_status(label, "executing")
            return
        if kind == "tool_completed":
            transcript.handle_tool_completed(payload)
            label = _progress.tool_progress_status_label(payload, pending=False)
            _set_turn_status(label, "reviewing")
            return
        if payload and _route_durable_activity_event(transcript, payload):
            return
        if payload and handle is not None and status_controller is not None:
            try:
                view = status_controller.update(
                    payload,
                    verbosity=transcript.verbosity,
                )
            except Exception:
                view = None
            if view is None:
                return
            label = str(getattr(view, "primary_text", "") or "")
            _set_turn_status(label, view.status_key)

    return _handle_progress


async def _run_interruptible_agent_turn(
    *,
    text: str,
    runtime: Any,
    transcript: TerminalTranscript,
    status_line: TerminalStatusLine | None,
    approval_callback: Callable[..., Any] | None = None,
    invalidate_prompt: Callable[[], None] | None = None,
) -> None:
    await run_interruptible_agent_turn(
        turn_runner=_run_agent_turn,
        watcher_factory=_start_escape_interrupt_watcher,
        text=text,
        runtime=runtime,
        transcript=transcript,
        status_line=status_line,
        approval_callback=approval_callback,
        invalidate_prompt=invalidate_prompt,
    )


async def _run_agent_turn(
    *,
    text: str,
    runtime: Any,
    transcript: TerminalTranscript,
    status_line: TerminalStatusLine | None,
    request_id: str | None = None,
    image_paths: list[str] | None = None,
    approval_callback: Callable[..., Any] | None = None,
    invalidate_prompt: Callable[[], None] | None = None,
) -> bool:
    if status_line is not None:
        status_line.set_state(state="responding", elapsed_seconds=0.0, turn_status="")
    status_tick_task: asyncio.Task[None] | None = None
    if status_line is not None:
        status_tick_task = asyncio.create_task(
            _progress.tick_turn_status_line(
                status_line=status_line,
                invalidate_prompt=invalidate_prompt,
            )
        )
    footer_provider = status_line.live_turn_footer if status_line is not None else None
    handle = transcript.begin_turn(role="assistant", footer_provider=footer_provider)
    reply = ""
    status_controller = PhaseStatusController(fallback_label="Working...")
    status_controller.start_turn()

    async def _settle_status() -> None:
        await _progress.stop_turn_status_line_tick(status_tick_task)
        status_controller.end_turn()
        if status_line is not None:
            _finalize_turn_status_line(runtime, status_line)

    initial_status = status_controller.view_model_for(
        None, verbosity=transcript.verbosity
    )
    setter = getattr(handle, "set_status_label", None)
    initial_label = str(initial_status.primary_text or status_controller.fallback_label)
    if callable(setter):
        setter(initial_label)
    if status_line is not None:
        status_line.set_state(state="responding", turn_status=initial_label)
    if callable(invalidate_prompt):
        invalidate_prompt()
    try:
        progress_callback = _build_turn_progress_callback(
            transcript=transcript,
            handle=handle,
            status_controller=status_controller,
            status_line=status_line,
            invalidate_prompt=invalidate_prompt,
        )
        room_reply = await run_room_turn_if_bound(
            runtime,
            text,
            progress_callback=progress_callback,
            approval_callback=approval_callback,
            transcript=transcript,
            handle=handle,
            request_id=request_id,
            image_paths=image_paths,
        )
        if room_reply is not None:
            reply = room_reply
        else:
            async for chunk in runtime_message_stream(
                runtime,
                text,
                progress_callback,
                approval_callback,
                request_id=request_id,
                image_paths=image_paths,
            ):
                chunk_str = str(chunk or "")
                if not chunk_str:
                    continue
                reply += chunk_str
                mark_active_chat_first_text()
                handle.append_token(chunk_str)
        await _settle_status()
        handle.complete(final_text=reply)
        push_phase_timing_report_if_enabled(runtime=runtime, transcript=transcript)
        return True
    except asyncio.CancelledError:
        try:
            await _settle_status()
            handle.complete(final_text=reply)
        except Exception:
            _LOGGER.debug("turn handle cancellation cleanup failed", exc_info=True)
        raise
    except Exception as exc:
        try:
            await _settle_status()
            handle.complete(final_text=reply)
        except Exception:
            _LOGGER.debug("turn handle failure cleanup failed", exc_info=True)
        transcript.push_message(
            ChatMessage(kind=MessageKind.ERROR, sender="error", body=str(exc))
        )
        return False
    finally:
        await _settle_status()
