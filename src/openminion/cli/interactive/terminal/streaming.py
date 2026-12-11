from __future__ import annotations

import time
from collections.abc import Callable
from threading import Event, Thread
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text

from openminion.cli.presentation.styles import StyleToken
from openminion.cli.presentation.messages import looks_like_markdown
from openminion.cli.status.tool_calls import (
    format_public_tool_activity,
    format_tool_fallback_marker,
    format_tool_provenance_marker,
)
from openminion.cli.presentation.markers import (
    MARKER_TOOL_FAIL,
    MARKER_TOOL_OK,
    MARKER_ASSISTANT,
    MARKER_TOOL_RUNNING,
    marker_text,
    token_rich_style,
)
from openminion.cli.presentation.models import ToolEvent
from openminion.cli.presentation.tool.schema_hint import format_schema_hint
from openminion.cli.status.token_usage import format_turn_usage
from openminion.cli.presentation.tool.formatting import (
    format_tool_duration,
    is_diff_result,
)

from .spinner import (
    THINKING_VERB,
    Spinner,
    format_elapsed_label,
    format_status_row,
)

_looks_like_markdown = looks_like_markdown


_STREAM_CURSOR = "▍"
_LIVE_STATUS_HINT = "esc interrupts"
_BOUNDED_FALLBACK_THRESHOLD_S = 0.05
_TOKEN_REFRESH_COALESCE_S = 0.05
_LIVE_REFRESH_PER_SECOND = 4
_TOOL_BLOCK_TRUNCATE_LINES = 6
_TOOL_BLOCK_TRUNCATE_CHARS = 480
_TOOL_BLOCK_VERBOSE_MAX_LINES = 200

_TOOL_MARKER = "●"


class TerminalTurnHandle:
    def __init__(
        self,
        console: Console,
        *,
        plain: bool = False,
        footer_provider: Any | None = None,
        show_response_time: bool = True,
        usage_provider: Any | None = None,
        usage_display: str = "total",
    ) -> None:
        self._console = console
        self._buffer = ""
        self._started_at: float = 0.0
        self._live: Live | None = None
        self._completed = False
        self._plain = bool(plain)
        self._spinner: Spinner | None = None
        self._in_thinking_frame = True
        self._active_tool: dict[str, Any] | None = None
        self._status_label = ""
        self._footer_provider = footer_provider
        self._show_response_time = bool(show_response_time)
        self._usage_provider = usage_provider
        self._usage_display = usage_display
        self._refresh_stop = Event()
        self._refresh_thread: Thread | None = None
        self._inline_status_mode = False
        self._terminal_writer: Callable[[Callable[[], None]], Any] | None = None
        self._prompt_safe_mode = False
        self._last_token_refresh_at = 0.0

    def set_terminal_writer(self, writer: Callable[[Callable[[], None]], Any]) -> None:
        self._terminal_writer = writer

    def _write_render(self, render: Callable[[], None]) -> None:
        writer = self._terminal_writer
        if writer is not None:
            writer(render)
            return
        render()

    def _refresh_live(self) -> None:
        if self._prompt_safe_mode:
            return
        if self._live is None:
            return
        try:
            self._live.update(self._render(), refresh=True)
        except Exception:
            return

    def set_status_label(self, label: str) -> None:
        self._status_label = str(label or "").strip()
        self._refresh_live()

    def set_active_tool(
        self,
        *,
        call_id: str,
        tool_name: str,
        args: dict[str, Any],
        started_at: float,
    ) -> None:
        self._active_tool = {
            "call_id": str(call_id or ""),
            "tool_name": str(tool_name or ""),
            "args": dict(args or {}),
            "started_at": float(started_at),
        }
        self._refresh_live()

    def clear_active_tool(self, call_id: str = "") -> None:
        if self._active_tool is None:
            return
        if call_id:
            active_id = str(self._active_tool.get("call_id", "") or "")
            if active_id and active_id != str(call_id):
                return
        self._active_tool = None
        self._refresh_live()

    def has_active_tool(self) -> bool:
        return self._active_tool is not None

    def start(self) -> "TerminalTurnHandle":
        self._started_at = time.monotonic()
        self._spinner = Spinner(self._started_at, plain=self._plain)
        self._refresh_stop.clear()
        self._prompt_safe_mode = self._terminal_writer is not None
        # Focus mode owns live status through the prompt toolbar. Other terminal
        # flows use Rich Live; avoid the old raw-ANSI inline writer because it
        # leaks escape bytes into prompt/PTY buffers.
        if self._prompt_safe_mode:
            self._write_render(self._console.print)
        else:
            self._live = Live(
                self._render(),
                console=self._console,
                transient=False,
                refresh_per_second=_LIVE_REFRESH_PER_SECOND,
                auto_refresh=True,
            )
            self._live.start(refresh=True)
            self._refresh_thread = Thread(
                target=self._run_live_refresh_loop,
                name="terminal-turn-refresh",
                daemon=True,
            )
            self._refresh_thread.start()
        return self

    def append_token(self, s: str) -> None:
        if self._completed:
            return
        if not s:
            return
        first_visible_text = not self._buffer and bool(str(s))
        if self._in_thinking_frame:
            self._in_thinking_frame = False
        self._buffer += s
        if self._should_refresh_token_append(first_visible_text=first_visible_text):
            self._refresh_live()

    def _should_refresh_token_append(self, *, first_visible_text: bool) -> bool:
        now = time.monotonic()
        if first_visible_text:
            self._last_token_refresh_at = now
            return True
        if now - self._last_token_refresh_at < _TOKEN_REFRESH_COALESCE_S:
            return False
        self._last_token_refresh_at = now
        return True

    def append_tool_block(self, event: ToolEvent) -> None:
        self.append_renderable(_render_tool_block(event))

    def append_renderable(self, renderable: Any) -> None:
        if self._prompt_safe_mode:
            self._write_render(lambda: self._console.print(renderable))
            return
        if self._live is not None:
            self._live.stop()
            self._write_render(lambda: self._console.print(renderable))
            self._live.start(refresh=True)
        else:
            self._write_render(lambda: self._console.print(renderable))

    def complete(self, final_text: str | None = None) -> None:
        if self._completed:
            return
        if final_text is not None:
            self._buffer = final_text
        elapsed = time.monotonic() - self._started_at
        is_bounded_fallback = elapsed <= _BOUNDED_FALLBACK_THRESHOLD_S
        self._refresh_stop.set()
        if self._prompt_safe_mode:
            final_renderable = self._render_final_body(elapsed_seconds=elapsed)
            if final_renderable is not None:

                def _print_final_with_gap() -> None:
                    self._console.print(final_renderable)
                    self._console.print()

                self._write_render(_print_final_with_gap)
            if self._refresh_thread is not None:
                self._refresh_thread.join(timeout=0.2)
                self._refresh_thread = None
            self._completed = True
            return
        if self._live is not None:
            final_renderable = self._render_final_body(elapsed_seconds=elapsed)
            if is_bounded_fallback:
                self._live.update(
                    final_renderable or Text(self._buffer or ""), refresh=True
                )
            else:
                if final_renderable is None:
                    final_renderable = Text()
                self._live.update(final_renderable, refresh=True)
            self._live.stop()
            self._live = None
        else:
            final_renderable = self._render_final_body(elapsed_seconds=elapsed)
            if final_renderable is not None:
                self._write_render(lambda: self._console.print(final_renderable))
        if self._refresh_thread is not None:
            self._refresh_thread.join(timeout=0.2)
            self._refresh_thread = None
        self._completed = True

    def _run_live_refresh_loop(self) -> None:
        while not self._refresh_stop.wait(0.2):
            self._refresh_live()

    def _refresh_prompt_safe_status(self) -> None:
        return

    def _response_time_row(self, elapsed_seconds: float | None) -> Text | None:
        parts: list[str] = []
        if self._show_response_time and elapsed_seconds is not None:
            parts.append(f"Done in {format_elapsed_label(elapsed_seconds)}")
        if callable(self._usage_provider):
            usage = format_turn_usage(self._usage_provider(), self._usage_display)
            if usage:
                parts.append(usage)
        if not parts:
            return None
        return Text(
            "  " + " · ".join(parts),
            style=token_rich_style(StyleToken.MUTED),
        )

    def _render_final_body(self, *, elapsed_seconds: float | None = None) -> Any | None:
        buffer = self._buffer or ""
        if not buffer:
            return None
        response_time = self._response_time_row(elapsed_seconds)
        if _looks_like_markdown(buffer):
            marker = marker_text(MARKER_ASSISTANT, bold=True)
            marker.append(" ")
            md = RichMarkdown(
                buffer,
                code_theme="monokai",
                inline_code_lexer="text",
                justify="left",
            )
            rows: list[Any] = [marker, md]
            if response_time is not None:
                rows.append(response_time)
            return Group(*rows)
        final_row = Text()
        final_row.append_text(marker_text(MARKER_ASSISTANT, bold=True))
        final_row.append(" ")
        final_row.append(buffer)
        if response_time is None:
            return final_row
        final_row.append("\n")
        final_row.append_text(response_time)
        return final_row

    def _render(
        self,
        *,
        force_no_cursor: bool = False,
        force_no_status: bool = False,
    ) -> Any:
        show_body_row = bool(
            self._buffer or self._completed or not self._in_thinking_frame
        )
        body_row: Text | None = None
        if show_body_row:
            body_row = Text()
            body_row.append_text(marker_text(MARKER_ASSISTANT, bold=True))
            body_row.append(" ")
            body_row.append(self._buffer or "")
            if not force_no_cursor and not self._completed:
                body_row.append(_STREAM_CURSOR, style="dim")

        running_block: Any = None
        if self._active_tool is not None:
            elapsed = max(
                0.0, time.monotonic() - float(self._active_tool["started_at"])
            )
            running_block = _render_in_progress_tool_block(
                self._active_tool["tool_name"],
                self._active_tool["args"],
                elapsed_seconds=elapsed,
            )

        footer_row: Any = None
        if callable(self._footer_provider):
            footer_text = str(self._footer_provider() or "").strip()
            if footer_text:
                footer_row = Text.from_ansi(footer_text)

        if force_no_status:
            rows: list[Any] = []
            if running_block is not None:
                rows.append(running_block)
            if body_row is not None:
                rows.append(body_row)
            if footer_row is not None:
                rows.append(footer_row)
            if not rows:
                return Text()
            return Group(*rows) if len(rows) > 1 else rows[0]

        now = time.monotonic()
        if self._spinner is None:
            rows = []
            if running_block is not None:
                rows.append(running_block)
            if body_row is not None:
                rows.append(body_row)
            if footer_row is not None:
                rows.append(footer_row)
            if not rows:
                return Text()
            return Group(*rows) if len(rows) > 1 else rows[0]
        if self._in_thinking_frame:
            verb = "" if self._plain else THINKING_VERB
        else:
            verb = self._spinner.current_verb(now)
        elapsed_label = self._spinner.elapsed_label(now)
        status_row = format_status_row(
            verb,
            elapsed_label,
            _LIVE_STATUS_HINT,
            plain=self._plain,
            status_label=self._status_label,
            spinner_frame=self._spinner.current_frame(now),
        )
        queue_hint_row = Text(
            "Type to queue for the next turn",
            style=token_rich_style(StyleToken.SYSTEM),
        )
        rows = []
        if running_block is not None:
            rows.append(running_block)
        if self._in_thinking_frame and body_row is None:
            rows.append(Text())
        elif body_row is not None:
            rows.append(body_row)
        if footer_row is not None:
            rows.append(footer_row)
        rows.append(status_row)
        rows.append(queue_hint_row)
        return Group(*rows)


def _render_tool_block(event: ToolEvent) -> Group:
    body_for_detection = event.full_content or event.content or ""
    if is_diff_result(event.tool_name, body_for_detection):
        return _render_diff_block(event, public_title=True)
    return _render_plain_tool_block(
        event,
        cap=_TOOL_BLOCK_TRUNCATE_LINES,
        include_event_markers=True,
        hint_style="dim italic",
        public_title=True,
    )


def _render_full_tool_block(event: ToolEvent, *, cap: int | None = None) -> Group:
    body_for_detection = event.full_content or event.content or ""
    if is_diff_result(event.tool_name, body_for_detection):
        return _render_diff_block(
            event,
            cap=cap,
            public_title=False,
            include_event_markers=False,
        )
    return _render_plain_tool_block(
        event,
        cap=cap,
        include_event_markers=False,
        hint_style="dim",
        public_title=False,
    )


def _render_plain_tool_block(
    event: ToolEvent,
    *,
    cap: int | None,
    include_event_markers: bool,
    hint_style: str,
    public_title: bool,
) -> Group:
    body_text = event.full_content or event.content or ""
    rows = [
        _tool_title_row(
            event,
            include_event_markers=include_event_markers,
            public_title=public_title,
        ),
        _collapsed_body_row(
            body_text,
            cap=cap,
            hint_style=hint_style,
            max_chars=_TOOL_BLOCK_TRUNCATE_CHARS if public_title else None,
        ),
    ]
    if hint := format_schema_hint(
        event.reason_code,
        event.model_tool_name or event.tool_name,
    ):
        rows.append(Text(hint, style=token_rich_style(StyleToken.MUTED)))
    return Group(*rows)


def _diff_line_style(line: str) -> str:
    if line.startswith("+++") or line.startswith("---"):
        return "bold"
    if line.startswith("+"):
        return "green"
    if line.startswith("-"):
        return "red"
    if line.startswith("@@"):
        return "cyan"
    if line.startswith("diff --git ") or line.startswith("index "):
        return "dim"
    return ""


def _render_diff_block(
    event: ToolEvent,
    *,
    cap: int | None = _TOOL_BLOCK_TRUNCATE_LINES,
    public_title: bool = True,
    include_event_markers: bool = True,
) -> Group:
    title_row = _tool_title_row(
        event,
        include_event_markers=include_event_markers,
        public_title=public_title,
    )
    body_text = (event.full_content or event.content or "").rstrip()
    if not body_text:
        body_text = "(no output)"
    lines = body_text.split("\n")
    body_row = Text()
    if cap is not None and len(lines) > cap:
        visible = lines[:cap]
        omitted = len(lines) - cap
        for line in visible:
            style = _diff_line_style(line)
            body_row.append(f"  {line}\n", style=style)
        body_row.append(
            f"  … +{omitted} lines (use /expand to see all)\n",
            style="dim italic",
        )
    else:
        for line in lines:
            style = _diff_line_style(line)
            body_row.append(f"  {line}\n", style=style)

    return Group(title_row, body_row)


def _tool_title_row(
    event: ToolEvent,
    *,
    include_event_markers: bool,
    public_title: bool,
) -> Text:
    exit_code = event.exit_code
    is_ok = exit_code in (None, 0)
    state_token = StyleToken.SUCCESS if is_ok else StyleToken.ERROR
    title_row = Text()
    title_row.append_text(
        marker_text(MARKER_TOOL_OK if is_ok else MARKER_TOOL_FAIL, bold=True)
    )
    title_row.append(" ")
    title = (
        format_public_tool_activity(
            event.model_tool_name or event.tool_name,
            pending=False,
        )
        if public_title
        else _verb_form_title(event)
    )
    title_row.append(title, style=token_rich_style(state_token, bold=True))
    if include_event_markers:
        title_row.append(
            _tool_event_markers(event),
            style=token_rich_style(StyleToken.MUTED),
        )
    duration = format_tool_duration(event.duration_ms)
    if duration:
        title_row.append(
            f" · {duration}",
            style=token_rich_style(StyleToken.MUTED),
        )
    if exit_code is not None and exit_code != 0:
        title_row.append(
            f" ✗ (exit {exit_code})",
            style=token_rich_style(StyleToken.ERROR, bold=True),
        )
    return title_row


def _collapsed_body_row(
    body_text: str,
    *,
    cap: int | None,
    hint_style: str,
    max_chars: int | None = None,
) -> Text:
    from openminion.cli.status.activity_ledger import collapse_output

    length_truncated = max_chars is not None and len(body_text) > max_chars
    collapsed = collapse_output(
        body_text[:max_chars] if length_truncated else body_text,
        max_lines=cap if cap is not None else 10**9,
    )
    body_row = Text()
    body_style = token_rich_style(StyleToken.MUTED)
    for index, line in enumerate(collapsed.visible_lines):
        prefix = "  └ " if index == 0 else "    "
        body_row.append(f"{prefix}{line}\n", style=body_style)
    if length_truncated:
        body_row.append(
            "    … output truncated (use /expand to see all)\n", style=hint_style
        )
    elif collapsed.truncated:
        body_row.append(f"    {collapsed.expand_hint}\n", style=hint_style)
    return body_row


def _tool_event_markers(event: ToolEvent) -> str:
    canonical = event.model_tool_name or event.tool_name
    runtime = event.runtime_tool_name
    provenance = format_tool_provenance_marker(
        model_tool_name=canonical,
        runtime_tool_name=runtime,
        family_has_multiple_providers=bool(runtime and runtime != canonical),
    )
    fallback = format_tool_fallback_marker(
        runtime_fallback_used=event.runtime_fallback_used,
        runtime_fallback_chain=event.runtime_fallback_chain,
    )
    return f"{provenance}{fallback}"


def _verb_form_title(event: ToolEvent) -> str:
    name = (event.tool_name or "tool").strip() or "tool"
    args = dict(event.args or {})
    if not args:
        return name
    # Tool-family arg picker.
    arg_value: Any = None
    for key in ("cmd", "command", "path", "file", "query", "pattern", "url"):
        if key in args:
            arg_value = args[key]
            break
    if arg_value is None:
        # Fall back to the first arg value.
        try:
            arg_value = next(iter(args.values()))
        except StopIteration:
            arg_value = None
    if arg_value is None:
        return name
    arg_str = str(arg_value).strip()
    if len(arg_str) > 60:
        arg_str = arg_str[:57] + "..."
    return f"{name}({arg_str})"


def _body_line_count(event: ToolEvent) -> int:
    body = (event.full_content or event.content or "").rstrip()
    if not body:
        return 0
    return body.count("\n") + 1


_format_elapsed_seconds = format_elapsed_label


def _render_in_progress_tool_block(
    tool_name: str,
    args: dict[str, Any] | None = None,
    elapsed_seconds: float = 0.0,
    *,
    public_title: bool = True,
) -> Group:
    synthetic = ToolEvent(
        tool_name=tool_name,
        args=dict(args or {}),
        content="",
        full_content="",
    )
    title = (
        format_public_tool_activity(tool_name, pending=True)
        if public_title
        else f"Running {_verb_form_title(synthetic)}"
    )

    title_row = Text()
    title_row.append_text(marker_text(MARKER_TOOL_RUNNING, bold=True))
    title_row.append(" ")
    title_row.append(
        title,
        style=token_rich_style(StyleToken.WARNING, bold=True),
    )
    if int(max(0.0, elapsed_seconds)) > 0:
        title_row.append(
            f" · {_format_elapsed_seconds(elapsed_seconds)}",
            style="dim",
        )

    return Group(title_row)


def is_truncated(event: ToolEvent) -> bool:
    body = event.full_content or event.content or ""
    return (
        _body_line_count(event) > _TOOL_BLOCK_TRUNCATE_LINES
        or len(body) > _TOOL_BLOCK_TRUNCATE_CHARS
    )


__all__ = [
    "TerminalTurnHandle",
    "_render_full_tool_block",
    "_render_tool_block",
    "is_truncated",
]
