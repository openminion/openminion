"""Bridge file-mention resolution into terminal submission."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openminion.cli.presentation.file_mentions import (
    MentionError,
    resolve_file_mentions,
)
from openminion.cli.presentation.models import ChatMessage, MessageKind


def workspace_roots_for(runtime: Any, working_dir: str) -> tuple[Path, ...]:
    roots: list[Path] = []
    if working_dir:
        roots.append(Path(working_dir))
    if not bool(getattr(runtime, "security_lab_required", False)):
        extra = getattr(runtime, "added_workspace_roots", None)
        if extra is None:
            extra = getattr(runtime, "_added_workspace_roots", ())
        if isinstance(extra, (list, tuple)):
            roots.extend(Path(item) for item in extra if str(item).strip())
    return tuple(roots) or (Path.cwd(),)


def mention_block_message(errors: tuple[MentionError, ...]) -> str:
    lines = ["Cannot attach referenced files:"]
    for error in errors:
        if error.code == "not_found":
            continue
        lines.append(f"- {error.code}: {error.path or error.token} ({error.message})")
    return "\n".join(lines)


def prepare_user_turn(text: str, runtime: Any, transcript: Any) -> str | None:
    working_dir = str(getattr(runtime, "working_dir", "") or "")
    resolution = resolve_file_mentions(
        text,
        workspace_roots=workspace_roots_for(runtime, working_dir),
    )
    if resolution.blocked:
        transcript.push_message(
            ChatMessage(
                kind=MessageKind.SYSTEM,
                sender="system",
                body=mention_block_message(resolution.errors),
            )
        )
        return None
    if resolution.files:
        transcript.render_attached_files(resolution.files)
    return str(resolution.expanded_text())
