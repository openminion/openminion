"""Bridge file-mention resolution into terminal submission."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openminion.cli.presentation.file_mentions import (
    MentionError,
    MentionResolution,
    resolve_file_mentions,
)


def workspace_roots_for(runtime: Any, working_dir: str) -> tuple[Path, ...]:
    roots: list[Path] = []
    if working_dir:
        roots.append(Path(working_dir))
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


def resolve_submission(
    text: str, *, runtime: Any, working_dir: str
) -> MentionResolution:
    return resolve_file_mentions(
        text, workspace_roots=workspace_roots_for(runtime, working_dir)
    )


def prepare_submission(
    text: str, *, runtime: Any, working_dir: str, transcript: Any
) -> tuple[str | None, str]:
    resolution = resolve_submission(text, runtime=runtime, working_dir=working_dir)
    if resolution.blocked:
        return None, mention_block_message(resolution.errors)
    if resolution.files:
        transcript.render_attached_files(resolution.files)
    return resolution.expanded_text(), ""
