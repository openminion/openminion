"""Resolve `@path` mentions into verified file references for user messages."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

MAX_FILES: Final = 8
MAX_FILE_BYTES: Final = 16 * 1024
MAX_TOTAL_BYTES: Final = 64 * 1024
_REFERENCE_ONLY_BYTES: Final = 64 * 1024
_PREVIEW_LINES: Final = 200
_BINARY_PROBE_BYTES: Final = 8192
_LANGUAGE_BY_SUFFIX: Final = {
    ".py": "python",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".sh": "bash",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".sql": "sql",
    ".ini": "ini",
    ".cfg": "ini",
    ".txt": "text",
}
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


@dataclass(frozen=True)
class MentionError:
    code: str
    token: str
    path: str = ""
    message: str = ""


@dataclass(frozen=True)
class ReferencedFile:
    path: str
    size_bytes: int
    sha256: str
    content: str | None = None
    truncated: bool = False
    reference_only: bool = False


@dataclass(frozen=True)
class MentionResolution:
    cleaned_text: str
    files: tuple[ReferencedFile, ...] = ()
    errors: tuple[MentionError, ...] = field(default_factory=tuple)

    @property
    def blocked(self) -> bool:
        return any(error.code != "not_found" for error in self.errors)

    def expanded_text(self) -> str:
        block = render_referenced_files(self.files)
        if not block:
            return self.cleaned_text
        separator = "\n\n" if self.cleaned_text.strip() else ""
        return f"{self.cleaned_text}{separator}{block}"


@dataclass(frozen=True)
class _MentionToken:
    start: int
    end: int
    text: str
    raw: str


def _tokens(text: str) -> list[_MentionToken]:
    tokens: list[_MentionToken] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] != "@":
            index += 1
            continue
        if index > 0 and not text[index - 1].isspace():
            index += 1
            continue
        start = index
        cursor = index + 1
        if cursor < length and text[cursor] == '"':
            closing = text.find('"', cursor + 1)
            if closing == -1:
                break
            value = text[cursor + 1 : closing]
            end = closing + 1
        else:
            end = cursor
            while end < length and not text[end].isspace():
                end += 1
            value = text[cursor:end]
        index = end
        if not value or value in {".", "./"}:
            continue
        if _URL_RE.match(value) or "*" in value:
            continue
        tokens.append(
            _MentionToken(start=start, end=end, text=value, raw=text[start:end])
        )
    return tokens


def _resolve_path(
    value: str, workspace_roots: tuple[Path, ...]
) -> tuple[Path | None, Path | None]:
    roots = tuple(root.expanduser().resolve(strict=False) for root in workspace_roots)
    if not roots:
        return None, None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = roots[0] / candidate
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return None, None
    for index, root in enumerate(roots):
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        return resolved, root if index == 0 else root
    return resolved, None


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:_BINARY_PROBE_BYTES]


def _relative_display(resolved: Path, roots: tuple[Path, ...]) -> str:
    for root in roots:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preview(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    return "\n".join(lines[:_PREVIEW_LINES])


def _resolve_candidate(
    token: _MentionToken, roots: tuple[Path, ...]
) -> tuple[Path | None, MentionError | None]:
    resolved, _match_root = _resolve_path(token.text, roots)
    if resolved is None:
        return None, None
    if not any(_is_inside(resolved, root) for root in roots):
        return None, MentionError(
            "outside_workspace",
            token.raw,
            token.text,
            "path resolves outside the workspace roots",
        )
    if not resolved.exists():
        return None, MentionError(
            "not_found", token.raw, token.text, "file does not exist"
        )
    if resolved.is_dir():
        return None, None
    return resolved, None


def _read_reference(
    token: _MentionToken,
    resolved: Path,
    roots: tuple[Path, ...],
    *,
    max_file_bytes: int,
) -> tuple[ReferencedFile | None, MentionError | None, int]:
    try:
        size = resolved.stat().st_size
        with resolved.open("rb") as handle:
            head = handle.read(_REFERENCE_ONLY_BYTES + 1)
    except OSError:
        return (
            None,
            MentionError("not_found", token.raw, token.text, "file is unreadable"),
            0,
        )
    if _is_binary(head):
        return (
            None,
            MentionError("binary", token.raw, token.text, "binary files are refused"),
            0,
        )
    if size > _REFERENCE_ONLY_BYTES:
        return (
            ReferencedFile(
                path=_relative_display(resolved, roots),
                size_bytes=size,
                sha256=_sha256_file(resolved),
                content=None,
                reference_only=True,
            ),
            None,
            0,
        )
    try:
        data = resolved.read_bytes()
        text_data = data.decode("utf-8")
    except OSError:
        return (
            None,
            MentionError("not_found", token.raw, token.text, "file is unreadable"),
            0,
        )
    except UnicodeDecodeError:
        return (
            None,
            MentionError("binary", token.raw, token.text, "file is not UTF-8 text"),
            0,
        )
    if size <= max_file_bytes:
        content = text_data
        truncated = False
    else:
        content = _preview(data)
        truncated = True
    return (
        ReferencedFile(
            path=_relative_display(resolved, roots),
            size_bytes=size,
            sha256=_sha256_bytes(data),
            content=content,
            truncated=truncated,
        ),
        None,
        size,
    )


def resolve_file_mentions(
    text: str,
    *,
    workspace_roots: tuple[Path, ...],
    max_files: int = MAX_FILES,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> MentionResolution:
    roots = tuple(root.expanduser().resolve(strict=False) for root in workspace_roots)
    tokens = _tokens(text)
    if not tokens:
        return MentionResolution(cleaned_text=text)
    removals: list[tuple[int, int]] = []
    files: list[ReferencedFile] = []
    errors: list[MentionError] = []
    seen: set[Path] = set()
    total_content_bytes = 0
    for token in tokens:
        resolved, error = _resolve_candidate(token, roots)
        if error is not None:
            errors.append(error)
            if error.code != "not_found":
                removals.append((token.start, token.end))
            continue
        if resolved is None:
            continue
        if resolved in seen:
            removals.append((token.start, token.end))
            continue
        if len(files) >= max_files:
            errors.append(
                MentionError(
                    "too_many",
                    token.raw,
                    token.text,
                    f"at most {max_files} files can be referenced",
                )
            )
            continue
        reference, read_error, counted = _read_reference(
            token, resolved, roots, max_file_bytes=max_file_bytes
        )
        if read_error is not None:
            errors.append(read_error)
            removals.append((token.start, token.end))
            continue
        if reference is None:
            continue
        if total_content_bytes + counted > max_total_bytes:
            errors.append(
                MentionError(
                    "too_large",
                    token.raw,
                    token.text,
                    f"referenced content exceeds {max_total_bytes} bytes",
                )
            )
            continue
        total_content_bytes += counted
        seen.add(resolved)
        files.append(reference)
        removals.append((token.start, token.end))
    cleaned = _remove_ranges(text, removals)
    return MentionResolution(
        cleaned_text=cleaned.strip(), files=tuple(files), errors=tuple(errors)
    )


def _is_inside(resolved: Path, root: Path) -> bool:
    try:
        resolved.relative_to(root)
    except ValueError:
        return False
    return True


def _remove_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return text
    result: list[str] = []
    cursor = 0
    for start, end in sorted(ranges):
        if start < cursor:
            continue
        result.append(text[cursor:start])
        cursor = end
    result.append(text[cursor:])
    return "".join(result)


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"


def render_referenced_files(files: tuple[ReferencedFile, ...]) -> str:
    if not files:
        return ""
    lines = ["Referenced files:"]
    for item in files:
        lines.append(
            f"- {item.path} ({format_size(item.size_bytes)}, sha256: {item.sha256})"
        )
        if item.reference_only or item.content is None:
            lines.append("  reference only; read the file for content.")
            continue
        language = _LANGUAGE_BY_SUFFIX.get(Path(item.path).suffix.lower(), "")
        lines.append("  content:")
        lines.append(f"  ```{language}")
        for line in item.content.splitlines():
            lines.append(f"  {line}")
        if item.truncated:
            lines.append("  [truncated, use file.read for the rest]")
        lines.append("  ```")
    return "\n".join(lines)
