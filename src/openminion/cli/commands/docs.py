"""Read package-local Markdown offline; read-only, no cache and no network."""

from __future__ import annotations

import argparse
import io
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from rich.console import Console
from rich.markdown import Markdown

from openminion.base.config.env import resolve_environment_config
from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload

DOCS_URL: Final = "https://www.openminion.com/docs/"
DEFAULT_SEARCH_LIMIT: Final = 50
_PAGE_SUFFIX: Final = ".md"


class DocsCommandError(Exception):
    """A refused docs operation with its shell exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class _DocPage:
    path: str
    title: str


def _has_markdown(root: Path) -> bool:
    return root.is_dir() and next(root.rglob(f"*{_PAGE_SUFFIX}"), None) is not None


def _resolve_docs_root() -> Path:
    configured = resolve_environment_config().get("OPENMINION_DOCS_ROOT", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if not _has_markdown(candidate):
            raise DocsCommandError(
                f"OPENMINION_DOCS_ROOT does not contain Markdown: {configured}"
            )
        return candidate.resolve()

    for parent in Path(__file__).resolve().parents:
        docs_root = parent / "docs"
        if (parent / "pyproject.toml").is_file() and _has_markdown(docs_root):
            return docs_root.resolve()

    raise DocsCommandError(
        f"Local documentation is not available in this installation.\nDocs: {DOCS_URL}"
    )


def _page_title(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            if title:
                return title
    return path.stem


def _is_within_root(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _iter_pages(root: Path) -> tuple[_DocPage, ...]:
    pages = []
    for path in sorted(root.rglob(f"*{_PAGE_SUFFIX}")):
        if not path.is_file():
            continue
        if not _is_within_root(root, path):
            raise DocsCommandError(
                f"Refused docs page outside the docs root: {path.relative_to(root).as_posix()}",
                2,
            )
        relative = path.relative_to(root).as_posix()
        try:
            title = _page_title(path)
        except OSError as exc:
            raise DocsCommandError(
                f"Cannot read docs page {relative}: {exc.strerror or exc}"
            ) from exc
        pages.append(_DocPage(path=relative, title=title))
    return tuple(pages)


def _requested_page(page: str) -> str:
    stripped = page.strip()
    pure = PurePosixPath(stripped)
    if (
        not stripped
        or pure.is_absolute()
        or "\\" in stripped
        or any(part in ("", "..") for part in pure.parts)
    ):
        raise DocsCommandError(
            f"Invalid page path {page!r}: use a relative page under the docs root.",
            2,
        )
    suffix = pure.suffix.lower()
    if suffix and suffix != _PAGE_SUFFIX:
        raise DocsCommandError(
            f"Refused {page!r}: only Markdown pages can be shown.",
            2,
        )
    return pure.with_suffix("").as_posix() if suffix else pure.as_posix()


def _match_page(pages: tuple[_DocPage, ...], page: str) -> _DocPage:
    requested = _requested_page(page)
    by_rel = {
        candidate.path.removesuffix(_PAGE_SUFFIX): candidate for candidate in pages
    }
    if requested in by_rel:
        return by_rel[requested]
    candidates = [
        candidate
        for candidate in pages
        if "/" not in requested and Path(candidate.path).stem == requested
    ]
    candidates = candidates or [
        candidate
        for candidate in pages
        if Path(candidate.path).stem.startswith(requested)
        or candidate.path.removesuffix(_PAGE_SUFFIX).startswith(requested)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        matches = "\n".join(f"  {candidate.path}" for candidate in candidates)
        raise DocsCommandError(
            f"Page prefix {page!r} is ambiguous. Matches:\n{matches}", 1
        )
    raise DocsCommandError(
        f"Page {requested!r} was not found under the docs root.\n"
        "Run `openminion docs` to list every page.",
        1,
    )


def _render_markdown(text: str) -> str:
    output = io.StringIO()
    console = Console(
        file=output,
        force_terminal=False,
        color_system=None,
        width=max(40, shutil.get_terminal_size((100, 24)).columns),
    )
    console.print(Markdown(text))
    return output.getvalue()


def _print_rendered(text: str, *, no_pager: bool) -> int:
    rendered = _render_markdown(text)
    pager = resolve_environment_config().get("PAGER", "").strip()
    pager_failed = False
    if not no_pager and pager and sys.stdout.isatty():
        try:
            completed = subprocess.run(  # noqa: S603 - PAGER is an operator-owned command, never shell-evaluated
                shlex.split(pager),
                input=rendered,
                text=True,
                check=False,
            )
        except (OSError, ValueError) as exc:
            pager_failed = True
            print(f"openminion: could not start pager: {exc}", file=sys.stderr)
        else:
            if completed.returncode == 0:
                return 0
            pager_failed = True
            print(
                f"openminion: pager exited with status {completed.returncode}",
                file=sys.stderr,
            )
    sys.stdout.write(rendered)
    sys.stdout.flush()
    return 1 if pager_failed else 0


def _print_index(pages: tuple[_DocPage, ...], *, as_json: bool) -> None:
    if as_json:
        print_json_payload([{"path": page.path, "title": page.title} for page in pages])
        return
    groups: dict[str, list[_DocPage]] = {}
    for page in pages:
        groups.setdefault(PurePosixPath(page.path).parent.as_posix(), []).append(page)
    print(f"{len(pages)} pages")
    for directory in sorted(groups):
        if directory != ".":
            print(f"{directory}/")
        for page in groups[directory]:
            print(f"  {page.path}  {page.title}")


def _print_page(
    root: Path,
    page: _DocPage,
    *,
    as_json: bool,
    raw: bool,
    no_pager: bool,
) -> int:
    content = (root / page.path).read_bytes()
    if raw:
        sys.stdout.buffer.write(content)
        sys.stdout.flush()
        return 0
    text = content.decode("utf-8", errors="replace")
    if as_json:
        print_json_payload({"path": page.path, "title": page.title, "content": text})
        return 0
    return _print_rendered(text, no_pager=no_pager)


def _search_pages(
    root: Path,
    pages: tuple[_DocPage, ...],
    query: str,
    limit: int,
) -> list[dict[str, object]]:
    matches: list[dict[str, object]] = []
    folded_query = query.casefold()
    for page in pages:
        if len(matches) >= limit:
            break
        try:
            text = (root / page.path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise DocsCommandError(
                f"Cannot read docs page {page.path}: {exc.strerror or exc}"
            ) from exc
        for line_number, line in enumerate(text.splitlines(), start=1):
            if folded_query in line.casefold():
                matches.append(
                    {"path": page.path, "line": line_number, "text": line.strip()}
                )
                if len(matches) >= limit:
                    break
    return matches


def _print_search(matches: list[dict[str, object]], *, as_json: bool) -> None:
    if as_json:
        print_json_payload(matches)
        return
    for match in matches:
        print(f"{match['path']}:{match['line']}: {match['text']}")


def run_docs(args: argparse.Namespace) -> int:
    target = str(getattr(args, "target", "") or "").strip()
    query = str(getattr(args, "query", "") or "").strip()
    as_json = bool(getattr(args, "json", False))
    raw = bool(getattr(args, "raw", False))
    no_pager = bool(getattr(args, "no_pager", False))
    limit = int(getattr(args, "limit", DEFAULT_SEARCH_LIMIT))
    try:
        if raw and as_json:
            raise DocsCommandError("--raw and --json cannot be combined.", 2)
        if target == "search" and not query:
            raise DocsCommandError("A non-empty search query is required.", 2)
        if raw and target in ("", "path", "search"):
            raise DocsCommandError("--raw is only valid when showing a page.", 2)
        if query and target != "search":
            raise DocsCommandError("Showing a page takes one PAGE argument.", 2)
        root = _resolve_docs_root()
        if target == "path":
            if as_json:
                print_json_payload({"path": str(root)})
            else:
                print(root)
            return 0
        pages = _iter_pages(root)
        if not target:
            _print_index(pages, as_json=as_json)
            return 0
        if target == "search":
            matches = _search_pages(root, pages, query, limit)
            _print_search(matches, as_json=as_json)
            return 0
        page = _match_page(pages, target)
        return _print_page(root, page, as_json=as_json, raw=raw, no_pager=no_pager)
    except DocsCommandError as exc:
        print(f"openminion: {exc}", file=sys.stderr)
        return exc.exit_code


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    docs = subparsers.add_parser("docs", help="Read the package documentation locally")
    docs.add_argument(
        "target",
        nargs="?",
        default="",
        metavar="PAGE|search|path",
        help="Page stem or relative path; 'search' with a query; or 'path'.",
    )
    docs.add_argument(
        "query",
        nargs="?",
        default="",
        metavar="QUERY",
        help="Casefolded search query for `docs search`.",
    )
    docs.add_argument(
        "--raw",
        action="store_true",
        help="Print the page bytes without Markdown rendering.",
    )
    docs.add_argument(
        "--no-pager",
        action="store_true",
        help="Do not pipe the rendered page through $PAGER.",
    )
    docs.add_argument(
        "--limit",
        type=_positive_int,
        default=DEFAULT_SEARCH_LIMIT,
        metavar="N",
        help=f"Maximum search results (default: {DEFAULT_SEARCH_LIMIT}).",
    )
    add_json_output_flag(docs)
    docs.set_defaults(handler=run_docs, needs_app=False)
