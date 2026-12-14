"""Read-only Claude Code import planner; it renders a plan and never writes."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import yaml

from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload

SCHEMA_VERSION: Final = "openminion.import.v1"
SOURCE_NAME: Final = "claude-code"
MAX_MARKDOWN_BYTES: Final = 64 * 1024
MAX_TOTAL_BYTES: Final = 1024 * 1024
_SKILL_FILENAME: Final = "SKILL.md"
_MEMORY_FILENAME: Final = "MEMORY.md"
_SECRET_PATTERNS: Final = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
)
_NOT_IMPORTED_FILES: Final = (
    ("settings.json", "permissions/hooks/env"),
    (".claude.json", "Claude Code settings"),
    (".credentials.json", "credentials"),
)
_EXCLUDED_SOURCE_NAMES: Final = frozenset(
    {"settings.json", ".claude.json", ".credentials.json", "id_rsa", "id_ed25519"}
)
_EXCLUDED_SOURCE_SUFFIXES: Final = (".key", ".pem")
_EXCLUDED_SOURCE_DIRS: Final = frozenset({"agents", "commands"})


@dataclass(frozen=True, slots=True)
class _PlanEntry:
    kind: str
    source: str
    name: str
    action: str
    reason: str
    content_hash: str = ""
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        payload = {
            "kind": self.kind,
            "source": self.source,
            "name": self.name,
            "action": self.action,
            "reason": self.reason,
        }
        if self.content_hash:
            payload["content_hash"] = self.content_hash
        if self.detail:
            payload["detail"] = self.detail
        return payload


@dataclass(slots=True)
class _Plan:
    source_home: Path
    project: Path
    entries: list[_PlanEntry] = field(default_factory=list)
    skills_found: int = 0
    memory_sections: int = 0
    project_files: list[str] = field(default_factory=list)
    not_imported: list[dict[str, str]] = field(default_factory=list)


def _hash_bytes(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _valid_front_matter(text: str) -> dict[str, object]:
    """Return parsed front matter only when the YAML block is well formed."""

    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}
    closing = next(
        (
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() == "---"
        ),
        None,
    )
    if closing is None:
        return {}
    try:
        parsed = yaml.safe_load("\n".join(lines[1:closing]))
    except yaml.YAMLError:
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _front_matter_text(front_matter: dict[str, object], key: str) -> str:
    value = front_matter.get(key)
    if not isinstance(value, str):
        return ""
    return value.strip()


def _source_relative(path: Path, root: Path) -> Path | None:
    """Resolve one source file and enforce containment and exclusion once."""

    try:
        resolved = path.resolve()
        relative = resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    if relative.parts and relative.parts[0] in _EXCLUDED_SOURCE_DIRS:
        return None
    if (
        resolved.name in _EXCLUDED_SOURCE_NAMES
        or resolved.suffix.lower() in _EXCLUDED_SOURCE_SUFFIXES
    ):
        return None
    return relative


def _read_markdown(
    path: Path,
    root: Path,
    *,
    remaining_total: int,
) -> tuple[bytes | None, str]:
    if _source_relative(path, root) is None:
        return None, "skipped:unsupported"
    try:
        size = path.stat().st_size
    except OSError:
        return None, "skipped:unsupported"
    if size > MAX_MARKDOWN_BYTES or size > remaining_total:
        return None, "skipped:too_large"
    try:
        content = path.read_bytes()
        content.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None, "skipped:unsupported"
    return content, ""


def _skill_entries(plan: _Plan, home: Path, remaining_total: int) -> int:
    skills_root = home / "skills"
    if not skills_root.is_dir():
        return remaining_total
    for skill_path in sorted(skills_root.glob(f"*/{_SKILL_FILENAME}")):
        plan.skills_found += 1
        rel = skill_path.relative_to(home).as_posix()
        content, reason = _read_markdown(
            skill_path, home, remaining_total=remaining_total
        )
        if content is None:
            plan.entries.append(
                _PlanEntry("skill", rel, skill_path.parent.name, "skipped", reason)
            )
            continue
        remaining_total -= len(content)
        text = content.decode("utf-8")
        if _contains_secret(text):
            plan.entries.append(
                _PlanEntry(
                    "skill", rel, skill_path.parent.name, "skipped", "skipped:secret"
                )
            )
            continue
        front_matter = _valid_front_matter(text)
        name = _front_matter_text(front_matter, "name")
        description = _front_matter_text(front_matter, "description")
        if not front_matter or not name or not description:
            plan.entries.append(
                _PlanEntry(
                    "skill",
                    rel,
                    skill_path.parent.name,
                    "skipped",
                    "skipped:invalid",
                    detail="frontmatter requires name and description",
                )
            )
            continue
        plan.entries.append(
            _PlanEntry(
                "skill",
                rel,
                name,
                "new",
                "new",
                content_hash=_hash_bytes(content),
                detail="draft; trust=untrusted_local",
            )
        )
    return remaining_total


def _memory_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    title = ""
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if title:
                sections.append((title, "\n".join(body).strip()))
            title = line[3:].strip()
            body = []
        elif title:
            body.append(line)
    if title:
        sections.append((title, "\n".join(body).strip()))
    return sections


def _memory_entries(
    plan: _Plan,
    path: Path,
    home: Path,
    *,
    kind: str,
    record_type: str,
    remaining_total: int,
) -> int:
    rel = path.relative_to(home).as_posix()
    content, reason = _read_markdown(path, home, remaining_total=remaining_total)
    if content is None:
        plan.entries.append(_PlanEntry(kind, rel, path.name, "skipped", reason))
        return remaining_total
    remaining_total -= len(content)
    text = content.decode("utf-8")
    sections = _memory_sections(text)
    plan.memory_sections += len(sections)
    if text.strip() and not sections:
        plan.entries.append(
            _PlanEntry(
                kind,
                rel,
                path.name,
                "skipped",
                "skipped:unsupported",
                detail="no level-two sections to plan",
            )
        )
        return remaining_total
    if _contains_secret(text):
        plan.entries.append(
            _PlanEntry(kind, rel, path.name, "skipped", "skipped:secret")
        )
        return remaining_total
    for title, body in sections:
        payload = f"{record_type}:{title}\n{body}".encode()
        plan.entries.append(
            _PlanEntry(
                kind,
                f"{rel}#{title}",
                title,
                "new",
                "new",
                content_hash=_hash_bytes(payload),
                detail=f"memory candidate type={record_type}",
            )
        )
    return remaining_total


def _scan_memory(plan: _Plan, home: Path, remaining_total: int) -> int:
    personal = home / "CLAUDE.md"
    if personal.is_file():
        remaining_total = _memory_entries(
            plan,
            personal,
            home,
            kind="memory",
            record_type="user_preference",
            remaining_total=remaining_total,
        )
    projects_root = home / "projects"
    if projects_root.is_dir():
        for memory_path in sorted(projects_root.glob(f"*/memory/{_MEMORY_FILENAME}")):
            remaining_total = _memory_entries(
                plan,
                memory_path,
                home,
                kind="memory",
                record_type="fact",
                remaining_total=remaining_total,
            )
    return remaining_total


def _project_instructions(plan: _Plan) -> None:
    for candidate in (
        plan.project / "CLAUDE.md",
        plan.project / ".claude" / "CLAUDE.md",
    ):
        if candidate.is_file():
            plan.project_files.append(str(candidate))
    for name, reason in _NOT_IMPORTED_FILES:
        if (plan.source_home / name).exists():
            plan.not_imported.append({"path": name, "reason": reason})
    for directory, reason in (("agents", "subagents"), ("commands", "slash commands")):
        if (plan.source_home / directory).is_dir():
            plan.not_imported.append({"path": directory + "/", "reason": reason})


def _aggregate(entries: list[_PlanEntry]) -> dict[str, object]:
    return {
        "found": len(entries),
        "new": sum(1 for entry in entries if entry.action == "new"),
        "skipped": sum(1 for entry in entries if entry.action == "skipped"),
    }


def _plan_payload(plan: _Plan) -> dict[str, object]:
    skill_entries = [entry for entry in plan.entries if entry.kind == "skill"]
    memory_entries = [entry for entry in plan.entries if entry.kind == "memory"]
    return {
        "schema": SCHEMA_VERSION,
        "source": SOURCE_NAME,
        "source_home": str(plan.source_home),
        "project": str(plan.project),
        "dry_run": True,
        "skills": _aggregate(skill_entries),
        "memory": {**_aggregate(memory_entries), "sections": plan.memory_sections},
        "project_instructions": {
            "paths": plan.project_files,
            "present": bool(plan.project_files),
            "already_used": None,
            "imported": False,
        },
        "not_imported": plan.not_imported,
        "entries": [entry.as_dict() for entry in plan.entries],
    }


def _print_plan(plan: _Plan) -> None:
    skills = _aggregate([entry for entry in plan.entries if entry.kind == "skill"])
    memory = _aggregate([entry for entry in plan.entries if entry.kind == "memory"])
    print(f"source: {SOURCE_NAME} ({plan.source_home})")
    print(
        f"skills: {skills['found']} found, {skills['new']} new, "
        f"{skills['skipped']} skipped"
    )
    print(
        f"memory: {plan.memory_sections} sections, {memory['new']} new, "
        f"{memory['skipped']} skipped"
    )
    if plan.project_files:
        print(
            "project instructions: CLAUDE.md present, not imported; "
            "project-context usage is outside this planner"
        )
    else:
        print("project instructions: none found")
    if plan.not_imported:
        details = ", ".join(
            f"{item['path']} ({item['reason']})" for item in plan.not_imported
        )
        print(f"not imported: {details}")
    for entry in plan.entries:
        if entry.action == "skipped":
            print(f"  skipped {entry.kind} {entry.source}: {entry.reason}")


def run_import(args: argparse.Namespace) -> int:
    source = str(getattr(args, "import_source", "") or "")
    if source != SOURCE_NAME:
        print(f"openminion: unsupported import source {source!r}", file=sys.stderr)
        return 2
    home = Path(str(getattr(args, "source_home", "~/.claude"))).expanduser()
    project = Path(str(getattr(args, "project", "."))).expanduser()
    if not home.is_dir():
        print(f"openminion: Claude Code home not found: {home}", file=sys.stderr)
        return 2
    plan = _Plan(source_home=home.resolve(), project=project.resolve())
    remaining = MAX_TOTAL_BYTES
    remaining = _skill_entries(plan, plan.source_home, remaining)
    _scan_memory(plan, plan.source_home, remaining)
    _project_instructions(plan)
    payload = _plan_payload(plan)
    if bool(getattr(args, "json", False)):
        print_json_payload(payload)
    else:
        _print_plan(plan)
    return 0


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    imports = subparsers.add_parser("import", help="Plan imports from other agents")
    sources = imports.add_subparsers(dest="import_source", required=True)
    claude = sources.add_parser(
        "claude-code", help="Plan a Claude Code migration without writing"
    )
    claude.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the plan; this is the default and only mode in this slice.",
    )
    claude.add_argument(
        "--source-home",
        default="~/.claude",
        help="Claude Code home to read (default: ~/.claude).",
    )
    claude.add_argument(
        "--project",
        default=".",
        help="Project directory to report for CLAUDE.md presence only (default: .).",
    )
    add_json_output_flag(claude)
    claude.set_defaults(handler=run_import, needs_app=False)
