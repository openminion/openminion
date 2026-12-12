# ruff: noqa: S101 - pytest assertions are the test contract
"""CLI import command: Claude Code dry-run planner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openminion.cli.main import main


@pytest.fixture
def import_home(tmp_path: Path) -> Path:
    home = tmp_path / "home" / ".claude"
    (home / "skills" / "alpha").mkdir(parents=True)
    (home / "skills" / "beta").mkdir()
    (home / "skills" / "broken").mkdir()
    (home / "projects" / "demo" / "memory").mkdir(parents=True)
    (home / "agents").mkdir()
    (home / "commands").mkdir()
    (home / "CLAUDE.md").write_text(
        "# Personal instructions\n\n## Style\nUse short answers.\n\n"
        "## Tools\nPrefer the shell.\n\n## Review\nAsk before deleting.\n",
        encoding="utf-8",
    )
    (home / "skills" / "alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Alpha helper\n---\n\n# Alpha\n\nDo alpha.\n",
        encoding="utf-8",
    )
    (home / "skills" / "beta" / "SKILL.md").write_text(
        "---\nname: beta\ndescription: Beta helper\n---\n\n# Beta\n\nDo beta.\n",
        encoding="utf-8",
    )
    (home / "skills" / "broken" / "SKILL.md").write_text(
        "---\nname: broken\n---\n\n# Broken\n\nNo description.\n",
        encoding="utf-8",
    )
    (home / "projects" / "demo" / "memory" / "MEMORY.md").write_text(
        "## Project fact\nThis project uses SQLite.\n\n"
        "## Project preference\nRun the focused tests first.\n",
        encoding="utf-8",
    )
    (home / "settings.json").write_text(
        '{"env": {"API_TOKEN": "sk-this-is-a-fake-secret-value"}}',
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    (project / "CLAUDE.md").write_text("# Project\n", encoding="utf-8")
    return home


def _run(home: Path, project: Path, *args: str) -> int:
    return main(
        [
            "import",
            "claude-code",
            "--source-home",
            str(home),
            "--project",
            str(project),
            *args,
        ]
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_dry_run_json_plan_and_no_writes(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    before = _snapshot(import_home)

    assert _run(import_home, project, "--json") == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["schema"] == "openminion.import.v1"
    assert payload["source"] == "claude-code"
    assert payload["dry_run"] is True
    assert payload["skills"]["found"] == 3
    assert payload["skills"]["new"] == 2
    assert payload["skills"]["skipped"] == 1
    assert payload["memory"]["sections"] == 5
    assert payload["memory"]["new"] == 5
    assert payload["project_instructions"]["present"] is True
    assert payload["project_instructions"]["already_used"] is None
    assert payload["project_instructions"]["imported"] is False
    assert payload["project_instructions"]["paths"] == [str(project / "CLAUDE.md")]
    assert {item["path"] for item in payload["not_imported"]} == {
        "settings.json",
        "agents/",
        "commands/",
    }
    reasons = {entry["reason"] for entry in payload["entries"]}
    assert "new" in reasons
    assert "skipped:invalid" in reasons
    assert _snapshot(import_home) == before


def test_dry_run_text_plan_reports_project_instructions(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    project = tmp_path / "project"

    assert _run(import_home, project) == 0
    output = capsys.readouterr().out
    assert "source: claude-code" in output
    assert "skills: 3 found, 2 new, 1 skipped" in output
    assert "project instructions: CLAUDE.md present, not imported" in output
    assert "settings.json (permissions/hooks/env)" in output


def test_secret_like_memory_is_skipped_without_leaking(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    leaked_value = "sk-live-fake-token-1234567890"
    (import_home / "CLAUDE.md").write_text(
        f"## Secret\n{leaked_value}\n", encoding="utf-8"
    )

    assert _run(import_home, tmp_path / "project", "--json") == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert leaked_value not in output
    assert any(entry["reason"] == "skipped:secret" for entry in payload["entries"])
    assert payload["memory"]["skipped"] == 1


def test_symlink_outside_source_home_is_skipped(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    outside = tmp_path / "outside.md"
    outside.write_text(
        "---\nname: outside\ndescription: outside skill\n---\n\n# Outside\n",
        encoding="utf-8",
    )
    (import_home / "skills" / "escape").mkdir()
    (import_home / "skills" / "escape" / "SKILL.md").symlink_to(outside)

    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    escaped = [
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/escape/SKILL.md"
    ]
    assert escaped
    assert escaped[0]["reason"] == "skipped:unsupported"
    assert payload["skills"]["skipped"] == 2


def test_oversize_skill_is_skipped(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    (import_home / "skills" / "big").mkdir()
    (import_home / "skills" / "big" / "SKILL.md").write_text(
        "---\nname: big\ndescription: big skill\n---\n" + ("x" * (65 * 1024)),
        encoding="utf-8",
    )

    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    big = [
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/big/SKILL.md"
    ]
    assert big
    assert big[0]["reason"] == "skipped:too_large"


def test_missing_source_home_exits_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))

    assert (
        main(
            [
                "import",
                "claude-code",
                "--source-home",
                str(tmp_path / "missing"),
            ]
        )
        == 2
    )
    assert "not found" in capsys.readouterr().err


def test_malformed_frontmatter_is_skipped(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    (import_home / "skills" / "malformed").mkdir()
    (import_home / "skills" / "malformed" / "SKILL.md").write_text(
        "---\nname: [unterminated\n---\n\n# Malformed\n",
        encoding="utf-8",
    )

    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    entry = next(
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/malformed/SKILL.md"
    )
    assert entry["reason"] == "skipped:invalid"


def test_skill_symlink_to_excluded_settings_is_not_read(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    (import_home / "skills" / "alias").mkdir()
    (import_home / "skills" / "alias" / "SKILL.md").symlink_to(
        import_home / "settings.json"
    )

    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    entry = next(
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/alias/SKILL.md"
    )
    assert entry["reason"] == "skipped:unsupported"
    assert "sk-this-is-a-fake-secret-value" not in json.dumps(payload)


def test_nonempty_personal_claude_md_without_sections_is_reported(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    (import_home / "CLAUDE.md").write_text(
        "A paragraph without headings.\n", encoding="utf-8"
    )

    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    entry = next(
        entry for entry in payload["entries"] if entry["source"] == "CLAUDE.md"
    )
    assert entry["reason"] == "skipped:unsupported"
    assert entry["detail"] == "no level-two sections to plan"


def test_agents_directory_alias_is_not_read_but_permitted_neighbor_is(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    private = import_home / "agents" / "private.md"
    private.write_text(
        "---\nname: private\ndescription: private agent\n---\n\n# Private\n",
        encoding="utf-8",
    )
    (import_home / "skills" / "agent-alias").mkdir()
    (import_home / "skills" / "agent-alias" / "SKILL.md").symlink_to(private)
    read_names: list[str] = []
    original = Path.read_bytes

    def spy(self: Path) -> bytes:
        read_names.append(str(self))
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", spy)
    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    alias = next(
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/agent-alias/SKILL.md"
    )
    assert alias["action"] == "skipped"
    read_resolved = {Path(name).resolve() for name in read_names}
    assert private.resolve() not in read_resolved
    assert (import_home / "skills" / "alpha" / "SKILL.md").resolve() in read_resolved


def test_null_frontmatter_fields_are_invalid_but_valid_neighbor_is_new(
    import_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "runtime-data"))
    (import_home / "skills" / "nulls").mkdir()
    (import_home / "skills" / "nulls" / "SKILL.md").write_text(
        "---\nname: null\ndescription: null\n---\n\n# Nulls\n",
        encoding="utf-8",
    )

    assert _run(import_home, tmp_path / "project", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    nulls = next(
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/nulls/SKILL.md"
    )
    assert nulls["reason"] == "skipped:invalid"
    alpha = next(
        entry
        for entry in payload["entries"]
        if entry["source"] == "skills/alpha/SKILL.md"
    )
    assert alpha["action"] == "new"
