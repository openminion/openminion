# ruff: noqa: S101 - pytest assertions are the test contract
"""CLI docs command: index, display, search, and local root resolution."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openminion.cli.commands import docs as docs_command
from openminion.cli.main import main


@pytest.fixture
def docs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "docs"
    (root / "guides").mkdir(parents=True)
    (root / "skills").mkdir()
    (root / "README.md").write_text(
        "# Root Page\n\nAlphaWord first page.\n\n**bold** text\n",
        encoding="utf-8",
    )
    (root / "guides" / "getting-started.md").write_text(
        "# Getting Started\n\nInstall and run.\n",
        encoding="utf-8",
    )
    (root / "guides" / "alpha-one.md").write_text(
        "# Alpha One\n\nalphaword lowercase page.\n",
        encoding="utf-8",
    )
    (root / "guides" / "alpha-two.md").write_text(
        "# Alpha Two\n\nAnother page.\n",
        encoding="utf-8",
    )
    (root / "skills" / "skill.md").write_text(
        "# Skill Page\n\nUse the skill.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENMINION_DOCS_ROOT", str(root))
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
    return root


def test_index_lists_paths_sorted_with_titles(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == [
        {"path": "README.md", "title": "Root Page"},
        {"path": "guides/alpha-one.md", "title": "Alpha One"},
        {"path": "guides/alpha-two.md", "title": "Alpha Two"},
        {"path": "guides/getting-started.md", "title": "Getting Started"},
        {"path": "skills/skill.md", "title": "Skill Page"},
    ]

    assert main(["docs"]) == 0
    text = capsys.readouterr().out
    assert "5 pages" in text
    assert "guides/" in text
    assert "getting-started.md  Getting Started" in text


def test_search_is_casefolded_and_honors_limit(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "search", "ALPHAWORD", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["path"] for item in payload] == [
        "README.md",
        "guides/alpha-one.md",
    ]
    assert all(item["line"] == 3 for item in payload)

    assert main(["docs", "search", "alphaword", "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["README.md:3: AlphaWord first page."]


def test_empty_search_query_returns_two(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "search"]) == 2
    assert "non-empty search query" in capsys.readouterr().err


def test_raw_prints_exact_bytes_and_default_renders_markdown(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = (docs_root / "README.md").read_text(encoding="utf-8")

    assert main(["docs", "README", "--raw"]) == 0
    assert capsys.readouterr().out == expected

    assert main(["docs", "README", "--no-pager"]) == 0
    rendered = capsys.readouterr().out
    assert "# Root Page" not in rendered
    assert "**bold**" not in rendered
    assert "bold" in rendered


def test_raw_and_json_cannot_be_combined(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "README", "--raw", "--json"]) == 2
    assert "--raw and --json" in capsys.readouterr().err


def test_ambiguous_prefix_lists_matches_and_exits_one(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "alpha"]) == 1
    err = capsys.readouterr().err
    assert "ambiguous" in err
    assert "guides/alpha-one.md" in err
    assert "guides/alpha-two.md" in err


def test_unknown_page_exits_one_with_listing_hint(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "getting-startted"]) == 1
    err = capsys.readouterr().err
    assert "was not found" in err
    assert "openminion docs" in err


def test_parent_traversal_and_non_markdown_are_refused(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "../outside.md"]) == 2
    assert "Invalid page path" in capsys.readouterr().err

    assert main(["docs", "notes.txt"]) == 2
    assert "only Markdown pages" in capsys.readouterr().err


def test_missing_docs_root_exits_one_with_url(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENMINION_DOCS_ROOT", raising=False)
    monkeypatch.setattr(docs_command, "_has_markdown", lambda _root: False)

    assert main(["docs"]) == 1
    err = capsys.readouterr().err
    assert "not available" in err
    assert "https://www.openminion.com/docs/" in err


def test_path_prints_resolved_root(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "path", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"path": str(docs_root.resolve())}

    assert main(["docs", "path"]) == 0
    assert capsys.readouterr().out.strip() == str(docs_root.resolve())


def test_no_pager_skips_the_pager_but_default_uses_it(
    docs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeStdout:
        def __init__(self) -> None:
            self.text = ""

        def write(self, value: str) -> None:
            self.text += value

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    fake = _FakeStdout()
    pager_calls: list[object] = []
    monkeypatch.setattr(docs_command.sys, "stdout", fake)
    monkeypatch.setenv("PAGER", "cat")
    monkeypatch.setattr(
        docs_command.subprocess,
        "run",
        lambda *args, **kwargs: (
            pager_calls.append((args, kwargs)),
            SimpleNamespace(returncode=0),
        )[1],
    )

    docs_command._print_rendered("plain text", no_pager=True)
    assert pager_calls == []
    assert "plain text" in fake.text

    docs_command._print_rendered("plain text", no_pager=False)
    assert len(pager_calls) == 1


def test_unique_prefix_resolves_page(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["docs", "gett", "--raw"]) == 0
    assert capsys.readouterr().out.startswith("# Getting Started")


def test_source_checkout_fallback_resolves_repo_docs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENMINION_DOCS_ROOT", raising=False)
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))

    assert main(["docs", "path"]) == 0
    expected = (Path(__file__).resolve().parents[2] / "docs").resolve()
    assert capsys.readouterr().out.strip() == str(expected)


def test_non_utf8_page_does_not_break_index_path_or_raw(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (docs_root / "broken.md").write_bytes(b"# Broken Page\n\xff\n")

    assert main(["docs", "--json"]) == 0
    index = json.loads(capsys.readouterr().out)
    assert {"path": "broken.md", "title": "Broken Page"} in index

    assert main(["docs", "path"]) == 0
    assert capsys.readouterr().out.strip() == str(docs_root.resolve())


def test_default_search_cap_is_fifty(
    docs_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (docs_root / "many.md").write_text(
        "\n".join("needle line" for _ in range(60)) + "\n",
        encoding="utf-8",
    )

    assert main(["docs", "search", "needle", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 50


def test_paths_outside_root_are_refused(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    inside = root / "inside.md"
    inside.write_text("# Inside\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\n", encoding="utf-8")

    assert docs_command._is_within_root(root, inside)
    assert not docs_command._is_within_root(root, outside)


def test_raw_preserves_invalid_utf8_bytes(
    docs_root: Path,
    capsysbinary: pytest.CaptureFixture[bytes],
) -> None:
    content = b"# Broken Page\n\xff\n"
    (docs_root / "broken.md").write_bytes(content)

    assert main(["docs", "broken", "--raw"]) == 0
    assert capsysbinary.readouterr().out == content


def test_explicit_invalid_docs_root_fails_clearly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENMINION_DOCS_ROOT", str(tmp_path / "missing"))
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))

    assert main(["docs", "path"]) == 1
    err = capsys.readouterr().err
    assert "OPENMINION_DOCS_ROOT" in err
    assert "does not contain Markdown" in err


def test_unreadable_page_fails_search_instead_of_partial_results(
    docs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (docs_root / "bad.md").write_text("# Bad\nneedle\n", encoding="utf-8")
    (docs_root / "healthy.md").write_text("# Healthy\nneedle\n", encoding="utf-8")
    original = Path.read_text

    def fail_on_bad(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "bad.md":
            raise PermissionError(13, "Permission denied", str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_on_bad)

    assert main(["docs", "search", "needle", "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bad.md" in captured.err
    assert "Permission denied" in captured.err


def test_failed_pager_returns_nonzero_with_diagnostic(
    docs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _FakeStdout:
        def __init__(self) -> None:
            self.text = ""

        def write(self, value: str) -> None:
            self.text += value

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    fake = _FakeStdout()
    monkeypatch.setattr(docs_command.sys, "stdout", fake)
    monkeypatch.setenv("PAGER", "cat")
    monkeypatch.setattr(
        docs_command.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=7),
    )

    assert main(["docs", "README"]) == 1
    err = capsys.readouterr().err
    assert "pager exited with status 7" in err
    assert "Root Page" in fake.text


def test_healthy_pager_and_no_pager_return_zero(
    docs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeStdout:
        def __init__(self) -> None:
            self.text = ""

        def write(self, value: str) -> None:
            self.text += value

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    fake = _FakeStdout()
    calls: list[object] = []
    monkeypatch.setattr(docs_command.sys, "stdout", fake)
    monkeypatch.setenv("PAGER", "cat")

    def _run(*args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(args)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(docs_command.subprocess, "run", _run)

    assert main(["docs", "README"]) == 0
    assert len(calls) == 1

    assert main(["docs", "README", "--no-pager"]) == 0
    assert len(calls) == 1
    assert "Root Page" in fake.text
