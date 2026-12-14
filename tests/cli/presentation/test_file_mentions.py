# ruff: noqa: S101
from __future__ import annotations

import hashlib
from pathlib import Path

from openminion.cli.presentation.file_mentions import (
    format_size,
    render_referenced_files,
    resolve_file_mentions,
)


def _write(path: Path, text: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_parser_ignores_email_and_keeps_missing_literal(tmp_path: Path) -> None:
    _write(tmp_path / "a.py", "print('a')\n")
    resolution = resolve_file_mentions(
        "mail a@b.com and @missing @a.py", workspace_roots=(tmp_path,)
    )
    assert [item.path for item in resolution.files] == ["a.py"]
    assert "a@b.com" in resolution.cleaned_text
    assert "@missing" in resolution.cleaned_text
    assert "@a.py" not in resolution.cleaned_text
    assert [error.code for error in resolution.errors] == ["not_found"]
    assert resolution.blocked is False
    assert resolution.expanded_text().startswith("mail a@b.com and @missing")


def test_resolver_handles_quotes_nested_and_duplicates(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "my file.py", "x = 1\n")
    _write(tmp_path / "src" / "app.py", "print('hi')\n")
    resolution = resolve_file_mentions(
        '@src/app.py @"src/my file.py" @./src/app.py',
        workspace_roots=(tmp_path,),
    )
    assert [item.path for item in resolution.files] == [
        "src/app.py",
        "src/my file.py",
    ]
    assert resolution.files[0].sha256 == hashlib.sha256(b"print('hi')\n").hexdigest()
    assert resolution.files[0].content == "print('hi')\n"
    assert "@" not in resolution.cleaned_text


def test_resolver_refuses_outside_absolute_symlink_and_binary(tmp_path: Path) -> None:
    within = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    _write(outside, "secret\n")
    within.mkdir()
    (within / "escape.txt").symlink_to(outside)
    _write(within / "data.bin", b"\x00\x01\x02")
    for text, code in (
        ("@/etc/passwd", "outside_workspace"),
        ("@../outside.txt", "outside_workspace"),
        ("@escape.txt", "outside_workspace"),
        ("@data.bin", "binary"),
    ):
        resolution = resolve_file_mentions(text, workspace_roots=(within,))
        assert resolution.files == ()
        assert resolution.errors[0].code == code
        assert resolution.blocked is True


def test_resolver_preview_reference_only_and_limits(tmp_path: Path) -> None:
    small = _write(tmp_path / "small.py", "ok\n")
    medium = _write(
        tmp_path / "medium.txt",
        "\n".join(f"line {i} " + "x" * 80 for i in range(300)),
    )
    huge = _write(tmp_path / "huge.txt", "x" * (70 * 1024))
    resolution = resolve_file_mentions(
        "@medium.txt", workspace_roots=(tmp_path,), max_file_bytes=16 * 1024
    )
    assert resolution.files[0].truncated is True
    assert "line 199" in (resolution.files[0].content or "")
    assert "line 200" not in (resolution.files[0].content or "")
    rendered = resolution.expanded_text()
    assert "[truncated, use file.read for the rest]" in rendered

    only_ref = resolve_file_mentions("@huge.txt", workspace_roots=(tmp_path,))
    assert only_ref.files[0].reference_only is True
    assert only_ref.files[0].content is None
    assert "reference only" in only_ref.expanded_text()

    too_many = resolve_file_mentions(
        " ".join(f"@f{i}.txt" for i in range(9)),
        workspace_roots=(_write_many(tmp_path),),
    )
    assert "too_many" in [error.code for error in too_many.errors]
    assert too_many.blocked is True

    _write(tmp_path / "a.txt", "a" * 600)
    _write(tmp_path / "b.txt", "b" * 600)
    total_resolution = resolve_file_mentions(
        "@a.txt @b.txt",
        workspace_roots=(tmp_path,),
        max_total_bytes=1024,
    )
    assert small.exists() and medium.exists() and huge.exists()
    assert "too_large" in [error.code for error in total_resolution.errors]


def _write_many(root: Path) -> Path:
    for index in range(9):
        _write(root / f"f{index}.txt", f"file {index}\n")
    return root


def test_render_and_size_format() -> None:
    from openminion.cli.presentation.file_mentions import ReferencedFile

    assert format_size(12_400) == "12.1 KB"
    item = ReferencedFile(
        path="src/app.py",
        size_bytes=12_400,
        sha256="3f" * 32,
        content="print('x')\n",
    )
    rendered = render_referenced_files((item,))
    assert rendered.startswith("Referenced files:\n- src/app.py (12.1 KB, sha256:")
    assert "```python\n  print('x')" in rendered
