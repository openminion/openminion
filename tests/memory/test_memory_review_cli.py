from __future__ import annotations

from contextlib import closing
from pathlib import Path

from typer.main import get_command
from typer.testing import CliRunner
import pytest

from openminion.modules.memory.cli import _build_app, _get_service
from openminion.modules.memory.models import MemoryRecord


@pytest.mark.parametrize(
    "allow_scope",
    [[], ["--allow-scope", "agent:other"], ["--allow-scope", "agent:source"]],
)
def test_import_cli_requires_operator_destination(tmp_path, monkeypatch, allow_scope):
    from openminion.modules.memory.portability.codec import write_bundle_snapshot
    from openminion.modules.memory.portability.models import MemoryBundleExportOptions

    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    source = tmp_path / "source.db"
    target = tmp_path / "target.db"
    _seed(source)
    with closing(_get_service(str(source))) as service:
        snapshot = service.export_bundle_snapshot(
            MemoryBundleExportOptions(scopes=["agent:source"])
        )
    bundle = write_bundle_snapshot(snapshot, tmp_path / "memory.tar.gz")
    result = CliRunner().invoke(
        _build_app(),
        ["import", "--bundle", str(bundle), "--db", str(target), *allow_scope],
    )
    allowed = allow_scope == ["--allow-scope", "agent:source"]
    assert result.exit_code == (0 if allowed else 1), result.output
    assert "private memory body" not in result.output
    with closing(_get_service(str(target))) as service:
        records = service._store.list_all()  # noqa: SLF001
    if allowed:
        assert len(records) == 1
        assert records[0].id == "review-record"
        assert records[0].content == "private memory body"
    else:
        assert records == []
        assert "destination" in result.output


def _seed(db: Path) -> None:
    with closing(_get_service(str(db))) as service:
        service._store.put(  # noqa: SLF001
            MemoryRecord(
                id="review-record",
                scope="agent:source",
                type="fact",
                key="fact:review",
                content="private memory body",
                source="user_said",
                created_at="2026-07-20T00:00:00+00:00",
                updated_at="2026-07-20T00:00:00+00:00",
            )
        )


def test_review_cli_full_approve_flow(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("OPENMINION_GENERATED_ROOT", str(tmp_path / "data" / "runtime"))
    source_db = tmp_path / "source.db"
    target_db = tmp_path / "target.db"
    _seed(source_db)
    runner = CliRunner()
    app = _build_app()
    artifact = tmp_path / "review.json"
    markdown = tmp_path / "review.md"
    plan = tmp_path / "plan.json"
    receipt = tmp_path / "receipt.json"

    result = runner.invoke(
        app,
        [
            "review",
            "export",
            "--scope",
            "agent:source",
            "--out",
            str(artifact),
            "--markdown-out",
            str(markdown),
            "--db",
            str(source_db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert artifact.exists() and markdown.exists()
    assert "private memory body" not in result.output

    result = runner.invoke(app, ["review", "inspect", "--artifact", str(artifact)])
    assert result.exit_code == 0, result.output
    assert "section.records: 1" in result.output
    assert "private memory body" not in result.output

    result = runner.invoke(
        app,
        [
            "review",
            "plan",
            "--artifact",
            str(artifact),
            "--out",
            str(plan),
            "--scope-rewrite",
            "agent:source=agent:target",
            "--allow-scope",
            "agent:target",
            "--conflict",
            "error",
            "--db",
            str(target_db),
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        app,
        [
            "review",
            "decide",
            "--plan",
            str(plan),
            "--out",
            str(receipt),
            "--reviewer",
            "operator",
            "--decision",
            "approve",
            "--db",
            str(target_db),
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        app,
        [
            "review",
            "apply",
            "--artifact",
            str(artifact),
            "--plan",
            str(plan),
            "--receipt",
            str(receipt),
            "--db",
            str(target_db),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "applied: True" in result.output
    with closing(_get_service(str(target_db))) as service:
        imported = service.get("review-record")
    assert imported.scope == "agent:target"
    assert imported.namespace.agent_id == "target"


def test_review_cli_reject_and_markdown_fail_closed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("OPENMINION_GENERATED_ROOT", str(tmp_path / "data" / "runtime"))
    db = tmp_path / "memory.db"
    _seed(db)
    runner = CliRunner()
    app = _build_app()
    artifact = tmp_path / "review.json"
    markdown = tmp_path / "review.md"
    plan = tmp_path / "plan.json"
    receipt = tmp_path / "receipt.json"

    assert (
        runner.invoke(
            app,
            [
                "review",
                "export",
                "--scope",
                "agent:source",
                "--out",
                str(artifact),
                "--markdown-out",
                str(markdown),
                "--db",
                str(db),
            ],
        ).exit_code
        == 0
    )
    bad = runner.invoke(
        app,
        [
            "review",
            "plan",
            "--artifact",
            str(markdown),
            "--out",
            str(plan),
            "--db",
            str(db),
        ],
    )
    assert bad.exit_code == 1
    assert "invalid_review_document" in bad.output

    assert (
        runner.invoke(
            app,
            [
                "review",
                "plan",
                "--artifact",
                str(artifact),
                "--out",
                str(plan),
                "--db",
                str(db),
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "review",
                "decide",
                "--plan",
                str(plan),
                "--out",
                str(receipt),
                "--reviewer",
                "operator",
                "--decision",
                "reject",
                "--db",
                str(db),
            ],
        ).exit_code
        == 0
    )
    result = runner.invoke(
        app,
        [
            "review",
            "apply",
            "--artifact",
            str(artifact),
            "--plan",
            str(plan),
            "--receipt",
            str(receipt),
            "--db",
            str(db),
        ],
    )
    assert result.exit_code == 1
    assert "review_rejected" in result.output

    missing = runner.invoke(
        app,
        [
            "review",
            "apply",
            "--artifact",
            str(artifact),
            "--plan",
            str(plan),
            "--db",
            str(db),
        ],
    )
    assert missing.exit_code != 0
    review_command = get_command(app).commands["review"]
    apply_command = review_command.commands["apply"]
    receipt = next(
        param for param in apply_command.params if param.name == "receipt_path"
    )
    assert receipt.required
    assert "--receipt" in receipt.opts
