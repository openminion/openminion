from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch, MagicMock

import pytest


def _make_args(**kwargs):
    class Args:
        pass

    a = Args()
    defaults = {
        "sqlite": "",
        "backend": "sqlite",
        "postgres_url": "",
        "module": None,
        "plan": False,
        "verify": False,
        "json": False,
        "output": None,
        "snapshot": None,
        "yes": False,
    }
    defaults.update(kwargs)
    for k, v in defaults.items():
        setattr(a, k, v)
    return a


class TestStorageMigrateHelpers:
    def test_get_validated_modules_sqlite(self):
        from openminion.cli.commands.storage import _get_validated_module_ids

        to_run, skipped = _get_validated_module_ids("sqlite", None)
        assert len(to_run) > 0
        assert len(skipped) == 0
        assert "session" in to_run
        assert "secret" in to_run

    def test_get_validated_modules_postgres(self):
        from openminion.cli.commands.storage import _get_validated_module_ids

        to_run, skipped = _get_validated_module_ids("postgres", None)
        assert "secret" in to_run
        assert "session" in to_run
        assert "memory" in to_run
        assert "storage" in skipped

    def test_single_module_sqlite(self):
        from openminion.cli.commands.storage import _get_validated_module_ids

        to_run, skipped = _get_validated_module_ids("sqlite", "secret")
        assert to_run == ["secret"]
        assert skipped == []

    def test_single_module_postgres_valid(self):
        from openminion.cli.commands.storage import _get_validated_module_ids

        to_run, skipped = _get_validated_module_ids("postgres", "session")
        assert to_run == ["session"]

    def test_single_module_postgres_invalid_raises(self):
        from openminion.cli.commands.storage import _get_validated_module_ids

        with pytest.raises(SystemExit):
            _get_validated_module_ids("postgres", "storage")

    def test_unknown_module_raises(self):
        from openminion.cli.commands.storage import _get_validated_module_ids

        with pytest.raises(SystemExit):
            _get_validated_module_ids("sqlite", "nonexistent_module")


class TestStorageMigratePlan:
    def test_plan_calls_detect(self, tmp_path, capsys):
        from openminion.cli.commands.storage import run_storage_migrate

        db = str(tmp_path / "test.db")

        mock_state = MagicMock()
        mock_state.alembic_revision = None

        mock_runner = MagicMock()
        mock_runner.detect.return_value = mock_state

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, plan=True, module="secret")
            run_storage_migrate(args)

        mock_runner.detect.assert_called_once()
        mock_runner.migrate.assert_not_called()

    def test_plan_json_output(self, tmp_path, capsys):
        from openminion.cli.commands.storage import run_storage_migrate

        db = str(tmp_path / "test.db")

        mock_state = MagicMock()
        mock_state.alembic_revision = "abc123"

        mock_runner = MagicMock()
        mock_runner.detect.return_value = mock_state

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, plan=True, module="secret", json=True)
            run_storage_migrate(args)

        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "modules" in data
        assert data["modules"][0]["module_id"] == "secret"


class TestStorageMigrateApply:
    def test_migrate_calls_runner(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_migrate

        db = str(tmp_path / "test.db")

        mock_report = MagicMock()
        mock_report.success = True
        mock_report.applied_versions = ["0001"]

        mock_runner = MagicMock()
        mock_runner.migrate.return_value = mock_report

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, module="secret")
            run_storage_migrate(args)

        mock_runner.migrate.assert_called_once_with(target="head")

    def test_migrate_verify_calls_combined_runner(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_migrate

        db = str(tmp_path / "test.db")

        mock_report = MagicMock()
        mock_report.success = True
        mock_report.applied_versions = ["0001"]

        mock_runner = MagicMock()
        mock_runner.migrate_with_verify.return_value = mock_report

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, module="secret", verify=True)
            run_storage_migrate(args)

        mock_runner.migrate_with_verify.assert_called_once_with(target="head")
        mock_runner.migrate.assert_not_called()

    def test_migrate_failure_exits_1(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_migrate

        db = str(tmp_path / "test.db")

        mock_runner = MagicMock()
        mock_runner.migrate.side_effect = RuntimeError("migration failed")

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, module="secret")
            with pytest.raises(SystemExit) as exc:
                run_storage_migrate(args)
            assert exc.value.code == 1

    def test_postgres_runs_all_validated_modules(self, tmp_path, capsys):
        from openminion.cli.commands.storage import run_storage_migrate

        mock_report = MagicMock()
        mock_report.success = True
        mock_report.applied_versions = []
        mock_runner = MagicMock()
        mock_runner.migrate.return_value = mock_report

        mock_engine = MagicMock()

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            with patch(
                "openminion.cli.commands.storage._get_postgres_engine",
                return_value=mock_engine,
            ):
                args = _make_args(
                    backend="postgres",
                    postgres_url="postgresql://localhost/test",
                    json=True,
                )
                run_storage_migrate(args)

        captured = capsys.readouterr()
        data = json.loads(captured.out)

        migrated = [m for m in data["modules"] if m["status"] in ("ok", "error")]
        skipped = [m for m in data["modules"] if m["status"] == "skipped"]

        assert len(migrated) == 14
        assert any(item["module_id"] == "storage" for item in skipped)

    def test_compress_module_migrates_a_new_sqlite_file(self, tmp_path, capsys):
        from openminion.cli.commands.storage import run_storage_migrate
        from openminion.modules.storage.migrations.module_ids import (
            get_module_application_id,
        )

        db = tmp_path / "compress.db"
        sqlite3.connect(db).close()

        code = 0
        try:
            run_storage_migrate(
                _make_args(sqlite=str(db), module="compress", json=True)
            )
        except SystemExit as exc:
            code = exc.code

        assert json.loads(capsys.readouterr().out)["modules"] == [
            {"module_id": "compress", "status": "ok", "success": True}
        ]
        assert code == 0
        with closing(sqlite3.connect(db)) as conn:
            revisions = conn.execute("SELECT version_num FROM alembic_version")
            assert revisions.fetchall() == [("0001_baseline",)]
            application_id = conn.execute("PRAGMA application_id").fetchone()[0]
            assert application_id == get_module_application_id("compress")
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        assert {
            "compression_runs",
            "dropped_reasons",
            "compression_failures",
            "om_meta",
        } <= tables


def _write_healthy_db(db: Path) -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t(a NOT NULL)")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.commit()


def _write_quick_check_failure_db(db: Path) -> None:
    # A NULL stored before the schema declares the column NOT NULL: SQLite
    # opens the file, and PRAGMA quick_check reports the row.
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t(a)")
        conn.execute("INSERT INTO t VALUES (NULL)")
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute(
            "UPDATE sqlite_master SET sql='CREATE TABLE t(a NOT NULL)' WHERE name='t'"
        )
        conn.commit()


def _write_non_database_file(db: Path) -> None:
    db.write_bytes(b"this is not a database " * 100)


class TestStorageVerify:
    def test_verify_calls_runner(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_verify
        from openminion.modules.storage.migrations.models import VerificationReport

        db = str(tmp_path / "test.db")

        mock_runner = MagicMock()
        mock_runner.verify.return_value = VerificationReport(
            module_id="secret",
            db_path=db,
            level="quick",
            quick_check="ok",
            integrity_check=None,
        )

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, module="secret")
            run_storage_verify(args)

        mock_runner.verify.assert_called_once()

    def test_verify_failure_exits_1(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_verify
        from openminion.modules.storage.migrations.models import (
            Finding,
            VerificationReport,
        )

        db = str(tmp_path / "test.db")

        mock_runner = MagicMock()
        mock_runner.verify.return_value = VerificationReport(
            module_id="secret",
            db_path=db,
            level="quick",
            quick_check="NULL value in t.a",
            integrity_check=None,
            findings=[
                Finding(
                    severity="fatal",
                    code="quick_check_failed",
                    message="PRAGMA quick_check returned non-ok result.",
                )
            ],
            ok=False,
        )

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, module="secret")
            with pytest.raises(SystemExit) as exc:
                run_storage_verify(args)
            assert exc.value.code == 1

    @pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
    @pytest.mark.parametrize(
        ("write_db", "exit_code", "status", "detail_key", "detail", "text_line"),
        [
            (_write_healthy_db, None, "passed", "report", "ok=True", "  pass  session"),
            (
                _write_quick_check_failure_db,
                1,
                "failed",
                "report",
                "quick_check_failed",
                "  FAIL  session",
            ),
            (
                _write_non_database_file,
                1,
                "error",
                "error",
                "file is not a database",
                "  error session: file is not a database",
            ),
        ],
        ids=["healthy", "quick_check_failure", "not_a_database"],
    )
    def test_verify_real_sqlite_file(
        self,
        tmp_path,
        capsys,
        as_json,
        write_db,
        exit_code,
        status,
        detail_key,
        detail,
        text_line,
    ):
        from openminion.cli.commands.storage import run_storage_verify

        db = tmp_path / "session.db"
        write_db(db)
        args = _make_args(sqlite=str(db), module="session", json=as_json)

        if exit_code is None:
            run_storage_verify(args)
        else:
            with pytest.raises(SystemExit) as exc:
                run_storage_verify(args)
            assert exc.value.code == exit_code

        out = capsys.readouterr().out
        if as_json:
            (module,) = json.loads(out)["modules"]
            assert module["module_id"] == "session"
            assert module["status"] == status
            assert detail in module[detail_key]
        else:
            assert out.splitlines() == [text_line]


class TestStorageBackup:
    def test_sqlite_backup_creates_file(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_backup

        db = str(tmp_path / "test.db")
        out = str(tmp_path / "backup.db")

        snapshot_path = str(tmp_path / "snap.db")
        Path(snapshot_path).write_bytes(b"fake snapshot")

        mock_artifact = MagicMock()
        mock_artifact.snapshot_path = snapshot_path
        mock_runner = MagicMock()
        mock_runner.backup.return_value = mock_artifact

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, backend="sqlite", output=out)
            run_storage_backup(args)

        assert Path(out).exists()

    def test_postgres_backup_prints_guidance_no_url(self, capsys):
        from openminion.cli.commands.storage import run_storage_backup

        args = _make_args(backend="postgres")
        run_storage_backup(args)
        captured = capsys.readouterr()
        # Must reference env var, not print any URL value
        assert "OPENMINION_STORAGE_POSTGRES_URL" in captured.out
        assert "pg_dump" in captured.out

    def test_postgres_backup_no_credentials_in_output(self, capsys):
        from openminion.cli.commands.storage import run_storage_backup

        args = _make_args(backend="postgres")
        args.postgres_url = "postgresql://user:SuperSecret@host/db"
        run_storage_backup(args)
        captured = capsys.readouterr()
        assert "SuperSecret" not in captured.out


class TestStorageRestore:
    def test_restore_requires_snapshot(self):
        from openminion.cli.commands.storage import run_storage_restore

        args = _make_args(snapshot=None, sqlite="/tmp/db.db", yes=True)
        with pytest.raises(SystemExit):
            run_storage_restore(args)

    def test_postgres_restore_prints_guidance(self, capsys):
        from openminion.cli.commands.storage import run_storage_restore

        args = _make_args(backend="postgres", snapshot="/tmp/backup.dump", yes=True)
        run_storage_restore(args)
        captured = capsys.readouterr()
        assert "pg_restore" in captured.out
        assert "OPENMINION_STORAGE_POSTGRES_URL" in captured.out

    def test_sqlite_restore_with_yes(self, tmp_path):
        from openminion.cli.commands.storage import run_storage_restore

        db = str(tmp_path / "test.db")
        snap = str(tmp_path / "snap.db")

        mock_runner = MagicMock()

        with patch(
            "openminion.cli.commands.storage._make_runner", return_value=mock_runner
        ):
            args = _make_args(sqlite=db, snapshot=snap, yes=True)
            run_storage_restore(args)

        mock_runner.restore.assert_called_once()


@pytest.mark.parametrize(
    "command", [["verify"], ["migrate"], ["migrate", "--plan"], ["migrate", "--verify"]]
)
@pytest.mark.parametrize("sqlite_args", [[], ["--sqlite", ""]])
@pytest.mark.parametrize("json_args", [[], ["--json"]])
def test_missing_sqlite_target_refuses_before_storage(
    tmp_path, monkeypatch, capsys, command, sqlite_args, json_args
):
    from openminion.cli.main import main

    monkeypatch.chdir(tmp_path)
    db = tmp_path / "existing.db"
    _write_healthy_db(db)
    before = db.read_bytes()
    with (
        patch("openminion.cli.commands.storage._make_runner") as make_runner,
        patch(
            "openminion.cli.commands.storage._build_storage_telemetry_hook"
        ) as telemetry,
        pytest.raises(SystemExit) as exc,
    ):
        main(["storage", *command, *sqlite_args, *json_args])

    assert exc.value.code == f"--sqlite is required for SQLite {command[0]}"
    make_runner.assert_not_called()
    telemetry.assert_not_called()
    assert capsys.readouterr().out == ""
    assert db.read_bytes() == before
    assert {p.name for p in tmp_path.iterdir() if p.is_file()} == {"existing.db"}


@pytest.mark.parametrize("command", ["verify", "migrate"])
@pytest.mark.parametrize("filename", [" ", "relative.db", "absolute"])
def test_explicit_sqlite_target_is_forwarded_unchanged(tmp_path, command, filename):
    from openminion.cli.main import main

    sqlite_path = str(tmp_path / "absolute.db") if filename == "absolute" else filename
    with (
        patch("openminion.cli.commands.storage._make_runner") as make_runner,
        patch("openminion.cli.commands.storage._build_storage_telemetry_hook"),
    ):
        assert (
            main(["storage", command, "--sqlite", sqlite_path, "--module", "session"])
            == 0
        )

    assert make_runner.call_count == 1
    assert make_runner.call_args.args == ("session", sqlite_path)
    assert make_runner.call_args.kwargs["backend_type"] == "sqlite"
    assert make_runner.call_args.kwargs["engine"] is None


@pytest.mark.parametrize("command", ["verify", "migrate"])
@pytest.mark.parametrize("backend_args", [[], ["--backend", "postgres"]])
@pytest.mark.parametrize("json_args", [[], ["--json"]])
def test_postgres_target_does_not_require_sqlite(
    capsys, command, backend_args, json_args
):
    from openminion.cli.main import main

    url = "postgresql://localhost/test"
    with (
        patch("openminion.cli.commands.storage._make_runner") as make_runner,
        patch("openminion.cli.commands.storage._get_postgres_engine") as get_engine,
        patch("openminion.cli.commands.storage._build_storage_telemetry_hook"),
    ):
        runner = make_runner.return_value
        runner.verify.return_value.ok = True
        runner.migrate.return_value.success = True
        assert (
            main(
                [
                    "storage",
                    command,
                    *backend_args,
                    "--postgres-url",
                    url,
                    "--module",
                    "session",
                    *json_args,
                ]
            )
            == 0
        )

    get_engine.assert_called_once_with(url)
    assert make_runner.call_count == 1
    assert make_runner.call_args.kwargs["backend_type"] == "postgres"
    assert make_runner.call_args.kwargs["engine"] is get_engine.return_value
    get_engine.return_value.dispose.assert_called_once_with()
    output = capsys.readouterr().out
    if json_args:
        row = (
            {
                "module_id": "session",
                "status": "passed",
                "report": str(runner.verify.return_value),
            }
            if command == "verify"
            else {"module_id": "session", "status": "ok", "success": True}
        )
        assert json.loads(output) == {"modules": [row]}
    else:
        assert output == (
            "  pass  session\n" if command == "verify" else "  ok  session\n"
        )


@pytest.mark.parametrize("command", ["verify", "migrate"])
@pytest.mark.parametrize(
    "args, message",
    [
        (["--backend", "postgres"], "--postgres-url is required for Postgres backend"),
        (["--module", "unknown"], "Unknown module: 'unknown'."),
    ],
)
def test_storage_target_keeps_existing_argument_errors(command, args, message):
    from openminion.cli.main import main

    with (
        patch("openminion.cli.commands.storage._make_runner") as make_runner,
        patch(
            "openminion.cli.commands.storage._build_storage_telemetry_hook"
        ) as telemetry,
        pytest.raises(SystemExit) as exc,
    ):
        main(["storage", command, *args])

    assert str(exc.value.code).startswith(message)
    make_runner.assert_not_called()
    telemetry.assert_not_called()
