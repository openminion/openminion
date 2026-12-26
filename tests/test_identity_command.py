from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from openminion.cli.commands import identity as identity_command
from openminion.cli.commands import identity_editor
from openminion.modules.identity.runtime.bundle_importer import (
    BundleTextDocument,
    build_profile_from_bundle_documents,
)
from openminion.modules.identity.models import AgentProfile
from openminion.modules.identity.runtime.service import IdentityCtl
from openminion.modules.identity.storage.store import SQLiteIdentityStore


def test_top_level_cli_routes_identity_apply_and_inspect_with_config(
    tmp_path: Path,
) -> None:
    identity_root = tmp_path / "custom-identity"
    identity_db = tmp_path / "custom-state" / "identity.db"
    config_path = tmp_path / "openminion.json"
    config_path.write_text(
        json.dumps(
            {
                "identity": {
                    "bundle_root": str(identity_root),
                    "db_path": str(identity_db),
                }
            }
        ),
        encoding="utf-8",
    )
    profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nReach the real top-level CLI.\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Precise\n",
            ),
        ],
    )
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(
        yaml.safe_dump(profile.model_dump(mode="python"), sort_keys=False),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("OPENMINION_IDENTITY_ROOT", None)
    env.pop("OPENMINION_IDENTITY_DB", None)
    command = [
        sys.executable,
        "-m",
        "openminion",
        "--config",
        str(config_path),
        "identity",
    ]

    applied = subprocess.run(
        [
            *command,
            "apply",
            "--file",
            str(candidate),
            "--expected-profile-version",
            "missing",
            "--expected-source-sha256",
            "missing",
            "--json",
        ],
        cwd=Path.cwd(),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    inspected = subprocess.run(
        [*command, "inspect", "--agent-id", "ops-agent", "--json"],
        cwd=Path.cwd(),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    listed = subprocess.run(
        [*command, "list"],
        cwd=Path.cwd(),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert applied.returncode == 0, applied.stderr
    assert inspected.returncode == 0, inspected.stderr
    assert listed.returncode == 0, listed.stderr
    assert "ops-agent" in listed.stdout
    assert json.loads(inspected.stdout)["effective_profile"]["role"]["mission"] == (
        "Reach the real top-level CLI."
    )
    assert (identity_root / "ops-agent" / "profile.yaml").is_file()
    assert identity_db.is_file()


def test_run_identity_import_from_bundle_stamps_bundle_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_root = tmp_path / "bundle-root" / "agents" / "ops-agent"
    bundle_root.mkdir(parents=True)
    (bundle_root / "AGENT.md").write_text(
        "## Mission\nImport from explicit bundle command.\n",
        encoding="utf-8",
    )
    (bundle_root / "SOUL.md").write_text(
        "## Voice\n- Concise\n",
        encoding="utf-8",
    )

    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    identity_command.run_identity_import_from_bundle(str(bundle_root))

    captured = capsys.readouterr()
    assert "imported: ops-agent" in captured.out

    profile = ctl.get_profile("ops-agent")
    assert profile is not None
    if profile is None:  # pragma: no cover
        raise AssertionError("expected imported profile")
    meta = dict(profile.meta or {})
    assert meta.get("source") == "bundle"
    assert bool(meta.get("bundle_imported"))
    assert bool(meta.get("bundle_fingerprint"))
    assert meta.get("bundle_root") == str(bundle_root.resolve())


def test_run_identity_import_from_bundle_refuses_yaml_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_root = tmp_path / "ops-agent"
    bundle_root.mkdir()
    (bundle_root / "AGENT.md").write_text(
        "## Mission\nBundle mission.\n", encoding="utf-8"
    )
    (bundle_root / "SOUL.md").write_text("## Voice\n- Direct\n", encoding="utf-8")

    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    yaml_profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nYAML mission.\n",
            )
        ],
    )
    ctl.upsert_profile(yaml_profile.model_copy(update={"meta": {"source": "yaml"}}))
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_import_from_bundle(str(bundle_root))

    assert exc_info.value.code == 1
    assert (
        "cannot overwrite a YAML-managed or protected profile"
        in capsys.readouterr().err
    )
    assert ctl.get_profile("ops-agent").role.mission == "YAML mission."


def test_run_identity_import_from_bundle_requires_agent_id_for_identity_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_root = tmp_path / "bundle-root" / "agents" / "ops-agent"
    bundle_root.mkdir(parents=True)
    (bundle_root / "AGENT.md").write_text(
        "## Mission\nBundle mission\n", encoding="utf-8"
    )
    (bundle_root / "SOUL.md").write_text("## Voice\n- Direct\n", encoding="utf-8")

    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    with pytest.raises(SystemExit):
        identity_command.run_identity_import_from_bundle(str(tmp_path / "bundle-root"))

    captured = capsys.readouterr()
    assert "--agent-id is required" in captured.err


def test_run_identity_export_yaml_single_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nKeep service healthy.\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Crisp\n",
            ),
        ],
    )
    ctl.upsert_profile(profile)
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    output_path = tmp_path / "single.yaml"
    identity_command.run_identity_export_yaml(str(output_path), agent_id="ops-agent")

    payload = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    assert payload["agent_id"] == "ops-agent"
    assert payload["role"]["mission"] == "Keep service healthy."
    captured = capsys.readouterr()
    assert "fidelity_notice: YAML export is lossless" in captured.out


def test_run_identity_export_yaml_all_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    ops = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nOps mission\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Precise\n",
            ),
        ],
    )
    support = build_profile_from_bundle_documents(
        agent_id="support-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nSupport mission\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Friendly\n",
            ),
        ],
    )
    ctl.upsert_profile(ops)
    ctl.upsert_profile(support)
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    output_path = tmp_path / "all.yaml"
    identity_command.run_identity_export_yaml(str(output_path))

    payload = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    assert sorted(payload["profiles"].keys()) == ["ops-agent", "support-agent"]


def test_run_identity_export_markdown_writes_bundle_and_lockfile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nShip safe changes.\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Clear\n",
            ),
        ],
    )
    ctl.upsert_profile(profile)
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    output_dir = tmp_path / "exports"
    identity_command.run_identity_export(
        output_dir=str(output_dir),
        agent_id="ops-agent",
    )

    bundle_dir = output_dir / "agents" / "ops-agent"
    assert (bundle_dir / "AGENT.md").is_file()
    assert (bundle_dir / "SOUL.md").is_file()
    lockfile = bundle_dir / ".identity-lock.json"
    assert lockfile.is_file()
    payload = json.loads(lockfile.read_text(encoding="utf-8"))
    assert payload["generated_from_profile_version"]
    assert sorted(item["relative_path"] for item in payload["files"]) == [
        "AGENT.md",
        "SOUL.md",
    ]
    captured = capsys.readouterr()
    assert "fidelity_notice: markdown bundle export is lossy" in captured.out


def test_run_identity_diff_reports_semantic_drift_and_lossy_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    base_profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nSQLite mission\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Crisp\n",
            ),
        ],
    )
    payload = base_profile.model_dump(mode="python")
    payload["role"]["domain"] = ["operations"]
    profile = AgentProfile.model_validate(payload)
    ctl.upsert_profile(profile)
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    bundle_dir = tmp_path / "bundles" / "agents" / "ops-agent"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "AGENT.md").write_text(
        "## Mission\nBundle mission\n",
        encoding="utf-8",
    )
    (bundle_dir / "SOUL.md").write_text(
        "## Voice\n- Crisp\n",
        encoding="utf-8",
    )

    identity_command.run_identity_diff(
        "ops-agent", bundle_dir=str(tmp_path / "bundles")
    )
    captured = capsys.readouterr()
    assert "semantic_bundle_drift_fields:" in captured.out
    assert "role.mission" in captured.out
    assert "fidelity_notice: markdown comparison is lossy" in captured.out
    assert "lossy_fields_not_compared:" in captured.out
    assert "role.domain" in captured.out
    assert "result: drifted" in captured.out


@pytest.mark.parametrize(
    ("drift_kind", "expected_phrase"),
    [
        ("change", "changed files"),
        ("add", "added files"),
        ("remove", "removed files"),
    ],
)
def test_markdown_export_requires_force_when_lockfile_drift_detected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    drift_kind: str,
    expected_phrase: str,
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nStable mission\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Stable\n",
            ),
        ],
    )
    ctl.upsert_profile(profile)
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    output_dir = tmp_path / "exports"
    identity_command.run_identity_export(
        output_dir=str(output_dir),
        agent_id="ops-agent",
    )
    bundle_dir = output_dir / "agents" / "ops-agent"

    if drift_kind == "change":
        (bundle_dir / "AGENT.md").write_text(
            "## Mission\nChanged mission\n", encoding="utf-8"
        )
    elif drift_kind == "add":
        (bundle_dir / "NOTES.md").write_text("extra note\n", encoding="utf-8")
    elif drift_kind == "remove":
        (bundle_dir / "SOUL.md").unlink()

    with pytest.raises(SystemExit):
        identity_command.run_identity_export(
            output_dir=str(output_dir),
            agent_id="ops-agent",
        )
    captured = capsys.readouterr()
    assert "without --force" in captured.err
    assert expected_phrase in captured.err

    identity_command.run_identity_export(
        output_dir=str(output_dir),
        agent_id="ops-agent",
        force=True,
    )


def _seed_profile(ctl: IdentityCtl, agent_id: str = "ops-agent") -> AgentProfile:
    profile = build_profile_from_bundle_documents(
        agent_id=agent_id,
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content=f"## Mission\n{agent_id} mission\n",
            ),
            BundleTextDocument(
                relative_path="SOUL.md",
                content="## Voice\n- Crisp\n",
            ),
        ],
    )
    ctl.upsert_profile(profile)
    return profile


def test_identity_inspect_cli_emits_structured_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    identity_root = tmp_path / "identity"
    source = identity_root / "ops-agent" / "profile.yaml"
    source.parent.mkdir(parents=True)
    profile = _seed_profile(ctl).model_copy(update={"meta": {"source": "yaml"}})
    ctl.upsert_profile(profile)
    source.write_text(
        yaml.safe_dump(profile.model_dump(mode="python", exclude_none=True)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        identity_editor,
        "get_identity_context",
        lambda **_kwargs: (ctl, identity_root),
    )

    identity_command.run_identity_inspect(agent_id="ops-agent", json_output=True)

    payload = json.loads(capsys.readouterr().out)
    assert payload["agent_id"] == "ops-agent"
    assert payload["source"] == "yaml"
    assert payload["authored_yaml"]
    assert payload["render"]["profile_version"] == payload["profile_version"]


def test_identity_cli_adopts_default_profile_through_inspect_and_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    identity_root = tmp_path / "identity"
    profile = _seed_profile(ctl).model_copy(update={"meta": {"source": "default"}})
    ctl.upsert_profile(profile)
    monkeypatch.setattr(
        identity_editor,
        "get_identity_context",
        lambda **_kwargs: (ctl, identity_root),
    )

    identity_command.run_identity_inspect(agent_id="ops-agent", json_output=True)
    inspected = json.loads(capsys.readouterr().out)
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(inspected["authored_yaml"], encoding="utf-8")

    identity_command.run_identity_apply(
        str(candidate),
        expected_profile_version=inspected["profile_version"],
        expected_source_sha256=inspected["source_sha256"],
        json_output=True,
    )

    applied = json.loads(capsys.readouterr().out)
    assert inspected["editable"] is True
    assert applied["source"] == "yaml"
    assert applied["editable"] is True


def test_identity_validate_file_does_not_open_the_canonical_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nValidate without storage mutation.\n",
            )
        ],
    )
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(
        yaml.safe_dump(profile.model_dump(mode="python", exclude_none=True)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        identity_command,
        "_get_identityctl",
        lambda: pytest.fail("candidate validation must not open the canonical store"),
    )

    identity_command.run_identity_validate(file_path=str(candidate), json_output=True)

    assert json.loads(capsys.readouterr().out)["agent_id"] == "ops-agent"


def test_identity_apply_cli_writes_and_reports_source_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    identity_root = tmp_path / "identity"
    candidate = tmp_path / "candidate.yaml"
    profile = build_profile_from_bundle_documents(
        agent_id="ops-agent",
        documents=[
            BundleTextDocument(
                relative_path="AGENT.md",
                content="## Mission\nApply through the CLI.\n",
            )
        ],
    )
    candidate.write_text(
        yaml.safe_dump(profile.model_dump(mode="python", exclude_none=True)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        identity_editor,
        "get_identity_context",
        lambda **_kwargs: (ctl, identity_root),
    )

    identity_command.run_identity_apply(
        str(candidate),
        expected_profile_version="missing",
        expected_source_sha256="missing",
        json_output=True,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["source_sha256"]
    assert payload["verification"]["ok"] is True
    assert (identity_root / "ops-agent" / "profile.yaml").is_file()


def test_identity_delete_rejects_yaml_managed_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile = _seed_profile(ctl).model_copy(update={"meta": {"source": "yaml"}})
    ctl.upsert_profile(profile)
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda **_kwargs: ctl)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_delete("ops-agent")

    assert exc_info.value.code == 1
    assert "cannot be deleted from SQLite" in capsys.readouterr().err
    assert ctl.get_profile("ops-agent") is not None


# ── IRGR-05: list ──────────────────────────────────────────────────────────


def test_run_identity_list_outputs_seeded_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile = _seed_profile(ctl, agent_id="ops-agent")
    ctl.upsert_profile(profile.model_copy(update={"meta": {"source": "bundle"}}))
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda **_kwargs: ctl)

    identity_command.run_identity_list()

    out = capsys.readouterr().out
    assert "Agent ID" in out
    assert "ops-agent" in out
    assert "Source" in out
    assert "bundle" in out


def test_run_identity_list_empty_db_prints_header_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda **_kwargs: ctl)

    identity_command.run_identity_list()

    out = capsys.readouterr().out
    assert "Agent ID" in out
    assert "ops-agent" not in out


@pytest.mark.parametrize(
    ("meta", "expected_source"),
    [
        ({"source": "yaml"}, "yaml"),
        ({"bundle_fingerprint": "fingerprint"}, "legacy-bundle"),
        ({}, "legacy-protected"),
    ],
)
def test_run_identity_list_uses_source_classification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    meta: dict[str, str],
    expected_source: str,
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile = _seed_profile(ctl, agent_id="ops-agent")
    ctl.upsert_profile(profile.model_copy(update={"meta": meta}))
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda **_kwargs: ctl)

    identity_command.run_identity_list()

    assert expected_source in capsys.readouterr().out


# ── IRGR-05: show ──────────────────────────────────────────────────────────


def test_run_identity_show_existing_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    _seed_profile(ctl, agent_id="ops-agent")
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    identity_command.run_identity_show("ops-agent")

    out = capsys.readouterr().out
    assert "agent_id: ops-agent" in out
    assert "ops-agent mission" in out


def test_run_identity_show_missing_profile_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_show("nonexistent-agent")

    assert exc_info.value.code == 1
    assert "not found" in capsys.readouterr().err


def test_run_identity_validate_outputs_profile_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    _seed_profile(ctl, agent_id="ops-agent")
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda **_kwargs: ctl)

    identity_command.run_identity_validate("ops-agent")

    out = capsys.readouterr().out
    assert "ok: true" in out
    assert "ops-agent" in out


def test_run_identity_validate_missing_profile_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda **_kwargs: ctl)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_validate("missing-agent")

    assert exc_info.value.code == 1
    assert "not found" in capsys.readouterr().err


def test_run_identity_warm_cache_and_clear_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    _seed_profile(ctl, agent_id="ops-agent")
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    identity_command.run_identity_warm_cache("ops-agent", purposes=["act"])
    identity_command.run_identity_clear_cache("ops-agent")

    out = capsys.readouterr().out
    assert "warmed: ops-agent (1)" in out
    assert "cleared_cache: ops-agent" in out


# ── IRGR-05: upsert ────────────────────────────────────────────────────────


def test_run_identity_upsert_loads_yaml_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    profile_path = tmp_path / "ops-agent.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "agent_id": "ops-agent",
                "display_name": "Ops Agent",
                "profile_revision": 1,
                "role": {
                    "mission": "Run ops",
                    "responsibilities": [],
                    "hard_constraints": [],
                },
                "personality": {"tone": "professional", "verbosity": "normal"},
                "risk": {
                    "risk_level": "medium",
                    "confirm_before": ["destructive_actions"],
                },
                "tool_posture": {"tool_use": "allowed"},
            }
        ),
        encoding="utf-8",
    )

    identity_command.run_identity_upsert(str(profile_path))

    out = capsys.readouterr().out
    assert "loaded: ops-agent" in out

    stored = ctl.get_profile("ops-agent")
    assert stored is not None
    if stored is not None:
        assert stored.role.mission == "Run ops"


def test_run_identity_upsert_missing_path_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_upsert(str(tmp_path / "missing.yaml"))

    assert exc_info.value.code == 1
    assert "does not exist" in capsys.readouterr().err


def test_run_identity_upsert_rejects_symlink_before_store_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)
    external = tmp_path / "external.yaml"
    external.write_text(
        yaml.safe_dump(
            {
                "agent_id": "ops-agent",
                "display_name": "Ops Agent",
                "profile_revision": 1,
                "role": {"mission": "External mission"},
                "personality": {"tone": "direct"},
                "risk": {"risk_level": "medium"},
                "tool_posture": {"tool_use": "restricted"},
            }
        ),
        encoding="utf-8",
    )
    linked = tmp_path / "linked.yaml"
    linked.symlink_to(external)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_upsert(str(linked))

    assert exc_info.value.code == 1
    assert "must not be a symlink" in capsys.readouterr().err
    assert ctl.get_profile("ops-agent") is None


def test_run_identity_upsert_bounds_invalid_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)
    profile_path = tmp_path / "invalid.yaml"
    profile_path.write_text("agent_id: [\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_upsert(str(profile_path))

    captured = capsys.readouterr()
    assert exc_info.value.code == 1
    assert captured.err.startswith("ERROR: ")
    assert "Traceback" not in captured.err
    assert ctl.list_profiles() == []


def test_run_identity_upsert_does_not_swallow_unexpected_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text("agent_id: ops-agent\n", encoding="utf-8")

    def raise_unexpected(*_args, **_kwargs):
        raise RuntimeError("unexpected store failure")

    monkeypatch.setattr(ctl, "load_profiles_from_path", raise_unexpected)

    with pytest.raises(RuntimeError, match="unexpected store failure"):
        identity_command.run_identity_upsert(
            str(profile_path),
            ctl=ctl,
        )


def test_missing_read_only_identity_commands_do_not_create_database(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    identity_root = tmp_path / "identity"
    identity_db = tmp_path / "state" / "identity.db"
    config_path = tmp_path / "openminion.json"
    config_path.write_text(
        json.dumps(
            {
                "identity": {
                    "bundle_root": str(identity_root),
                    "db_path": str(identity_db),
                }
            }
        ),
        encoding="utf-8",
    )

    list_args = argparse.Namespace(
        identity_command="list",
        config=str(config_path),
        home_root=tmp_path,
        data_root=None,
    )
    assert identity_command._run_registered_identity_command(list_args) == 0
    assert "Agent ID" in capsys.readouterr().out
    assert not identity_db.exists()

    read_only_args = [
        argparse.Namespace(identity_command="show", agent_id="missing-agent"),
        argparse.Namespace(
            identity_command="export",
            agent_id="missing-agent",
            output=None,
            output_dir=None,
            force=False,
        ),
        argparse.Namespace(
            identity_command="diff",
            agent_id="missing-agent",
            bundle_dir=str(identity_root),
        ),
        argparse.Namespace(
            identity_command="render",
            agent_id="missing-agent",
            purpose="act",
            max_tokens=180,
        ),
    ]
    for args in read_only_args:
        args.config = str(config_path)
        args.home_root = tmp_path
        args.data_root = None
        with pytest.raises(SystemExit) as exc_info:
            identity_command._run_registered_identity_command(args)
        assert exc_info.value.code == 1
        capsys.readouterr()
        assert not identity_db.exists()

    inspect_args = argparse.Namespace(
        identity_command="inspect",
        agent_id="missing-agent",
        json=True,
        config=str(config_path),
        home_root=tmp_path,
        data_root=None,
    )
    with pytest.raises(SystemExit) as exc_info:
        identity_command._run_registered_identity_command(inspect_args)

    assert exc_info.value.code == 1
    assert not identity_db.exists()


@pytest.mark.parametrize("invalid_kind", ["directory", "broken_symlink"])
def test_read_only_identity_rejects_invalid_database_paths(
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    identity_db = tmp_path / "state" / "identity.db"
    identity_db.parent.mkdir()
    if invalid_kind == "directory":
        identity_db.mkdir()
    else:
        identity_db.symlink_to(tmp_path / "missing.db")
    config_path = tmp_path / "openminion.json"
    config_path.write_text(
        json.dumps({"identity": {"db_path": str(identity_db)}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="identity database path"):
        identity_editor.get_identity_context(
            config_path=config_path,
            home_root=tmp_path,
            read_only=True,
        )


# ── IRGR-05: delete ────────────────────────────────────────────────────────


def test_run_identity_delete_existing_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    _seed_profile(ctl, agent_id="ops-agent")
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    identity_command.run_identity_delete("ops-agent")

    out = capsys.readouterr().out
    assert "Successfully deleted" in out
    assert ctl.get_profile("ops-agent") is None


def test_run_identity_delete_missing_profile_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    with pytest.raises(SystemExit) as exc_info:
        identity_command.run_identity_delete("nonexistent-agent")

    assert exc_info.value.code == 1
    assert "not found" in capsys.readouterr().err


# ── IRGR-05: render ────────────────────────────────────────────────────────


def test_run_identity_render_existing_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    _seed_profile(ctl, agent_id="ops-agent")
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    identity_command.run_identity_render("ops-agent", purpose="verify", max_tokens=0)

    out = capsys.readouterr().out
    assert "Rendering Stats" in out
    assert "Purpose: judge" in out
    assert "Max Tokens: 1" in out
    assert "Warning:" in out


def test_run_identity_render_missing_profile_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctl = IdentityCtl(
        store=SQLiteIdentityStore(sqlite_path=str(tmp_path / "identity.db"))
    )
    monkeypatch.setattr(identity_command, "_get_identityctl", lambda: ctl)

    with pytest.raises(SystemExit):
        identity_command.run_identity_render(
            "nonexistent-agent", purpose="act", max_tokens=180
        )
