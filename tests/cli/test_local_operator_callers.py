from __future__ import annotations

import io
import json
import os
import sys
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from openminion.cli.commands.skill import _run_skill_admission, _run_skill_ingest
from openminion.modules.skill.cli import main as module_cli_main
from openminion.modules.skill.interfaces import SkillIngestAuthority

_SKILL_MD = (
    "---\nname: operator-identity\ndescription: Operator identity control.\n---\n"
    "\n## Summary\nControl skill for operator identity.\n"
    "\n## Procedure\n- {step}\n"
    "\n## Verification\n- Confirm the bundle was inspected.\n"
)


@pytest.fixture
def captured_principals(monkeypatch) -> list[tuple[str, str]]:
    captured: list[tuple[str, str]] = []
    original = SkillIngestAuthority.local_operator.__func__

    def spy(cls, *, surface: str, principal_id: str, **kwargs):
        captured.append((surface, principal_id))
        return original(cls, surface=surface, principal_id=principal_id, **kwargs)

    monkeypatch.setattr(SkillIngestAuthority, "local_operator", classmethod(spy))
    return captured


@pytest.fixture(params=["environment", "passwd"])
def named_user(request, monkeypatch) -> str:
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.delenv(name, raising=False)
    if request.param == "environment":
        monkeypatch.setenv("USER", "ci-operator")
        return "ci-operator"
    # getpass.getuser() imports pwd when it is called; give it a controlled one.
    monkeypatch.setattr(os, "getuid", lambda: 4242, raising=False)
    lookup = {4242: ("passwd-operator",)}
    monkeypatch.setitem(
        sys.modules, "pwd", SimpleNamespace(getpwuid=lookup.__getitem__)
    )
    return "passwd-operator"


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "skill.json"
    path.write_text(
        json.dumps(
            {
                "skill": {
                    "sqlite_path": str(tmp_path / "skills.db"),
                    "wal": False,
                    "known_tools": ["file"],
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def _run(handler, args: Namespace) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = handler(args)
    payload = json.loads(buf.getvalue().strip())
    assert code == 0, payload
    return payload


def _ingest(config: Path, skill: Path, step: str) -> dict:
    skill.write_text(_SKILL_MD.format(step=step), encoding="utf-8")
    return _run(
        _run_skill_ingest,
        Namespace(
            file=str(skill),
            name=None,
            scope="global",
            agent_id=None,
            config=str(config),
        ),
    )


def _admission(config: Path, action: str, **fields) -> dict:
    return _run(
        _run_skill_admission,
        Namespace(
            skill_action=action,
            reason=f"operator identity control: {action}",
            verification_check=None,
            verification_result=None,
            verification_evidence_ref=None,
            config=str(config),
            **fields,
        ),
    )


def test_cli_ingest_admission_and_rollback_keep_the_named_operator(
    tmp_path: Path, monkeypatch, captured_principals, named_user
) -> None:
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path))
    config = _config(tmp_path)
    skill = tmp_path / "SKILL.md"

    first = _ingest(config, skill, "Inspect the bundle.")
    _admission(
        config,
        "admit",
        skill_id=first["skill_id"],
        version_hash=first["version_hash"],
        expected_active_version_hash="none",
        target_status="verified",
    )
    second = _ingest(config, skill, "Inspect the bundle twice.")
    _admission(
        config,
        "admit",
        skill_id=second["skill_id"],
        version_hash=second["version_hash"],
        expected_active_version_hash=first["version_hash"],
        target_status="verified",
    )
    _admission(
        config,
        "rollback",
        skill_id=first["skill_id"],
        to_version_hash=first["version_hash"],
        expected_active_version_hash=second["version_hash"],
    )

    principal = f"local:{named_user}"
    assert captured_principals == [
        ("cli.skill.ingest", principal),
        ("cli.skill.admit", principal),
        ("cli.skill.ingest", principal),
        ("cli.skill.admit", principal),
        ("cli.skill.rollback", principal),
    ]


def test_module_cli_ingest_admission_rollback_and_disable_keep_the_named_operator(
    tmp_path: Path, monkeypatch, captured_principals, named_user
) -> None:
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path))
    config = str(_config(tmp_path))
    skill = tmp_path / "SKILL.md"

    def run(*argv: str) -> dict:
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert module_cli_main(["--config", config, *argv]) == 0
        return json.loads(buf.getvalue().strip())

    def ingest(step: str) -> dict:
        skill.write_text(_SKILL_MD.format(step=step), encoding="utf-8")
        return run("ingest", "--name", "operator-identity", "--file", str(skill))

    first = ingest("Inspect the bundle.")
    run(
        "admit",
        "--skill-id",
        first["skill_id"],
        "--version-hash",
        first["version_hash"],
        "--expected-active-version-hash",
        "none",
        "--target-status",
        "verified",
        "--reason",
        "operator identity control",
    )
    second = ingest("Inspect the bundle twice.")
    run(
        "admit",
        "--skill-id",
        second["skill_id"],
        "--version-hash",
        second["version_hash"],
        "--expected-active-version-hash",
        first["version_hash"],
        "--target-status",
        "verified",
        "--reason",
        "operator identity control",
    )
    run(
        "rollback",
        "--skill-id",
        first["skill_id"],
        "--to-version-hash",
        first["version_hash"],
        "--expected-active-version-hash",
        second["version_hash"],
        "--reason",
        "operator identity control",
    )
    run("disable", first["skill_id"], "--reason", "operator identity control")

    principal = f"local:{named_user}"
    assert captured_principals == [
        ("module_cli.skill.ingest", principal),
        ("module_cli.skill.admit", principal),
        ("module_cli.skill.ingest", principal),
        ("module_cli.skill.admit", principal),
        ("module_cli.skill.rollback", principal),
        ("module_cli.skill.disable", principal),
    ]
