from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(
    *args: str, env: dict[str, str], cwd: Path = PROJECT_ROOT
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "openminion", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def _extract_doctor_payload(output: str) -> dict[str, object]:
    match = re.search(r"(\{\s*\"checks\":.*\})\s*\Z", output, re.S)
    if match is None:
        raise AssertionError(f"doctor JSON payload not found in output:\n{output}")
    return json.loads(match.group(1))


def test_first_user_cli_path_succeeds_with_echo_provider(tmp_path: Path) -> None:
    home_root = tmp_path / "home"
    data_root = home_root / ".openminion"
    config_path = tmp_path / "config.json"
    home_root.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["OPENMINION_HOME"] = str(home_root)
    env["OPENMINION_DATA_ROOT"] = str(data_root)
    env["OPENMINION_GENERATED_ROOT"] = str(data_root / "runtime")

    config_init = _run_cli(
        "--config",
        str(config_path),
        "config",
        "init",
        "--provider",
        "echo",
        "--force",
        env=env,
    )
    assert config_init.returncode == 0, config_init.stderr or config_init.stdout

    verify_smoke = _run_cli(
        "--config",
        str(config_path),
        "verify",
        "smoke",
        env=env,
    )
    assert verify_smoke.returncode == 0, verify_smoke.stdout + verify_smoke.stderr
    assert "verify: OK suite=smoke" in verify_smoke.stdout

    doctor = _run_cli(
        "--config",
        str(config_path),
        "doctor",
        "--json",
        env=env,
    )
    assert doctor.returncode == 0, doctor.stdout + doctor.stderr
    doctor_payload = _extract_doctor_payload(doctor.stdout)
    assert doctor_payload["summary"]["ok"] is True
    assert doctor_payload["summary"]["default_channel"] == "console"

    agent = _run_cli(
        "--config",
        str(config_path),
        "agent",
        "--message",
        "hello",
        env=env,
    )
    assert agent.returncode == 0, agent.stdout + agent.stderr
    assert "openminion: hello" in agent.stdout


_SETUP = ("setup", "--provider", "openai", "--model", "gpt-4.1-mini", "--no-chat")
_SENTINEL = '{"sentinel": true}'


def _setup_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    user_home = tmp_path / "user-home"
    user_home.mkdir(exist_ok=True)
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("OPENMINION_")
    }
    env.update(
        HOME=str(user_home),
        USERPROFILE=str(user_home),
        OPENAI_API_KEY="sk-test-not-real",
        **{name: value.format(tmp=tmp_path) for name, value in extra.items()},
    )
    return env


@pytest.mark.parametrize(
    ("root_args", "env_extra", "expected"),
    [
        ((), {}, "work/.openminion/agents.json"),
        ((), {"OPENMINION_HOME": "{tmp}/env-home"}, "env-home/.openminion/agents.json"),
        (
            ("--home-root", "{tmp}/flag-home"),
            {"OPENMINION_HOME": "{tmp}/env-home"},
            "flag-home/.openminion/agents.json",
        ),
        (
            (
                "--home-root",
                "{tmp}/flag-home",
                "--config",
                "{tmp}/explicit/custom.json",
            ),
            {"OPENMINION_HOME": "{tmp}/env-home"},
            "explicit/custom.json",
        ),
        (("--config", "relative/custom.json"), {}, "work/relative/custom.json"),
        ((), {"OPENMINION_CONFIG_ROOT": "config-root"}, "work/config-root/agents.json"),
    ],
    ids=[
        "working-directory",
        "env-home",
        "home-root-flag",
        "config",
        "relative-config",
        "config-root",
    ],
)
def test_setup_subcommand_writes_the_documented_config_target(
    tmp_path: Path,
    root_args: tuple[str, ...],
    env_extra: dict[str, str],
    expected: str,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    user_config = tmp_path / "user-home" / ".openminion" / "agents.json"
    user_config.parent.mkdir(parents=True)
    user_config.write_text(_SENTINEL, encoding="utf-8")

    result = _run_cli(
        *(arg.format(tmp=tmp_path) for arg in root_args),
        *_SETUP,
        env=_setup_env(tmp_path, **env_extra),
        cwd=work,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    target = (tmp_path / expected).resolve()
    assert f"Configuration saved at {target}" in result.stdout
    written = {path.resolve() for path in tmp_path.rglob("*.json")}
    assert written == {target, user_config.resolve()}
    assert user_config.read_text(encoding="utf-8") == _SENTINEL


def test_bare_launch_does_not_read_a_working_directory_config(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    env = _setup_env(tmp_path)

    setup = _run_cli(*_SETUP, env=env, cwd=work)
    assert setup.returncode == 0, setup.stdout + setup.stderr
    assert (work / ".openminion" / "agents.json").is_file()

    bare = _run_cli(env=env, cwd=work)
    assert bare.returncode == 2
    assert "Default config file not found" in bare.stdout + bare.stderr


def test_setup_through_main_keeps_existing_config_and_sends_no_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openminion.cli.main import main as cli_main

    target = tmp_path / ".openminion" / "agents.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps(
            {
                "logging": {"level": "DEBUG"},
                "agents": {"existing": {"provider": "echo"}},
                "default_agent": "existing",
            }
        ),
        encoding="utf-8",
    )
    calls: list[object] = []
    monkeypatch.setattr(
        "openminion.cli.commands.setup._run_setup_provider_check",
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0,
    )
    monkeypatch.chdir(tmp_path)
    with mock.patch.dict(os.environ, _setup_env(tmp_path), clear=True):
        assert cli_main(list(_SETUP)) == 0

    assert calls == []
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["logging"]["level"] == "DEBUG"
    assert payload["agents"]["existing"]["provider"] == "echo"
    assert payload["agents"]["openminion"]["provider"] == "openai"
    assert payload["default_agent"] == "openminion"
