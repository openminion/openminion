from __future__ import annotations

from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest

from openminion.base.config import OpenMinionConfig, save_config
from openminion.cli.commands.doctor import run_doctor
from openminion.services.bootstrap.onboarding import (
    OnboardingInspectionRequest,
    OnboardingState,
    OnboardingStatusService,
)
from openminion.services.health.probes import probe_provider_session
from openminion.services.health.service import collect_health_snapshot
from tests._csc_fixtures import _csc_install_default_agent

_CORTENSOR_ENV_KEYS = (
    "CORTENSOR_API_URL",
    "CORTENSOR_API_MODE",
    "CORTENSOR_SESSION_ID",
    "CORTENSOR_SESSION_IDS",
    "CORTENSOR_DEDICATED_SESSION_IDS",
    "CORTENSOR_EPHEMERAL_SESSION_IDS",
)


def _clear_cortensor_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _CORTENSOR_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _make_cortensor_config(
    tmp_path: Path,
    *,
    api_mode: str = "cortensor_completion",
    base_url: str = "http://127.0.0.1:8080/api/v2/completions",
    session_id: int = 0,
) -> tuple[OpenMinionConfig, Path]:
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="cortensor")
    config.runtime.log_level = "ERROR"
    config.providers.cortensor.api_key = ""
    config.providers.cortensor.api_mode = api_mode
    config.providers.cortensor.base_url = base_url
    config.providers.cortensor.session_id = session_id
    config.providers.cortensor.session_ids = []
    config.providers.cortensor.dedicated_session_ids = []
    config.providers.cortensor.ephemeral_session_ids = []
    config.storage.path = str(tmp_path / "state" / "health.db")
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    return config, config_path


@pytest.mark.parametrize(
    ("env_var", "env_value", "expected_ids"),
    [
        ("CORTENSOR_SESSION_ID", "7", "7"),
        ("CORTENSOR_SESSION_IDS", "11, 12", "11, 12"),
        ("CORTENSOR_DEDICATED_SESSION_IDS", "21,22", "21, 22"),
        ("CORTENSOR_EPHEMERAL_SESSION_IDS", "31, 32", "31, 32"),
    ],
)
def test_probe_provider_session_honors_all_four_cortensor_env_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    env_value: str,
    expected_ids: str,
) -> None:
    _clear_cortensor_env(monkeypatch)
    config, _ = _make_cortensor_config(tmp_path, session_id=0)
    monkeypatch.setenv(env_var, env_value)

    result = probe_provider_session(config, "cortensor")
    assert result is not None
    assert result.id == "provider.cortensor.session_id"
    assert result.status == "ok"
    assert f"({expected_ids})" in result.message


def test_probe_provider_session_honors_mode_and_url_env_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cortensor_env(monkeypatch)

    completion_cfg, _ = _make_cortensor_config(
        tmp_path / "chat_override",
        api_mode="cortensor_completion",
        base_url="http://127.0.0.1:8080/api/v2/completions",
        session_id=0,
    )
    monkeypatch.setenv("CORTENSOR_API_MODE", "openai_chat")
    monkeypatch.setenv("CORTENSOR_API_URL", "https://api.cortensor.app/v1")
    assert probe_provider_session(completion_cfg, "cortensor") is None

    _clear_cortensor_env(monkeypatch)
    portal_cfg, _ = _make_cortensor_config(
        tmp_path / "completion_mode_override",
        api_mode="auto",
        base_url="https://api.cortensor.app/v1",
        session_id=0,
    )
    monkeypatch.setenv("CORTENSOR_API_MODE", "cortensor_completion")
    failed = probe_provider_session(portal_cfg, "cortensor")
    assert failed is not None
    assert failed.status == "fail"

    _clear_cortensor_env(monkeypatch)
    monkeypatch.setenv("CORTENSOR_API_URL", "http://127.0.0.1:8080/api/v2/completions")
    url_failed = probe_provider_session(portal_cfg, "cortensor")
    assert url_failed is not None
    assert url_failed.status == "fail"

    monkeypatch.setenv("CORTENSOR_SESSION_ID", "19")
    url_ok = probe_provider_session(portal_cfg, "cortensor")
    assert url_ok is not None
    assert url_ok.status == "ok"
    assert "(19)" in url_ok.message


def test_probe_provider_session_preserves_precedence_and_invalid_unset_neighbors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cortensor_env(monkeypatch)

    cfg_with_session, _ = _make_cortensor_config(tmp_path / "prec", session_id=5)
    monkeypatch.setenv("CORTENSOR_SESSION_ID", "42")
    override_res = probe_provider_session(cfg_with_session, "cortensor")
    assert override_res is not None
    assert override_res.status == "ok"
    assert "(42)" in override_res.message

    monkeypatch.setenv("CORTENSOR_SESSION_ID", "not-a-number")
    fallback_res = probe_provider_session(cfg_with_session, "cortensor")
    assert fallback_res is not None
    assert fallback_res.status == "ok"
    assert "(5)" in fallback_res.message

    cfg_unset, _ = _make_cortensor_config(tmp_path / "unset", session_id=0)
    for bad_value in ("", "0", "-3", "abc"):
        if bad_value:
            monkeypatch.setenv("CORTENSOR_SESSION_ID", bad_value)
        else:
            monkeypatch.delenv("CORTENSOR_SESSION_ID", raising=False)
        fail_res = probe_provider_session(cfg_unset, "cortensor")
        assert fail_res is not None
        assert fail_res.status == "fail"

    assert probe_provider_session(cfg_unset, "openai") is None


def test_doctor_health_and_onboarding_consumers_agree_on_cortensor_env_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cortensor_env(monkeypatch)
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / ".openminion"))
    _, config_path = _make_cortensor_config(tmp_path, session_id=0)

    unset_snap = collect_health_snapshot(str(config_path))
    unset_checks = {c["id"]: c["status"] for c in unset_snap["checks"]}
    assert unset_snap["ok"] is False
    assert unset_checks["provider.cortensor.session_id"] == "fail"

    buf_fail = io.StringIO()
    with redirect_stdout(buf_fail):
        fail_code = run_doctor(
            Namespace(
                config=str(config_path),
                check_turn=False,
                message="doctor ping",
                target="doctor",
                channel=None,
                json=True,
            )
        )
    doc_fail = json.loads(buf_fail.getvalue())
    doc_fail_checks = {c["id"]: c["status"] for c in doc_fail["checks"]}
    assert fail_code == 1
    assert doc_fail_checks["provider.cortensor.session_id"] == "fail"

    onboarding = OnboardingStatusService()
    onboarding_fail = onboarding.inspect(
        OnboardingInspectionRequest(
            config_path=config_path,
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            process_env={
                "OPENMINION_HOME": str(tmp_path),
                "OPENMINION_DATA_ROOT": str(tmp_path / ".openminion"),
            },
        )
    )
    assert onboarding_fail.state == OnboardingState.CONFIG_ERROR

    monkeypatch.setenv("CORTENSOR_SESSION_ID", "7")
    ok_snap = collect_health_snapshot(str(config_path))
    ok_checks = {c["id"]: c["status"] for c in ok_snap["checks"]}
    assert ok_snap["ok"] is True
    assert ok_checks["provider.cortensor.session_id"] == "ok"
    assert ok_checks["runtime.bootstrap"] == "ok"

    buf_ok = io.StringIO()
    with redirect_stdout(buf_ok):
        ok_code = run_doctor(
            Namespace(
                config=str(config_path),
                check_turn=False,
                message="doctor ping",
                target="doctor",
                channel=None,
                json=True,
            )
        )
    doc_ok = json.loads(buf_ok.getvalue())
    doc_ok_checks = {c["id"]: c["status"] for c in doc_ok["checks"]}
    assert ok_code == 0
    assert doc_ok_checks["provider.cortensor.session_id"] == "ok"
    assert doc_ok_checks["runtime.bootstrap"] == "ok"

    # Onboarding uses its request-scoped resolved environment even when process env is cleared.
    _clear_cortensor_env(monkeypatch)
    onboarding_ok = onboarding.inspect(
        OnboardingInspectionRequest(
            config_path=config_path,
            home_root=tmp_path,
            data_root=tmp_path / ".openminion",
            process_env={
                "OPENMINION_HOME": str(tmp_path),
                "OPENMINION_DATA_ROOT": str(tmp_path / ".openminion"),
                "CORTENSOR_SESSION_ID": "7",
            },
        )
    )
    assert onboarding_ok.state == OnboardingState.READY
