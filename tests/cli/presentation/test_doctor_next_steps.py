from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace

from openminion.cli.commands.doctor import DoctorCheck
from openminion.cli.presentation.doctor import check_next_steps, render_doctor_output


def _check(
    check_id: str,
    *,
    status: str = "fail",
    message: str = "broken",
    remediation: str = "",
    recommended_actions: list[dict[str, object]] | None = None,
) -> DoctorCheck:
    return DoctorCheck(
        id=check_id,
        status=status,
        message=message,
        remediation=remediation,
        recommended_actions=recommended_actions,
    )


def _render(
    checks: list[DoctorCheck],
    *,
    as_json: bool = False,
    summary_only: bool = False,
) -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        render_doctor_output(
            args=SimpleNamespace(json=as_json, summary_only=summary_only),
            summary={"status": "fail"},
            checks=checks,
            ok_count=1,
            warn_count=1,
            fail_count=1,
        )
    return buffer.getvalue()


def test_ok_check_has_no_next_steps() -> None:
    check = _check("provider.openai.key", status="ok", remediation="unused")
    assert check_next_steps(check) == []


def test_remediation_becomes_next_step() -> None:
    check = _check("identity.bundle", remediation="Create a profile, then re-run.")
    assert check_next_steps(check) == ["Create a profile, then re-run."]
    output = _render([check])
    assert "  Next: Create a profile, then re-run." in output


def test_recommended_actions_are_preferred_and_blanks_are_skipped() -> None:
    check = _check(
        "channels.enabled",
        remediation="unused fallback",
        recommended_actions=[
            {"description": "Add `console` to `enabled_channels`."},
            {"description": "  "},
        ],
    )
    assert check_next_steps(check) == ["Add `console` to `enabled_channels`."]


def test_check_without_guidance_prints_no_next_line() -> None:
    output = _render([_check("provider.cortensor.key", status="warn")])
    assert "  Next: " not in output


def test_json_exposes_the_same_steps_as_text() -> None:
    checks = [
        _check("provider.openai.key", remediation="Set the provider key."),
        _check("provider.cortensor.key", status="warn"),
        _check("storage.ready", status="ok"),
    ]
    text_steps = [
        line.removeprefix("  Next: ")
        for line in _render(checks).splitlines()
        if line.startswith("  Next: ")
    ]
    payload = json.loads(_render(checks, as_json=True))
    check_by_id = {check["id"]: check for check in payload["checks"]}
    assert text_steps == check_by_id["provider.openai.key"]["next_steps"]
    assert "next_steps" not in check_by_id["provider.cortensor.key"]
    assert len(text_steps) == 1


def test_summary_only_hides_ok_checks_but_keeps_next_steps() -> None:
    checks = [
        _check("config.exists", status="ok"),
        _check("provider.openai.key", remediation="Set the provider key."),
    ]
    output = _render(checks, summary_only=True)
    assert "[OK] config.exists" not in output
    assert "[FAIL] provider.openai.key: broken" in output
    assert "  Next: Set the provider key." in output
