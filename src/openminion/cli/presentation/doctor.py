"""Doctor output rendering; recovery guidance stays owned by each check."""

from __future__ import annotations

from typing import Any, Protocol

from openminion.cli.presentation.json_output import print_json_payload


class DoctorCheckView(Protocol):
    id: str
    status: str
    message: str
    remediation: str
    recommended_actions: list[dict[str, Any]] | None

    def to_dict(self) -> dict[str, Any]: ...


def check_next_steps(check: DoctorCheckView) -> list[str]:
    """Return the guidance the check owner attached."""
    if check.status == "ok":
        return []
    descriptions = [
        str(action.get("description") or "").strip()
        for action in check.recommended_actions or []
    ]
    steps = [description for description in descriptions if description]
    if steps:
        return steps
    remediation = str(check.remediation or "").strip()
    return [remediation] if remediation else []


def render_doctor_output(
    *,
    args: Any,
    summary: dict[str, Any],
    checks: list[DoctorCheckView],
    ok_count: int,
    warn_count: int,
    fail_count: int,
) -> None:
    steps_by_check = [(check, check_next_steps(check)) for check in checks]
    if getattr(args, "json", False):
        payload_checks = []
        for check, steps in steps_by_check:
            payload = check.to_dict()
            if steps:
                payload["next_steps"] = steps
            payload_checks.append(payload)
        print_json_payload({"summary": summary, "checks": payload_checks})
        return
    print(
        f"doctor: {summary['status'].upper()} "
        f"(ok={ok_count} warn={warn_count} fail={fail_count})"
    )
    summary_only = bool(getattr(args, "summary_only", False))
    for check, steps in steps_by_check:
        if summary_only and check.status == "ok":
            continue
        print(f"[{check.status.upper()}] {check.id}: {check.message}")
        for step in steps:
            print(f"  Next: {step}")
