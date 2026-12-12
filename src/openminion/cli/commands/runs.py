"""Live-only operator controls for queued and running runtime turns."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload
from openminion.cli.transport.daemon_client import (
    daemon_request,
    resolve_daemon_endpoint,
)

_LIVE_ONLY_HELP = (
    "live turns only; pause/resume/redirect do not survive a restart and do "
    "not resume terminal or budget-stopped turns"
)


def run_runs(args: argparse.Namespace) -> int:
    action = str(getattr(args, "runs_command", "") or "status").strip().lower()
    trace_id = str(getattr(args, "trace_id", "") or "").strip()
    method, path, payload = _request_parts(args, action=action, trace_id=trace_id)
    try:
        endpoint = resolve_daemon_endpoint(
            getattr(args, "config", None),
            home_root=getattr(args, "home_root", None),
            data_root=getattr(args, "data_root", None),
        )
        status, response = daemon_request(
            endpoint=endpoint,
            method=method,
            path=path,
            payload=payload,
        )
    except RuntimeError as exc:
        print(f"runs {action} failed: {exc}", file=sys.stderr)
        return 1
    if status >= 400:
        error = response.get("error")
        detail = error if isinstance(error, dict) else {}
        code = str(detail.get("code") or "request_failed")
        message = str(detail.get("message") or response)
        print(f"runs {action} failed: {code}: {message}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print_json_payload(response, sort_keys=False, default=str)
    else:
        _print_control_human(action=action, payload=response)
    return 0


def _request_parts(
    args: argparse.Namespace, *, action: str, trace_id: str
) -> tuple[str, str, dict[str, Any] | None]:
    if action == "status":
        return "GET", f"/v1/turns/{trace_id}", None
    if action == "pause":
        return "POST", f"/v1/turns/{trace_id}/pause", None
    if action == "resume":
        return "POST", f"/v1/turns/{trace_id}/resume", None
    if action == "cancel":
        return "POST", f"/v1/turn/{trace_id}/cancel", None
    instruction = str(getattr(args, "instruction", "") or "").strip()
    return (
        "POST",
        f"/v1/turns/{trace_id}/redirect",
        {"instruction": instruction},
    )


def _print_control_human(*, action: str, payload: dict[str, Any]) -> None:
    trace_id = str(payload.get("trace_id", "") or "")
    if action == "cancel":
        print(f"trace {trace_id} cancel requested")
        return
    if action == "redirect":
        entry = payload.get("entry") or {}
        print(
            f"trace {trace_id} steering queued "
            f"queue_id={entry.get('queue_id', '')} "
            f"target={entry.get('target_trace_id', '')}"
        )
        return
    control = payload.get("control") or {}
    state = control.get("state", "")
    if action == "status":
        print(
            f"trace {trace_id} state={state} "
            f"admission={payload.get('admission', '')} "
            f"session={payload.get('session_id', '')}"
        )
        return
    print(f"trace {trace_id} {action}: state={state}")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    runs = subparsers.add_parser(
        "runs",
        help=f"Inspect and control live runtime turns ({_LIVE_ONLY_HELP})",
    )
    runs_subcommands = runs.add_subparsers(dest="runs_command", required=True)

    status = runs_subcommands.add_parser(
        "status", help=f"Show one live turn state ({_LIVE_ONLY_HELP})"
    )
    status.add_argument("trace_id")
    add_json_output_flag(status)
    status.set_defaults(handler=run_runs, needs_app=False)

    for name, help_text in (
        ("pause", "Pause a live turn at its next model boundary"),
        ("resume", "Resume a pause_requested or paused live turn"),
        ("cancel", "Cancel a queued or running live turn"),
    ):
        command = runs_subcommands.add_parser(
            name, help=f"{help_text} ({_LIVE_ONLY_HELP})"
        )
        command.add_argument("trace_id")
        add_json_output_flag(command)
        command.set_defaults(handler=run_runs, needs_app=False)

    redirect = runs_subcommands.add_parser(
        "redirect",
        help=(
            "Queue one steering instruction for a running live turn; it is "
            f"applied at the next model call ({_LIVE_ONLY_HELP})"
        ),
    )
    redirect.add_argument("trace_id")
    redirect.add_argument("instruction", help="Operator direction to apply")
    add_json_output_flag(redirect)
    redirect.set_defaults(handler=run_runs, needs_app=False)


__all__ = ["register", "run_runs"]
