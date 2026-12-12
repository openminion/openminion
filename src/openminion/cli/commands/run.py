from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from openminion.base.config.bootstrap import bootstrap_config_path
from openminion.base.config.core import resolve_default_agent_id
from openminion.cli.presentation.json_output import print_json_payload
from openminion.cli.transport.runtime_source import call_daemon_or_inproc
from openminion.cli.transport.daemon_client import (
    DaemonStreamEvent,
    daemon_request,
    daemon_stream_request,
)
from openminion.cli.config import load_cli_config_from_args, resolve_cli_roots
from openminion.cli.parser.flags import (
    add_json_output_flag,
    add_profile_selector,
    add_runtime_source_flag,
)
from openminion.api.turns import run_turn
from openminion.services.gateway.constants import CALLER_HANDLES_DELIVERY_METADATA_KEY

load_config = load_cli_config_from_args

TURN_OUTCOME_COMPLETED = "completed"
TURN_OUTCOME_NEEDS_USER = "needs_user"
TURN_OUTCOME_DENIED = "denied"
TURN_OUTCOME_FAILED = "failed"


def _apply_turn_outcome(
    args: Any,
    response: dict[str, Any],
    *,
    jsonl: bool,
    frames: "_StreamFramePrinter",
) -> None:
    """Report the turn outcome in-band; the process exit status is untouched.

    The outcome reaches the caller through the printed envelope and the JSONL frames,
    not through the exit code. Exit status here is what the previous release produced
    on this route: 0 once the transport answered, because a returned envelope is not a
    transport error. A distinct exit-code mapping is deferred pending the compatibility
    decision on the public exit contract.
    """
    turn_outcome = _turn_outcome(response)
    if turn_outcome != TURN_OUTCOME_COMPLETED:
        response["turn_outcome"] = turn_outcome
    if jsonl and frames.count == 0:
        # Buffered fallback: no frame reached the caller, so synthesize the pair the
        # server would have sent. The done frame makes no completion claim.
        print_json_payload({"event": "response", "data": response}, indent=None)
        print_json_payload({"event": "done", "data": {"ok": True}}, indent=None)
    elif jsonl:
        frames.flush_done(turn_outcome)
    _print_output(args, response)
    if turn_outcome != TURN_OUTCOME_COMPLETED and not bool(
        getattr(args, "json", False)
    ):
        print(f"openminion: turn outcome: {turn_outcome}", file=sys.stderr)


class _StreamFramePrinter:
    """Forward daemon frames, holding the single ``done`` frame until the turn ends.

    The server sends ``response`` and ``done`` before this command sees the
    authoritative envelope, and the streamed response frame need not carry the turn
    metadata the projection needs. Response frames are forwarded as they arrive;
    ``done`` is held back and emitted once, after the projection, so the outcome on it
    comes from the returned envelope rather than from the stream summary.
    """

    def __init__(self) -> None:
        self.count = 0
        self._done: dict[str, Any] | None = None

    def __call__(self, event: DaemonStreamEvent) -> None:
        self.count += 1
        if event.event == "done":
            self._done = dict(event.data) if isinstance(event.data, dict) else {}
            return
        print_json_payload({"event": event.event, "data": event.data}, indent=None)

    def flush_done(self, turn_outcome: str) -> None:
        if self._done is None:
            return
        done = self._done
        self._done = None
        if turn_outcome != TURN_OUTCOME_COMPLETED:
            done["turn_outcome"] = turn_outcome
        print_json_payload({"event": "done", "data": done}, indent=None)


def _turn_metadata(response: dict[str, Any]) -> dict[str, Any]:
    turn = response.get("turn")
    if not isinstance(turn, dict):
        return {}
    metadata = turn.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _confirmation_outcome(metadata: dict[str, Any]) -> dict[str, Any] | None:
    raw = metadata.get("confirmation_outcome")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


def _turn_outcome(response: dict[str, Any]) -> str:
    """Project the returned turn to one of the four reported outcome values.

    Transport ``ok`` stays separate: ``run`` prints the turn either way. Error
    precedence is unchanged — a returned error or an ``error`` finish reason wins over
    waiting and denial. The projection only decides what is reported; it does not
    decide the process exit status, which this route keeps from the previous release.
    """
    metadata = _turn_metadata(response)
    turn = response.get("turn")
    errors = turn.get("errors") if isinstance(turn, dict) else None
    if errors or str(metadata.get("finish_reason", "")).strip().lower() == "error":
        return TURN_OUTCOME_FAILED
    confirmation = _confirmation_outcome(metadata)
    if confirmation and str(confirmation.get("result", "")).strip().lower() == "denied":
        return TURN_OUTCOME_DENIED
    if str(metadata.get("brain_status", "")).strip().lower() == "waiting_user":
        return TURN_OUTCOME_NEEDS_USER
    return TURN_OUTCOME_COMPLETED


def run_openminion(args: Any) -> int:
    message = _resolve_message(args)
    image_paths = list(getattr(args, "image", None) or [])
    if not message and not image_paths:
        raise RuntimeError("Provide a prompt, --file or --image.")
    from openminion.cli.transport.images import read_selected_images

    images = read_selected_images(image_paths)

    config = _load_run_config(args)
    workspace_root = _resolve_workspace_root(args, config)
    if getattr(args, "config", None):
        bootstrap_config_path(Path(args.config).expanduser())
    mode = str(config.runtime.process_mode or "daemon").strip().lower()
    auto_start = bool(config.runtime.daemon_auto_start)

    request_payload: dict[str, Any] = {
        "message": message,
        "input_text": message,
        "agent_id": str(getattr(args, "agent", "") or "").strip()
        or resolve_default_agent_id(config),
        "session_id": str(getattr(args, "session", "") or "").strip() or "cli-run",
        "channel": "console",
        "target": "cli-user",
        "deliver": False,
        "meta": {
            "purpose": str(getattr(args, "purpose", "") or "").strip(),
            "source": "openminion.run",
            "resume": str(bool(getattr(args, "resume", False))).lower(),
            "reset_session": str(bool(getattr(args, "reset_session", False))).lower(),
            "inbound_metadata": {
                CALLER_HANDLES_DELIVERY_METADATA_KEY: "true",
                **({"workspace_root": workspace_root} if workspace_root else {}),
            },
        },
    }

    if mode == "single-process":
        setattr(args, "runtime_source", "inproc")

    jsonl = bool(getattr(args, "jsonl", False))
    stream = bool(getattr(args, "stream", False)) or jsonl
    path = "/v1/turn/stream" if stream else "/v1/turn"
    frames = _StreamFramePrinter()
    transport_timeout_seconds = int(config.runtime.chat_turn_timeout_seconds) + 5

    def call_daemon(endpoint: Any) -> tuple[int, dict[str, Any]]:
        if images:
            query = urlencode(
                {key: request_payload[key] for key in ("agent_id", "channel", "target")}
            )
            image_path = f"/v1/sessions/{quote(request_payload['session_id'], safe='')}/images?{query}"
            refs = []
            try:
                for data, mime in images:
                    status, uploaded = daemon_request(
                        endpoint=endpoint,
                        method="POST",
                        path=image_path,
                        data=data,
                        content_type=mime,
                    )
                    if status != 201:
                        return status, uploaded
                    refs.append(uploaded["image"]["ref"])
            finally:
                if len(refs) != len(images):
                    for ref in refs:
                        daemon_request(
                            endpoint=endpoint,
                            method="DELETE",
                            path=f"/v1/sessions/{quote(request_payload['session_id'], safe='')}/images/{ref[8:]}?{query}",
                        )
            request_payload["image_refs"] = refs
        if stream:
            return daemon_stream_request(
                endpoint=endpoint,
                method="POST",
                path=path,
                payload=request_payload,
                timeout_s=transport_timeout_seconds,
                on_event=frames if jsonl else None,
            )
        return daemon_request(
            endpoint=endpoint,
            method="POST",
            path=path,
            payload=request_payload,
            timeout_s=transport_timeout_seconds,
        )

    previous_disable_level = logging.root.manager.disable
    roots = resolve_cli_roots(
        config_path=getattr(args, "config", None),
        home_root=getattr(args, "home_root", None),
        data_root=getattr(args, "data_root", None),
    )
    suppress_default_logs = not roots.env.openminion_log_level
    if suppress_default_logs:
        logging.disable(logging.INFO)
    try:
        result = call_daemon_or_inproc(
            args=args,
            auto_start=auto_start,
            daemon_call=call_daemon,
            inproc_call=lambda: _run_inproc(args, request_payload, images=images),
        )
    finally:
        if suppress_default_logs:
            logging.disable(previous_disable_level)
    response = dict(result.payload)
    response.setdefault("runtime_source", result.source)
    if result.fallback_reason:
        response.setdefault("runtime_fallback_reason", result.fallback_reason)
    if not response.get("ok", False):
        raise RuntimeError(_format_api_error(response, 500))
    _apply_turn_outcome(args, response, jsonl=jsonl, frames=frames)
    return 0


def _resolve_workspace_root(args: Any, config: Any) -> str:
    """Workspace root for this turn's file tools, or ``""`` to keep the configured one.

    ``--dir`` wins; the caller's cwd applies only when ``runtime.tool_workspace_root``
    is unset, because the ingress already applies a configured root and the command
    sends nothing for it.
    """
    raw = str(getattr(args, "dir", "") or "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if not candidate.is_dir():
            raise RuntimeError(f"--dir is not a directory: {candidate}")
        return str(candidate.resolve())
    configured = str(getattr(config.runtime, "tool_workspace_root", "") or "").strip()
    if configured:
        return ""
    return str(Path.cwd())


def _run_inproc(
    args: Any,
    request_payload: dict[str, Any],
    *,
    images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    turn_payload = {
        "message": request_payload["message"],
        "agent_id": request_payload["agent_id"],
        "session_id": request_payload["session_id"],
        "channel": request_payload["channel"],
        "target": request_payload["target"],
        "deliver": bool(request_payload.get("deliver", False)),
        "inbound_metadata": {
            "workspace_root": request_payload.get("meta", {})
            .get("inbound_metadata", {})
            .get("workspace_root", ""),
            "resume": request_payload.get("meta", {}).get("resume", "false"),
            "reset_session": request_payload.get("meta", {}).get(
                "reset_session", "false"
            ),
            CALLER_HANDLES_DELIVERY_METADATA_KEY: "true",
        },
    }
    runtime = None
    if images or getattr(args, "home_root", None) or getattr(args, "data_root", None):
        from openminion.api.runtime import APIRuntime

        runtime = APIRuntime.from_config_path(
            getattr(args, "config", None),
            home_root=getattr(args, "home_root", None),
            data_root=getattr(args, "data_root", None),
        )
    try:
        if images:
            from openminion.cli.transport.images import ingest_selected_images

            turn_payload["image_refs"] = ingest_selected_images(
                runtime,
                images,
                **{
                    key: request_payload[key]
                    for key in ("session_id", "agent_id", "channel", "target")
                },
            )
        turn = run_turn(
            config_path=args.config,
            payload=turn_payload,
            runtime=runtime,
        )
    finally:
        if runtime is not None:
            runtime.close()
    return {"ok": True, "turn": turn, "trace_id": str(turn.get("run_id", "")).strip()}


def _load_run_config(args: Any) -> Any:
    loader = globals().get("load_config", load_cli_config_from_args)
    if loader is load_cli_config_from_args:
        return load_cli_config_from_args(args)
    return loader(getattr(args, "config", None))


def _print_output(args: Any, payload: dict[str, Any]) -> None:
    if bool(getattr(args, "jsonl", False)):
        return
    if bool(getattr(args, "json", False)):
        print_json_payload(payload)
        return

    turn = payload.get("turn")
    if isinstance(turn, dict):
        text = (
            str(turn.get("final_text", "")).strip() or str(turn.get("body", "")).strip()
        )
        if text:
            print(text)
            return
    print_json_payload(payload)


def _resolve_message(args: Any) -> str:
    from_file = str(getattr(args, "file", "") or "").strip()
    if from_file:
        path = Path(from_file).expanduser().resolve()
        if not path.exists():
            raise RuntimeError(f"Prompt file not found: {path}")
        return path.read_text(encoding="utf-8").strip()
    return str(getattr(args, "prompt", "") or "").strip()


def _format_api_error(payload: dict[str, Any], status: int) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        message = str(error.get("message", "")).strip()
        if message:
            return f"daemon request failed ({status}): {message}"
    return f"daemon request failed ({status})"


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    run = subparsers.add_parser(
        "run", help="Run one turn through daemon or in-process runtime"
    )
    run.add_argument("prompt", nargs="?", default="", help="Prompt text")
    add_profile_selector(
        run,
        dest="agent",
        default=argparse.SUPPRESS,
        help_text="Configured profile id",
    )
    run.add_argument(
        "--session",
        default=argparse.SUPPRESS,
        help="Session id",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="Force reuse of the latest resolved thread even if settled",
    )
    run.add_argument(
        "--reset-session",
        action="store_true",
        help="Force creation of a fresh thread for this session",
    )
    run.add_argument("--purpose", default="", help="Optional purpose tag")
    run.add_argument("--file", default="", help="Read prompt body from file")
    run.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="PATH",
        help="Attach a PNG, JPEG or WebP image; repeat up to four times",
    )
    run.add_argument("--stream", action="store_true", help="Use /v1/turn/stream")
    run.add_argument(
        "--jsonl",
        action="store_true",
        help="Write stream events as one JSON object per line",
    )
    add_runtime_source_flag(run)
    from openminion.cli.ux.verbosity import (
        add_progress_flag,
        add_verbosity_flag,
    )

    add_verbosity_flag(run)
    add_progress_flag(run, include_aliases=True)
    add_json_output_flag(run)
    run.set_defaults(handler=run_openminion, needs_app=False)
