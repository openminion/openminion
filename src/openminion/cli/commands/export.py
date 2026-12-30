from __future__ import annotations

import argparse
import json
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openminion.cli.bootstrap.loader import load_config
from openminion.modules.storage.runtime.context import build_runtime_storage
from openminion.modules.storage.runtime.session_store import SessionStore
from openminion.modules.telemetry.usage import RunStats


def run_export(args) -> int:
    config_path = args.config
    config = load_config(config_path)
    storage_path = str(config.storage.path)

    session_id = str(getattr(args, "session_id", "")).strip()
    if not session_id:
        print("Error: --session-id is required.")
        return 1

    out_format = str(getattr(args, "format", "jsonl")).strip().lower()
    if out_format not in ("jsonl", "md"):
        print(f"Error: Unknown format '{out_format}'.")
        return 1

    out_path_str = str(getattr(args, "output", "")).strip()
    out_path = Path(out_path_str) if out_path_str else None

    include_events = bool(getattr(args, "include_events", False))

    messages: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    runtime_storage = build_runtime_storage(storage_path)
    try:
        sessions: SessionStore = runtime_storage.sessions
        session = sessions.get_session(session_id)
        if session is None:
            print(f"Error: Session '{session_id}' not found.")
            return 1

        unbounded_limit = 2_147_483_647
        for message in sessions.list_messages(
            session_id=session_id, limit=unbounded_limit
        ):
            stats = RunStats.from_message_metadata(message.metadata)
            messages.append(
                {
                    "type": "message",
                    "id": str(message.id),
                    "role": str(message.role),
                    "body": str(message.body),
                    "metadata": dict(message.metadata),
                    "stats": stats.as_payload() if stats is not None else {},
                    "created_at": str(message.created_at),
                }
            )

        if include_events:
            for event in sessions.list_events(
                session_id=session_id,
                newest_first=False,
                limit=unbounded_limit,
            ):
                events.append(
                    {
                        "type": "event",
                        "id": str(event.id),
                        "event_type": str(event.event_type),
                        "payload": dict(event.payload),
                        "created_at": str(event.created_at),
                    }
                )
    finally:
        runtime_storage.close()

    records = _merge_transcript(messages, events)

    if out_format == "jsonl":
        output = "\n".join(json.dumps(record, sort_keys=True) for record in records)
    else:
        output = _export_md(session_id, records)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
        print(f"Exported {len(records)} records to {out_path}")
    else:
        print(output)

    return 0


def run_export_security(args: argparse.Namespace) -> int:
    from openminion.cli.commands.autonomy_project import project_task_manager
    from openminion.modules.task.project import load_latest_project_checkpoint
    from openminion.cli.config import load_cli_manager_from_args
    from openminion.modules.artifact.config import from_base_config
    from openminion.modules.artifact.control import ArtifactCtl
    from openminion.modules.tool.errors import ToolRuntimeError
    from openminion.tools.security.review import (
        render_security_report,
        render_security_review,
        render_security_review_summary,
    )

    config = load_cli_manager_from_args(args)
    artifacts = from_base_config(
        base_config=config.base_config,
        home_root=config.home_root,
        data_root=config.data_root,
    )
    is_report = args.export_command == "security-report"
    with ArtifactCtl(artifacts) as ctl:
        try:
            if is_report:
                print(
                    render_security_report(ctl, args.report_ref, summary=args.summary)
                )
            elif args.summary:
                print(render_security_review_summary(ctl, args.review_ref))
            else:
                project = None
                if args.project_task_id is not None:
                    with closing(project_task_manager(args)) as manager:
                        project = load_latest_project_checkpoint(
                            manager, task_id=args.project_task_id
                        )
                    if (
                        project is None
                        or project.project_run.task_id != args.project_task_id
                    ):
                        raise ToolRuntimeError(
                            "INVALID_ARGUMENT", "project unavailable"
                        )
                print(render_security_review(ctl, args.review_ref, project=project))
        except (ToolRuntimeError, ValueError):
            name = "report" if is_report else "review"
            print(f"Security {name} unavailable or invalid.", file=sys.stderr)
            return 1
    return 0


def _transcript_key(record: dict[str, Any]) -> str:
    return str(record["created_at"])


def _merge_transcript(
    messages: list[dict[str, Any]], events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Interleave messages and events, both given in store order, by created_at.

    Messages sharing a created_at keep their append order, and events sharing
    one keep their insertion order: the sort is stable, so tied events stay as
    `list_events` returns them. Nothing stored orders a message against an
    event, so at an exact created_at tie the messages come first, then the
    events. This is a presentation rule; it does not say which was written
    first.
    """
    ordered_events = sorted(events, key=_transcript_key)
    merged: list[dict[str, Any]] = []
    next_event = 0
    for message in messages:
        while next_event < len(ordered_events) and _transcript_key(
            ordered_events[next_event]
        ) < _transcript_key(message):
            merged.append(ordered_events[next_event])
            next_event += 1
        merged.append(message)
    merged.extend(ordered_events[next_event:])
    return merged


def _export_md(session_id: str, records: list[dict[str, Any]]) -> str:
    lines = [
        f"# Session Transcript: {session_id}",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "---",
        "",
    ]

    for item in records:
        if item["type"] == "message":
            role = item["role"].capitalize()
            lines.append(f"### {role}")
            lines.append(f"_{item['created_at']}_")
            lines.append("")
            lines.append(item["body"])
            if item.get("metadata"):
                meta_str = json.dumps(item["metadata"], sort_keys=True)
                lines.append(f"\n*Metadata*: `{meta_str}`")
            lines.append("\n---")
        elif item["type"] == "event":
            lines.append(f"### Event: {item['event_type']}")
            lines.append(f"_{item['created_at']}_")
            lines.append("")
            payload_str = json.dumps(item["payload"], indent=2, sort_keys=True)
            lines.append("```json\n" + payload_str + "\n```")
            lines.append("\n---")

    return "\n".join(lines).strip()


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    export = subparsers.add_parser("export", help="Export commands")
    export_subcommands = export.add_subparsers(dest="export_command", required=True)

    export_transcript = export_subcommands.add_parser(
        "transcript", help="Export session transcript"
    )
    export_transcript.add_argument(
        "--session-id", required=True, help="Session identifier"
    )
    export_transcript.add_argument(
        "--format", choices=["jsonl", "md"], default="jsonl", help="Export format"
    )
    export_transcript.add_argument(
        "--output", default="", help="Output file path (default: stdout)"
    )
    export_transcript.add_argument(
        "--include-events", action="store_true", help="Include session events"
    )
    export_transcript.set_defaults(handler=run_export, needs_app=False)

    report = export_subcommands.add_parser(
        "security-report", help="Print a saved source security report as Markdown"
    )
    report.add_argument(
        "--report-ref", required=True, help="Source report artifact reference"
    )
    summary_help = "Show source coverage and counts without prose or identifiers"
    report.add_argument("--summary", action="store_true", help=summary_help)
    report.set_defaults(handler=run_export_security, needs_app=False)

    review = export_subcommands.add_parser(
        "security-review", help="Print a saved security review as Markdown"
    )
    review.add_argument(
        "--review-ref", required=True, help="Security review artifact reference"
    )
    view = review.add_mutually_exclusive_group()
    view.add_argument("--summary", action="store_true", help=summary_help)
    view.add_argument(
        "--project-task-id",
        help="Include verified checks from the project cycle that published the review",
    )
    review.set_defaults(handler=run_export_security, needs_app=False)
