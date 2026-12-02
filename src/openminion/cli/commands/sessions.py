from __future__ import annotations

import argparse
from contextlib import closing
import sqlite3
import sys
from typing import Any

from openminion.api.runtime import APIRuntime
from openminion.base.config import resolve_agent_config
from openminion.cli.config import load_cli_manager_from_args
from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload
from openminion.cli.presentation.session_timeline import (
    build_timeline,
    render_timeline,
    timeline_payload,
)
from openminion.modules.artifact.config import from_base_config
from openminion.modules.artifact.control import ArtifactCtl
from openminion.modules.session.schemas import ContinuationError
from openminion.modules.storage import build_runtime_storage


def _load_runtime(args: Any) -> APIRuntime:
    return APIRuntime.from_config_path(
        getattr(args, "config", None),
        home_root=getattr(args, "home_root", None),
        data_root=getattr(args, "data_root", None),
    )


def _load_session_storage(args: Any) -> Any:
    manager = load_cli_manager_from_args(args)
    config = manager.base_config
    return build_runtime_storage(
        config.storage.path,
        env=manager.env,
        record_backend=config.storage.record_backend(),
        record_backend_options=config.storage.record_backend_options(),
    )


def _session_turn_usage_display(args: Any, agent_id: str) -> str:
    config = load_cli_manager_from_args(args).base_config
    return str(resolve_agent_config(config, agent_id).turn_usage_display)


def _resolve_continuation_source(
    store: Any,
    *,
    source_session_id: str,
    agent_id: str,
    last: bool,
    target_session_id: str,
) -> tuple[str, str] | None:
    if source_session_id and last:
        print(
            "openminion sessions continue: source session and --last are mutually exclusive",
            file=sys.stderr,
        )
        return None
    if not source_session_id and not last:
        print(
            "openminion sessions continue: a source session or --last is required",
            file=sys.stderr,
        )
        return None
    if source_session_id and not agent_id:
        print(
            "openminion sessions continue: --agent is required with a source session",
            file=sys.stderr,
        )
        return None
    if last:
        rows = store.list_sessions(
            filters={"status": "active"},
            limit=1,
            agent_id=agent_id or None,
        )
        if not rows:
            print(
                "openminion sessions continue: no active sessions found",
                file=sys.stderr,
            )
            return None
        row = rows[0]
        source_session_id = str(row.get("session_id", "") or "").strip()
        if not source_session_id:
            print(
                "openminion sessions continue: active session has no session_id",
                file=sys.stderr,
            )
            return None
        if not agent_id:
            agent_id = str(row.get("active_agent_id", "") or "").strip()
            if not agent_id:
                print(
                    "openminion sessions continue: active session has no active agent; pass --agent",
                    file=sys.stderr,
                )
                return None
    if target_session_id and target_session_id == source_session_id:
        print(
            "openminion sessions continue: target session must differ from source",
            file=sys.stderr,
        )
        return None
    return source_session_id, agent_id


def run_sessions_continue(args) -> int:
    source_session_id = str(getattr(args, "source_session_id", "") or "").strip()
    target_session_id = str(getattr(args, "target_session", "") or "").strip()
    agent_id = str(getattr(args, "agent", "") or "").strip()
    last = bool(getattr(args, "last", False))
    dry_run = bool(getattr(args, "dry_run", False))
    output_json = bool(getattr(args, "output_json", False))
    if (
        (source_session_id and last)
        or (not source_session_id and not last)
        or (source_session_id and not agent_id)
    ):
        print(
            "openminion sessions continue: source session and --agent are required "
            "unless --last is used",
            file=sys.stderr,
        )
        return 2
    try:
        runtime = _load_runtime(args)
        from openminion.api.operations.session_continuations import (
            resolve_session_continuation_store,
        )
        from openminion.modules.session import SessionContinuationService
        from openminion.modules.session.diagnostics.continuation import (
            continuation_telemetry_sink,
        )

        store = resolve_session_continuation_store(runtime)
        owned_store = getattr(runtime, "session_continuation_store", None) is None
        resolved = _resolve_continuation_source(
            store,
            source_session_id=source_session_id,
            agent_id=agent_id,
            last=last,
            target_session_id=target_session_id,
        )
        if resolved is None:
            return 2
        source_session_id, agent_id = resolved
        service = SessionContinuationService(
            store,
            telemetry_sink=continuation_telemetry_sink(
                runtime,
                session_id=source_session_id,
            ),
        )
        if dry_run:
            payload: dict[str, Any] = {
                "status": "previewed",
                "preview": service.preview(
                    source_session_id,
                    target_agent_id=agent_id,
                    expires_in_seconds=int(getattr(args, "expires_in_seconds", 86_400)),
                ).model_dump(mode="json"),
            }
        else:
            built = service.create(
                source_session_id,
                target_agent_id=agent_id,
                expires_in_seconds=int(getattr(args, "expires_in_seconds", 86_400)),
            )
            assert built.packet is not None
            if not target_session_id:
                target_session_id = store.create_session(initial_agent_id=agent_id)
            applied = service.apply(
                target_session_id,
                packet_id=built.packet.packet_id,
            )
            payload = {
                "status": applied.status,
                "packet": built.packet.model_dump(mode="json"),
                "apply": applied.model_dump(mode="json"),
            }
    except (ContinuationError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"openminion sessions continue: {exc}", file=sys.stderr)
        return 1
    finally:
        if "store" in locals() and "owned_store" in locals() and owned_store:
            store.close()
        if "runtime" in locals():
            runtime.close()

    if output_json:
        print_json_payload(payload)
    elif dry_run:
        preview_payload = payload["preview"]["payload"]
        print(
            "Continuation preview: "
            f"source={source_session_id} agent={agent_id} "
            f"refs={len(preview_payload.get('recent_event_refs', []))}"
        )
    else:
        print(
            f"Continued {source_session_id} into {target_session_id} "
            f"({payload['status']})."
        )
    return 0


def run_sessions_list(args) -> int:
    agent_filter = str(getattr(args, "agent", "") or "").strip().lower()
    status_filter = str(getattr(args, "status", "") or "").strip().lower()
    channel_filter = str(getattr(args, "channel", "") or "").strip().lower()
    limit = max(1, int(getattr(args, "limit", 50) or 50))
    output_json = bool(getattr(args, "output_json", False))

    try:
        runtime = _load_session_storage(args)
    except Exception as exc:
        print(f"openminion sessions: startup error — {exc}", file=sys.stderr)
        return 1

    try:
        rows = _build_rows(
            runtime,
            agent_filter=agent_filter,
            status_filter=status_filter,
            channel_filter=channel_filter,
            limit=limit,
        )
    finally:
        runtime.close()

    if output_json:
        print_json_payload(rows)
        return 0

    _print_table(rows)
    return 0


def _build_rows(
    runtime: Any,
    *,
    agent_filter: str,
    status_filter: str = "",
    channel_filter: str = "",
    limit: int,
) -> list[dict[str, Any]]:
    try:
        sessions = runtime.sessions.list_sessions(
            limit=limit,
            agent_id=agent_filter or None,
            status=status_filter or None,
            channel=channel_filter or None,
        )
    except Exception as exc:
        print(f"openminion sessions: could not list sessions — {exc}", file=sys.stderr)
        return []

    rows: list[dict[str, Any]] = []
    for session in sessions:
        agent_id = _session_agent_id(session)
        if agent_filter and not agent_id.lower().startswith(agent_filter):
            continue

        name = str(session.metadata.get("name", "")).strip()
        try:
            turn_count = runtime.sessions.count_messages(session_id=session.id)
        except Exception:
            turn_count = 0

        rows.append(
            {
                "id": session.id,
                "name": name,
                "agent": agent_id,
                "channel": session.channel,
                "turns": turn_count,
                "age": _age_label(session.updated_at),
                "status": session.status,
            }
        )
        if len(rows) >= limit:
            break

    return rows


def run_sessions_delete(args) -> int:
    session_id = str(getattr(args, "session_id", "") or "").strip()
    if not session_id:
        print("openminion sessions: missing session id", file=sys.stderr)
        return 2

    assume_yes = bool(getattr(args, "yes", False))
    if not assume_yes:
        confirmation = input(
            f"Delete session '{session_id}' permanently? [y/N] "
        ).strip()
        if confirmation.lower() not in {"y", "yes"}:
            print("Cancelled.")
            return 1

    try:
        manager = load_cli_manager_from_args(args)
        config = manager.base_config
        artifact_config = from_base_config(
            base_config=config,
            home_root=manager.home_root,
            data_root=manager.data_root,
        )
        runtime = build_runtime_storage(
            config.storage.path,
            env=manager.env,
            record_backend=config.storage.record_backend(),
            record_backend_options=config.storage.record_backend_options(),
        )
    except Exception as exc:
        print(f"openminion sessions: startup error — {exc}", file=sys.stderr)
        return 1

    try:
        with closing(runtime), ArtifactCtl(artifact_config) as artifactctl:
            session = runtime.sessions.get_session(session_id)
            if session is not None:
                artifactctl.revoke_session_images(session.image_scope)
            deleted = bool(runtime.sessions.delete_session(session_id))
            artifactctl.ref_remove_owner("session", session_id)
    except Exception as exc:
        print(f"openminion sessions: could not delete session — {exc}", file=sys.stderr)
        return 1

    if not deleted:
        print(
            f"openminion sessions: session not found — {session_id}",
            file=sys.stderr,
        )
        return 1

    print(f"Deleted session {session_id}.")
    return 0


def _session_payload(sessions: Any, session_id: str) -> dict[str, Any]:
    session = sessions.get_session(session_id)
    if session is None:
        raise ValueError(f"Session not found: {session_id}")
    context = sessions.get_session_context(session_id=session_id)
    return {
        "id": session.id,
        "agent": _session_agent_id(session),
        "channel": session.channel,
        "target": session.target,
        "status": session.status,
        "turns": sessions.count_messages(session_id=session.id),
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "last_activity_at": session.last_activity_at,
        "closed_at": session.closed_at,
        "expires_at": session.expires_at,
        "metadata": dict(session.metadata),
        "context": (
            {
                "pinned_context": context.pinned_context,
                "summary_short": context.summary_short,
                "rolling_summary": context.rolling_summary,
                "compacted_message_count": context.compacted_message_count,
                "version": context.version,
                "updated_at": context.updated_at,
            }
            if context is not None
            else None
        ),
    }


def _session_agent_id(session: Any) -> str:
    from openminion.modules.storage.runtime.session_store import (
        agent_id_from_session_key,
    )

    return (
        agent_id_from_session_key(session.session_key)
        or str(getattr(session, "active_agent_id", "") or "").strip()
    )


def run_sessions_show(args) -> int:
    session_id = str(getattr(args, "session_id", "") or "").strip()
    try:
        with closing(_load_session_storage(args)) as runtime:
            payload = _session_payload(runtime.sessions, session_id)
        payload["turn_usage_display"] = _session_turn_usage_display(
            args,
            str(payload["agent"]),
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"openminion sessions show: {exc}", file=sys.stderr)
        return 1

    if bool(getattr(args, "output_json", False)):
        print_json_payload(payload)
        return 0
    print(
        f"Session {payload['id']}: status={payload['status']} "
        f"turns={payload['turns']} channel={payload['channel']}"
    )
    context = payload["context"]
    if context is None:
        print("Context: not compacted")
    else:
        print(
            "Context: "
            f"version={context['version']} "
            f"compacted_messages={context['compacted_message_count']}"
        )
        if context["summary_short"]:
            print(f"Summary: {context['summary_short']}")
    return 0


_TIMELINE_ERRORS = (OSError, RuntimeError, TypeError, ValueError, sqlite3.DatabaseError)


def run_sessions_timeline(args: Any) -> int:
    session_id = str(getattr(args, "session_id", "") or "").strip()
    if not session_id:
        print("openminion sessions timeline: missing session id", file=sys.stderr)
        return 2

    limit = min(5000, max(1, int(getattr(args, "limit", 500))))
    output_json = bool(getattr(args, "output_json", False))

    try:
        runtime = _load_session_storage(args)
    except _TIMELINE_ERRORS as exc:
        print(f"openminion sessions timeline: {exc}", file=sys.stderr)
        return 1

    try:
        if runtime.sessions.get_session(session_id) is None:
            print(
                f"openminion sessions timeline: unknown session {session_id!r}",
                file=sys.stderr,
            )
            return 1
        entries = build_timeline(
            messages=runtime.sessions.list_recent_messages(
                session_id=session_id,
                limit=limit,
            ),
            events=runtime.sessions.list_events(
                session_id=session_id,
                limit=limit,
                newest_first=True,
            ),
        )
    except _TIMELINE_ERRORS as exc:
        print(
            f"openminion sessions timeline: could not read timeline: {exc}",
            file=sys.stderr,
        )
        return 1
    finally:
        runtime.close()

    total = len(entries)
    latest = entries[-limit:]
    if output_json:
        print_json_payload(
            timeline_payload(session_id=session_id, entries=latest, total=total)
        )
    else:
        print(render_timeline(session_id=session_id, entries=latest, total=total))
    return 0


def run_sessions_update(args) -> int:
    session_id = str(getattr(args, "session_id", "") or "").strip()
    action = str(getattr(args, "lifecycle_action", "") or "").strip()
    reason = str(getattr(args, "reason", "") or "").strip() or None
    try:
        with closing(_load_session_storage(args)) as runtime:
            if action == "expire":
                session = runtime.sessions.expire_session(
                    session_id=session_id,
                    expires_at=str(getattr(args, "at", "") or "").strip() or None,
                    reason=reason,
                )
            else:
                session = runtime.sessions.set_session_status(
                    session_id=session_id,
                    status=str(getattr(args, "status", "") or "").strip(),
                    reason=reason,
                )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"openminion sessions {action}: {exc}", file=sys.stderr)
        return 1
    print(f"Session {session.id} is now {session.status}.")
    return 0


def _age_label(iso: str) -> str:
    from datetime import datetime, timezone

    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return "—"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = int((datetime.now(timezone.utc) - dt).total_seconds())
    if delta < 3600:
        return f"{max(1, delta // 60)}m"
    if delta < 86400:
        return f"{delta // 3600}h"
    return f"{delta // 86400}d"


def _print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("No sessions found.")
        return

    headers = ["ID", "NAME", "AGENT", "CHANNEL", "TURNS", "AGE", "STATUS"]
    col_widths = {h: len(h) for h in headers}
    field_map = {
        "ID": "id",
        "NAME": "name",
        "AGENT": "agent",
        "CHANNEL": "channel",
        "TURNS": "turns",
        "AGE": "age",
        "STATUS": "status",
    }
    for row in rows:
        for h in headers:
            col_widths[h] = max(col_widths[h], len(str(row[field_map[h]])))

    def _fmt_row(values: list[str]) -> str:
        parts = []
        for h, v in zip(headers, values):
            parts.append(v.ljust(col_widths[h]))
        return "  ".join(parts)

    print(_fmt_row(headers))
    print(_fmt_row(["-" * col_widths[h] for h in headers]))
    for row in rows:
        print(_fmt_row([str(row[field_map[h]]) for h in headers]))


def _register_lifecycle_commands(sessions_subcommands: Any) -> None:
    show = sessions_subcommands.add_parser(
        "show", help="Show session lifecycle and compacted context"
    )
    show.add_argument("session_id", help="Session id to inspect")
    add_json_output_flag(
        show,
        dest="output_json",
        help_text="Emit session details as JSON",
    )
    show.set_defaults(handler=run_sessions_show, needs_app=False)

    close = sessions_subcommands.add_parser(
        "close", help="Close a session without deleting it"
    )
    close.add_argument("session_id", help="Session id to close")
    close.add_argument("--reason", default="manual_close", help="Optional reason")
    close.set_defaults(
        handler=run_sessions_update,
        lifecycle_action="close",
        status="closed",
        needs_app=False,
    )

    status = sessions_subcommands.add_parser(
        "set-status", help="Set a session to active, idle, paused, stale, or closed"
    )
    status.add_argument("session_id", help="Session id to update")
    status.add_argument(
        "status", choices=("active", "idle", "paused", "stale", "closed")
    )
    status.add_argument("--reason", default="", help="Optional reason")
    status.set_defaults(
        handler=run_sessions_update,
        lifecycle_action="set-status",
        needs_app=False,
    )

    expire = sessions_subcommands.add_parser(
        "expire", help="Expire and close a session"
    )
    expire.add_argument("session_id", help="Session id to expire")
    expire.add_argument("--at", default="", help="Optional ISO-8601 expiry timestamp")
    expire.add_argument("--reason", default="", help="Optional reason")
    expire.set_defaults(
        handler=run_sessions_update,
        lifecycle_action="expire",
        needs_app=False,
    )


def _register_timeline_command(sessions_subcommands: Any) -> None:
    timeline = sessions_subcommands.add_parser(
        "timeline", help="Show a compact event timeline for a session"
    )
    timeline.add_argument("session_id", help="Session id to inspect")
    timeline.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Show at most N recent messages and events (default 500, max 5000)",
    )
    add_json_output_flag(
        timeline,
        dest="output_json",
        help_text="Emit timeline JSON",
    )
    timeline.set_defaults(handler=run_sessions_timeline, needs_app=False)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sessions_cmd = subparsers.add_parser(
        "sessions",
        aliases=("session",),
        help="Session browser and management",
    )
    sessions_subcommands = sessions_cmd.add_subparsers(
        dest="sessions_command", required=True
    )
    sessions_list_cmd = sessions_subcommands.add_parser("list", help="List sessions")
    sessions_list_cmd.add_argument(
        "--agent", default=None, help="Filter by agent id prefix"
    )
    sessions_list_cmd.add_argument(
        "--status", default=None, help="Filter by session status"
    )
    sessions_list_cmd.add_argument(
        "--channel", default=None, help="Filter by session channel"
    )
    sessions_list_cmd.add_argument(
        "--limit", type=int, default=50, help="Max rows to return (default 50)"
    )
    add_json_output_flag(
        sessions_list_cmd, dest="output_json", help_text="Emit JSON array"
    )
    sessions_list_cmd.set_defaults(handler=run_sessions_list, needs_app=False)
    _register_timeline_command(sessions_subcommands)
    _register_lifecycle_commands(sessions_subcommands)

    sessions_delete_cmd = sessions_subcommands.add_parser(
        "delete", help="Permanently delete a session"
    )
    sessions_delete_cmd.add_argument("session_id", help="Session id to delete")
    sessions_delete_cmd.add_argument(
        "--yes",
        action="store_true",
        help="Delete without prompting for confirmation",
    )
    sessions_delete_cmd.set_defaults(handler=run_sessions_delete, needs_app=False)

    sessions_continue_cmd = sessions_subcommands.add_parser(
        "continue",
        help="Continue explicit source-session state into an empty target",
    )
    sessions_continue_cmd.add_argument(
        "source_session_id",
        nargs="?",
        default="",
        help="Source session id (omit with --last)",
    )
    sessions_continue_cmd.add_argument(
        "--last",
        action="store_true",
        help="Continue the most recent active session",
    )
    sessions_continue_cmd.add_argument(
        "--target-session",
        default=None,
        help="Existing empty target session (created when omitted)",
    )
    sessions_continue_cmd.add_argument(
        "--agent",
        default="",
        help="Target agent id; inferred from the active session when omitted",
    )
    sessions_continue_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview eligibility and redaction without writing",
    )
    sessions_continue_cmd.add_argument(
        "--expires-in-seconds",
        type=int,
        default=86_400,
        help="Packet lifetime in seconds (default 86400, maximum 604800)",
    )
    add_json_output_flag(
        sessions_continue_cmd,
        dest="output_json",
        help_text="Emit typed continuation JSON",
    )
    sessions_continue_cmd.set_defaults(handler=run_sessions_continue, needs_app=False)
