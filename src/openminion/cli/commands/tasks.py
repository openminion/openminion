from __future__ import annotations

import argparse
from typing import Any, cast

from openminion.api.runtime import APIRuntime
from openminion.base.config.core import resolve_default_agent_id
from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload
from openminion.cli.status.overview import task_dependency_lines
from openminion.modules.task.surface import (
    TaskSurface,
    build_task_surface,
    resolve_task_surface_source,
)
from .task_tools import build_schedule_payload, execute_task_tool


def _execute_task_tool(
    app: APIRuntime,
    args: argparse.Namespace,
    *,
    tool_name: str,
    payload: dict[str, object],
) -> dict[str, object]:
    return execute_task_tool(
        app,
        args,
        tool_name=tool_name,
        payload=payload,
        owner="tasks",
    )


def run_tasks(args: argparse.Namespace, app: APIRuntime) -> int:
    action = str(getattr(args, "tasks_command", "") or "list").strip().lower()
    agent_id = str(getattr(args, "agent_id", "") or "").strip()
    if not agent_id:
        agent_id = resolve_default_agent_id(app.config)
    args.agent_id = agent_id
    surface = build_task_surface(
        resolve_task_surface_source(app),
        agent_id=agent_id,
        session_id=str(getattr(args, "session", "") or "").strip(),
        limit=int(getattr(args, "limit", 50) or 50),
    )
    try:
        if action == "list":
            payload = surface.inventory()
        elif action == "show":
            runs_limit = getattr(args, "runs_limit", None)
            payload = _show_payload(
                surface,
                getattr(args, "task_id", ""),
                runs_limit=int(cast(int, runs_limit or getattr(args, "limit", 5))),
            )
        elif action in {
            "pause",
            "resume",
            "cancel",
            "run-now",
            "update",
            "delete-history",
        }:
            payload = _tool_action_payload(app, args, action=action)
        elif action in {"scheduler-status", "scheduler-pause", "scheduler-resume"}:
            payload = _scheduler_tool_payload(app, args, action=action)
        else:
            print(f"Unknown tasks command: {action}")
            return 1
    except (KeyError, ValueError, PermissionError, NotImplementedError) as exc:
        payload = _task_error_payload(exc)
    except (AttributeError, TypeError, RuntimeError) as exc:
        payload = _task_error_payload(exc)

    scheduler_readiness = getattr(app, "scheduler_readiness", None)
    if (
        payload.get("ok")
        and (action == "list" or _payload_requires_daemon(payload))
        and callable(scheduler_readiness)
    ):
        payload["scheduler"] = scheduler_readiness()
        task_manager = resolve_task_surface_source(app)
        scheduler_control_status = getattr(
            task_manager, "scheduler_control_status", None
        )
        if callable(scheduler_control_status):
            control = scheduler_control_status()
            payload["scheduler"] = {
                **payload["scheduler"],
                **control,
                "updated_by": control.get("actor"),
            }

    if bool(getattr(args, "json", False)):
        print_json_payload(payload, sort_keys=False, default=str)
    else:
        _print_human(action=action, payload=payload, surface=surface)
    return 0 if payload.get("ok") else 1


def _show_payload(
    surface: Any,
    task_id: str,
    *,
    runs_limit: int = 5,
) -> dict[str, Any]:
    task = surface.show_task(task_id, runs_limit=runs_limit)
    if task is None:
        return {"ok": False, "error": f"task not found: {task_id}"}
    return {"ok": True, "task": task}


def _tool_action_payload(
    app: APIRuntime,
    args: argparse.Namespace,
    *,
    action: str,
) -> dict[str, Any]:
    task_id = str(getattr(args, "task_id", "") or "").strip()
    tool_name = f"task.{action.replace('-', '_')}"
    arguments: dict[str, object] = {"task_id": task_id}
    if action == "update":
        arguments.update(
            {
                "instruction": str(getattr(args, "instruction", "") or "").strip(),
                "schedule": build_schedule_payload(args),
                "expected_updated_at": str(
                    getattr(args, "expected_updated_at", "") or ""
                ).strip(),
            }
        )
    result = _execute_task_tool(
        app,
        args,
        tool_name=tool_name,
        payload=arguments,
    )
    result_data = result["data"]
    payload = {
        "ok": result["ok"],
        "action": action,
        "error": result["error"],
        **(result_data if isinstance(result_data, dict) else {}),
    }
    if result["ok"] and action in {"pause", "resume", "cancel"}:
        task = build_task_surface(
            resolve_task_surface_source(app),
            agent_id=str(getattr(args, "agent_id", "") or "").strip(),
            session_id=str(getattr(args, "session", "") or "").strip(),
        ).show_task(task_id)
        if task is not None:
            payload["task"] = task
    return payload


def _scheduler_tool_payload(
    app: APIRuntime, args: argparse.Namespace, *, action: str
) -> dict[str, Any]:
    tool_name = f"task.{action.replace('-', '_')}"
    arguments: dict[str, object] = {}
    if action == "scheduler-pause":
        arguments["reason"] = str(getattr(args, "reason", "") or "").strip()
    if action != "scheduler-status":
        arguments["expected_updated_at"] = str(
            getattr(args, "expected_updated_at", "") or ""
        ).strip()
    result = _execute_task_tool(
        app,
        args,
        tool_name=tool_name,
        payload=arguments,
    )
    result_data = result["data"]
    return {
        "ok": result["ok"],
        "action": action,
        "error": result["error"],
        **(result_data if isinstance(result_data, dict) else {}),
    }


def _payload_requires_daemon(payload: dict[str, Any]) -> bool:
    task = payload.get("task")
    if isinstance(task, dict) and task.get("daemon_required"):
        return True
    return any(
        isinstance(item, dict) and item.get("daemon_required")
        for item in payload.get("tasks", [])
    )


def _task_error_payload(exc: Exception) -> dict[str, Any]:
    code = str(getattr(exc, "code", "") or "").strip()
    payload: dict[str, Any] = {"ok": False, "error": str(exc)}
    if code:
        payload["error_code"] = code
    return payload


def _print_human(*, action: str, payload: dict[str, Any], surface: TaskSurface) -> None:
    if not payload.get("ok"):
        code = str(payload.get("error_code") or "").strip()
        prefix = f"{code}: " if code else ""
        print(f"Error: {prefix}{payload.get('error') or 'task operation failed'}")
        return
    if action == "list":
        tasks = list(payload.get("tasks", []))
        print("Tasks")
        print("=====")
        scheduler = dict(payload.get("scheduler") or {})
        if scheduler:
            state = scheduler.get("state", "unknown")
            if scheduler.get("paused"):
                print(f"scheduler: paused (daemon: {state})")
                if scheduler.get("reason"):
                    print(f"scheduler_reason: {scheduler['reason']}")
            else:
                print(f"scheduler: {state}")
            if scheduler.get("check_command"):
                print(f"scheduler_check: {scheduler['check_command']}")
        if not tasks:
            print("No tasks found.")
            return
        for task in tasks:
            due = task.get("due_at") or "-"
            last_run = task.get("last_run") or {}
            print(
                f"[{task.get('lifecycle_state') or task.get('status', 'PENDING')}] "
                f"{task.get('id')}: {task.get('title')} "
                f"type={task.get('task_kind', '-')} "
                f"schedule={task.get('schedule_summary', '-')} "
                f"next={due} last={last_run.get('state') or '-'} "
                f"state={task['operator_state']}"
            )
            for line in task_dependency_lines(surface, task):
                print(line)
        return
    if action.startswith("scheduler-"):
        control = dict(payload.get("scheduler_control") or {})
        print("Task scheduler")
        print("==============")
        print(f"paused: {str(bool(control.get('paused'))).lower()}")
        print(f"updated_at: {control.get('updated_at') or '-'}")
        if control.get("reason"):
            print(f"reason: {control['reason']}")
        if control.get("actor"):
            print(f"actor: {control['actor']}")
        return
    task = payload.get("task")
    if isinstance(task, dict):
        _print_task_detail(task, dict(payload.get("scheduler") or {}))
        if action == "show":
            print(f"state={task['operator_state']}")
            for line in task_dependency_lines(surface, task):
                print(line)
        return
    print(f"Task action {payload.get('action')} completed")


def _print_task_detail(task: dict[str, Any], scheduler: dict[str, Any]) -> None:
    print("Task")
    print("====")
    print(f"id: {task.get('id')}")
    print(f"title: {task.get('title')}")
    print(f"status: {task.get('status')}")
    due = task.get("due_at")
    if due:
        print(f"due: {due}")
    if task.get("schedule_summary"):
        print(f"schedule: {task.get('schedule_summary')}")
    if task.get("security_scan") is not None:
        _print_security_scan(task["security_scan"])
    if task.get("daemon_required"):
        if scheduler.get("paused"):
            print(f"scheduler: paused (daemon: {scheduler.get('state', 'unknown')})")
            if scheduler.get("reason"):
                print(f"scheduler_reason: {scheduler['reason']}")
        else:
            print(f"scheduler: {scheduler.get('state', 'unknown')}")
        if scheduler.get("check_command"):
            print(f"scheduler_check: {scheduler['check_command']}")
    if task.get("last_run"):
        last_run = task["last_run"]
        print(f"last_run: {last_run.get('state')}")
        if last_run.get("isolated_session_id"):
            print(f"result_session: {last_run['isolated_session_id']}")
        if last_run.get("last_error"):
            error = last_run["last_error"]
            print(f"last_error: {error.get('code')}: {error.get('message')}")
        delivery = last_run.get("delivery") or {}
        if delivery:
            print(f"delivery: {delivery.get('state') or delivery.get('mode') or '-'}")
            if delivery.get("error"):
                print(f"delivery_error: {delivery['error']}")
        if last_run.get("delivery_targets"):
            print(f"delivery_targets: {', '.join(last_run['delivery_targets'])}")
    recent_runs = list(task.get("recent_runs") or [])
    if recent_runs:
        print("recent_runs:")
        for run in recent_runs:
            print(
                f"- {run.get('run_id')}: {run.get('state')} "
                f"session={run.get('isolated_session_id') or '-'}"
            )
    if task.get("valid_actions"):
        print(f"actions: {', '.join(task['valid_actions'])}")


def _print_security_scan(scan: dict[str, Any]) -> None:
    print("security_scan:")
    for key in (
        "checks",
        "expires_at",
        "timeout_seconds",
        "max_runs",
        "admitted_runs",
        "remaining_runs",
        "last_admitted_run_id",
        "status",
        "completed_run_id",
    ):
        value = scan[key]
        print(f"  {key}: {value if value is not None else 'unavailable'}")
    for section in (
        "last_attempt",
        "last_successful_evidence",
        "repair_handoff",
        "repair_project",
    ):
        evidence = scan[section]
        print(f"  {section}: {'unavailable' if evidence is None else ''}")
        if evidence is not None:
            for key, value in evidence.items():
                if value is not None:
                    print(f"    {key}: {value}")


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--agent-id", default="", help="Agent id for task inventory")
    parser.add_argument("--session", default="", help="Session id for task inventory")
    parser.add_argument("--limit", type=int, default=50, help="Maximum tasks to show")
    add_json_output_flag(parser)
    parser.set_defaults(handler=run_tasks, needs_app=True)


def _register_task_action(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> None:
    parser = subcommands.add_parser(name, help=f"{name.capitalize()} a task")
    parser.add_argument("task_id", help="Exact task id")
    _add_common_args(parser)


def _add_update_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--instruction", required=True)
    schedule = parser.add_mutually_exclusive_group(required=True)
    schedule.add_argument("--every-ms", dest="every_ms", type=int)
    schedule.add_argument("--cron", dest="cron_expr")
    schedule.add_argument("--at", dest="at_iso")
    parser.add_argument("--tz", dest="timezone", default=None)
    parser.add_argument("--expected-updated-at", required=True)


def _register_scheduler_commands(
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    scheduler = subcommands.add_parser("scheduler", help="Task scheduler controls")
    scheduler_subcommands = scheduler.add_subparsers(dest="scheduler_command")
    status = scheduler_subcommands.add_parser("status", help="Show scheduler state")
    _add_common_args(status)
    status.set_defaults(tasks_command="scheduler-status")
    pause = scheduler_subcommands.add_parser("pause", help="Pause new task dispatch")
    pause.add_argument("--reason", required=True)
    pause.add_argument("--expected-updated-at", required=True)
    pause.add_argument("--confirm", action="store_true")
    _add_common_args(pause)
    pause.set_defaults(tasks_command="scheduler-pause")
    resume = scheduler_subcommands.add_parser("resume", help="Resume task dispatch")
    resume.add_argument("--expected-updated-at", required=True)
    resume.add_argument("--confirm", action="store_true")
    _add_common_args(resume)
    resume.set_defaults(tasks_command="scheduler-resume")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    tasks = subparsers.add_parser("tasks", help="Task inventory and controls")
    task_subcommands = tasks.add_subparsers(dest="tasks_command")

    list_parser = task_subcommands.add_parser("list", help="List tasks")
    _add_common_args(list_parser)

    show_parser = task_subcommands.add_parser("show", help="Show one task")
    show_parser.add_argument("task_id", help="Exact task id")
    show_parser.add_argument(
        "--runs-limit",
        type=int,
        default=None,
        help="Maximum recent runs to show (capped at 20)",
    )
    _add_common_args(show_parser)
    show_parser.set_defaults(limit=5)

    for name in ("pause", "resume", "cancel"):
        _register_task_action(task_subcommands, name)
    _register_task_action(task_subcommands, "run-now")
    update = task_subcommands.add_parser("update", help="Update a scheduled task")
    update.add_argument("task_id", help="Exact task id")
    _add_update_args(update)
    _add_common_args(update)
    delete_history = task_subcommands.add_parser(
        "delete-history", help="Delete terminal run history"
    )
    delete_history.add_argument("task_id", help="Exact task id")
    delete_history.add_argument("--confirm", action="store_true")
    _add_common_args(delete_history)
    _register_scheduler_commands(task_subcommands)
    tasks.set_defaults(handler=run_tasks, needs_app=True, tasks_command="list")
