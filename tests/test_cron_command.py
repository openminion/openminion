from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from argparse import Namespace
from types import SimpleNamespace
from unittest import mock

from openminion.base.config import ToolSelectionConfig
from openminion.cli.commands.cron import run_cron
from openminion.cli.commands.task_tools import build_schedule_payload
from openminion.cli.parser.base import build_parser


class CronCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        current = sys.modules.get("openminion.cli.commands.cron")
        if current is not None:
            globals()["cron_command"] = current
            globals()["run_cron"] = current.run_cron

    def _mock_app(self, *, ok: bool = True, data: dict | None = None, error: str = ""):
        result = SimpleNamespace(
            ok=ok,
            data=dict(data or {}),
            error=error,
            tool_name="task.schedule",
        )
        batch = SimpleNamespace(results=[result])
        tools = mock.Mock()
        tools.execute_calls.return_value = batch
        config = SimpleNamespace(
            agents={"ops": object()},
            default_agent="ops",
            runtime=SimpleNamespace(
                env={"OPENMINION_DEBUG": "1"},
                tool_selection=ToolSelectionConfig(),
            ),
        )
        task_manager = mock.Mock(spec=["get_task", "list_scheduled_jobs"])
        return SimpleNamespace(
            config=config,
            tools=tools,
            task_manager=task_manager,
            scheduler_readiness=mock.Mock(return_value={"state": "ready"}),
        )

    def test_build_schedule_payload_every_ms(self) -> None:
        args = Namespace(every_ms=60_000, cron_expr="", at_iso="", timezone="")
        self.assertEqual(
            build_schedule_payload(args),
            {"kind": "every", "every_ms": 60_000},
        )

    def test_cron_help_describes_task_run_and_scheduler_status(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit):
            build_parser().parse_args(["cron", "--help"])

        help_text = output.getvalue()
        self.assertIn("run                 Run one exact owned task now", help_text)
        self.assertIn(
            "status              Show scheduler health and dispatch state",
            help_text,
        )

    def test_build_schedule_payload_cron_with_tz(self) -> None:
        args = Namespace(
            every_ms=None, cron_expr="*/5 * * * *", at_iso="", timezone="UTC"
        )
        self.assertEqual(
            build_schedule_payload(args),
            {"kind": "cron", "expr": "*/5 * * * *", "tz": "UTC"},
        )

    def test_build_schedule_payload_at(self) -> None:
        args = Namespace(
            every_ms=None, cron_expr="", at_iso="2026-03-21T00:00:00Z", timezone=""
        )
        self.assertEqual(
            build_schedule_payload(args),
            {"kind": "at", "at": "2026-03-21T00:00:00Z"},
        )

    def test_build_schedule_payload_rejects_non_positive_every_ms(self) -> None:
        args = Namespace(every_ms=0, cron_expr="", at_iso="", timezone="")
        with self.assertRaisesRegex(ValueError, "at least 10000"):
            build_schedule_payload(args)

    def test_run_cron_create_dispatches_task_schedule(self) -> None:
        app = self._mock_app(
            ok=True,
            data={
                "task_id": "job-123",
                "name": "health-check",
                "next_due_at": "2026-03-21T00:00:00Z",
            },
        )
        args = Namespace(
            cron_command="create",
            instruction="check health",
            every_ms=60_000,
            cron_expr="",
            at_iso="",
            timezone="",
            name="health-check",
            agent_id="ops",
            session="cron-cli",
            json=False,
        )

        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {
            "runtime_binding_policies": {"enabled": True}
        }
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)

        self.assertEqual(code, 0)
        self.assertIn("Scheduled task created", stdout.getvalue())
        app.tools.execute_calls.assert_called_once()
        call = app.tools.execute_calls.call_args
        tool_calls = call.args[0]
        context = call.kwargs["context"]
        self.assertEqual(tool_calls[0].name, "task.schedule")
        self.assertEqual(tool_calls[0].arguments["instruction"], "check health")
        self.assertEqual(
            tool_calls[0].arguments["schedule"],
            {"kind": "every", "every_ms": 60_000},
        )
        self.assertEqual(context.session_id, "cron-cli")
        self.assertEqual(context.metadata["agent_id"], "ops")
        self.assertIs(context.task_manager, app.task_manager)
        self.assertIs(context.scheduler_readiness, app.scheduler_readiness)

    def test_run_cron_uses_configured_default_agent(self) -> None:
        app = self._mock_app(
            ok=True,
            data={"task_id": "job-123", "name": "health-check"},
        )
        args = Namespace(
            cron_command="create",
            instruction="check health",
            every_ms=60_000,
            cron_expr="",
            at_iso="",
            timezone="",
            name="health-check",
            agent_id="",
            session="cron-cli",
            json=False,
        )
        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with mock.patch(
            "openminion.cli.commands.task_tools.ToolSelectionService",
            return_value=selector,
        ):
            self.assertEqual(run_cron(args, app), 0)
        context = app.tools.execute_calls.call_args.kwargs["context"]
        self.assertEqual(context.metadata["agent_id"], "ops")

    def test_run_cron_status_reports_health_and_dispatch_state(self) -> None:
        app = self._mock_app(
            data={
                "scheduler": {"state": "ready"},
                "scheduler_control": {
                    "paused": True,
                    "reason": "maintenance",
                    "updated_at": "revision-1",
                },
            }
        )
        app.scheduler_readiness.return_value = {
            "state": "ready",
            "last_heartbeat_at": "2026-10-18T12:00:00Z",
        }
        args = Namespace(
            cron_command="status",
            agent_id="ops",
            session="cron-cli",
            json=False,
        )

        with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
            code = run_cron(args, app)

        self.assertEqual(code, 0)
        self.assertIn("Scheduler Status", stdout.getvalue())
        self.assertIn("Dispatch: paused", stdout.getvalue())
        self.assertIn("Dispatch reason: maintenance", stdout.getvalue())
        self.assertNotIn("Registered scheduled tasks", stdout.getvalue())
        tool_call = app.tools.execute_calls.call_args.args[0][0]
        self.assertEqual(tool_call.name, "task.scheduler_status")

    def test_run_cron_status_json_keeps_daemon_exit_semantics(self) -> None:
        app = self._mock_app(
            data={
                "scheduler": {"state": "ready"},
                "scheduler_control": {"paused": False, "updated_at": "revision-1"},
            }
        )
        app.scheduler_readiness.return_value = {"state": "ready"}
        args = Namespace(
            cron_command="status",
            agent_id="ops",
            session="cron-cli",
            json=True,
        )

        with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
            code = run_cron(args, app)

        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["scheduler"]["state"], "ready")
        self.assertFalse(payload["scheduler_control"]["paused"])

    def test_run_cron_status_fails_when_dispatch_state_is_unavailable(self) -> None:
        app = self._mock_app(ok=False, error="db unavailable")
        app.scheduler_readiness.return_value = {"state": "ready"}
        args = Namespace(
            cron_command="status",
            agent_id="ops",
            session="cron-cli",
            json=True,
        )

        with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
            code = run_cron(args, app)

        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 1)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "db unavailable")

    def test_run_cron_status_is_nonzero_when_scheduler_is_unhealthy(self) -> None:
        app = self._mock_app()
        app.scheduler_readiness.return_value = {
            "state": "unavailable",
            "reason": "daemon_unreachable",
            "check_command": "openminion service status cron",
        }

        with mock.patch("sys.stdout", new_callable=io.StringIO):
            code = run_cron(
                Namespace(
                    cron_command="status",
                    agent_id="ops",
                    session="cron-cli",
                    json=False,
                ),
                app,
            )

        self.assertEqual(code, 1)

    def test_run_cron_pause_dispatches_task_pause(self) -> None:
        app = self._mock_app(ok=True, data={"task_id": "job-123", "enabled": False})
        args = Namespace(
            cron_command="pause",
            task_id="job-123",
            agent_id="ops",
            session="cron-cli",
            json=False,
        )
        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)
        self.assertEqual(code, 0)
        self.assertIn("Scheduled task paused", stdout.getvalue())
        tool_call = app.tools.execute_calls.call_args.args[0][0]
        self.assertEqual(tool_call.name, "task.pause")
        self.assertEqual(tool_call.arguments, {"task_id": "job-123"})

    def test_run_cron_resume_dispatches_task_resume(self) -> None:
        app = self._mock_app(
            ok=True,
            data={
                "task_id": "job-123",
                "enabled": True,
                "next_due_at": "2026-03-21T00:00:00Z",
            },
        )
        args = Namespace(
            cron_command="resume",
            task_id="job-123",
            agent_id="ops",
            session="cron-cli",
            json=False,
        )
        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)
        self.assertEqual(code, 0)
        self.assertIn("Scheduled task resumed", stdout.getvalue())
        tool_call = app.tools.execute_calls.call_args.args[0][0]
        self.assertEqual(tool_call.name, "task.resume")

    def test_run_cron_show_dispatches_task_show(self) -> None:
        app = self._mock_app(
            ok=True,
            data={
                "task": {
                    "task_id": "job-123",
                    "enabled": True,
                    "schedule_summary": "every:60000ms",
                    "next_due_at": "2026-03-21T00:00:00Z",
                    "latest_run_state": "completed",
                    "latest_run_at": "2026-03-20T23:59:00Z",
                    "failure_count": 0,
                }
            },
        )
        args = Namespace(
            cron_command="show",
            task_id="job-123",
            runs_limit=7,
            agent_id="ops",
            session="cron-cli",
            json=False,
        )
        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)
        self.assertEqual(code, 0)
        self.assertIn("Scheduled task details", stdout.getvalue())
        tool_call = app.tools.execute_calls.call_args.args[0][0]
        self.assertEqual(tool_call.name, "task.show")
        self.assertEqual(tool_call.arguments, {"task_id": "job-123", "runs_limit": 7})

    def test_run_cron_run_dispatches_task_run_now(self) -> None:
        app = self._mock_app(ok=True, data={"run_id": "run-123"})
        args = Namespace(
            cron_command="run",
            job_id="job-123",
            agent_id="ops",
            session="cron-cli",
            json=False,
        )
        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)
        self.assertEqual(code, 0)
        self.assertIn("run-123", stdout.getvalue())
        tool_call = app.tools.execute_calls.call_args.args[0][0]
        self.assertEqual(tool_call.name, "task.run_now")
        self.assertEqual(tool_call.arguments, {"task_id": "job-123"})

    def _run_cron_run(self, app, *, json_output: bool) -> tuple[int, str]:
        args = Namespace(
            cron_command="run",
            job_id="job-123",
            agent_id="ops",
            session="cron-cli",
            json=json_output,
        )
        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)
        return code, stdout.getvalue()

    def test_run_cron_run_says_when_the_daemon_is_not_running(self) -> None:
        app = self._mock_app(ok=True, data={"run_id": "run-123", "state": "queued"})
        app.scheduler_readiness.return_value = {
            "state": "unreachable",
            "reason": "daemon_unreachable",
        }

        code, text = self._run_cron_run(app, json_output=False)
        self.assertEqual(code, 0)
        self.assertIn("Scheduled task queued", text)
        self.assertIn("run-123", text)
        self.assertIn("Start it with: openminion daemon start", text)

        code, raw = self._run_cron_run(app, json_output=True)
        self.assertEqual(code, 0)
        data = json.loads(raw)["data"]
        self.assertEqual(data["run_id"], "run-123")
        self.assertEqual(data["state"], "queued")
        self.assertIn("openminion daemon start", data["scheduler_note"])

    def test_run_cron_run_note_says_ready_when_the_daemon_is_ready(self) -> None:
        app = self._mock_app(ok=True, data={"run_id": "run-123"})

        code, text = self._run_cron_run(app, json_output=False)
        self.assertEqual(code, 0)
        self.assertIn("daemon scheduler is ready", text)
        self.assertNotIn("openminion daemon start", text)

    def test_run_cron_create_json_error_returns_nonzero(self) -> None:
        app = self._mock_app(ok=False, data={}, error="task.schedule failed")
        args = Namespace(
            cron_command="create",
            instruction="check health",
            every_ms=None,
            cron_expr="*/5 * * * *",
            at_iso="",
            timezone="UTC",
            name=None,
            agent_id=None,
            session="cron-cli",
            json=True,
        )

        selector = mock.Mock()
        selector.runtime_binding_policy_metadata.return_value = {}
        with (
            mock.patch(
                "openminion.cli.commands.task_tools.ToolSelectionService",
                return_value=selector,
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = run_cron(args, app)

        self.assertEqual(code, 1)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "task.schedule failed")
