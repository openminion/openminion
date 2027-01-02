from __future__ import annotations

import argparse
import shlex
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping

from openminion.modules.session.diagnostics.events import emit_session_operation
from openminion.modules.policy.models import build_policy_facts

if TYPE_CHECKING:
    from openminion.cli.commands.project_launch import ProjectLaunchRequest

ProjectApprovalCallback = Callable[
    [str, dict[str, Any], Any, dict[str, Any] | None], Awaitable[bool]
]
PROJECT_START_POLICY_FACTS = build_policy_facts(
    canonical_tool="project.start",
    reason_code="project_start_approval",
    risk={
        "risk_class": "state_change",
        "side_effects": "local",
        "reversibility": "unknown",
    },
    duration_options=["allow_once", "deny"],
)


def _select_project_run(
    store: Any,
    *,
    action: str,
    run_id: str | None,
    session_id: str,
    agent_id: str,
) -> Any:
    if not run_id:
        if action != "status":
            raise ValueError("An exact RUN_ID is required.")
        runs = [
            run
            for run in store.list_runs(limit=None)
            if run.session_id == session_id
            and run.execution_selectors.agent_id == agent_id
        ]
        if len(runs) != 1:
            raise ValueError(
                "Choose an exact RUN_ID; this session has no single project."
            )
        run = runs[0]
    else:
        run = store.require(run_id)
    if run.session_id != session_id or run.execution_selectors.agent_id != agent_id:
        raise ValueError("Project belongs to another session or agent.")
    return run


def _parse_project_control(line: str) -> argparse.Namespace:
    tokens = shlex.split(line)
    if tokens and tokens[0] == "/project":
        tokens = tokens[1:]
    action = tokens.pop(0) if tokens else ""
    actions = {
        "status",
        "show",
        "report",
        "pause",
        "resume",
        "cancel",
        "redirect",
        "answer",
        "reprioritize",
        "extend-budget",
    }
    if action not in actions:
        raise ValueError("unknown /project control action")
    parser = argparse.ArgumentParser(
        prog=f"/project {action}", add_help=False, exit_on_error=False
    )
    parser.add_argument("run_id", nargs="?")
    if action == "redirect":
        parser.add_argument("--direction", default="")
    elif action == "answer":
        parser.add_argument("--input-request-id", default="")
        parser.add_argument("--answer", default="")
    elif action == "reprioritize":
        parser.add_argument("--priority", default="")
    elif action == "extend-budget":
        parser.add_argument("--extra-iterations", type=int, default=0)
        parser.add_argument("--extra-wall-clock-ms", type=int, default=0)
        parser.add_argument("--extra-tool-calls", type=int, default=0)
    try:
        parsed, unknown = parser.parse_known_args(tokens)
    except (argparse.ArgumentError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    if unknown:
        raise ValueError(f"unexpected /project arguments: {' '.join(unknown)}")
    if action != "status" and not parsed.run_id:
        raise ValueError("An exact RUN_ID is required.")
    if action == "answer" and (
        not parsed.input_request_id.strip() or not parsed.answer.strip()
    ):
        raise ValueError("answer requires --input-request-id and --answer")
    if action == "redirect" and not parsed.direction.strip():
        raise ValueError("redirect requires --direction")
    if action == "reprioritize" and not parsed.priority.strip():
        raise ValueError("reprioritize requires --priority")
    parsed.action = action
    return parsed


def _project_control_args(runtime: Any) -> argparse.Namespace:
    from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH

    return argparse.Namespace(
        config=str(runtime.config_path),
        home_root=runtime.home_root,
        data_root=runtime.data_root,
        task_db=str(runtime.data_root / DEFAULT_INTEGRATED_SQLITE_SUBPATH),
    )


def _apply_guidance_control(manager: Any, run: Any, parsed: argparse.Namespace) -> Any:
    from openminion.modules.task.project import (
        ProjectControlAction,
        apply_project_control,
    )

    if parsed.action == "redirect":
        return apply_project_control(
            manager,
            task_id=run.task_id,
            action=ProjectControlAction.REDIRECT,
            direction=parsed.direction,
        )
    if parsed.action == "answer":
        return apply_project_control(
            manager,
            task_id=run.task_id,
            action=ProjectControlAction.ANSWER_INPUT,
            input_request_id=parsed.input_request_id,
            answer=parsed.answer,
        )
    if parsed.action == "reprioritize":
        return apply_project_control(
            manager,
            task_id=run.task_id,
            action=ProjectControlAction.REPRIORITIZE,
            priority=parsed.priority,
        )
    if parsed.action == "extend-budget":
        return apply_project_control(
            manager,
            task_id=run.task_id,
            action=ProjectControlAction.EXTEND_BUDGET,
            extra_iterations=parsed.extra_iterations,
            extra_wall_clock_ms=parsed.extra_wall_clock_ms,
            extra_tool_calls=parsed.extra_tool_calls,
        )


class RuntimeProjectMixin:
    _rt: Any

    if TYPE_CHECKING:

        @property
        def agent_id(self) -> str: ...

        @property
        def is_bound(self) -> bool: ...

        @property
        def session_id(self) -> str: ...

        @property
        def working_dir(self) -> str: ...

        @property
        def permission_mode(self) -> str: ...

        def _turn_session_id(self) -> str: ...

        def _policy_approval_callback(
            self, callback: ProjectApprovalCallback | None
        ) -> ProjectApprovalCallback | None: ...

    def execute_project_control(self, line: str) -> tuple[str, str]:
        from openminion.cli.commands.autonomy_project import (
            cancel_project_task_wake,
            persisted_verification_waiver,
            project_task_manager,
            resume_project_run,
            schedule_unattended_project,
            workspace_path_from_ref,
        )
        from openminion.modules.task import AutonomyRunStore
        from openminion.modules.task.autonomy import (
            AutonomyRunPhase,
            AutonomyRunStatus,
            resolve_autonomy_state_root,
        )
        from openminion.modules.task.project import (
            ProjectControlAction,
            apply_project_control,
            render_project_control_result,
        )
        from openminion.modules.task.project.reports import (
            build_project_report_from_task,
            render_project_report,
        )

        if not self.is_bound:
            raise RuntimeError("No active session for /project.")
        parsed = _parse_project_control(line)
        action = parsed.action
        store = AutonomyRunStore(root=resolve_autonomy_state_root(self._rt.home_root))
        run = _select_project_run(
            store,
            action=action,
            run_id=parsed.run_id,
            session_id=self.session_id,
            agent_id=self.agent_id,
        )
        args = _project_control_args(self._rt)
        manager = project_task_manager(args)
        try:
            if action in {"pause", "resume", "cancel"}:
                if run.status in {
                    AutonomyRunStatus.COMPLETED,
                    AutonomyRunStatus.CANCELLED,
                }:
                    raise ValueError(f"Project is already {run.status.value}.")
                if action == "pause":
                    apply_project_control(
                        manager, task_id=run.task_id, action=ProjectControlAction.PAUSE
                    )
                    run = store.transition(
                        run.run_id,
                        status=AutonomyRunStatus.BLOCKED,
                        phase=AutonomyRunPhase.CLOSED,
                        operator_summary="Project paused by operator.",
                        next_action_hint=f"Resume with /project resume {run.run_id}.",
                    )
                elif action == "resume":
                    run = resume_project_run(
                        manager,
                        store,
                        run,
                        workspace=workspace_path_from_ref(run.workspace_ref)
                        or Path(self.working_dir),
                        waiver=persisted_verification_waiver(run),
                    )
                    if run.status == AutonomyRunStatus.BLOCKED:
                        message = (
                            run.last_error.message
                            if run.last_error
                            else "verifier unavailable"
                        )
                        return "error", f"Project blocked: {message}"
                    run = schedule_unattended_project(args, store, manager, run)
                else:
                    cancel_project_task_wake(args, run, manager)
                    run = store.transition(
                        run.run_id,
                        status=AutonomyRunStatus.CANCELLED,
                        phase=AutonomyRunPhase.CLOSED,
                        operator_summary="Project cancelled by operator.",
                    )
            else:
                guidance_result = _apply_guidance_control(manager, run, parsed)
                if action == "redirect":
                    return "system", render_project_control_result(guidance_result)
            report = build_project_report_from_task(manager, task_id=run.task_id)
            if (
                report.project_run.session_id != run.session_id
                or report.project_run.autonomy_run_id != run.run_id
            ):
                raise ValueError("Checkpoint belongs to another session or run.")
            report.project_run.status = run.status
            report.project_run.phase = run.phase
            return "system", render_project_report(report)
        finally:
            manager.close()

    def prepare_project_command(self, line: str) -> ProjectLaunchRequest:
        if not self.is_bound:
            raise RuntimeError("No active session for /project.")
        from openminion.cli.commands.project_launch import parse_focus_project_launch

        return parse_focus_project_launch(
            line,
            session_id=self.session_id,
            agent_id=self.agent_id,
            workspace_boundary=Path(self.working_dir),
            config_ref=str(self._rt.config_path),
            security_args=_project_control_args(self._rt),
        )

    async def approve_project_handoff(
        self,
        metadata: Mapping[str, Any] | None,
        approval_callback: ProjectApprovalCallback | None,
        *,
        source_request: str = "",
    ) -> str:
        if (
            metadata is None
            or "project_handoff" not in metadata
            or approval_callback is None
        ):
            return ""
        from openminion.cli.commands.project_launch import (
            build_project_launch_request,
            resolve_project_repository,
        )
        from openminion.modules.brain.adapters.session import SessctlAdapter
        from openminion.modules.brain.paths import resolve_brain_sessions_db_path
        from openminion.modules.brain.schemas.decisions import ProjectHandoff
        from openminion.modules.brain.state import consume_project_handoff
        from openminion.modules.task.project import validate_project_verifier

        handoff = ProjectHandoff.model_validate_json(metadata["project_handoff"])
        if not handoff.verification_commands:
            return (
                "Project proposal needs at least one concrete verification command. "
                "Ask the agent to continue in the foreground or propose the project "
                "again with a verifier."
            )
        if handoff.max_iterations is None or handoff.max_iterations < 2:
            return (
                "Project proposal needs an explicit multi-cycle budget of at least "
                "2 iterations. Ask the agent to propose the project again."
            )
        boundary = Path(self.working_dir)
        permission_profile_id = self.permission_mode
        if permission_profile_id not in {"readonly", "bypass"}:
            permission_profile_id = "local-safe"
        repository = resolve_project_repository(boundary, handoff.repository or "")
        try:
            validate_project_verifier(
                handoff.verification_commands,
                workspace=repository,
                required=True,
            )
        except ValueError as exc:
            return f"Project proposal has an unusable verification command: {exc}"
        request = build_project_launch_request(
            goal=handoff.goal,
            session_id=self.session_id,
            agent_id=self.agent_id,
            workspace_boundary=boundary,
            repository=repository,
            require_git_repository=(
                bool(handoff.repository) or (repository / ".git").exists()
            ),
            config_ref=str(self._rt.config_path),
            turn_target="focus",
            permission_profile_id=permission_profile_id,
            verification_commands=handoff.verification_commands,
            verification_domain=handoff.verification_domain,
            success_criteria=handoff.success_criteria,
            source_request=source_request,
            **handoff.model_dump(
                include={"max_iterations", "max_wall_clock_ms", "max_tool_calls"},
                exclude_none=True,
            ),
        )
        policy_callback = self._policy_approval_callback(approval_callback)
        assert policy_callback is not None
        approved = await policy_callback(
            "project.start",
            self.project_launch_approval_args(request),
            request.run.run_id,
            PROJECT_START_POLICY_FACTS,
        )
        session_api = SessctlAdapter(
            resolve_brain_sessions_db_path(storage_path=self._rt.storage_path)
        )
        try:
            consumed = consume_project_handoff(
                session_api,
                session_id=self._turn_session_id(),
                agent_id=self.agent_id,
                handoff=handoff,
            )
        finally:
            session_api.close()
        if not consumed:
            return "Project proposal is no longer pending; nothing was launched."
        _, body = (
            self.launch_prepared_project(request)
            if approved
            else self.deny_prepared_project(request)
        )
        return body

    @staticmethod
    def project_launch_approval_args(
        request: ProjectLaunchRequest,
    ) -> dict[str, object]:
        run = request.run
        return {
            **(
                {
                    "security_repair": request.security_repair.model_dump(
                        mode="json", exclude={"protected_files", "evidence_refs"}
                    )
                }
                if request.security_repair is not None
                else {}
            ),
            "run_id": run.run_id,
            "agent_id": run.execution_selectors.agent_id,
            "config_ref": run.execution_selectors.config_ref,
            "goal": run.goal_text,
            "success_criteria": list(request.success_criteria),
            "workspace_boundary": str(request.workspace_boundary),
            "repository": str(request.repository),
            "expected_checks": list(request.expected_checks),
            "release_tools": request.release_tools,
            "permission_profile_id": run.permission_profile_id,
            "max_iterations": run.continuation_policy.max_iterations,
            "max_wall_clock_ms": run.continuation_policy.max_wall_clock_ms,
            "max_tool_calls": run.continuation_policy.max_tool_calls,
            "require_operator_after_blocked": (
                run.continuation_policy.require_operator_after_blocked
            ),
            "verification_domain": run.execution_selectors.verification_domain,
            "verifier_ref": run.execution_selectors.verifier_ref,
            "verification_commands": list(
                run.execution_selectors.verification_commands
            ),
            "verification_waiver_reason": (
                run.execution_selectors.verification_waiver_reason
            ),
            "turn_timeout_seconds": run.execution_selectors.turn_timeout_seconds,
            "verification_timeout_seconds": (
                run.execution_selectors.verification_timeout_seconds
            ),
        }

    def launch_prepared_project(self, request: ProjectLaunchRequest) -> tuple[str, str]:
        from openminion.cli.commands.autonomy_project import (
            ensure_project_daemon_ready,
            launch_project,
            persisted_verification_waiver,
            schedule_unattended_project,
            verifier_preflight_error,
        )
        from openminion.modules.task import AutonomyRunStore, TaskManager
        from openminion.modules.task.autonomy import (
            AutonomyRunPhase,
            AutonomyRunStatus,
            resolve_autonomy_state_root,
        )
        from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH
        from openminion.modules.task.runtime.lifecycle import TaskLifecycleState

        store = AutonomyRunStore(root=resolve_autonomy_state_root(self._rt.home_root))
        database = (self._rt.data_root / DEFAULT_INTEGRATED_SQLITE_SUBPATH).resolve()
        manager = TaskManager.for_lifecycle_db(db_path=database)
        try:
            error = verifier_preflight_error(
                request.run,
                workspace=request.repository,
                waiver=persisted_verification_waiver(request.run),
            )
            if error is not None:
                return self._block_project_without_verifier(
                    request, store, error, AutonomyRunStatus, AutonomyRunPhase
                )

            try:
                ensure_project_daemon_ready(
                    argparse.Namespace(
                        home_root=self._rt.home_root,
                        data_root=self._rt.data_root,
                    ),
                    config_ref=request.run.execution_selectors.config_ref,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                return "error", f"Project was not queued: {exc}"

            run = launch_project(
                request,
                store=store,
                manager=manager,
                args=_project_control_args(self._rt),
            )
            if run.status == AutonomyRunStatus.BLOCKED:
                self._record_project_launch(
                    request,
                    event_type="project.launch_blocked",
                    status="blocked",
                    reason_code="security_baseline_invalid",
                )
                return (
                    "error",
                    f"Project blocked: {run.operator_summary}\nRun: {run.run_id}",
                )
            try:
                run = schedule_unattended_project(
                    _project_control_args(self._rt), store, manager, run
                )
            except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
                if run.task_id:
                    manager.transition_task(
                        task_id=run.task_id,
                        to_state=TaskLifecycleState.PAUSED,
                    )
                blocked = store.transition(
                    run.run_id,
                    status=AutonomyRunStatus.BLOCKED,
                    phase=AutonomyRunPhase.CLOSED,
                    operator_summary="Project wake could not be scheduled.",
                    next_action_hint=(
                        f"Resume with `openminion autonomy resume {run.run_id} "
                        "--unattended`."
                    ),
                )
                self._record_project_launch(
                    request,
                    event_type="project.launch_blocked",
                    status="blocked",
                    reason_code="wake_schedule_failed",
                )
                return ("error", f"Project blocked: {exc}\n{blocked.next_action_hint}")
            self._record_project_launch(
                request, event_type="project.launched", status="ok"
            )
            return (
                "system",
                f"Project queued: {run.run_id}\n"
                f"Project: prun_{run.run_id}\n"
                f"Task: {run.task_id}\n"
                f"Workspace: {request.repository}\n"
                f"Next: {run.next_action_hint}",
            )
        finally:
            manager.close()

    def _block_project_without_verifier(
        self,
        request: ProjectLaunchRequest,
        store: Any,
        error: Any,
        status: Any,
        phase: Any,
    ) -> tuple[str, str]:
        store.create(request.run)
        blocked = store.transition(
            request.run.run_id,
            status=status.BLOCKED,
            phase=phase.CLOSED,
            operator_summary="Project blocked before execution.",
            next_action_hint="Configure a verifier, then rerun `/project start`.",
            error=error,
        )
        self._record_project_launch(
            request,
            event_type="project.launch_blocked",
            status="blocked",
            reason_code=error.code,
        )
        return (
            "error",
            f"Project blocked: {error.message}\n"
            f"Run: {blocked.run_id}\n"
            f"Next: {blocked.next_action_hint}",
        )

    def deny_prepared_project(self, request: ProjectLaunchRequest) -> tuple[str, str]:
        self._record_project_launch(
            request,
            event_type="project.launch_denied",
            status="denied",
            reason_code="operator_denied",
        )
        return ("error", "Project launch denied.")

    def _record_project_launch(
        self,
        request: ProjectLaunchRequest,
        *,
        event_type: str,
        status: str,
        reason_code: str | None = None,
    ) -> None:
        run = request.run
        payload = {
            **(
                {
                    "security_repair": request.security_repair.model_dump(
                        include={
                            "source_task_id",
                            "source_job_id",
                            "source_run_id",
                            "report_ref",
                            "review_ref",
                            "finding_id",
                        },
                        mode="json",
                    )
                }
                if request.security_repair is not None
                else {}
            ),
            "autonomy_run_id": run.run_id,
            "project_run_id": f"prun_{run.run_id}",
            "goal_id": run.goal_id,
            "workspace_boundary": str(request.workspace_boundary),
            "execution_repository": str(request.repository),
            "actor_type": "human" if reason_code else "system",
            "actor_id": "operator" if reason_code else self.agent_id,
            "task_id": run.task_id,
            "status": status,
            "redaction": "bounded",
            **({"reason_code": reason_code} if reason_code else {}),
        }
        self._rt.sessions.append_event(
            session_id=self.session_id,
            event_type=event_type,
            payload=payload,
        )
        emit_session_operation(
            telemetryctl=self._rt.telemetry_service,
            session_id=self.session_id,
            turn_id=f"project-launch:{run.run_id}",
            operation=("project_launch_denied" if reason_code else "project_launch"),
            status=status,
            extra=payload,
        )
