from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Callable, cast

from openminion.base.config.core import resolve_default_agent_id
from openminion.base.logging import format_structured_event, get_logger
from openminion.modules.artifact.refs import create_default_artifactctl
from openminion.services.runtime.routine_context import (
    build_routine_pre_turn_context,
    write_routine_artifact,
)
from openminion.services.agent.execution.composition import AgentServiceTurnFlowAdapter
from openminion.modules.policy.adapters.memory import (
    memory_capture_recovery_allowed,
)
from openminion.modules.session.diagnostics import events as session_events
from openminion.tools.task.routine.dispatcher import (
    RoutineDispatcher,
    build_default_dispatcher,
    build_paused_routine_result,
    build_routine_run_result,
    run_routine_pre_turn,
    write_routine_artifact_result,
)
from openminion.tools.task.routine.schemas import RoutinePayloadV1
from openminion.services.runtime.cron.audit import watch_write_audit_entries
from openminion.modules.task.cron_payloads import (
    build_cron_turn_result,
    trusted_watch_context,
    build_cron_request_payload,
    build_expired_watch_result,
    finalize_watch_turn,
    mark_idle_tick_request,
    raise_for_cron_turn_errors,
    turn_wait_timeout as wait,
    watch_condition_value,
    watch_output,
)
from openminion.modules.task.watch_execution import execute_watch_check_turn
from openminion.modules.task import ProjectCycleDecision, TaskManager
from openminion.modules.task.project.checkpoints import (
    link_project_wake,
    project_wake_link,
)
from openminion.modules.task.project import StaleProjectCycleClaim
from openminion.services.runtime.project_worker import ProjectWorkerResult
from openminion.services.runtime.project_worker import build_cron_project_worker
from openminion.tools.task.constants import (
    CONSOLIDATION_PAYLOAD_KEY,
    CONSOLIDATION_TASK_KIND,
    DEFAULT_CONSOLIDATION_BATCH_LIMIT,
    DEFAULT_CONSOLIDATION_MAX_ITERATIONS,
    DEFAULT_CONSOLIDATION_TIMEOUT_SECONDS,
    DEFAULT_WATCH_MAX_CHECKS,
    DEFAULT_WATCH_MAX_ITERATIONS,
    DEFAULT_WATCH_TIMEOUT_SECONDS,
    DEFAULT_WATCH_TTL_MINUTES,
    WATCH_DEFAULT_ALLOWED_TOOLS,
    WATCH_PAYLOAD_KEY,
    WATCH_TURN_KIND_ACTION,
    WATCH_TURN_KIND_CHECK,
)

_CRON_LOGGER = get_logger("modules.cron")
CronRequestBuilder = Callable[
    [dict[str, Any], str, dict[str, str] | None, dict[str, str] | None], Any
]


def _capture_candidate_extractor(
    agent_service: Any,
) -> Callable[[Any, str, str, str], list[dict[str, Any]]]:
    """Fit the agent's keyword-only extractor to the capture recovery callback.

    Recovery passes the runtime session store first; the extractor records its
    events through the brain session API that the agent's runner uses for
    turns, so that session API is passed instead.
    """

    def extract(
        _sessions: Any, session_id: str, root_turn_id: str, user_message: str
    ) -> list[dict[str, Any]]:
        return cast(
            list[dict[str, Any]],
            agent_service.extract_memory_capture_candidates(
                session_api=agent_service._get_runner().session_api,
                session_id=session_id,
                root_turn_id=root_turn_id,
                user_message=user_message,
            ),
        )

    return extract


class CronTurnExecutor:
    """Execute daemon-hosted cron runs without closure-captured state."""

    def __init__(
        self,
        *,
        runtime: Any,
        cron_store: Any,
        request_builder: CronRequestBuilder,
        timeout_s: float,
        task_manager: TaskManager | None = None,
        routine_dispatcher: RoutineDispatcher | None = None,
        artifactctl_factory: Callable[[], Any] = create_default_artifactctl,
    ) -> None:
        self._runtime = runtime
        self._cron_store = cron_store
        self._request_builder = request_builder
        self._timeout_s = max(10.0, float(timeout_s))
        self._task_manager = task_manager
        self._routine_dispatcher = routine_dispatcher or build_default_dispatcher()
        self._artifactctl_factory = artifactctl_factory

    def execute(self, job: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        if not getattr(self._runtime, "runtime_manager", None):
            return {"summary": "no runtime manager", "error": True}

        payload = job.get("payload", {})
        if (
            payload.get("kind") == "systemEvent"
            and payload.get("event_text") == "prune_cron_runs"
        ):
            return self._execute_system_event(payload)

        payload = job.get("payload", {})
        if not isinstance(payload, dict):
            payload = {}
        if payload.get("kind") == "agentIdleTick":
            return self._execute_idle_tick_turn(job=job, run=run, payload=payload)
        if payload.get("kind") == "projectCycle":
            return self._execute_project_cycle(job=job, run=run, payload=payload)
        watch = self._watch_metadata(payload)
        if watch is not None:
            current_checks = int(watch.get("checks_completed", 0) or 0)
            if self._watch_ttl_expired(job=job, watch=watch):
                return build_expired_watch_result(
                    watch_output=watch_output,
                    watch_terminal_summary=self._watch_terminal_summary,
                    watch=watch,
                    checks_completed=current_checks,
                )
            routine = self._routine_dispatcher.routine_for(payload)
            if routine is not None:
                return self._execute_routine_turn(
                    job=job,
                    run=run,
                    payload=payload,
                    watch=watch,
                    routine=routine,
                )
            if self._routine_dispatcher.has_routine_block(payload):
                return {
                    "summary": "routine payload is invalid or unsupported",
                    "error": True,
                }
            return self._execute_watch_turn(
                job=job, run=run, payload=payload, watch=watch
            )

        if "security_scan" in payload:
            from .security import execute_security_run

            if not self._agent_is_registered(str(job.get("agent_id", ""))):
                return {
                    "summary": "security scan agent is not registered",
                    "error": True,
                }
            return execute_security_run(
                runtime=self._runtime,
                manager=self._task_manager,
                store=self._cron_store,
                job=job,
                run=run,
                request_builder=self._request_builder,
                artifactctl_factory=self._artifactctl_factory,
                timeout_s=self._timeout_s,
            )
        return self._execute_agent_turn(job=job, run=run, payload=payload)

    def _execute_project_cycle(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        run_id = str(payload.get("run_id") or "").strip()
        task_id = str(payload.get("task_id") or "").strip()
        if not run_id or not task_id:
            return {"summary": "project cycle missing run_id or task_id", "error": True}
        worker, task_manager = build_cron_project_worker(
            runtime=self._runtime,
            cron_store=self._cron_store,
            run_id=run_id,
            payload=payload,
            execute=lambda turn_payload: self._execute_agent_turn(
                job=job,
                run=run,
                payload=turn_payload,
            ),
            owner_id=f"cron:{str(run.get('run_id') or job.get('job_id') or 'project')}",
        )
        try:
            result = worker.run_cycle(
                run_id,
                triggering_cron_job_id=str(job.get("job_id") or "").strip() or None,
            )
        except Exception as exc:  # noqa: BLE001 - cron execution boundary
            return {
                "summary": f"Project cycle failed: {type(exc).__name__}: {exc}",
                "error": True,
            }
        next_job_id = self._record_project_wake(
            result,
            payload=payload,
            task_manager=task_manager,
        )
        session_events.record_project_check_events(runtime=self._runtime, result=result)
        return {
            "summary": result.run.operator_summary or "Project cycle completed.",
            "metadata": {
                "autonomy_run_id": run_id,
                "project_run_id": result.project_run.project_run_id,
                "task_id": task_id,
                "checkpoint_id": result.project_run.last_checkpoint_id,
                "decision": result.decision.value,
                "next_wake_job_id": next_job_id,
                "reconciled_only": result.reconciled_only,
                **session_events.project_check_metadata(result.check_events),
            },
        }

    def _record_project_wake(
        self,
        result: ProjectWorkerResult,
        *,
        payload: dict[str, Any],
        task_manager: TaskManager,
    ) -> str | None:
        project_run = result.project_run
        job_id = str(project_run.next_wake_job_id or "").strip()
        if result.decision != ProjectCycleDecision.CONTINUE or not job_id:
            return None
        try:
            previous = project_wake_link(task_manager, project_run)
        except StaleProjectCycleClaim:
            return None
        if previous not in {None, project_run.triggering_cron_job_id, job_id}:
            return None
        created = self._cron_store.get_cron_job(job_id) is None
        if created:
            self._add_project_wake(project_run, job_id, payload)
        try:
            link_project_wake(
                task_manager, project_run, previous_job_id=previous, job_id=job_id
            )
        except StaleProjectCycleClaim:
            if created:
                self._cron_store.delete_cron_job(job_id)
            return None
        return job_id

    def _add_project_wake(
        self, project_run: Any, job_id: str, payload: dict[str, Any]
    ) -> None:
        next_payload = dict(payload)
        next_payload["kind"] = "projectCycle"
        cycle_interval_seconds = int(payload.get("cycle_interval_seconds", 1) or 1)
        self._cron_store.add_cron_job(
            name=f"Project cycle {project_run.autonomy_run_id}",
            schedule={
                "kind": "at",
                "at": (
                    datetime.now(timezone.utc)
                    + timedelta(seconds=cycle_interval_seconds)
                ).isoformat(),
            },
            payload=next_payload,
            agent_id=project_run.execution_selectors.agent_id,
            session_target="isolated",
            delivery={"mode": "none"},
            delete_after_run=True,
            max_concurrency=1,
            job_id=job_id,
        )

    def _execute_watch_turn(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
        watch: dict[str, Any],
    ) -> dict[str, Any]:
        result = execute_watch_check_turn(
            runtime=self._runtime,
            execute_turn=self._execute_agent_turn,
            job=job,
            run=run,
            payload=payload,
            watch=watch,
        )
        metadata = dict(result.get("metadata") or {})
        condition_value = (
            None if bool(result.get("error")) else watch_condition_value(metadata)
        )
        watch_summary = str(metadata.get("watch_summary", "") or "").strip()
        summary = str(result.get("summary", "") or "").strip() or watch_summary
        return finalize_watch_turn(
            cron_store=self._cron_store,
            watch_output_builder=watch_output,
            watch_terminal_summary=self._watch_terminal_summary,
            watch_ttl_expired=self._watch_ttl_expired,
            job=job,
            payload=payload,
            watch=watch,
            result=result,
            condition_value=condition_value,
            summary=summary,
            action_executor=partial(
                self._maybe_execute_watch_action,
                job=job,
                run=run,
                payload=payload,
                watch=watch,
            ),
        )

    def _maybe_execute_watch_action(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
        watch: dict[str, Any],
        terminal_reason: str,
        summary: str,
    ) -> tuple[bool, str, tuple[dict[str, Any], ...], str]:
        if terminal_reason != "condition_met":
            return False, "", (), summary
        action_result = self._execute_watch_action_turn(
            job=job,
            run=run,
            payload=payload,
            watch=watch,
            watch_summary=summary,
        )
        if action_result is None:
            return False, "", (), summary
        action_summary = str(action_result.get("summary", "") or "").strip()
        if action_summary:
            summary = action_summary
        write_audit_entries = watch_write_audit_entries(
            metadata=dict(action_result.get("metadata") or {}),
        )
        return True, action_summary, write_audit_entries, summary

    def _execute_watch_action_turn(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
        watch: dict[str, Any],
        watch_summary: str,
    ) -> dict[str, Any] | None:
        action_instruction = str(watch.get("on_condition_action", "") or "").strip()
        if not action_instruction:
            return None
        action_watch = dict(watch)
        action_watch["turn_kind"] = WATCH_TURN_KIND_ACTION
        action_payload = dict(payload)
        action_payload["message"] = self._watch_action_message(
            watch=watch,
            watch_summary=watch_summary,
            action_instruction=action_instruction,
        )
        action_payload[WATCH_PAYLOAD_KEY] = action_watch
        return self._execute_agent_turn(job=job, run=run, payload=action_payload)

    def _execute_routine_model_turn(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
        watch: dict[str, Any],
        routine_watch: dict[str, Any],
        handler: Any,
        facts: Any,
    ) -> tuple[dict[str, Any], str]:
        if not bool(getattr(handler, "requires_model_turn", True)):
            return {}, ""
        routine_payload = dict(payload)
        routine_payload[WATCH_PAYLOAD_KEY] = routine_watch
        routine_payload["message"] = handler.render_turn(
            check_instruction=str(watch.get("check_instruction", "")).strip(),
            facts=facts,
        )
        turn_result = self._execute_agent_turn(
            job=job, run=run, payload=routine_payload
        )
        return turn_result, str(turn_result.get("summary", "") or "")

    def _execute_routine_turn(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
        watch: dict[str, Any],
        routine: RoutinePayloadV1,
    ) -> dict[str, Any]:
        handler = self._routine_dispatcher.get(routine.routine_kind)
        if handler is None:
            return {"summary": "routine handler is not registered", "error": True}
        routine_id = str(job.get("job_id", "") or "").strip() or "<unknown>"
        pre_turn_ctx = build_routine_pre_turn_context(
            runtime=self._runtime,
            routine_id=routine_id,
            session_id=str(payload.get("session_id") or "").strip(),
            agent_id=self._resolve_agent_id(job) or "",
            allowed_tools=handler.pre_turn_tools_for(routine),
            subject_id=getattr(routine.config, "subject_id", ""),
            tool_resources=getattr(self._runtime, "tool_resources", {}),
        )
        facts, pre_turn_error = run_routine_pre_turn(
            handler=handler,
            routine=routine,
            routine_id=routine_id,
            context=pre_turn_ctx,
        )
        if pre_turn_error is not None:
            return cast(dict[str, Any], pre_turn_error)
        routine_watch = dict(watch)
        routine_watch["allowed_tools"] = list(handler.model_turn_tools)
        routine_watch.update(handler.finalizer_watch_overrides)
        turn_result, outcome_text = self._execute_routine_model_turn(
            job=job,
            run=run,
            payload=payload,
            watch=watch,
            routine_watch=routine_watch,
            handler=handler,
            facts=facts,
        )
        if turn_result.get("error"):
            return turn_result
        try:
            post = handler.post_turn(
                routine=routine,
                routine_id=routine_id,
                facts=facts,
                outcome_text=outcome_text,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "summary": f"routine post-turn failed: {exc}",
                "error": True,
            }
        if bool((post.metadata or {}).get("routine_paused", False)):
            return build_paused_routine_result(  # type: ignore[no-any-return]
                routine, watch, output_builder=watch_output
            )
        if bool((post.metadata or {}).get("routine_terminal", False)):
            routine_watch["stop_on_condition"] = True
        artifact_id, artifact_error = write_routine_artifact_result(
            writer=write_routine_artifact,
            artifactctl_factory=self._artifactctl_factory,
            routine_id=routine_id,
            post=post,
            session_id=str(payload.get("session_id") or "").strip(),
            agent_id=self._resolve_agent_id(job) or "",
        )
        if artifact_error is not None:
            return cast(dict[str, Any], artifact_error)
        routine_result = build_routine_run_result(
            routine_kind=routine.routine_kind,
            post=post,
            artifact_id=artifact_id,
            isolated_session_id=turn_result.get("isolated_session_id"),
        )
        routine_result["metadata"]["watch_summary"] = routine_result["summary"]
        return finalize_watch_turn(
            cron_store=self._cron_store,
            watch_output_builder=watch_output,
            watch_terminal_summary=self._watch_terminal_summary,
            watch_ttl_expired=self._watch_ttl_expired,
            job=job,
            payload=payload,
            watch=routine_watch,
            result=routine_result,
            condition_value=post.condition_value if post.ok else None,
            summary=str(routine_result["summary"]),
            routine=(
                post.updated_routine.model_dump(mode="json")
                if post.updated_routine is not None
                else None
            ),
        )

    def _execute_agent_turn(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        manager = getattr(self._runtime, "runtime_manager", None)
        if manager is None:
            return {"summary": "no runtime manager", "error": True}
        message = payload.get("message", "Run scheduled job.")
        agent_id = self._resolve_agent_id(job)
        if agent_id is None:
            return {"summary": "cron job missing agent id", "error": True}
        if not self._agent_is_registered(agent_id):
            return {
                "summary": f"cron job agent is not registered in this daemon: {agent_id}",
                "error": True,
            }

        consolidation = self._consolidation_metadata(
            payload,
            job_id=str(job.get("job_id") or "").strip(),
        )
        if CONSOLIDATION_PAYLOAD_KEY in payload and consolidation is None:
            return self._disable_untrusted_consolidation_job(job=job)
        if consolidation:
            assembly = self._runtime.resolve_memory_assembly(agent_id)
            agent_service = self._runtime.resolve_agent_service(agent_id)
            service_port = AgentServiceTurnFlowAdapter(agent_service)
            assembly.recover_pending_captures(
                sessions=self._runtime.sessions,
                agent_id=agent_id,
                extract_candidates=_capture_candidate_extractor(agent_service),
                authorize=partial(
                    memory_capture_recovery_allowed,
                    policy=service_port.security_policy,
                    tools=service_port.tools,
                    agent_id=service_port.identity_agent_id,
                ),
                limit=int(consolidation.get("batch_limit", 32) or 32),
            )

        request_payload = self._request_payload(
            job=job,
            run=run,
            message=message,
            payload=payload,
        )
        inbound_metadata = payload.get("inbound_metadata")
        if isinstance(inbound_metadata, dict):
            request_meta = request_payload.setdefault("meta", {})
            if isinstance(request_meta, dict):
                request_meta["inbound_metadata"] = dict(inbound_metadata)
        goal_runtime = self._resolve_goal_runtime(agent_id=agent_id)
        if goal_runtime is not None:
            try:
                goal_runtime.advance_from_cron(
                    goal_id=str(payload.get("goal_id", "") or "").strip() or None,
                    mission_id=str(payload.get("mission_id", "") or "").strip() or None,
                    session_api=self._resolve_session_api(agent_id=agent_id),
                    session_id=str(request_payload.get("session_id", "") or "").strip(),
                )
                request_meta = request_payload.setdefault("meta", {})
                if isinstance(request_meta, dict):
                    request_meta["goal_context_preloaded"] = "true"
            except Exception:
                pass
        trusted_context = (
            self._trusted_consolidation_context(request_payload)
            if consolidation is not None
            else None
        )
        watch_context = trusted_watch_context(request_payload)
        request = self._request_builder(
            request_payload,
            agent_id,
            trusted_context,
            watch_context,
        )
        handle = manager.submit_turn(request)
        result = handle.result(timeout_s=wait(self._timeout_s, request_payload))
        return build_cron_turn_result(
            result=result,
            session_id=request.session_id,
            consolidation=consolidation,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )

    def _execute_idle_tick_turn(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """PAE-02: fire a proactive idle tick on an existing session."""
        manager = getattr(self._runtime, "runtime_manager", None)
        if manager is None:
            return {"summary": "no runtime manager", "error": True}

        agent_id = self._resolve_agent_id(job)
        if agent_id is None:
            return {"summary": "pae idle tick missing agent id", "error": True}
        if not self._agent_is_registered(agent_id):
            return {
                "summary": (
                    f"pae idle tick agent is not registered in this daemon: {agent_id}"
                ),
                "error": True,
            }

        session_id = str(payload.get("session_id") or "").strip()
        if not session_id:
            return {
                "summary": "pae idle tick payload missing session_id",
                "error": True,
            }
        plan_id = str(payload.get("plan_id") or "").strip()

        try:
            payload_grace = int(payload.get("user_activity_grace_seconds", 0) or 0)
        except (TypeError, ValueError):
            payload_grace = 0
        suppressed = self._check_idle_tick_user_activity_gate(
            agent_id=agent_id,
            session_id=session_id,
            plan_id=plan_id,
            grace_seconds=payload_grace,
        )
        if suppressed is not None:
            return suppressed

        request_payload = self._request_payload(
            job=job,
            run=run,
            message="",  # idle ticks don't carry a user message
            payload=payload,
        )
        request_payload["session_id"] = session_id
        mark_idle_tick_request(request_payload, plan_id=plan_id)
        return self._submit_idle_tick_turn(
            manager=manager,
            request_payload=request_payload,
            agent_id=agent_id,
        )

    def _submit_idle_tick_turn(
        self,
        *,
        manager: Any,
        request_payload: dict[str, Any],
        agent_id: str,
    ) -> dict[str, Any]:
        request = self._request_builder(request_payload, agent_id, None, None)
        handle = manager.submit_turn(request)
        result = handle.result(timeout_s=wait(self._timeout_s, request_payload))
        raise_for_cron_turn_errors(result)
        metadata = getattr(result, "metadata", {}) or {}
        metadata_dict = dict(metadata) if isinstance(metadata, dict) else {}
        final_text = str(getattr(result, "final_text", "") or "").strip()
        if str(metadata_dict.get("pae_idle_tick_noop", "")).strip().lower() == "true":
            summary = "PAE idle tick: no-op"
        elif final_text:
            summary = final_text
        else:
            summary = "PAE idle tick completed."
        return {
            "summary": summary,
            "metadata": metadata_dict,
        }

    def _check_idle_tick_user_activity_gate(
        self,
        *,
        agent_id: str,
        session_id: str,
        plan_id: str,
        grace_seconds: int,
    ) -> dict[str, Any] | None:
        if grace_seconds <= 0:
            return None
        session_api = self._resolve_session_api(agent_id=agent_id)
        if session_api is None:
            return None
        try:
            from openminion.modules.brain.loop.proactive_entrypoint import (
                is_user_active,
            )
        except Exception:  # noqa: BLE001
            return None
        if not is_user_active(
            session_api=session_api,
            session_id=session_id,
            grace_seconds=grace_seconds,
        ):
            return None
        try:
            append_event = getattr(session_api, "append_event", None)
            if callable(append_event):
                append_event(
                    session_id,
                    "pae.idle_tick.suppressed",
                    {
                        "reason": "user_activity",
                        "grace_seconds": grace_seconds,
                        "plan_id": plan_id,
                    },
                    actor_type="system",
                    actor_id=agent_id,
                    importance=2,
                    redaction="none",
                    status="ok",
                )
        except Exception:  # noqa: BLE001 — telemetry is best-effort
            pass
        return {
            "summary": (
                f"PAE idle tick suppressed: user activity within {grace_seconds}s"
            ),
            "metadata": {"pae_suppressed": "user_activity"},
        }

    def _resolve_session_api(self, *, agent_id: str) -> Any | None:
        del agent_id  # reserved for future per-agent resolution
        cron_store = getattr(self, "_cron_store", None)
        if (
            cron_store is not None
            and callable(getattr(cron_store, "list_events", None))
            and callable(getattr(cron_store, "append_event", None))
        ):
            return cron_store
        runtime_manager = getattr(self._runtime, "runtime_manager", None)
        if runtime_manager is None:
            return None
        for attr in ("get_session_api", "session_api"):
            resolver = getattr(runtime_manager, attr, None)
            if callable(resolver):
                try:
                    return resolver()
                except Exception:  # noqa: BLE001
                    return None
            if resolver is not None:
                return resolver
        return None

    def _resolve_agent_id(self, job: dict[str, Any]) -> str | None:
        requested_agent_id = str(job.get("agent_id", "") or "").strip()
        if requested_agent_id:
            return requested_agent_id
        try:
            return resolve_default_agent_id(self._runtime.config)
        except Exception:  # noqa: BLE001
            return None

    def _resolve_goal_runtime(self, *, agent_id: str) -> Any | None:
        resolver = getattr(self._runtime, "resolve_agent_service", None)
        if not callable(resolver):
            return None
        try:
            agent_service = resolver(agent_id)
        except Exception:  # noqa: BLE001
            return None
        runner_getter = getattr(agent_service, "_get_runner", None)
        if callable(runner_getter):
            try:
                runner = runner_getter()
            except Exception:  # noqa: BLE001
                return None
        else:
            runner = getattr(agent_service, "_runner", None)
        return getattr(runner, "goal_runtime", None) if runner is not None else None

    def _agent_is_registered(self, agent_id: str) -> bool:
        list_registered_agents = getattr(self._runtime, "list_registered_agents", None)
        if not callable(list_registered_agents):
            return True
        try:
            registered_agents = {
                str(item or "").strip()
                for item in list_registered_agents()
                if str(item or "").strip()
            }
        except Exception:  # noqa: BLE001
            registered_agents = set()
        return not registered_agents or agent_id in registered_agents

    def _request_payload(
        self,
        *,
        job: dict[str, Any],
        run: dict[str, Any],
        message: Any,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return build_cron_request_payload(
            job=job,
            run=run,
            message=message,
            payload=payload,
            consolidation_metadata=partial(
                self._consolidation_metadata,
                job_id=str(job.get("job_id") or "").strip(),
            ),
            watch_metadata=self._watch_metadata,
        )

    def _consolidation_metadata(
        self,
        payload: dict[str, Any],
        *,
        job_id: str,
    ) -> dict[str, Any] | None:
        raw = payload.get(CONSOLIDATION_PAYLOAD_KEY)
        if not isinstance(raw, dict):
            return None
        task = (
            self._task_manager.get_task_by_job(job_id)
            if self._task_manager is not None
            else None
        )
        if task is None or task.metadata.get("kind") != CONSOLIDATION_TASK_KIND:
            return None
        metadata = dict(raw)
        metadata.setdefault("batch_limit", DEFAULT_CONSOLIDATION_BATCH_LIMIT)
        metadata.setdefault("max_iterations", DEFAULT_CONSOLIDATION_MAX_ITERATIONS)
        metadata.setdefault("timeout_seconds", DEFAULT_CONSOLIDATION_TIMEOUT_SECONDS)
        return metadata

    def _disable_untrusted_consolidation_job(
        self,
        *,
        job: dict[str, Any],
    ) -> dict[str, Any]:
        job_id = str(job.get("job_id") or "").strip()
        result = {
            "summary": (
                "memory consolidation job is missing trusted task provenance; "
                "it was paused and must be recreated with task.consolidate_memory"
            ),
            "error": True,
        }
        task_manager = self._task_manager
        if task_manager is not None:
            task = task_manager.get_task_by_job(job_id)
            if task is not None:
                task_manager.pause_task(task.task_id)
                return result
        self._cron_store.set_cron_job_enabled(
            job_id,
            False,
            cancel_queued=True,
        )
        return result

    @staticmethod
    def _trusted_consolidation_context(
        request_payload: dict[str, Any],
    ) -> dict[str, str]:
        metadata = dict(request_payload.get("meta") or {})
        return {
            key: str(metadata[key])
            for key in (
                "memory_consolidation_job",
                "memory_consolidation_target_scope",
                "memory_consolidation_batch_limit",
                "memory_consolidation_max_iterations",
                "memory_consolidation_timeout_seconds",
            )
        }

    def _watch_metadata(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        raw = payload.get(WATCH_PAYLOAD_KEY)
        if not isinstance(raw, dict):
            return None
        watch = dict(raw)
        watch.setdefault("max_checks", DEFAULT_WATCH_MAX_CHECKS)
        watch.setdefault("checks_completed", 0)
        watch.setdefault("ttl_minutes", DEFAULT_WATCH_TTL_MINUTES)
        watch.setdefault("timeout_seconds", DEFAULT_WATCH_TIMEOUT_SECONDS)
        watch.setdefault("max_iterations", DEFAULT_WATCH_MAX_ITERATIONS)
        watch.setdefault("allowed_tools", list(WATCH_DEFAULT_ALLOWED_TOOLS))
        watch.setdefault("check_profile_id", None)
        watch.setdefault("target_id", None)
        watch.setdefault("stop_on_condition", True)
        watch.setdefault("delivery_cooldown_minutes", 0)
        watch.setdefault("deliver_resolution", False)
        watch.setdefault("last_alert_requested_at", None)
        watch.setdefault("turn_kind", WATCH_TURN_KIND_CHECK)
        watch.setdefault("write_authorized", False)
        watch.setdefault("write_audit", [])
        return watch

    def _watch_ttl_expired(self, *, job: dict[str, Any], watch: dict[str, Any]) -> bool:
        created_at = str(watch.get("created_at") or job.get("created_at") or "").strip()
        if not created_at:
            return False
        try:
            created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        except ValueError:
            return False
        now = datetime.now(timezone.utc)
        ttl_minutes = int(
            watch.get("ttl_minutes", DEFAULT_WATCH_TTL_MINUTES)
            or DEFAULT_WATCH_TTL_MINUTES
        )
        return created + timedelta(minutes=ttl_minutes) <= now

    def _watch_terminal_summary(
        self,
        *,
        watch: dict[str, Any],
        checks_completed: int,
        terminal_reason: str,
        fallback: str,
    ) -> str:
        if terminal_reason == "ttl_expired":
            description = str(watch.get("description", "") or "").strip()
            if description:
                return f"Watch expired: {description}"
            return fallback or "Watch expired."
        if terminal_reason == "max_checks_reached":
            description = str(watch.get("description", "") or "").strip()
            if description:
                return (
                    f"Watch expired after {checks_completed} checks without alert: "
                    f"{description}"
                )
            return fallback or "Watch expired after reaching max checks."
        return fallback

    def _watch_action_message(
        self,
        *,
        watch: dict[str, Any],
        watch_summary: str,
        action_instruction: str,
    ) -> str:
        description = str(watch.get("description", "") or "").strip()
        alert_condition = str(watch.get("alert_condition", "") or "").strip()
        lines = [
            "This is a watch-triggered follow-up action turn.",
            f"Declared action: {action_instruction}",
        ]
        if description:
            lines.append(f"Watch description: {description}")
        if alert_condition:
            lines.append(f"Alert condition: {alert_condition}")
        if watch_summary:
            lines.append(f"Triggered check summary: {watch_summary}")
        if bool(watch.get("write_authorized", False)):
            lines.append(
                "This watch has operator-authorized background write access for this "
                "watch job only. Write-capable tools may run without an interactive "
                "confirmation prompt; normal tool policy/path checks still apply."
            )
        else:
            lines.append(
                "Use auto-allowed/background-safe tools only. "
                "Confirmation-required tools fail closed in watch-triggered action runs."
            )
        return "\n".join(lines)

    def _execute_system_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        days = int(payload.get("kwargs", {}).get("days", 7))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        try:
            deleted = self._cron_store.delete_old_cron_runs(cutoff)
            summary = f"Pruned {deleted} old cron runs."
            _CRON_LOGGER.info(
                format_structured_event(
                    "cron.cleanup.completed",
                    summary=summary,
                    deleted=deleted,
                )
            )
            return {"summary": summary, "status": "completed"}
        except Exception as exc:  # noqa: BLE001
            return {"summary": f"Failed to prune cron runs: {exc}", "error": True}
