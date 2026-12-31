import asyncio
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping

from openminion.base.config import resolve_data_root, resolve_home_root
from openminion.base.config.env import resolve_environment_config
from openminion.modules.artifact.refs import create_default_artifactctl
from openminion.modules.runtime.sync import raise_if_cancelled
from openminion.modules.task.project import (
    StaleProjectCycleClaim,
    current_project_cycle_claim,
)
from openminion.modules.brain.constants import (
    BRAIN_ACTION_STATUS_NEEDS_USER,
    BRAIN_ACTION_STATUS_SUCCESS,
    BRAIN_STATE_ERROR,
)
from openminion.modules.brain.interfaces import BRAIN_ADAPTER_INTERFACE_VERSION
from .permission_mode import permission_mode_from_inputs
from openminion.modules.tool import (
    Policy,
    RuntimeContext,
    ToolRegistry,
    ToolSpec,
    build_runtime_repositories,
    create_run_root,
    enforce_watch_target_binding,
    new_run_id,
    resolve_binding_for_call,
    validate_model_tool_args,
)
from openminion.modules.tool.adapters import AllowAllSafetyAdapter
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.plugin_api import PolicyAdapter
from openminion.modules.tool.contracts.schemas import TOOL_ERROR_CONFIRM_REQUIRED
from openminion.modules.tool.runtime.routing import build_runtime_tool_routing_metadata
from .command_metadata import (
    _confirmation_replay_metadata,
    _extract_runtime_message_ref,
    _first_non_empty,
    _inject_runtime_message_ref,
    _orchestration_metadata_from_command,
    _runtime_permissions_from_command,
    _runtime_workspace_from_command,
)
from .policy_authorization import (
    authorize_exact_tool_call,
    deny_inline_canonical_confirmation,
    invoke_inline_approval_callback,
    requires_canonical_policy,
    requires_policy_confirmation,
    settle_inline_canonical_confirmation,
)
from .github_merge import execute_github_merge_pr_project_effect
from .github_release import execute_github_release_project_effect
from .github_update import execute_github_update_pr_project_effect
from .github_workflow import execute_github_workflow_project_effect
from .project_github import execute_github_open_pr_project_effect
from .project_git import execute_git_remote_project_effect, is_git_remote_project_action
from .policy_context import (
    _agent_id_from_policy,
    _apply_agent_command_policy,
    _apply_reactions_default_policy,
    _prepare_tool_policy,
    _background_write_authorized,
    _build_policy_adapter,
    _permission_mode_origin,
    _coerce_policy,
    _is_confirm_required_code,
    _policy_context_metadata,
    _resolve_auto_confirm,
    _runtime_background_write_authorization_enabled,
    _runtime_env_from_policy,
    _watch_write_authorization_requested,
)
from .results import (
    _error_envelope,
    _normalized_artifact_refs,
    _tool_allowlist_error,
    run_runtime_tool,
    run_tool_spec,
)

if TYPE_CHECKING:
    from .execution_context import ToolExecutionContextBuilder

_WORKSPACE_OVERRIDE: ContextVar[Path | None] = ContextVar(
    "openminion_tool_workspace_override", default=None
)
_REPOSITORY_ROOT: ContextVar[str | None] = ContextVar(
    "openminion_repository_root", default=None
)
_ADDED_WORKSPACE_ROOTS: ContextVar[tuple[Path, ...]] = ContextVar(
    "openminion_tool_added_workspace_roots",
    default=(),
)
_SECURITY_SCAN_CONTEXT: ContextVar[str | None] = ContextVar(
    "openminion_security_scan_context", default=None
)
_TURN_TOOL_ALLOWLIST: ContextVar[frozenset[str] | None] = ContextVar(
    "openminion_turn_tool_allowlist", default=None
)
_PROJECT_GITHUB_EFFECTS: dict[str, Callable[..., dict[str, Any]]] = {
    "github.update_pr": execute_github_update_pr_project_effect,
    "github.merge_pr": execute_github_merge_pr_project_effect,
    "github.dispatch_workflow": execute_github_workflow_project_effect,
    "github.create_release": execute_github_release_project_effect,
}


def _availability_error(
    spec: ToolSpec,
    args: dict[str, Any],
    ctx: RuntimeContext,
    start_time: float,
) -> dict[str, Any] | None:
    check = spec.availability_check
    if check is None:
        return None
    try:
        check(args, ctx)
    except ToolRuntimeError as exc:
        return _error_envelope(
            status=BRAIN_STATE_ERROR,
            summary=exc.message or "Tool is unavailable",
            code=exc.code,
            message=exc.message or "Tool is unavailable",
            latency_ms=int((time.monotonic() - start_time) * 1000),
            details=dict(exc.details or {}),
        )
    return None


def current_repository_root() -> str | None:
    return _REPOSITORY_ROOT.get()


class ToolAdapter:
    contract_version = BRAIN_ADAPTER_INTERFACE_VERSION

    def __init__(
        self,
        workspace_root: Path,
        runtime_config: Any | None = None,
        runtime_registry: ToolRegistry | None = None,
        artifactctl: Any | None = None,
        policy: Policy | None = None,
        policy_adapter: PolicyAdapter | None = None,
        policy_ctl: Any | None = None,
        reactions_enabled: bool = True,
        skill_api: Any | None = None,
        secret_service: Any | None = None,
        tool_resources: Mapping[str, Any] | None = None,
        memory_service: Any | None = None,
        knowledge_graph_service: Any | None = None,
        ops_service: Any | None = None,
        a2a_delegate_api: Any | None = None,
        agent_query: Callable[[], list[dict[str, Any]]] | None = None,
        agent_id: str | None = None,
        agent_profile: Any | None = None,
        task_manager: Any | None = None,
        scheduler_readiness: Callable[[], dict[str, Any]] | None = None,
        telemetryctl: Any | None = None,
        sandbox_runner: Any | None = None,
        security_lab_runner: Any | None = None,
        identity_security_lab_facts: Callable[[], dict[str, Any]] | None = None,
        retrieve_ctl: Any | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        policy_from_none = policy is None
        self.policy = _coerce_policy(policy)
        self.policy_adapter = policy_adapter
        self.policy_ctl = policy_ctl
        self._approval_callback: Callable[..., bool] | None = None
        self.reactions_enabled = reactions_enabled
        self.skill_api = skill_api
        self.secret_service = secret_service
        self.tool_resources = dict(tool_resources or {})
        self.memory_service = memory_service
        self.knowledge_graph_service = knowledge_graph_service
        self.ops_service = ops_service
        self.a2a_delegate_api = a2a_delegate_api
        self.agent_query = agent_query
        self.agent_profile = agent_profile
        self.task_manager = task_manager
        self.scheduler_readiness = scheduler_readiness
        self.telemetryctl = telemetryctl
        self._telemetry_turn: ContextVar[dict[str, str]] = ContextVar(
            "tool_telemetry_turn"
        )
        self.retrieve_ctl = retrieve_ctl
        self.sandbox_runner = sandbox_runner
        self.security_lab_runner = security_lab_runner
        self.security_lab_config = getattr(runtime_config, "security_lab", None)
        self.identity_security_lab_facts = identity_security_lab_facts
        self.allow_background_write_authorization = (
            _runtime_background_write_authorization_enabled(runtime_config)
        )
        self._owns_artifactctl = artifactctl is None
        if artifactctl is not None:
            self.artifactctl = artifactctl
        else:
            try:
                self.artifactctl = create_default_artifactctl()
            except Exception:
                self.artifactctl = None
        self.agent_id = str(agent_id or "").strip() or _agent_id_from_policy(
            self.policy
        )
        policy_raw = getattr(self.policy, "raw", None)
        if isinstance(policy_raw, dict):
            workspace_value = str(policy_raw.get("workspace_root", "") or "").strip()
            if policy_from_none or not workspace_value:
                policy_raw["workspace_root"] = str(self.workspace_root)
            policy_raw["agent_id"] = self.agent_id
            context_metadata = policy_raw.get("context_metadata")
            context_metadata = (
                dict(context_metadata) if isinstance(context_metadata, Mapping) else {}
            )
            policy_raw["context_metadata"] = context_metadata
            context_metadata.setdefault("agent_id", self.agent_id)
            context_metadata.setdefault(
                "allow_background_write_authorization",
                str(self.allow_background_write_authorization).lower(),
            )
            tool_config = getattr(runtime_config, "tools", None)
            context_metadata.update(build_runtime_tool_routing_metadata(tool_config))
            context_metadata["runtime_env"] = dict(
                getattr(runtime_config, "env", None) or {}
            )
        _apply_reactions_default_policy(self.policy, runtime_config)
        _apply_agent_command_policy(self.policy, agent_profile)
        if runtime_registry is not None:
            self.registry = runtime_registry
        else:
            from openminion.modules.tool import build_default_tool_registry

            self.registry = build_default_tool_registry(config=runtime_config)

    def _build_execution_context_builder(self) -> "ToolExecutionContextBuilder":
        from .execution_context import ToolExecutionContextBuilder

        return ToolExecutionContextBuilder(
            agent_id=self.agent_id,
            tool_resources=getattr(self, "tool_resources", {}),
            memory_service=getattr(self, "memory_service", None),
            sandbox_runner=getattr(self, "sandbox_runner", None),
            security_lab_runner=getattr(self, "security_lab_runner", None),
            security_lab_config=getattr(self, "security_lab_config", None),
            identity_security_lab_facts=getattr(
                self, "identity_security_lab_facts", None
            ),
            exposure_service=getattr(self.registry, "exposure_service", None),
        )

    def close(self) -> None:
        if self.secret_service is not None:
            secret_service = self.secret_service
            self.secret_service = None
            secret_service.close_sync()
        if self._owns_artifactctl and self.artifactctl is not None:
            self._owns_artifactctl = False
            artifactctl = self.artifactctl
            self.artifactctl = None
            artifactctl.close()

    def set_telemetry_context(self, *, session_id: str, turn_id: str) -> None:
        self._telemetry_turn.set({session_id: turn_id})

    @contextmanager
    def restrict_tools(self, allowed_tools: tuple[str, ...]) -> Iterator[None]:
        allowlist = frozenset(
            name for item in allowed_tools if (name := str(item or "").strip())
        )
        token = _TURN_TOOL_ALLOWLIST.set(allowlist)
        try:
            yield
        finally:
            _TURN_TOOL_ALLOWLIST.reset(token)

    @staticmethod
    def is_tool_allowed(tool_name: str) -> bool:
        allowlist = _TURN_TOOL_ALLOWLIST.get()
        return allowlist is None or str(tool_name or "").strip() in allowlist

    def set_approval_callback(
        self,
        callback: Callable[..., bool] | None,
    ) -> Callable[..., bool] | None:
        previous = self._approval_callback
        self._approval_callback = callback if callable(callback) else None
        delegate_setter = getattr(self.a2a_delegate_api, "set_approval_callback", None)
        if callable(delegate_setter):
            delegate_setter(self._approval_callback)
        return previous

    def _replay_inline_approval(
        self,
        *,
        command: dict[str, Any],
        tool_name: str,
        args: dict[str, Any],
        approval_id: str,
        session_id: str,
        trace_id: str,
        start_time: float,
        details: Mapping[str, Any] | None = None,
        reason_code: str = "",
    ) -> dict[str, Any] | None:
        if self._approval_callback is None:
            return None
        try:
            approved = invoke_inline_approval_callback(
                self._approval_callback,
                policy_ctl=self.policy_ctl,
                tool_name=tool_name,
                args=args,
                approval_id=approval_id,
                details=details,
                reason_code=reason_code,
            )
        except Exception as exc:
            try:
                raise_if_cancelled()
            except asyncio.CancelledError:
                deny_inline_canonical_confirmation(
                    self.policy_ctl, tool_name, approval_id
                )
                raise
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary="Tool approval failed",
                code="POLICY_DENIED",
                message=str(exc) or "Tool approval failed",
                latency_ms=int((time.monotonic() - start_time) * 1000),
                details={"reason": "approval_callback_failed"},
            )
        if policy_err := settle_inline_canonical_confirmation(
            self.policy_ctl,
            tool_name=tool_name,
            approval_id=approval_id,
            approved=approved,
            start_time=start_time,
        ):
            return policy_err
        if not approved:
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary="Tool execution denied by operator",
                code="POLICY_DENIED",
                message="Tool execution denied by operator.",
                latency_ms=int((time.monotonic() - start_time) * 1000),
                details={"reason": "operator_denied"},
            )
        inputs = command.get("inputs")
        replay_inputs = dict(inputs) if isinstance(inputs, Mapping) else {}
        replay_inputs["confirmation_grant_id"] = approval_id
        replay_inputs["confirmation_source"] = "policy_replay"
        return self.execute(
            command={**command, "inputs": replay_inputs},
            session_id=session_id,
            trace_id=trace_id,
        )

    def _effective_workspace_root(self, policy: Policy | None = None) -> Path:
        override = _WORKSPACE_OVERRIDE.get()
        if override is not None:
            return override
        raw = getattr(policy or self.policy, "raw", None)
        if isinstance(raw, Mapping):
            workspace_root = str(raw.get("workspace_root", "") or "").strip()
            if workspace_root:
                return Path(workspace_root).expanduser()
        return self.workspace_root

    @contextmanager
    def workspace_override(
        self,
        workspace_root: Path,
        *,
        added_roots: tuple[Path, ...] = (),
        security_scan_context: str | None = None,
        repository_root: str | None = None,
    ) -> Iterator[None]:
        workspace_token = _WORKSPACE_OVERRIDE.set(Path(workspace_root).expanduser())
        repository_token = _REPOSITORY_ROOT.set(repository_root)
        roots_token = _ADDED_WORKSPACE_ROOTS.set(
            tuple(Path(root).expanduser().resolve() for root in added_roots)
        )
        scan_token = _SECURITY_SCAN_CONTEXT.set(security_scan_context)
        try:
            yield
        finally:
            _REPOSITORY_ROOT.reset(repository_token)
            _SECURITY_SCAN_CONTEXT.reset(scan_token)
            _ADDED_WORKSPACE_ROOTS.reset(roots_token)
            _WORKSPACE_OVERRIDE.reset(workspace_token)

    def execute(
        self, *, command: dict[str, Any], session_id: str, trace_id: str
    ) -> dict[str, Any]:
        tool_name = str(command.get("tool_name", ""))
        raw_args = command.get("args", {})
        args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        inputs = command.get("inputs")
        permission_mode = permission_mode_from_inputs(inputs)
        replay_confirmation_metadata = _confirmation_replay_metadata(inputs)
        start_time = time.monotonic()
        runtime_message_ref = _extract_runtime_message_ref(command=command, args=args)
        orchestration_metadata = _orchestration_metadata_from_command(command)
        requested_workspace = _runtime_workspace_from_command(command)
        _inject_runtime_message_ref(
            tool_name=tool_name, args=args, message_ref=runtime_message_ref
        )
        if not self.is_tool_allowed(tool_name):
            return _tool_allowlist_error(tool_name)
        tool_name, spec, runtime_tool = self._resolve_registry_tool(tool_name)
        if spec is None and runtime_tool is None:
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary=f"Unknown tool: {tool_name}",
                code="NOT_FOUND",
                message=f"Tool '{tool_name}' is not registered.",
            )
        if isinstance(runtime_tool, ToolSpec):
            spec = runtime_tool
            runtime_tool = None
        try:
            policy_for_run = _prepare_tool_policy(
                self.policy,
                parent=self.workspace_root,
                active=_WORKSPACE_OVERRIDE.get(),
                added_roots=_ADDED_WORKSPACE_ROOTS.get(),
                task_manager=self.task_manager,
                agent_id=self.agent_id,
                builder=self._build_execution_context_builder(),
                scan_context=_SECURITY_SCAN_CONTEXT.get(),
                args=args,
                requested_workspace=requested_workspace,
                spec=spec,
                runtime_message_ref=runtime_message_ref,
                tool_name=tool_name,
                session_id=session_id,
                orchestration_metadata=orchestration_metadata,
                replay_confirmation_metadata=replay_confirmation_metadata,
            )
        except (ValueError, ToolRuntimeError) as exc:
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary="Tool policy blocked execution",
                code=exc.code
                if isinstance(exc, ToolRuntimeError)
                else "INVALID_RUNTIME_CONTEXT",
                message=str(exc),
            )
        if runtime_tool is not None:
            return self._execute_openminion_runtime_tool(
                tool=runtime_tool,
                tool_name=tool_name,
                args=args,
                session_id=session_id,
                trace_id=trace_id,
                start_time=start_time,
                policy=policy_for_run,
                orchestration_metadata=orchestration_metadata,
                replay_confirmation_metadata=replay_confirmation_metadata,
            )
        if not isinstance(spec, ToolSpec):
            handler = getattr(spec, "handler", None)
            if handler is None:
                return _error_envelope(
                    status=BRAIN_STATE_ERROR,
                    summary=f"Invalid tool spec for: {tool_name}",
                    code="INVALID_SPEC",
                    message=f"Tool '{tool_name}' did not provide a handler.",
                )
            spec = ToolSpec(
                name=tool_name,
                args_model=getattr(spec, "args_model", dict),
                min_scope=str(getattr(spec, "min_scope", "READ_ONLY") or "READ_ONLY"),
                handler=handler,
                dangerous=bool(getattr(spec, "dangerous", False)),
                idempotent=bool(getattr(spec, "idempotent", True)),
                tags=tuple(getattr(spec, "tags", ("core",)) or ("core",)),
                capabilities=getattr(spec, "capabilities", None),
            )
        try:
            if hasattr(spec.args_model, "model_validate"):
                validated_args = validate_model_tool_args(
                    args, spec.args_model, tool_name
                )
            else:
                validated_args = dict(args)
        except (TypeError, ValueError) as exc:
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary="Invalid tool arguments",
                code="INVALID_ARGUMENT",
                message=str(exc),
                latency_ms=int((time.monotonic() - start_time) * 1000),
            )
        run_id = new_run_id()
        try:
            home_root = resolve_home_root()
            env_owner = resolve_environment_config(
                runtime_env=_runtime_env_from_policy(policy_for_run)
            )
            data_root = resolve_data_root(
                home_root, data_root=env_owner.get("OPENMINION_DATA_ROOT", "")
            )
            run_root = create_run_root(
                policy_for_run, run_id, root_override=data_root / "tool-runs"
            )
        except Exception as exc:
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary="Failed to configure execution environment",
                code="EXEC_ERROR",
                message=str(exc),
                latency_ms=int((time.monotonic() - start_time) * 1000),
            )
        effective_workspace_root = self._effective_workspace_root(policy_for_run)
        replay_confirmed = bool(replay_confirmation_metadata)
        watch_write_authorization_requested = _watch_write_authorization_requested(
            tool_name=tool_name, args=args
        )
        if (
            watch_write_authorization_requested
            and not self.allow_background_write_authorization
            and not replay_confirmed
            and permission_mode != "bypass"
        ):
            approval_id = new_run_id()
            replay = self._replay_inline_approval(
                command=command,
                tool_name=tool_name,
                args=args,
                approval_id=approval_id,
                session_id=session_id,
                trace_id=trace_id,
                start_time=start_time,
                reason_code="background_write_authorization_required",
            )
            if replay is not None:
                return replay
            return _error_envelope(
                status=BRAIN_ACTION_STATUS_NEEDS_USER,
                summary="Background watch write authorization requires approval.",
                code=TOOL_ERROR_CONFIRM_REQUIRED,
                message=(
                    "Background watch write authorization requires explicit "
                    "operator confirmation."
                ),
                latency_ms=int((time.monotonic() - start_time) * 1000),
                details={
                    "requires_confirm": True,
                    "approval_id": approval_id,
                    "choices": ["allow_once", "allow_session", "deny"],
                    "reason": "background_write_authorization_requested",
                    "tool_name": tool_name,
                },
            )
        background_write_authorized = _background_write_authorized(inputs)
        project_task_id = _first_non_empty(orchestration_metadata, ("project_task_id",))
        auto_confirm = _resolve_auto_confirm(
            tool_name=tool_name,
            args=validated_args,
            permission_mode=permission_mode,
            permission_mode_origin=_permission_mode_origin(inputs),
            replay_confirmed=replay_confirmed,
            background_write_authorized=background_write_authorized,
        )
        if project_task_id and tool_name in {
            "github.open_pr",
            "github.update_pr",
            "github.merge_pr",
        }:
            auto_confirm = True
        approval_satisfied = (
            replay_confirmed
            or background_write_authorized
            or (permission_mode in {"auto", "bypass"} and auto_confirm)
        )
        policy_adapter = _build_policy_adapter(
            tool_name=tool_name,
            tool_spec=spec,
            policy=policy_for_run,
            workspace=effective_workspace_root,
            confirm=auto_confirm or requires_canonical_policy(tool_name),
            extra_adapter=self.policy_adapter,
            approval_satisfied=approval_satisfied,
        )
        context_metadata = _policy_context_metadata(policy_for_run)
        enforce_watch_target_binding(validated_args, context_metadata)
        builder = self._build_execution_context_builder()
        ctx = RuntimeContext(
            policy=policy_for_run,
            workspace=effective_workspace_root,
            repository_root=current_repository_root(),
            run_root=run_root,
            env=env_owner,
            scope=policy_for_run.max_scope(),
            confirm=auto_confirm,
            repositories=build_runtime_repositories(context_metadata=context_metadata),
            safety_adapter=AllowAllSafetyAdapter(),
            policy_adapter=policy_adapter,
            skill_api=self.skill_api,
            secret_service=self.secret_service,
            tool_resources=self.tool_resources,
            subject_id="local",
            telemetryctl=self.telemetryctl,
            artifactctl=self.artifactctl,
            retrieve_ctl=self.retrieve_ctl,
            memory_service=self.memory_service,
            knowledge_graph_service=self.knowledge_graph_service,
            ops_service=self.ops_service,
            a2a_delegate_api=self.a2a_delegate_api,
            agent_query=self.agent_query,
            telemetry_session_id=session_id,
            telemetry_turn_id=self._telemetry_turn.get({}).get(session_id, trace_id),
            **_runtime_permissions_from_command(command, permission_mode),
            agent_profile=self.agent_profile,
            tool_registry=self.registry,
            task_manager=self.task_manager,
            project_task_id=project_task_id,
            scheduler_readiness=self.scheduler_readiness,
            sandbox_runner=self.sandbox_runner,
            security_lab_runner=self.security_lab_runner,
            security_lab_metadata=lambda: builder.security_lab_metadata(session_id),
        )
        ctx.session_id, ctx.trace_id = session_id, trace_id
        ctx.agent_id, ctx.run_id = self.agent_id, run_id
        ctx.tool_name = tool_name
        ctx.tool_call_id = str(command.get("command_id", "") or "")
        ctx.invocation_id = str(command.get("idempotency_key", "") or "")
        if runtime_message_ref is not None:
            ctx.message_ref = dict(runtime_message_ref)
        if error := _availability_error(spec, validated_args, ctx, start_time):
            return error
        if ctx.policy_adapter is not None:
            policy_decision = ctx.policy_adapter.evaluate(
                tool_name=tool_name,
                tool_spec=spec,
                args=validated_args,
            )
            if not policy_decision.allowed:
                details = dict(policy_decision.details or {})
                details.setdefault(
                    "requires_confirm",
                    bool(policy_decision.requires_confirm),
                )
                requires_confirm = requires_policy_confirmation(policy_decision)
                status = (
                    BRAIN_ACTION_STATUS_NEEDS_USER
                    if requires_confirm
                    else BRAIN_STATE_ERROR
                )
                error_code = (
                    TOOL_ERROR_CONFIRM_REQUIRED
                    if requires_confirm
                    else str(policy_decision.code or "POLICY_DENIED")
                )
                if requires_confirm:
                    approval_id = str(details.get("approval_id", "") or new_run_id())
                    details.setdefault("approval_id", approval_id)
                    details.setdefault(
                        "choices",
                        ["allow_once", "allow_session", "deny"],
                    )
                    details.setdefault("reason", "policy_confirmation_required")
                    replay = self._replay_inline_approval(
                        command=command,
                        tool_name=tool_name,
                        args=validated_args,
                        approval_id=approval_id,
                        session_id=session_id,
                        trace_id=trace_id,
                        start_time=start_time,
                        details=details,
                        reason_code=str(policy_decision.code or ""),
                    )
                    if replay is not None:
                        return replay
                return _error_envelope(
                    status=status,
                    summary=str(
                        policy_decision.reason or "Policy denied tool execution"
                    ),
                    code=error_code,
                    message=str(policy_decision.reason or "Policy denied"),
                    latency_ms=int((time.monotonic() - start_time) * 1000),
                    details=details,
                )
            if policy_decision.modified_args:
                validated_args = dict(policy_decision.modified_args)
        return self._invoke_validated_tool(
            command=command,
            validated_args=validated_args,
            ctx=ctx,
            spec=spec,
            orchestration=orchestration_metadata,
            replay_confirmed=replay_confirmed,
            background_write_authorized=background_write_authorized,
            start_time=start_time,
        )

    def _check_project_cycle(
        self, task_id: str, orchestration: Mapping[str, Any], session_id: str | None
    ) -> None:
        claim = current_project_cycle_claim()
        required = orchestration.get("project_cycle_required")
        if claim is None and not required:
            return
        if claim is None or not task_id or self.task_manager is None:
            raise StaleProjectCycleClaim("Missing invoking project cycle")
        if required:
            if orchestration.get("agent_id") != self.agent_id:
                raise StaleProjectCycleClaim("Brain agent mismatch")
            session_id = orchestration.get("runtime_session_id")
        claim.require_publication_binding(
            self.task_manager.get_task(task_id),
            self.task_manager.lifecycle_repository.get_project_cycle_claim(task_id),
            self.agent_id,
            session_id,
        )

    def _invoke_validated_tool(
        self,
        *,
        command: dict[str, Any],
        validated_args: dict[str, Any],
        ctx: RuntimeContext,
        spec: ToolSpec,
        orchestration: Mapping[str, Any],
        replay_confirmed: bool,
        background_write_authorized: bool,
        start_time: float,
    ) -> dict[str, Any]:
        tool_name = ctx.tool_name
        try:
            validated_args = authorize_exact_tool_call(
                validated_args, ctx, self.policy_ctl, spec=spec
            )
            task_id = ctx.project_task_id
            github_effect = _PROJECT_GITHUB_EFFECTS.get(tool_name)
            if tool_name == "github.open_pr":
                github_effect = partial(
                    execute_github_open_pr_project_effect,
                    idempotency_key=str(command.get("idempotency_key") or ""),
                )
            git_publication = is_git_remote_project_action(tool_name, validated_args)
            if github_effect or git_publication:
                self._check_project_cycle(task_id, orchestration, ctx.session_id)
            if github_effect and task_id:
                return github_effect(
                    task_manager=self.task_manager,
                    task_id=task_id,
                    actor_ref=f"agent:{self.agent_id}",
                    args=validated_args,
                    ctx=ctx,
                    spec=spec,
                    start_time=start_time,
                    background_write_authorized=background_write_authorized,
                )
            if tool_name in {"github.dispatch_workflow", "github.create_release"}:
                raise ToolRuntimeError(
                    "POLICY_DENIED",
                    "Release-only GitHub actions require an approved project.",
                    {"reason_code": "github_release_project_required"},
                )
            invoke = partial(
                run_tool_spec,
                spec=spec,
                validated_args=validated_args,
                context=ctx,
                start_time=start_time,
                background_write_authorized=background_write_authorized,
                tool_name=tool_name,
            )
            if not git_publication:
                return invoke()
            return self._invoke_project_git_effect(
                validated_args, ctx, invoke, start_time, background_write_authorized
            )
        except (StaleProjectCycleClaim, ToolRuntimeError) as exc:
            if isinstance(exc, StaleProjectCycleClaim):
                exc = ToolRuntimeError(
                    "POLICY_DENIED", "Project cycle authority is missing or stale."
                )
            requires_confirm = _is_confirm_required_code(exc.code)
            if requires_confirm and not replay_confirmed:
                details = dict(exc.details or {})
                approval_id = str(details.get("approval_id", "") or new_run_id())
                replay = self._replay_inline_approval(
                    command=command,
                    tool_name=tool_name,
                    args=dict(details.get("preview") or validated_args),
                    approval_id=approval_id,
                    session_id=str(ctx.session_id or ""),
                    trace_id=ctx.trace_id,
                    start_time=start_time,
                    details=details,
                    reason_code=str(exc.code or ""),
                )
                if replay is not None:
                    return replay
            return _error_envelope(
                status=BRAIN_ACTION_STATUS_NEEDS_USER
                if requires_confirm
                else BRAIN_STATE_ERROR,
                summary=exc.message or "Tool execution failed",
                code=TOOL_ERROR_CONFIRM_REQUIRED if requires_confirm else exc.code,
                message=exc.message or "Tool execution failed",
                latency_ms=int((time.monotonic() - start_time) * 1000),
                details=dict(exc.details or {}),
            )
        except Exception:
            return _error_envelope(
                status=BRAIN_STATE_ERROR,
                summary="Tool execution failed",
                code="EXEC_ERROR",
                message="Tool execution failed",
                latency_ms=int((time.monotonic() - start_time) * 1000),
            )

    def _invoke_project_git_effect(
        self,
        validated_args: dict[str, Any],
        ctx: RuntimeContext,
        invoke: Callable[[], dict[str, Any]],
        start_time: float,
        background_write_authorized: bool,
    ) -> dict[str, Any]:
        project_task_id = ctx.project_task_id
        if not project_task_id:
            raise ToolRuntimeError(
                "POLICY_DENIED",
                "Git publication requires a project action.",
                {"reason_code": "project_context_required"},
            )
        if self.task_manager is None:
            raise ToolRuntimeError(
                "INVALID_REQUEST",
                "Project tool execution requires the task manager.",
                {
                    "reason_code": "project_task_manager_unavailable",
                    "project_task_id": project_task_id,
                },
            )
        return execute_git_remote_project_effect(
            start_time=start_time,
            background_write_authorized=background_write_authorized,
            task_manager=self.task_manager,
            task_id=project_task_id,
            tool_name=ctx.tool_name,
            actor_ref=f"agent:{self.agent_id}",
            args=validated_args,
            ctx=ctx,
            invoke=invoke,
        )

    def _resolve_registry_tool(self, tool_name: str) -> tuple[str, Any, Any]:
        spec = None
        runtime_tool = None

        def assign(entry: Any) -> bool:
            nonlocal spec, runtime_tool
            if entry is None:
                return False
            if hasattr(entry, "execute") and not hasattr(entry, "handler"):
                runtime_tool = entry
            elif spec is None:
                spec = entry
            return True

        if hasattr(self.registry, "get"):
            try:
                spec = self.registry.get(tool_name)
            except KeyError:
                pass
        if spec is None:
            tools = getattr(self.registry, "_tools", None)
            if isinstance(tools, Mapping) and not assign(tools.get(tool_name)):
                resolution = resolve_binding_for_call(
                    raw_tool_name=tool_name,
                    available_tool_names=tuple(tools),
                )
                resolved_name = str(
                    getattr(resolution, "runtime_tool_name", "") or ""
                ).strip()
                if resolved_name and assign(tools.get(resolved_name)):
                    tool_name = resolved_name
        elif hasattr(spec, "execute") and not hasattr(spec, "handler"):
            runtime_tool = spec
        return tool_name, spec, runtime_tool

    def _execute_openminion_runtime_tool(
        self,
        *,
        tool: Any,
        tool_name: str,
        args: dict[str, Any],
        session_id: str,
        trace_id: str,
        start_time: float,
        policy: Policy | None = None,
        orchestration_metadata: Mapping[str, Any] | None = None,
        replay_confirmation_metadata: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        effective_policy = policy or self.policy
        context = self._build_execution_context_builder().build(
            policy=effective_policy,
            session_id=session_id,
            trace_id=trace_id,
            orchestration_metadata=orchestration_metadata,
            replay_confirmation_metadata=replay_confirmation_metadata,
        )
        result, error = run_runtime_tool(
            tool=tool,
            args=args,
            context=context,
            registry=self.registry,
            runtime_env=_runtime_env_from_policy(effective_policy),
            approval_callback=self._approval_callback,
            start_time=start_time,
        )
        if error is not None:
            return error
        ok = bool(getattr(result, "ok", False))
        content = str(getattr(result, "content", "") or "")
        error_message = str(getattr(result, "error", "") or "")
        data = getattr(result, "data", {})
        outputs = dict(data) if isinstance(data, Mapping) else {"data": data}
        outputs.update(
            {
                "tool_name": str(getattr(result, "tool_name", "") or tool_name),
                "content": content,
                "verified": bool(getattr(result, "verified", False)),
                "source": str(getattr(result, "source", "") or "openminion"),
            }
        )
        error_code = ""
        error_details: dict[str, Any] = {}
        if isinstance(data, Mapping):
            error_code = str(data.get("error_code", "") or "").strip()
            raw_details = data.get("details")
            if isinstance(raw_details, Mapping):
                error_details = dict(raw_details)
        requires_confirm = _is_confirm_required_code(error_code)
        if requires_confirm and not replay_confirmation_metadata:
            approval_id = str(error_details.get("approval_id", "") or new_run_id())
            replay_args = error_details.get("replay_args", args)
            replay_args = replay_args if isinstance(replay_args, Mapping) else args
            replay = self._replay_inline_approval(
                command={"tool_name": tool_name, "args": dict(replay_args)},
                tool_name=tool_name,
                args=dict(error_details.get("preview") or args),
                approval_id=approval_id,
                session_id=session_id,
                trace_id=trace_id,
                start_time=start_time,
                details=error_details,
                reason_code=error_code,
            )
            if replay is not None:
                return replay
        status = BRAIN_ACTION_STATUS_SUCCESS if ok else BRAIN_STATE_ERROR
        if not ok and requires_confirm:
            status = BRAIN_ACTION_STATUS_NEEDS_USER
        response: dict[str, Any] = {
            "status": status,
            "summary": content
            if ok
            else error_message or content or "Tool execution failed",
            "outputs": outputs,
            "artifact_refs": _normalized_artifact_refs(
                outputs.get("artifact_refs") or outputs.get("artifacts")
            ),
            "memory_refs": [],
            "metrics": {
                "latency_ms": int((time.monotonic() - start_time) * 1000),
                "tokens_used": 0,
                "cost_estimate": 0.0,
            },
        }
        if not ok:
            response["error"] = {
                "code": error_code or "EXEC_ERROR",
                "message": error_message or "Tool execution failed",
                "details": error_details,
            }
        return response
