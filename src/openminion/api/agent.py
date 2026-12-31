"""Typed declarative Agent API backed by APIRuntime."""

from __future__ import annotations

from collections.abc import Awaitable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
import inspect
import json
from threading import Event
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Generic, TypeVar, cast
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from openminion.api.runtime import APIRuntime
from openminion.modules.controlplane.constants import (
    CALLER_HANDLES_DELIVERY_METADATA_KEY,
)
from openminion.modules.tool.registry import ToolRegistry, ToolSpec

if TYPE_CHECKING:  # pragma: no cover
    from openminion.api.handoff import (
        DelegatedMemoryReadRequest,
        Handoff,
        SubagentRunContext,
    )

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")
ToolInput = str | Callable[..., Any]
_ApprovalCallback = Callable[[str, dict[str, Any], str], bool | Awaitable[bool]]


class AgentOutputValidationError(ValueError):
    """Raised when the agent reply cannot be coerced into ``output_type``."""

    def __init__(
        self,
        message: str,
        *,
        raw_text: str,
        validation_error: ValidationError | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.validation_error = validation_error


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Public view of one observed tool execution, parsed from turn metadata.

    Populated from the ``tool_results`` metadata entry that post-execution
    processing attaches to every turn that dispatched tools.

    The record reports what was *observed*; it does not assert the
    application's required effect. ``ok``/``verified`` describe the recorded
    execution outcome only — an executed-but-failed call is still recorded
    here, and absent records mean the metadata carries no evidence, not that
    no execution happened.
    """

    name: str
    ok: bool
    verified: bool
    call_id: str = ""
    error: str = ""

    @classmethod
    def from_payload(cls, item: dict[str, Any]) -> ToolExecutionRecord:
        return cls(
            name=str(item.get("name") or item.get("tool_name") or ""),
            ok=bool(item.get("ok")),
            verified=bool(item.get("verified")),
            call_id=str(item.get("call_id") or item.get("id") or ""),
            error=str(item.get("error") or ""),
        )


@dataclass
class AgentRunResult(Generic[OutputT]):
    """Normalized result returned by :class:`Agent` runs."""

    output: OutputT
    text: str
    raw: dict[str, Any]
    run_id: str | None = None
    run_state: str | None = None
    session_id: str | None = None
    id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    thread_id: str | None = None
    tools_executed: tuple[ToolExecutionRecord, ...] = field(default_factory=tuple)

    @classmethod
    def _parse_tool_activity(cls, metadata: dict[str, Any]) -> tuple[ToolExecutionRecord, ...]:
        """Best-effort parse of the tool-activity metadata keys.

        Missing or malformed entries fall back to empty; the metadata dict
        itself remains the source of truth for callers that need the raw form.
        """
        raw_results = metadata.get("tool_results")
        if not isinstance(raw_results, str) or not raw_results.strip():
            return ()
        try:
            items = json.loads(raw_results)
        except (json.JSONDecodeError, TypeError):
            return ()
        if not isinstance(items, list):
            return ()
        records = []
        for item in items:
            if isinstance(item, dict):
                records.append(ToolExecutionRecord.from_payload(item))
        return tuple(records)


class Agent(Generic[InputT, OutputT]):
    """Typed declarative agent facade backed by :class:`APIRuntime`."""

    def __init__(
        self,
        *,
        instructions: str | None = None,
        output_type: type[OutputT] | None = None,
        runtime: APIRuntime | None = None,
        config_path: str | None = None,
        agent_id: str | None = None,
        model: str | None = None,
        tools: list[ToolInput] | None = None,
        forced_tools: list[str] | None = None,
        handoffs: list["Handoff"] | None = None,
        name: str | None = None,
        session_id: str | None = None,
        subagent_context: "SubagentRunContext | None" = None,
        delegated_memory_request: "DelegatedMemoryReadRequest | None" = None,
    ) -> None:
        if runtime is not None and config_path is not None:
            raise ValueError("runtime and config_path cannot be used together")
        self.instructions = instructions
        self.output_type = output_type
        self.agent_id = (agent_id or "").strip() or None
        self.model = model
        self._tools_supplied = tools is not None
        self.tools: list[str] = []
        self._tool_family_builders: list[Callable[[], Any]] = []
        for configured_tool in tools or []:
            if isinstance(configured_tool, str):
                self.tools.append(configured_tool)
                continue
            family_builder = getattr(configured_tool, "tool_family_spec", None)
            tool_decl = getattr(configured_tool, "tool_decl", None)
            tool_name = str(getattr(tool_decl, "name", "") or "").strip()
            if (
                not callable(configured_tool)
                or not callable(family_builder)
                or not tool_name
            ):
                raise TypeError(
                    "Agent tools must be registered tool names or functions decorated "
                    "with openminion.tool"
                )
            self._tool_family_builders.append(family_builder)
            if tool_name not in self.tools:
                self.tools.append(tool_name)
        self.forced_tools = list(forced_tools) if forced_tools else []
        self.handoffs: list["Handoff"] = list(handoffs) if handoffs else []
        self.name = name or "agent"
        self.session_id = (session_id or "").strip() or uuid4().hex
        self.subagent_context = subagent_context
        self.delegated_memory_request = delegated_memory_request
        self._runtime: APIRuntime | None = runtime
        self._config_path = config_path
        self._owns_runtime = runtime is None

        if self.handoffs:
            from openminion.api.handoff import (
                _validate_unique_resolved_names,
                build_delegate_tool,
            )

            _validate_unique_resolved_names(self.handoffs)
            self.handoff_tool_names: list[str] = [
                build_delegate_tool(h).name for h in self.handoffs
            ]
            for tname in self.handoff_tool_names:
                if tname not in self.tools:
                    self.tools.append(tname)
        else:
            self.handoff_tool_names = []

    def _ensure_runtime(self) -> APIRuntime:
        if self._runtime is None:
            self._runtime = APIRuntime.from_config_path(
                self._config_path, logging_mode="interactive"
            )
        return self._runtime

    def _serialize_input(self, value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, BaseModel):
            return value.model_dump_json()
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=True, sort_keys=True)
        return str(value)

    def _build_payload(
        self,
        message: str,
        *,
        session_id: str | None = None,
        timeout_seconds: float | None = None,
        thread_id: str | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        inbound_metadata = {CALLER_HANDLES_DELIVERY_METADATA_KEY: "true"}
        requested_thread_id = (thread_id or "").strip()
        if requested_thread_id:
            # The runtime's explicit-thread routing resumes this thread.
            inbound_metadata["thread_id"] = requested_thread_id
        if resume:
            # Parity with CLI `run --resume`: ask the gateway's routing to
            # resume the session's latest resolved thread.
            inbound_metadata["resume"] = "true"
        payload: dict[str, Any] = {
            "message": message,
            "session_id": (session_id or "").strip() or self.session_id,
            "deliver": False,
            "inbound_metadata": inbound_metadata,
        }
        if self.agent_id:
            payload["agent_id"] = self.agent_id
        if self.instructions:
            payload["override_system_prompt"] = self.instructions
        if self.model:
            payload["override_model"] = self.model
        if self.tools or self._tools_supplied:
            payload["allowed_tools"] = list(self.tools)
        if self.forced_tools:
            payload["forced_tools"] = list(self.forced_tools)
        if timeout_seconds is not None:
            payload["timeout_seconds"] = timeout_seconds
        elif (
            self.subagent_context is not None
            and self.subagent_context.timeout_seconds is not None
        ):
            payload["timeout_seconds"] = self.subagent_context.timeout_seconds
        return payload

    def _register_tools_for_run(
        self, registry: ToolRegistry, risk_scope: ExitStack
    ) -> tuple[list[str], list[str]]:
        """Register run-scoped tools, risks, and exposure profiles.

        Returns ``(tool_names, profile_ids)`` that this call newly added, so
        cleanup never touches tools or profiles that existed beforehand. On
        failure everything added so far is rolled back before re-raising.
        """
        from openminion.api.handoff import build_delegate_family_spec
        from openminion.modules.tool.errors import ToolRuntimeError
        from openminion.modules.tool.framework import derive_tool_specs

        families = [builder() for builder in self._tool_family_builders]
        handoff_family = build_delegate_family_spec(self.handoffs)
        if handoff_family is not None:
            families.append(handoff_family)

        existing_tools = registry.list()
        registered: list[str] = []
        added_profiles: list[str] = []
        active_specs: dict[str, Any] = {}
        restored_visibility: list[ToolSpec] = []
        try:
            for family in families:
                added_profiles.extend(
                    registry.exposure_service.register_profiles(
                        family.exposure_profiles
                    )
                    or ()
                )
                for spec in derive_tool_specs(family):
                    key = spec.name.strip()
                    existing = existing_tools.get(key)
                    if (
                        isinstance(existing, ToolSpec)
                        and inspect.unwrap(existing.handler)
                        is inspect.unwrap(spec.handler)
                        and existing.args_model is spec.args_model
                    ):
                        if not existing.prompt_visible_runtime_name:
                            existing.prompt_visible_runtime_name = True
                            restored_visibility.append(existing)
                        active_specs[key] = existing
                        continue
                    spec.prompt_visible_runtime_name = True
                    registry.add(spec)
                    registered.append(spec.name)
                    registered_spec = registry.get(spec.name)
                    existing_tools[spec.name] = registered_spec
                    active_specs[spec.name] = registered_spec
            for item in restored_visibility:
                risk_scope.callback(setattr, item, "prompt_visible_runtime_name", False)
            action_policy = getattr(self._runtime, "action_policy", None)
            if action_policy is not None and active_specs:
                risk_scope.enter_context(
                    action_policy.temporary_tool_risks(active_specs)
                )
        except (ToolRuntimeError, TypeError, ValueError, AttributeError):
            for item in restored_visibility:
                item.prompt_visible_runtime_name = False
            self._unregister_tools(registry, registered, added_profiles)
            raise
        return registered, added_profiles

    @staticmethod
    def _unregister_tools(
        registry: ToolRegistry | None,
        tool_names: list[str],
        profile_ids: list[str] | None = None,
    ) -> None:
        if registry is None:
            return
        for name in reversed(tool_names):
            registry.unregister(name)
        if profile_ids:
            registry.exposure_service.unregister_profiles(profile_ids)

    def _coerce_output(self, text: str) -> OutputT:
        if self.output_type is None or self.output_type is str:
            return cast(OutputT, text)
        if isinstance(self.output_type, type) and issubclass(
            self.output_type, BaseModel
        ):
            try:
                return cast(OutputT, self.output_type.model_validate_json(text))
            except ValidationError as exc:
                error = exc
                # Some providers wrap JSON answers in prose; recover the first
                # balanced object before failing validation.
                stripped = _extract_json_object(text)
                if stripped:
                    try:
                        return cast(
                            OutputT,
                            self.output_type.model_validate_json(stripped),
                        )
                    except ValidationError as recovered_exc:
                        error = recovered_exc
                raise AgentOutputValidationError(
                    f"Reply did not validate against {self.output_type.__name__}: {error}",
                    raw_text=text,
                    validation_error=error,
                ) from error
        try:
            return self.output_type(text)  # type: ignore[call-arg]
        except Exception as exc:  # noqa: BLE001
            raise AgentOutputValidationError(
                f"Reply could not be coerced to {self.output_type!r}: {exc}",
                raw_text=text,
            ) from exc

    def _run_once(
        self,
        message: InputT,
        *,
        session_id: str | None = None,
        on_delta: Callable[[object], None] | None = None,
        timeout_seconds: float | None = None,
        approval_callback: _ApprovalCallback | None = None,
        cancel_event: Event | None = None,
        thread_id: str | None = None,
        resume: bool = False,
    ) -> AgentRunResult[OutputT]:
        runtime = self._ensure_runtime()
        payload = self._build_payload(
            self._serialize_input(message),
            session_id=session_id,
            timeout_seconds=timeout_seconds,
            thread_id=thread_id,
            resume=resume,
        )
        run_context = None
        delegated_grant_id = None
        temporary_tools = bool(self.handoffs or self._tool_family_builders)
        registry = getattr(runtime, "tools", None) if temporary_tools else None
        if temporary_tools and not isinstance(registry, ToolRegistry):
            raise TypeError(
                "Agent decorated tools and handoffs require APIRuntime.tools "
                "to be a ToolRegistry"
            )
        registration_scope = (
            registry.temporary_registration_scope()
            if registry is not None
            else nullcontext()
        )
        with registration_scope, ExitStack() as risk_scope:
            try:
                if self.subagent_context is not None:
                    from openminion.api.handoff import materialize_subagent_run_context

                    run_context = materialize_subagent_run_context(
                        self.subagent_context,
                        self.delegated_memory_request,
                        action_policy=getattr(runtime, "action_policy", None),
                    )
                    self.subagent_context = run_context
                    delegated_grant_id = run_context.memory_grant_id
                registered_tools, registered_profiles = (
                    self._register_tools_for_run(registry, risk_scope)
                    if registry is not None
                    else ([], [])
                )
                try:
                    internal_approval_callback = None
                    if approval_callback is not None:

                        def internal_approval_callback(
                            tool_name: str,
                            args: dict[str, Any],
                            approval_id: str,
                            _policy_facts: dict[str, Any],
                        ) -> bool | Awaitable[bool]:
                            return approval_callback(tool_name, args, approval_id)

                    raw = runtime.run_turn(
                        payload=payload,
                        progress_callback=on_delta,
                        approval_callback=internal_approval_callback,
                        cancel_event=cancel_event,
                        trusted_subagent_context=run_context,
                    )
                finally:
                    self._unregister_tools(
                        registry, registered_tools, registered_profiles
                    )
            finally:
                if delegated_grant_id is not None:
                    runtime.action_policy.revoke_grant(delegated_grant_id)
        return self._to_run_result(raw)

    def _to_run_result(self, raw: Any) -> AgentRunResult[OutputT]:
        """Convert one canonical run payload into the public run result.

        Owns the result-side contract of a finished turn: body and facts
        validation, output coercion, and the final identity fields. Keeping
        this conversion in one owner lets ``run``/``run_stream`` share it
        verbatim and keeps the run loop itself to admission and polling.
        """
        if not isinstance(raw, dict) or "body" not in raw:
            raise RuntimeError("APIRuntime.run_turn() returned no canonical body")
        reply_text = str(raw["body"] or "")
        raw_payload = dict(raw)
        metadata_value = raw_payload.get("metadata", {})
        stats_value = raw_payload.get("stats", {})
        if not isinstance(metadata_value, dict) or not isinstance(stats_value, dict):
            raise RuntimeError("APIRuntime.run_turn() returned invalid result facts")
        output = self._coerce_output(reply_text)
        return AgentRunResult(
            output=output,
            text=reply_text,
            raw=raw_payload,
            id=str(raw_payload.get("id") or "").strip() or None,
            session_id=str(raw_payload.get("session_id") or "").strip() or None,
            run_id=str(raw_payload.get("run_id") or "").strip() or None,
            run_state=str(raw_payload.get("run_state") or "").strip() or None,
            metadata=dict(metadata_value),
            stats=dict(stats_value),
            thread_id=str(metadata_value.get("thread_id") or "").strip() or None,
            tools_executed=AgentRunResult._parse_tool_activity(metadata_value),
        )

    def run(
        self,
        message: InputT,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        timeout_seconds: float | None = None,
        approval_callback: _ApprovalCallback | None = None,
        cancel_event: Event | None = None,
        resume: bool = False,
    ) -> AgentRunResult[OutputT]:
        """Run one turn.

        Pass ``resume=True`` to continue the session's latest resolved
        thread without tracking its ``thread_id`` yourself (parity with
        CLI ``run --resume``). An explicit ``thread_id`` always wins.
        """
        return self._run_once(
            message,
            session_id=session_id,
            thread_id=thread_id,
            timeout_seconds=timeout_seconds,
            approval_callback=approval_callback,
            cancel_event=cancel_event,
            resume=resume,
        )

    def run_stream(
        self,
        message: InputT,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        on_delta: Callable[[object], None] | None = None,
        timeout_seconds: float | None = None,
        approval_callback: _ApprovalCallback | None = None,
        cancel_event: Event | None = None,
        resume: bool = False,
    ) -> AgentRunResult[OutputT]:
        """Run one turn while forwarding progress events to ``on_delta``.

        ``resume=True`` behaves like in :meth:`run` (CLI ``--resume`` parity).
        """
        return self._run_once(
            message,
            session_id=session_id,
            thread_id=thread_id,
            on_delta=on_delta,
            timeout_seconds=timeout_seconds,
            approval_callback=approval_callback,
            cancel_event=cancel_event,
            resume=resume,
        )

    def close(self) -> None:
        if self._runtime is not None and self._owns_runtime:
            self._runtime.close()
            self._runtime = None

    def __enter__(self) -> Agent[InputT, OutputT]:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()


def _extract_json_object(text: str) -> str | None:
    """Return the first decodable JSON object span from ``text``."""

    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return text[start : start + end]
    return None
