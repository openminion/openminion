import json
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from openminion.base.memory_scope import session_scope
from openminion.api.core.lifecycle import close_runtime_session
from openminion.base.config import RunProfileOverrides
from openminion.base.config.action_policy import (
    ACTION_POLICY_SESSION_OVERRIDE_KEY,
    normalize_action_policy_mode_override,
)
from openminion.base.config.runtime.profile import (
    PERMISSION_MODE_DEFAULT,
    PERMISSION_MODE_VALUES,
    next_permission_mode,
)
from openminion.cli.status import TokenUsageTotals
from openminion.cli.interactive.models import ModelSelection
from openminion.modules.memory.errors import MemctlError
from openminion.modules.memory.interfaces import (
    CandidateListOptions,
    ListQueryOptions,
    RecordOrder,
)
from openminion.modules.llm.config import resolve_provider_identity_translation
from openminion.modules.skill import Skill
from openminion.modules.skill.errors import SkillError

from .skill_status import skill_learning_summary

_PROVIDER_CONFIG_ALIASES = {
    "claude": "anthropic",
}
_MODEL_CONNECTION_SESSION_KEY = "override_model_connection"
_MODEL_SESSION_KEY = "override_model"
_PERMISSION_MODE_SESSION_KEY = "permission_mode"
_PERMISSION_OVERRIDES_SESSION_KEY = "permission_overrides"


class RuntimeControlsMixin:
    _added_workspace_roots: tuple[str, ...]
    _agent_id: str | None
    _agent_id_override: str | None
    _completed_session_usage: TokenUsageTotals
    _current_turn_usage: TokenUsageTotals | None
    _memory_provider: Any
    _model_override_model: str
    _model_override_connection: str
    _model_override_provider: str
    _action_policy_mode_override: str
    _permission_mode: str
    _permission_overrides: dict[str, str]
    _read_only_mode: bool
    _rt: Any
    _session_id: str | None
    _statusline_command: str
    _target: str
    _working_dir: str | None

    if TYPE_CHECKING:

        @property
        def agent_id(self) -> str: ...

        @property
        def is_bound(self) -> bool: ...

        @property
        def session_id(self) -> str: ...

        def bind_session(self, session_id: str) -> None: ...

        def _session_metadata_patch(self) -> dict[str, Any]: ...

        def create_new_session(self) -> str: ...

        def _reset_token_usage_accounting(self) -> None: ...

        def _sync_conversation_id(self) -> None: ...

        def token_usage_snapshot(self) -> Any: ...

        def token_usage_report(self, *, recent: int | None = None) -> str: ...

        def token_cost_report(self) -> str: ...

    def close_current_session(self) -> str:
        if not self.is_bound:
            raise ValueError("no active session")
        session_id = self.session_id
        close_runtime_session(self._rt, session_id, reason="focus_user_close")
        self._session_id = None
        self._sync_conversation_id()
        self._project_context_pending = False
        self._reset_token_usage_accounting()
        return session_id

    def list_models(self) -> list[ModelSelection]:
        catalog = getattr(self._rt, "model_connection_catalog", None)
        if not callable(catalog):
            return []
        rows = list(catalog(self.agent_id) or [])
        active_connection = self._model_override_connection
        active_model = self._model_override_model
        if not active_connection:
            default_row = next(
                (row for row in rows if bool(row.get("is_default"))),
                rows[0] if rows else None,
            )
            if default_row is not None:
                active_connection = str(default_row["connection_id"])
                active_model = str(default_row["model"])
        return [
            ModelSelection(
                index=index,
                connection_id=str(row["connection_id"]),
                connection_name=str(row["connection_name"]),
                provider=str(row["provider"]),
                transport_adapter=str(row["transport_adapter"]),
                model=str(row["model"]),
                configured_connection=bool(row["configured_connection"]),
                active=str(row["connection_id"]) == active_connection
                and str(row["model"]) == active_model,
                agent_default=bool(row["is_default"]),
            )
            for index, row in enumerate(rows, start=1)
        ]

    def switch_model(self, target: str) -> ModelSelection:
        raw = str(target or "").strip()
        if not raw or raw.lower() == "default":
            self._clear_model_selection()
            self._persist_session_model_selection()
            self._rebind_model_gateway()
            return self._active_model_selection()
        selected = self._resolve_model_selection(raw)
        if not selected.configured_connection:
            self._clear_model_selection()
            self._persist_session_model_selection()
            return self._active_model_selection()
        self._model_override_connection = (
            selected.connection_id if selected.configured_connection else ""
        )
        self._model_override_provider = selected.provider
        self._model_override_model = selected.model
        self._persist_session_model_selection()
        self._rebind_model_gateway()
        return self._active_model_selection()

    def set_default_model(self, target: str) -> ModelSelection:
        selected = self._resolve_model_selection(target)
        self._rt.set_agent_default_model(
            agent_id=self.agent_id,
            connection_id=selected.connection_id,
            model=selected.model,
        )
        return self.switch_model("default")

    def add_model(self, model: str) -> ModelSelection:
        active = self._active_model_selection()
        self._rt.add_agent_model(
            agent_id=self.agent_id,
            connection_id=active.connection_id,
            model=model,
        )
        selected = self._resolve_model_selection(
            f"{active.connection_id} {model.strip()}"
        )
        return self.switch_model(str(selected.index))

    def model_setup_presets(self) -> tuple[Any, ...]:
        from openminion.modules.llm.setup_catalog import list_setup_presets

        return tuple(list_setup_presets())

    def build_model_setup(
        self,
        *,
        preset_id: str,
        model: str,
        base_url: str,
        connection_id: str,
        stored_api_key: str = "",
        allow_local_api_key: bool = False,
    ) -> Any:
        from openminion.services.bootstrap.provider_setup import (
            ProviderSetupRequest,
            build_provider_setup,
        )
        from openminion.base.config.env import resolve_environment_config

        return build_provider_setup(
            ProviderSetupRequest(
                preset_id=preset_id,
                agent_id=self.agent_id,
                model=model,
                base_url=base_url,
                stored_api_key=stored_api_key,
                allow_local_api_key=allow_local_api_key,
                config_path=str(self._rt.config_path),
                home_root=Path(self._rt.home_root),
                data_root=Path(self._rt.data_root),
                env=resolve_environment_config(
                    runtime_env=self._rt.config.runtime.env
                ).snapshot(),
                add_model=True,
                connection_id=connection_id,
            ),
            existing_config=self._rt.config,
        )

    def apply_model_setup(self, result: Any) -> ModelSelection:
        self._rt.apply_provider_setup(result, agent_id=self.agent_id)
        selected = self._resolve_model_selection(
            f"{result.preview.connection_id} {result.preview.model}"
        )
        return self.switch_model(str(selected.index))

    def restore_session_model_selection(self, record: Any) -> None:
        metadata = getattr(record, "metadata", {})
        if not isinstance(metadata, Mapping):
            return
        connection_id = str(
            metadata.get(_MODEL_CONNECTION_SESSION_KEY, "") or ""
        ).strip()
        model = str(metadata.get(_MODEL_SESSION_KEY, "") or "").strip()
        if not connection_id:
            self._clear_model_selection()
            self._rebind_model_gateway()
            return
        selected = self._resolve_model_selection(f"{connection_id} {model}".strip())
        self._model_override_connection = (
            selected.connection_id if selected.configured_connection else ""
        )
        self._model_override_provider = selected.provider
        self._model_override_model = selected.model
        self._rebind_model_gateway()

    def _clear_model_selection(self) -> None:
        self._model_override_connection = ""
        self._model_override_provider = ""
        self._model_override_model = ""

    def _model_request_overrides(self) -> dict[str, str]:
        return {
            "override_provider": self._model_override_connection
            or self._model_override_provider,
            "override_model": self._model_override_model,
        }

    def _rebind_model_gateway(self) -> None:
        overrides = RunProfileOverrides(
            provider=self._model_override_connection or self._model_override_provider,
            model=self._model_override_model,
        )
        self._gateway = self._rt.resolve_gateway(self.agent_id, overrides=overrides)

    def _resolve_model_selection(self, target: str) -> ModelSelection:
        rows = self.list_models()
        if not rows:
            raise ValueError("this agent has no configured model connections")
        raw = str(target or "").strip()
        if raw.isdigit():
            index = int(raw)
            selected = next((row for row in rows if row.index == index), None)
            if selected is not None:
                return selected
        connection_id, _, model = raw.partition(" ")
        matches = [
            row
            for row in rows
            if row.connection_id == connection_id
            and (not model or row.model == model.strip())
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            default = next((row for row in matches if row.agent_default), None)
            if default is not None:
                return default
            raise ValueError(
                f"connection {connection_id!r} has multiple models; use its row number"
            )
        valid = ", ".join(str(row.index) for row in rows)
        raise ValueError(f"unknown model choice {raw!r}; valid row numbers: {valid}")

    def _active_model_selection(self) -> ModelSelection:
        rows = self.list_models()
        selected = next((row for row in rows if row.active), None)
        if selected is None:
            raise ValueError("this agent has no active configured model")
        return selected

    def _persist_session_model_selection(self) -> None:
        if not self.is_bound or not self.session_id:
            return
        self._rt.sessions.update_session_metadata(
            session_id=self.session_id,
            patch={
                _MODEL_CONNECTION_SESSION_KEY: self._model_override_connection,
                _MODEL_SESSION_KEY: self._model_override_model,
            },
        )

    @property
    def read_only_mode(self) -> bool:
        return self.permission_mode == "readonly"

    @property
    def added_workspace_root_count(self) -> int:
        return len(self._added_workspace_roots)

    def set_read_only_mode(self, enabled: bool) -> bool:
        self.set_permission_posture(
            permission_mode="readonly" if enabled else PERMISSION_MODE_DEFAULT,
            action_policy_mode="ask",
        )
        return self.read_only_mode

    @property
    def permission_mode(self) -> str:
        explicit = str(getattr(self, "_permission_mode", "") or "").strip().lower()
        if explicit:
            return explicit
        if bool(getattr(self, "_read_only_mode", False)):
            return "readonly"
        return PERMISSION_MODE_DEFAULT

    def set_permission_mode(self, mode: str) -> str:
        normalized = self._normalize_permission_mode(mode)
        self.set_permission_posture(
            permission_mode=normalized,
            action_policy_mode=self.action_policy_mode_override or "ask",
        )
        return self.permission_mode

    def cycle_permission_mode(self) -> str:
        mode = next_permission_mode(self.permission_mode)
        action_mode = "auto" if mode == "auto" else "ask"
        self.set_permission_posture(
            permission_mode=mode,
            action_policy_mode=action_mode,
        )
        return self.permission_mode

    @property
    def action_policy_mode_override(self) -> str:
        return str(getattr(self, "_action_policy_mode_override", "") or "").strip()

    def set_session_action_policy_mode(self, mode: str) -> str:
        normalized = normalize_action_policy_mode_override(mode)
        if normalized is None:
            raise ValueError(
                "unknown action policy mode; valid modes: ask, auto, bypass"
            )
        self.set_permission_posture(
            permission_mode=self.permission_mode,
            action_policy_mode=normalized,
        )
        return normalized

    def set_permission_posture(
        self,
        *,
        permission_mode: str,
        action_policy_mode: str,
        permission_overrides: Mapping[str, str] | None = None,
    ) -> tuple[str, str]:
        overrides_supplied = permission_overrides is not None
        normalized_mode = self._normalize_permission_mode(permission_mode)
        normalized_action = normalize_action_policy_mode_override(action_policy_mode)
        if normalized_action is None:
            raise ValueError(
                "unknown action policy mode; valid modes: ask, auto, bypass"
            )
        normalized_overrides = self._normalize_permission_overrides(
            self.permission_overrides
            if permission_overrides is None
            else permission_overrides
        )
        if self.is_bound and self.session_id:
            self._rt.sessions.update_session_metadata(
                session_id=self.session_id,
                patch={
                    _PERMISSION_MODE_SESSION_KEY: normalized_mode,
                    ACTION_POLICY_SESSION_OVERRIDE_KEY: normalized_action,
                    _PERMISSION_OVERRIDES_SESSION_KEY: json.dumps(
                        normalized_overrides, sort_keys=True
                    ),
                },
            )
        self._permission_mode = (
            "" if normalized_mode == PERMISSION_MODE_DEFAULT else normalized_mode
        )
        self._read_only_mode = normalized_mode == "readonly"
        self._action_policy_mode_override = normalized_action
        self._permission_overrides = normalized_overrides
        self._permission_overrides_explicit |= overrides_supplied
        return self.permission_mode, normalized_action

    def _configured_permission_defaults(self) -> tuple[str, str, dict[str, str]]:
        configured = getattr(self._rt, "run_profile_overrides", RunProfileOverrides())
        mode = self._normalize_permission_mode(
            str(getattr(configured, "permission_mode", "") or "default")
        )
        overrides = self._normalize_permission_overrides(
            dict(getattr(configured, "permission_overrides", ()) or ())
        )
        action = mode if mode in {"auto", "bypass"} else ""
        return mode, action, overrides

    def _apply_configured_permission_defaults(self) -> None:
        mode, action, overrides = self._configured_permission_defaults()
        self._permission_mode = "" if mode == PERMISSION_MODE_DEFAULT else mode
        self._read_only_mode = mode == "readonly"
        self._action_policy_mode_override = action
        self._permission_overrides = overrides
        self._permission_overrides_explicit = bool(overrides)

    def restore_session_permission_posture(self, record: Any) -> None:
        metadata = getattr(record, "metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        default_mode, default_action, default_overrides = (
            self._configured_permission_defaults()
        )
        try:
            mode = self._normalize_permission_mode(
                str(
                    metadata.get(_PERMISSION_MODE_SESSION_KEY, default_mode)
                    or default_mode
                )
            )
            raw_action = str(
                metadata.get(ACTION_POLICY_SESSION_OVERRIDE_KEY, default_action)
                or default_action
            ).strip()
            action = normalize_action_policy_mode_override(raw_action)
            if raw_action and action is None:
                raise ValueError("invalid action policy mode")
            raw_overrides = metadata.get(
                _PERMISSION_OVERRIDES_SESSION_KEY, default_overrides
            )
            if isinstance(raw_overrides, str):
                raw_overrides = json.loads(raw_overrides)
            overrides = self._normalize_permission_overrides(raw_overrides)
        except (TypeError, ValueError):
            mode, action, overrides = default_mode, default_action, default_overrides
            self._permission_posture_diagnostic = (
                "Malformed saved permission posture ignored; configured defaults apply."
            )
        else:
            self._permission_posture_diagnostic = ""
        self._permission_mode = "" if mode == PERMISSION_MODE_DEFAULT else mode
        self._read_only_mode = mode == "readonly"
        self._action_policy_mode_override = action or ""
        self._permission_overrides = overrides
        self._permission_overrides_explicit = (
            _PERMISSION_OVERRIDES_SESSION_KEY in metadata or bool(default_overrides)
        )

    @staticmethod
    def _normalize_permission_mode(mode: str) -> str:
        normalized = str(mode or "").strip().lower() or PERMISSION_MODE_DEFAULT
        if normalized not in PERMISSION_MODE_VALUES:
            valid = ", ".join(sorted(PERMISSION_MODE_VALUES))
            raise ValueError(f"unknown permission mode {mode!r}; valid modes: {valid}")
        return normalized

    @staticmethod
    def _normalize_permission_overrides(overrides: Mapping[str, str]) -> dict[str, str]:
        if not isinstance(overrides, Mapping):
            raise TypeError("permission overrides must be a mapping")
        normalized: dict[str, str] = {}
        for tool_name, mode in overrides.items():
            tool = str(tool_name or "").strip().lower()
            value = str(mode or "").strip().lower()
            if not tool or value not in {"ask", "auto", "bypass", "readonly"}:
                raise ValueError(
                    "permission overrides require tool names and valid modes"
                )
            normalized[tool] = value
        return normalized

    @property
    def permission_overrides(self) -> dict[str, str]:
        return dict(getattr(self, "_permission_overrides", {}) or {})

    def set_permission_override(self, tool_name: str, mode: str) -> str:
        tool = str(tool_name or "").strip().lower()
        if not tool:
            raise ValueError("tool name is required")
        normalized = str(mode or "").strip().lower()
        if normalized in {"default", "reset", "clear"}:
            overrides = self.permission_overrides
            overrides.pop(tool, None)
            self.set_permission_posture(
                permission_mode=self.permission_mode,
                action_policy_mode=self.action_policy_mode_override or "ask",
                permission_overrides=overrides,
            )
            return PERMISSION_MODE_DEFAULT
        allowed = {"ask", "auto", "bypass", "readonly"}
        if normalized not in allowed:
            valid = ", ".join(sorted(allowed | {PERMISSION_MODE_DEFAULT}))
            raise ValueError(
                f"unknown per-tool permission mode {mode!r}; valid modes: {valid}"
            )
        overrides = self.permission_overrides
        overrides[tool] = normalized
        self.set_permission_posture(
            permission_mode=self.permission_mode,
            action_policy_mode=self.action_policy_mode_override or "ask",
            permission_overrides=overrides,
        )
        return normalized

    def clear_permission_override(self, tool_name: str) -> bool:
        tool = str(tool_name or "").strip().lower()
        if not tool:
            raise ValueError("tool name is required")
        overrides = self.permission_overrides
        removed = overrides.pop(tool, None) is not None
        self.set_permission_posture(
            permission_mode=self.permission_mode,
            action_policy_mode=self.action_policy_mode_override or "ask",
            permission_overrides=overrides,
        )
        return removed

    def list_permission_grants(self) -> list[Any]:
        return list(self._rt.action_policy.list_grants(active_only=True))

    def revoke_permission_grant(self, grant_id: str) -> bool:
        normalized = str(grant_id or "").strip()
        if not normalized:
            raise ValueError("grant ID is required")
        return bool(self._rt.action_policy.revoke_grant(normalized))

    @property
    def effort_level(self) -> str:
        return str(getattr(self, "_effort_level", "") or "").strip()

    def set_effort_level(self, level: str) -> str:
        normalized = str(level or "").strip().lower()
        if normalized in {"", "default", "reset", "clear"}:
            self._effort_level = ""
            return "default"
        allowed = {"low", "medium", "high", "xhigh", "max"}
        if normalized not in allowed:
            valid = ", ".join((*sorted(allowed), "default"))
            raise ValueError(f"unknown effort level {level!r}; valid levels: {valid}")
        self._effort_level = normalized
        return normalized

    @property
    def statusline_command(self) -> str:
        return str(getattr(self, "_statusline_command", "") or "").strip()

    def set_statusline_command(self, command: str) -> str:
        normalized = str(command or "").strip()
        if normalized.lower() in {"", "default", "off", "reset", "clear"}:
            self._statusline_command = ""
            return "default"
        self._statusline_command = normalized
        return normalized

    def statusline_label(self) -> str:
        command = self.statusline_command
        if not command:
            return ""
        import subprocess

        try:
            proc = subprocess.run(
                command,
                cwd=self._working_dir or None,
                shell=True,
                text=True,
                capture_output=True,
                timeout=0.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        output = (proc.stdout or proc.stderr or "").strip().splitlines()
        return output[0][:80] if output else ""

    def list_memory_records(self) -> list[dict[str, Any]]:
        provider = self._memory_query_provider()
        if provider is not None and callable(getattr(provider, "list_records", None)):
            try:
                options = ListQueryOptions(
                    scopes=self._memory_report_scopes(),
                    limit=200,
                    order_by=RecordOrder.UPDATED_AT_DESC,
                )
                return list(provider.list_records(options) or [])
            except (MemctlError, RuntimeError, ValueError, TypeError, OSError):
                return []
        return []

    def list_memory_candidates(self) -> list[dict[str, Any]]:
        provider = self._memory_query_provider()
        lister = getattr(provider, "list_candidates", None)
        if provider is not None and callable(lister):
            try:
                return list(lister(session_id=self.session_id, limit=50) or [])
            except (MemctlError, RuntimeError, ValueError, TypeError, OSError):
                return []
        service = getattr(provider, "_service", None)
        candidate_lister = getattr(service, "candidate_list", None)
        if callable(candidate_lister):
            try:
                return list(
                    candidate_lister(
                        CandidateListOptions(session_id=self.session_id, limit=50)
                    )
                    or []
                )
            except (MemctlError, RuntimeError, ValueError, TypeError, OSError):
                return []
        return []

    def memory_report(self) -> str:
        from openminion.cli.presentation.visible_parity import format_memory_report
        from openminion.modules.memory.runtime.capture_status import (
            project_capture_processing,
            summarize_capture_processing,
            summarize_recall_processing,
        )

        records = self.list_memory_records()
        candidates = self.list_memory_candidates()
        events: list[Any] = []
        if self.is_bound:
            for event_prefix in ("turn.outcome", "memory.", "knowledge_graph.query."):
                events.extend(
                    reversed(
                        self._rt.sessions.list_events(
                            session_id=self.session_id,
                            limit=1000,
                            newest_first=True,
                            event_type_prefix=event_prefix,
                        )
                    )
                )
        capture = summarize_capture_processing(project_capture_processing(events))
        provider = self._memory_query_provider()
        enabled = bool(getattr(provider, "enabled", provider is not None))
        precision_options = getattr(provider, "_precision_options", None)
        mode = str(getattr(precision_options, "mode", "legacy") or "legacy")
        recall_adapter = getattr(provider, "_recall_adapter", None)
        adapter_capabilities = getattr(recall_adapter, "capabilities", None)
        capabilities = tuple(
            name
            for name in ("keyword", "graph", "recency", "trust", "vector", "rerank")
            if bool(getattr(adapter_capabilities, name, False))
        )
        recall = summarize_recall_processing(
            events,
            enabled=enabled,
            mode=mode,
            capabilities=capabilities,
            supported=mode == "legacy" or recall_adapter is not None,
        )
        return format_memory_report(
            records,
            candidates,
            session_id=self.session_id,
            capture=capture,
            recall=recall,
        )

    def _memory_query_provider(self) -> Any:
        provider = getattr(self, "_memory_provider", None)
        if provider is not None:
            return provider
        return getattr(self._rt, "memory_queries", None)

    def _memory_report_scopes(self) -> list[str]:
        scopes: list[str] = []
        if self.is_bound and self.session_id:
            scopes.append(session_scope(self.session_id))
        agent_id = str(getattr(self, "agent_id", "") or "").strip()
        if agent_id:
            scopes.append(f"agent:{agent_id}")
        return [*scopes, "global:system"]

    def _configured_skill_ids(self) -> list[str]:
        config = getattr(self._rt, "config", None)
        agents = getattr(config, "agents", {}) if config is not None else {}
        profile = agents.get(self.agent_id) if isinstance(agents, Mapping) else None
        configured: list[str] = []
        if profile is not None:
            raw_skill = getattr(profile, "skill", None)
            if isinstance(raw_skill, str) and raw_skill.strip():
                configured.append(raw_skill.strip())
            elif isinstance(raw_skill, (list, tuple)):
                configured.extend(
                    str(item).strip() for item in raw_skill if str(item).strip()
                )
            configured.extend(
                str(item).strip()
                for item in list(getattr(profile, "skill_catalog", []) or [])
                if str(item).strip()
            )
        return list(dict.fromkeys(configured))

    def _catalog_skill_rows(self) -> list[dict[str, Any]]:
        metadata = self._session_metadata_patch()
        config = getattr(self._rt, "config_path", None) or {}
        with closing(Skill(config, home_root=Path(self._rt.home_root))) as skill:
            summaries = skill.catalog_summaries(
                agent_id=self.agent_id,
                repository_root=metadata["repository_root"] or None,
            )
        return [{**summary, "source": "catalog"} for summary in summaries]

    def list_skill_rows(self) -> list[dict[str, Any]]:
        rows = self._catalog_skill_rows()
        catalog_ids = {str(row["id"]) for row in rows}
        rows.extend(
            {"id": skill_id, "source": "config (unavailable)"}
            for skill_id in self._configured_skill_ids()
            if skill_id not in catalog_ids
        )
        return rows

    def skills_report(self, skill_id: str = "") -> str:
        requested_id = str(skill_id or "").strip()
        if requested_id:
            metadata = self._session_metadata_patch()
            try:
                with closing(
                    Skill(
                        getattr(self._rt, "config_path", None) or {},
                        home_root=Path(self._rt.home_root),
                    )
                ) as skill:
                    package = skill.get_runtime_skill(
                        requested_id,
                        agent_id=self.agent_id,
                        repository_root=metadata["repository_root"] or None,
                    )
            except SkillError as exc:
                if (
                    exc.code != "NOT_FOUND"
                    or requested_id not in self._configured_skill_ids()
                ):
                    raise
                return f"Skill: {requested_id}\n  status   unavailable\n  source   configured only\n\nThis skill is configured but is not installed in the catalog."
            lines = [
                f"Skill: {package.display_name or package.name}",
                f"  id       {package.skill_id}",
                f"  status   {package.status}",
                f"  scope    {package.scope}",
                f"  risk     {package.risk_class}",
                f"  version  {package.version_hash}",
            ]
            if package.tools:
                lines.append(f"  tools    {', '.join(package.tools)}")
            if package.tags:
                lines.append(f"  tags     {', '.join(package.tags)}")
            for key, value in package.sections.items():
                text = str(value or "").strip()
                if text:
                    lines.extend(("", f"{key.replace('_', ' ').title()}:", text))
            return "\n".join(lines)

        rows = self.list_skill_rows()
        learning_summary = skill_learning_summary(
            config_path=getattr(self._rt, "config_path", None),
            home_root=Path(self._rt.home_root),
            data_root=Path(self._rt.data_root),
            agent_id=self.agent_id,
        )
        if not rows and not learning_summary:
            return "(no skills)"
        lines = ["Skills:"]
        if not rows:
            lines.append("  (none)")
        for row in rows[:20]:
            lines.append(f"  - {row.get('id')} · {row.get('source', 'config')}")
        if len(rows) > 20:
            lines.append(f"  showing 20 of {len(rows)} skills")
        if learning_summary:
            lines.extend(("", *learning_summary))
        lines.append("Use /skills <skill_id> to view details.")
        return "\n".join(lines)

    def undo_last_turn(self) -> dict[str, Any]:
        if not self.is_bound or not self.session_id:
            return {"ok": False, "message": "(no undoable action)"}
        turns = self._undo_source_turns()
        if len(turns) <= 1:
            return {"ok": False, "message": "(no undoable action)"}
        cut = len(turns)
        while cut > 0 and self._undo_role(turns[cut - 1]) != "user":
            cut -= 1
        if cut <= 0:
            return {"ok": False, "message": "(no undoable action)"}
        kept = turns[: cut - 1]
        old_session = self.session_id
        new_session = self.create_new_session()
        self._append_undo_records(new_session, kept)
        self.bind_session(new_session)
        return {
            "ok": True,
            "message": f"rewound latest turn into {new_session} (from {old_session})",
            "session_id": new_session,
        }

    def _undo_source_turns(self) -> list[Any]:
        legacy_lister = getattr(self._rt.sessions, "list_turns", None)
        if callable(legacy_lister):
            try:
                return list(legacy_lister(self.session_id, limit=500) or [])
            except TypeError:
                return list(legacy_lister(self.session_id) or [])
        message_lister = getattr(self._rt.sessions, "list_messages", None)
        if not callable(message_lister):
            return []
        try:
            return list(message_lister(session_id=self.session_id, limit=500) or [])
        except TypeError:
            return list(message_lister(self.session_id, limit=500) or [])

    def _append_undo_records(self, session_id: str, records: list[Any]) -> None:
        message_appender = getattr(self._rt.sessions, "append_message", None)
        turn_appender = getattr(self._rt.sessions, "append_turn", None)
        for record in records:
            role = self._undo_role(record)
            text = self._undo_text(record)
            if role not in {"user", "assistant", "system", "tool"} or not text:
                continue
            if callable(message_appender):
                message_appender(
                    session_id=session_id,
                    conversation_id=self._undo_attr(record, "conversation_id"),
                    thread_id=self._undo_attr(record, "thread_id"),
                    attach_id=self._undo_attr(record, "attach_id"),
                    role=role,
                    body=text,
                    metadata=self._undo_metadata(record),
                )
            elif callable(turn_appender):
                turn_appender(session_id, role, text)

    def _undo_role(self, record: Any) -> str:
        raw = self._undo_attr(record, "role").strip().lower()
        if raw == "inbound":
            return "user"
        if raw in {"outbound", "agent"}:
            return "assistant"
        return raw

    def _undo_text(self, record: Any) -> str:
        return (
            self._undo_attr(record, "content")
            or self._undo_attr(record, "text")
            or self._undo_attr(record, "body")
        )

    def _undo_metadata(self, record: Any) -> dict[str, Any]:
        if isinstance(record, Mapping):
            metadata = record.get("metadata") or record.get("meta") or {}
        else:
            metadata = getattr(record, "metadata", {}) or getattr(record, "meta", {})
        return dict(metadata) if isinstance(metadata, Mapping) else {}

    def _undo_attr(self, record: Any, name: str) -> str:
        if isinstance(record, Mapping):
            return str(record.get(name, "") or "")
        return str(getattr(record, name, "") or "")

    def compact_history(self) -> dict[str, Any]:
        if not self.is_bound or not self.session_id:
            return {
                "compacted_count": 0,
                "summary_updated": False,
                "reason": "no_session",
            }
        from openminion.services.runtime.bootstrap import (
            build_session_context_service,
        )

        service = build_session_context_service(
            config=self._rt.config,
            sessions=self._rt.sessions,
            logger=self._rt.logger.getChild("focus.compact"),
            config_path=Path(self._rt.config_path),
            storage_path=self._rt.storage_path,
            memory_root=self._rt.memory_root,
            data_root=self._rt.data_root,
            retrieve_ctl=getattr(self._rt, "retrieve_ctl", None),
        )
        result = service.compact_session(session_id=self.session_id, force=True)
        payload: dict[str, Any] = {
            "compacted_count": int(getattr(result, "compacted_count", 0) or 0),
            "summary_updated": bool(getattr(result, "summary_updated", False)),
            "archive_relative_path": str(
                getattr(result, "archive_relative_path", "") or ""
            ),
            "reason": str(getattr(result, "reason", "") or ""),
            "budget_source": str(getattr(result, "budget_source", "") or ""),
        }
        try:
            snap = self.token_usage_snapshot()
            session_total = getattr(snap, "session_total_tokens", None)
            if session_total is not None:
                payload["session_total_tokens"] = session_total
        except Exception:
            pass
        return payload

    @property
    def provider_name(self) -> str:
        provider_name, _ = self._provider_model_identity()
        return provider_name

    @property
    def model_name(self) -> str:
        _, model_name = self._provider_model_identity()
        return model_name

    @property
    def service_vendor_name(self) -> str:
        selected = next((row for row in self.list_models() if row.active), None)
        if selected is not None:
            return selected.connection_name
        provider_name, _ = self._provider_model_identity()
        provider_identity = self._provider_identity(provider_name)
        return str(provider_identity.get("service_vendor") or provider_name).strip()

    @property
    def transport_adapter_name(self) -> str:
        selected = next((row for row in self.list_models() if row.active), None)
        if selected is not None:
            return selected.transport_adapter
        provider_name, _ = self._provider_model_identity()
        provider_identity = self._provider_identity(provider_name)
        return str(provider_identity.get("transport_adapter") or "").strip()

    def _provider_identity(self, provider_name: str) -> Mapping[str, Any]:
        provider_cfg = self._provider_config(provider_name)
        identity = getattr(provider_cfg, "provider_identity", None)
        if isinstance(identity, Mapping) and identity:
            return identity
        return resolve_provider_identity_translation(
            provider_name,
            model=str(getattr(provider_cfg, "model", "") or "").strip(),
            base_url=str(getattr(provider_cfg, "base_url", "") or "").strip(),
        )

    def _provider_config(self, provider_name: str) -> Any:
        providers_cfg = getattr(getattr(self._rt, "config", None), "providers", None)
        provider_key = str(provider_name or "").strip().lower()
        provider_key = _PROVIDER_CONFIG_ALIASES.get(provider_key, provider_key)
        return (
            getattr(providers_cfg, provider_key, None)
            if providers_cfg is not None and provider_key
            else None
        )

    def _provider_model_identity(self) -> tuple[str, str]:
        selected = next((row for row in self.list_models() if row.active), None)
        if selected is not None:
            return selected.provider, selected.model
        try:
            profile = self._rt.resolve_agent_profile(self.agent_id)
        except (AttributeError, TypeError, ValueError):
            config = getattr(self._rt, "config", None)
            agents = getattr(config, "agents", None)
            profile = agents.get(self.agent_id) if isinstance(agents, Mapping) else None
        provider_name = str(getattr(profile, "provider", "") or "").strip()
        model_name = str(getattr(profile, "model", "") or "").strip()
        profile_provider_overrides = getattr(profile, "provider_config_overrides", None)
        if not model_name and isinstance(profile_provider_overrides, Mapping):
            model_name = str(profile_provider_overrides.get("model", "") or "").strip()
        if not provider_name and profile is None:
            if self._model_override_provider or self._model_override_model:
                return (
                    self._model_override_provider,
                    self._model_override_model,
                )
            return "", ""
        if self._model_override_provider:
            if self._model_override_provider != provider_name:
                model_name = ""
            provider_name = self._model_override_provider
        if self._model_override_model:
            model_name = self._model_override_model

        provider_cfg = self._provider_config(provider_name)
        if not model_name:
            model_name = str(getattr(provider_cfg, "model", "") or "").strip()
        return provider_name, model_name
