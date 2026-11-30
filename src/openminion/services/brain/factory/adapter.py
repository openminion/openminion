from pathlib import Path
from typing import Any
from collections.abc import Callable, Mapping

from openminion.base.config import ActionPolicyConfig
from openminion.base.config.env import EnvironmentConfig
from openminion.modules.brain.adapters.factory import (
    create_a2a_adapter,
    create_compress_adapter,
    create_context_adapter,
    create_memory_adapter,
    create_policy_adapter,
    create_safety_adapter,
    create_session_adapter,
    create_skill_adapter,
    create_tool_adapter,
)
from openminion.services.agent.context.history import _resolve_system_prompt


def create_session_api(
    *,
    mode: str,
    db_path: str,
    telemetryctl: Any | None = None,
    artifact_config: Any | None = None,
) -> Any:
    return create_session_adapter(
        mode=mode,
        db_path=db_path,
        telemetryctl=telemetryctl,
        artifact_config=artifact_config,
    )


def create_tool_api(
    *,
    mode: str,
    workspace_root: str,
    runtime_config: Any,
    runtime_registry: Any | None = None,
    agent_name: str | None = None,
    skill_api: Any | None = None,
    secret_service: Any | None = None,
    tool_resources: Mapping[str, Any] | None = None,
    memory_service: Any | None = None,
    knowledge_graph_service: Any | None = None,
    ops_service: Any | None = None,
    policy_ctl: Any | None = None,
    a2a_delegate_api: Any | None = None,
    agent_query: Any | None = None,
    agent_profile: Any | None = None,
    tool_policy: Mapping[str, Any] | None = None,
    task_manager: Any | None = None,
    scheduler_readiness: Callable[[], dict[str, Any]] | None = None,
    telemetryctl: Any | None = None,
    artifactctl: Any | None = None,
    retrieve_ctl: Any | None = None,
    sandbox_runner: Any | None = None,
    security_lab_runner: Any | None = None,
    identity_security_lab_facts: Callable[[], dict[str, Any]] | None = None,
) -> Any:
    if tool_policy is None:
        profile_policy = getattr(agent_profile, "tool_policy", None)
        tool_policy = profile_policy if isinstance(profile_policy, Mapping) else None
    return create_tool_adapter(
        mode=mode,
        workspace=workspace_root,
        runtime_config=runtime_config,
        runtime_registry=runtime_registry,
        policy=tool_policy,
        reactions_enabled=getattr(runtime_config, "reactions_enabled", True),
        agent_id=str(agent_name or "").strip() or None,
        skill_api=skill_api,
        secret_service=secret_service,
        tool_resources=tool_resources,
        memory_service=memory_service,
        knowledge_graph_service=knowledge_graph_service,
        ops_service=ops_service,
        policy_ctl=policy_ctl,
        a2a_delegate_api=a2a_delegate_api,
        agent_query=agent_query,
        agent_profile=agent_profile,
        task_manager=task_manager,
        scheduler_readiness=scheduler_readiness,
        telemetryctl=telemetryctl,
        artifactctl=artifactctl,
        retrieve_ctl=retrieve_ctl,
        sandbox_runner=sandbox_runner,
        security_lab_runner=security_lab_runner,
        identity_security_lab_facts=identity_security_lab_facts,
    )


def create_a2a_api(
    *,
    mode: str,
    home_root: Path,
    agent_name: str,
    config: Any | None,
    env: EnvironmentConfig | None = None,
    runtime_resolver: Any = None,
) -> Any:
    return create_a2a_adapter(
        mode=mode,
        home_root=home_root,
        agent_id=agent_name.strip() or None,
        config=config,
        env=env,
        runtime_resolver=runtime_resolver,
    )


def create_context_api(
    *,
    mode: str,
    session_store: Any,
    system_prompt: str,
    identity_budget_config: Any | None = None,
    identity_db_path: str | Path | None = None,
    runtime_token_budget: int | None = None,
    vector_adapter: Any | None = None,
    telemetryctl: Any | None = None,
    skill_config: Any | None = None,
    skill_home_root: Any | None = None,
    artifactctl: Any | None = None,
    owns_artifactctl: bool = False,
    retrieve_api: Any | None = None,
) -> Any:
    plugin_registry = None
    if retrieve_api is not None:
        from openminion.modules.context.contracts import PluginRegistry
        from openminion.services.context.adapter import CompactedEpisodeRetriever

        plugin_registry = PluginRegistry()
        plugin_registry.register_retriever(CompactedEpisodeRetriever(retrieve_api))

    return create_context_adapter(
        mode=mode,
        session_store=session_store,
        identity_system_prompt=_resolve_system_prompt(system_prompt),
        identity_budget_config=identity_budget_config,
        identity_db_path=identity_db_path,
        runtime_token_budget=runtime_token_budget,
        vectorctl=vector_adapter,
        vector_adapter=vector_adapter,
        telemetryctl=telemetryctl,
        skill_config=skill_config,
        skill_home_root=skill_home_root,
        artifactctl=artifactctl,
        owns_artifactctl=owns_artifactctl,
        plugin_registry=plugin_registry,
    )


def create_memory_api(
    *,
    mode: str,
    db_dir: Path,
    config: Any | None,
    vector_adapter: Any | None,
    telemetryctl: Any | None = None,
    agent_id: str | None = None,
) -> Any:
    return create_memory_adapter(
        mode=mode,
        db_path=None if config is not None else db_dir,
        vector_adapter=vector_adapter,
        config=config,
        telemetryctl=telemetryctl,
        agent_id=agent_id,
    )


def create_policy_api(
    *,
    mode: str,
    db_dir: Path,
    policy_service: Any | None = None,
    action_policy_config: ActionPolicyConfig | None = None,
    tool_registry: Any | None = None,
    tool_resources: Mapping[str, Any] | None = None,
) -> Any:
    if policy_service is not None and mode != "local":
        from openminion.modules.brain.adapters.policy import PolicyCtlBrainAdapter

        return PolicyCtlBrainAdapter(
            policy_service,
            action_policy_config=action_policy_config,
            tool_registry=tool_registry,
            tool_resources=tool_resources,
        )
    return create_policy_adapter(mode=mode, db_path=db_dir)


def create_safety_api(*, mode: str, audit_log: Any | None = None) -> Any:
    return create_safety_adapter(mode=mode, audit_log=audit_log)


def create_safety_api_for_service(service: Any) -> Any:
    return create_safety_api(
        mode=service.mode, audit_log=getattr(service, "_audit_log", None)
    )


def create_compress_api(
    *,
    mode: str,
    db_dir: Path,
    telemetryctl: Any | None = None,
) -> Any:
    return create_compress_adapter(mode=mode, db_path=db_dir, telemetryctl=telemetryctl)


def create_skill_api(
    *,
    mode: str,
    db_dir: Path,
    home_root: Path,
    config: Any | None,
    telemetryctl: Any | None = None,
) -> Any:
    return create_skill_adapter(
        mode=mode,
        db_path=db_dir,
        home_root=home_root,
        config=config,
        telemetryctl=telemetryctl,
    )
