from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from openminion.base.config import OpenMinionConfig
from openminion.modules.brain.config import (
    from_base_config as derive_brain_runtime_config,
)
from openminion.modules.brain.paths import (
    resolve_brain_runtime_db_path,
    resolve_brain_sessions_db_path,
)
from openminion.modules.memory.runtime.assembly import RuntimeMemoryAssembly
from openminion.modules.task.constants import DEFAULT_INTEGRATED_SQLITE_SUBPATH
from openminion.services.runtime.bootstrap import (
    build_agent_runtime_service,
    build_brain_runner_bundle,
)
from tests._csc_fixtures import _csc_install_default_agent


def test_brain_path_helpers_keep_session_and_runtime_dbs_separate(
    tmp_path: Path,
) -> None:
    storage_path = tmp_path / "state" / "runtime.db"
    resolved_session_db_path = tmp_path / "state" / "brain" / "sessions.db"

    assert resolve_brain_sessions_db_path(storage_path=storage_path) == (
        tmp_path / "state" / "brain" / "sessions.db"
    )
    assert resolve_brain_runtime_db_path(storage_path=storage_path) == (
        tmp_path / "state" / "brain" / "brain.db"
    )
    assert resolve_brain_runtime_db_path(storage_path=resolved_session_db_path) == (
        tmp_path / "state" / "brain" / "brain.db"
    )


def test_disabled_memory_does_not_install_terminal_capture_writer(
    tmp_path: Path,
) -> None:
    config = OpenMinionConfig()
    sessions = SimpleNamespace()
    disabled = RuntimeMemoryAssembly(gateway=object())
    active = RuntimeMemoryAssembly(gateway=object(), memctl=object())

    with mock.patch(
        "openminion.services.brain.service.BrainBridgeService",
        return_value=object(),
    ) as bridge:
        common = {
            "config": config,
            "plugins": object(),
            "provider": object(),
            "logger": logging.getLogger("test.bootstrap.capture_writer"),
            "tools": object(),
            "security_policy": None,
            "self_improvement": object(),
            "storage_path": tmp_path / "runtime.db",
            "home_root": tmp_path,
            "data_root": tmp_path,
            "config_path": tmp_path / "config.yaml",
            "sessions": sessions,
        }
        build_agent_runtime_service(
            **common,
            runtime_memory_assembly=disabled,
        )
        assert bridge.call_args.kwargs["terminal_capture_writer"] is None

        build_agent_runtime_service(
            **common,
            runtime_memory_assembly=active,
        )
        assert bridge.call_args.kwargs["terminal_capture_writer"] is not None


@pytest.mark.parametrize("mode", ["auto", "local"])
@pytest.mark.parametrize(
    ("brain_tool_policy", "expected_tool_policy"),
    [({"scope": "POWER_USER"}, {"scope": "POWER_USER"}), ("review-only", None)],
)
def test_build_brain_runner_bundle_uses_brain_runtime_db_and_artifact_ownership(
    tmp_path: Path,
    mode: str,
    brain_tool_policy: str | dict[str, str],
    expected_tool_policy: dict[str, str] | None,
) -> None:
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    config.module_configs["brain"] = {"tool_policy": brain_tool_policy}
    brain_config = derive_brain_runtime_config(
        base_config=config,
        home_root=tmp_path,
        data_root=tmp_path,
    ).brain
    session_db_path = tmp_path / "state" / "brain" / "sessions.db"
    expected_runtime_db_path = tmp_path / "state" / "brain" / "brain.db"
    identity_db_path = tmp_path / "identity" / "identity.db"
    artifact_config = object()
    turn_input_queue = object()
    sandbox_runner = object()
    security_lab_runner = object()
    shared_retrieve_ctl = object()

    service = SimpleNamespace(
        _config=config,
        mode=mode,
        db_path=str(session_db_path),
        _telemetryctl=None,
        _runtime_handle=SimpleNamespace(turn_input_queue=turn_input_queue),
        _logger=logging.getLogger("test.bootstrap.brain_runtime_db"),
        _retrieve_service=shared_retrieve_ctl,
        _action_policy_service=None,
        _self_improvement=None,
        _tools=None,
        _provider=None,
        _env=None,
        _vector_sync=None,
        _terminal_capture_writer=None,
        _audit_log=None,
        _sandbox_runner=sandbox_runner,
        _security_lab_runner=security_lab_runner,
        _identity_security_lab_facts=lambda: {},
        _resolve_identity_db_path=lambda: str(identity_db_path),
        _runtime_memory_assembly=SimpleNamespace(
            memctl=SimpleNamespace(),
            vector_adapter=SimpleNamespace(),
        ),
        _context=SimpleNamespace(
            home_paths=SimpleNamespace(home_root=tmp_path, data_root=tmp_path),
            workspace_root=str(tmp_path),
        ),
        _get_manager_config=lambda name: (
            artifact_config if name == "artifact" else None
        ),
        _validate_adapter_contracts=lambda **_kwargs: None,
        _resolve_override_value=lambda _key: "",
        _resolve_brain_config=lambda: brain_config,
        _validate_runner_contract=lambda _runner: None,
        _resolve_llm_wrapper=lambda _llm_api: None,
    )

    shared_task_manager = object()
    fake_runner = SimpleNamespace(task_manager=shared_task_manager)
    shared_artifactctl = SimpleNamespace()
    captured: dict[str, object] = {}

    def _capture_goal_store(path: str, *args, **kwargs):
        del args, kwargs
        captured["goal_db_path"] = Path(path)
        return SimpleNamespace()

    def _capture_mission_store(path: str, *args, **kwargs):
        del args, kwargs
        captured["mission_db_path"] = Path(path)
        return SimpleNamespace()

    def _capture_goal_runtime(
        *, goal_store, mission_store, checkpoint_manager, owns_stores
    ):
        captured["goal_store"] = goal_store
        captured["mission_store"] = mission_store
        captured["checkpoint_manager"] = checkpoint_manager
        captured["owns_stores"] = owns_stores
        return SimpleNamespace(goal_store=goal_store, mission_store=mission_store)

    with ExitStack() as stack:
        artifact_factory = stack.enter_context(
            mock.patch(
                "openminion.services.runtime.bootstrap.create_default_artifactctl",
                return_value=shared_artifactctl,
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_llm_adapter",
                return_value=SimpleNamespace(),
            )
        )
        session_factory = stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_session_api",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_a2a_api",
                return_value=SimpleNamespace(),
            )
        )
        context_factory = stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_context_api",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_memory_api",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_policy_api",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_safety_api",
                return_value=SimpleNamespace(),
            )
        )
        retrieve_api = SimpleNamespace()
        retrieve_factory = stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.init_retrieve_adapter",
                return_value=retrieve_api,
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_skill_api",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.init_rlm_adapter",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_compress_api",
                return_value=SimpleNamespace(),
            )
        )
        tool_api_factory = stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.create_tool_api",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.factory.vector.init_vector_adapter",
                return_value=(SimpleNamespace(), None),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.metadata.resolve_llm_profiles",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.metadata.resolve_agent_budgets",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.services.brain.metadata.resolve_runner_options",
                return_value=SimpleNamespace(),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.modules.brain.schemas.AgentProfile",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.modules.session.storage.repository.create_sqlite_cron_repository",
                return_value=SimpleNamespace(),
            )
        )
        task_manager_factory = stack.enter_context(
            mock.patch(
                "openminion.modules.task.TaskManager.from_cron_repository",
                return_value=shared_task_manager,
            )
        )
        runner_factory = stack.enter_context(
            mock.patch(
                "openminion.services.brain.service.BrainRunner",
                return_value=fake_runner,
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.modules.brain.storage.goals.SQLiteGoalStore",
                side_effect=_capture_goal_store,
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.modules.brain.storage.missions.SQLiteMissionStateStore",
                side_effect=_capture_mission_store,
            )
        )
        stack.enter_context(
            mock.patch(
                "openminion.modules.brain.runtime.goal.long_running.LongRunningGoalRuntime",
                side_effect=_capture_goal_runtime,
            )
        )
        runner = build_brain_runner_bundle(service)

    assert runner is fake_runner
    assert captured["goal_db_path"] == expected_runtime_db_path
    assert captured["mission_db_path"] == expected_runtime_db_path
    assert captured["owns_stores"] is True
    assert captured["goal_db_path"] != session_db_path
    assert (
        task_manager_factory.call_args.kwargs["db_path"]
        == (tmp_path / DEFAULT_INTEGRATED_SQLITE_SUBPATH).resolve()
    )
    assert task_manager_factory.call_args.kwargs["db_path"] != session_db_path
    assert tool_api_factory.call_args.kwargs["task_manager"] is shared_task_manager
    assert tool_api_factory.call_args.kwargs["tool_policy"] == expected_tool_policy
    assert runner_factory.call_args.kwargs["task_manager"] is shared_task_manager
    assert runner_factory.call_args.kwargs["turn_input_queue"] is turn_input_queue
    expected_artifactctl = shared_artifactctl if mode == "auto" else None
    assert artifact_factory.call_args_list == (
        [mock.call(artifact_config)] if mode == "auto" else []
    )
    assert session_factory.call_args.kwargs["artifact_config"] is artifact_config
    assert context_factory.call_args.kwargs["artifactctl"] is expected_artifactctl
    assert context_factory.call_args.kwargs["owns_artifactctl"] is (mode == "auto")
    assert context_factory.call_args.kwargs["identity_db_path"] == str(identity_db_path)
    assert retrieve_factory.call_count == 1
    assert retrieve_factory.call_args.kwargs["retrieve_service"] is shared_retrieve_ctl
    assert context_factory.call_args.kwargs["retrieve_api"] is retrieve_api
    assert tool_api_factory.call_args.kwargs["artifactctl"] is expected_artifactctl
    assert tool_api_factory.call_args.kwargs["retrieve_ctl"] is shared_retrieve_ctl
    assert tool_api_factory.call_args.kwargs["sandbox_runner"] is sandbox_runner
    assert (
        tool_api_factory.call_args.kwargs["security_lab_runner"] is security_lab_runner
    )
