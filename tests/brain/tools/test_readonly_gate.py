from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch
from typing import Any

import pytest

from tests.tools.github import test_project_open_pr as opening
from openminion.modules.brain.execution.validation import normalize_execution_result
from openminion.modules.brain.loop.tools.parallel import _execute_prepared_sub_batch
from openminion.modules.brain.tools.executor.tool import (
    execute_prepared_tool_dispatch,
    prepare_tool_dispatch,
)
from openminion.modules.task.runtime.lifecycle_models import (
    StaleProjectCycleClaim,
    current_project_cycle_claim,
    project_cycle_scope,
)
from openminion.tools.github.providers import provider_registry, register_provider
from openminion.modules.brain.constants import (
    BRAIN_ACTION_STATUS_BLOCKED,
    BRAIN_ACTION_STATUS_FAILED,
    BRAIN_ACTION_STATUS_SUCCESS,
    BRAIN_COMMAND_KIND_AGENT,
    BRAIN_COMMAND_KIND_TOOL,
    BRAIN_INTERNAL_MODE_ACT_ORCHESTRATE,
)
from openminion.modules.brain.schemas import (
    ActionResult,
    AgentCommand,
    ArtifactRef,
    BudgetCounters,
    RequestReadiness,
    ToolCommand,
    WorkingState,
)
from openminion.modules.brain.tools.action_dispatch import (
    execute_action_dispatch,
)
from openminion.modules.brain.tools.executor.dispatch import (
    _command_lineage_payload,
    _inject_runtime_tool_metadata,
)
from openminion.modules.brain.tools.lifecycle import (
    LIFECYCLE_EVENT_ON_SUBAGENT_STOP,
    get_default_lifecycle_registry,
    reset_default_lifecycle_registry,
)


def _make_state(*, permission_mode: str = "default") -> WorkingState:
    state = WorkingState(
        session_id="s-readonly-gate",
        agent_id="agent",
        budgets_remaining=BudgetCounters(
            ticks=10, tool_calls=5, a2a_calls=5, tokens=1000, time_ms=10000
        ),
    )
    state.permission_mode = permission_mode
    return state


def _make_command(
    *, tool_name: str, command_id: str = "cmd-1", args: dict[str, Any] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        kind=BRAIN_COMMAND_KIND_TOOL,
        command_id=command_id,
        idempotency_key=f"idem-{command_id}",
        tool_name=tool_name,
        title=f"tool:{tool_name}",
        args=args or {},
    )


def _make_runner() -> SimpleNamespace:
    return SimpleNamespace(
        safety_api=None,
        options=SimpleNamespace(idempotency_enabled=False),
        tool_api=None,
        a2a_api=None,
        _emit_brain_operation=lambda **kwargs: True,
        _emit_tool_progress_event=None,
        _remember_idempotency=lambda **kwargs: None,
        _validate_tool_args=lambda **kwargs: None,
        _budget_blocked_result=lambda **kwargs: None,
        _normalize_execution_result=lambda **kwargs: (None, None),
    )


def dispatch_project_pr(adapter, *, task_id, session_id, agent_id):
    state = _make_state(permission_mode="bypass")
    state.runtime_session_id = session_id
    state.agent_id = agent_id
    state.resume_task_id_hint = task_id
    command = ToolCommand(
        title="Publish",
        tool_name="github.open_pr",
        args=opening._ARGS,
        idempotency_key="open-pr-1",
    )
    runner = _make_runner()
    runner.tool_api = adapter
    runner._normalize_execution_result = normalize_execution_result
    result, _ = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=SimpleNamespace(emit=lambda *a, **k: None),
        sanitize_tool_command_args=lambda runner, command: (command.args, []),
        execute_action_fn=None,
    )
    return result


@pytest.mark.parametrize(
    "fault", ["released", "session", "agent", "missing_task", "stale_save"]
)
def test_project_publication_requires_invoking_cycle(tmp_path, monkeypatch, fault):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    provider = opening._ProjectGithubProvider()
    register_provider(provider)
    try:
        with closing(opening._project_manager(tmp_path)) as manager:
            opening._issue_grant(manager)
            adapter = opening._adapter(tmp_path, manager)
            repository = manager.lifecycle_repository
            claim = repository.acquire_project_cycle_claim(
                task_id="task-1",
                owner_id="private-owner",
                expected_checkpoint_id="checkpoint-1",
            )
            if fault == "released":
                repository.release_project_cycle_claim(claim)
            with project_cycle_scope(None if fault == "released" else claim):
                if fault == "stale_save":
                    with patch(
                        "openminion.modules.brain.adapters.tool.runtime.execute_github_open_pr_project_effect",
                        side_effect=StaleProjectCycleClaim(claim.owner_id),
                    ):
                        result = dispatch_project_pr(
                            adapter,
                            task_id="task-1",
                            session_id="session-1",
                            agent_id="agent-1",
                        )
                else:
                    result = dispatch_project_pr(
                        adapter,
                        task_id=None if fault == "missing_task" else "task-1",
                        session_id="foreign" if fault == "session" else "session-1",
                        agent_id="foreign" if fault == "agent" else "agent-1",
                    )
            assert provider.mutation_calls == 0
            assert result.error.code == "POLICY_DENIED"
            assert claim.owner_id not in str(result)
            if fault == "released":
                direct = adapter.execute(
                    command=opening._command(),
                    session_id="session-1",
                    trace_id="direct",
                )
                assert direct["status"] == "success"
                assert provider.mutation_calls == 1
    finally:
        provider_registry().reset()


def test_parallel_prepared_project_dispatch_keeps_restriction_after_release(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    with closing(opening._project_manager(tmp_path)) as manager:
        opening._issue_grant(manager)
        claim = manager.lifecycle_repository.acquire_project_cycle_claim(
            task_id="task-1",
            owner_id="private-owner",
            expected_checkpoint_id="checkpoint-1",
        )
        state = _make_state(permission_mode="bypass")
        state.agent_id = "agent-1"
        state.runtime_session_id = "session-1"
        state.resume_task_id_hint = "task-1"
        runner = _make_runner()
        runner.tool_api = opening._adapter(tmp_path, manager)
        commands = [
            ToolCommand(
                title="Publish", tool_name=" github.open_pr ", args=opening._ARGS
            )
            for _ in range(2)
        ]
        with project_cycle_scope(claim):
            prepared = {
                i: prepare_tool_dispatch(
                    runner,
                    state=state,
                    command=command,
                    original_command=command,
                    logger=SimpleNamespace(emit=lambda *a, **k: None),
                )
                for i, command in enumerate(commands)
            }
        manager.lifecycle_repository.release_project_cycle_claim(claim)
        assert claim.owner_id not in str(prepared)

        def execute(prepared_dispatch):
            result = execute_prepared_tool_dispatch(runner, prepared_dispatch)
            return current_project_cycle_claim(), result.raw_output

        loop = SimpleNamespace(
            execute_prepared_tool_dispatch=execute,
            finalize_tool_result=lambda prepared_dispatch, raw_result: raw_result,
        )
        with patch(
            "openminion.modules.brain.adapters.tool.runtime.execute_github_open_pr_project_effect"
        ) as write:
            for binding in (None, claim):
                with project_cycle_scope(binding):
                    results = _execute_prepared_sub_batch(
                        loop_ctx=loop,
                        tool_calls=commands,
                        prepared_by_index=prepared,
                        sub_batch=[0, 1],
                    )
                for _, (seen, result) in results.values():
                    assert seen is binding
                    assert result["error"]["code"] == "POLICY_DENIED"
            write.assert_not_called()


@pytest.mark.parametrize("base_mode", ["ask", "readonly"])
@pytest.mark.parametrize("project_task_id", [None, "project-task-1"])
def test_tool_lineage_carries_runtime_session_into_tool_metadata(
    project_task_id,
    base_mode,
) -> None:
    state = _make_state()
    state.runtime_session_id = "focus-session"
    state.runtime_conversation_id = "focus-conversation"
    state.task_backed_task_id = "internal-task-1"
    state.resume_task_id_hint = project_task_id
    state.permission_mode = base_mode
    state.permission_overrides = {"file.write": "bypass"}
    command = _make_command(tool_name="task.schedule")
    payload: dict[str, Any] = {
        "meta": {
            "orchestration": {
                "project_task_id": "stale-model-input",
                "project_cycle_required": False,
            },
            "permission_overrides": {"exec.run": "bypass"},
            "base_permission_mode": "bypass",
        }
    }

    lineage = _command_lineage_payload(state=state, command=command)
    _inject_runtime_tool_metadata(payload, state=state, lineage=lineage)

    assert payload["meta"]["orchestration"]["runtime_session_id"] == "focus-session"
    assert payload["meta"]["orchestration"]["conversation_id"] == "focus-conversation"
    assert payload["meta"]["orchestration"]["brain_session_id"] == "s-readonly-gate"
    assert payload["meta"]["orchestration"]["task_backed_task_id"] == "internal-task-1"
    assert payload["meta"]["orchestration"].get("project_task_id") == project_task_id
    assert payload["meta"]["orchestration"].get("project_cycle_required") is (
        True if project_task_id else None
    )
    assert payload["meta"]["permission_overrides"] == {"file.write": "bypass"}
    assert payload["meta"]["base_permission_mode"] == base_mode


# ── readonly mode blocks write-capable tools ───────────────────────


@pytest.mark.parametrize(
    "tool_name",
    [
        "file.write",
        "file.edit",
        "code.patch",
        "exec.run",
        "git.commit",
        "memory.write",
        "task.schedule",
        "skill.ingest",
        "tool.author",
        "blockchain.send_transaction",
    ],
)
def test_readonly_blocks_write_tools(tool_name: str) -> None:
    state = _make_state(permission_mode="readonly")
    command = _make_command(tool_name=tool_name)
    runner = _make_runner()
    logger = SimpleNamespace(emit=lambda *a, **k: None)
    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )
    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_BLOCKED
    assert result.error.code == "PERMISSION_DENIED_READONLY"
    assert result.error.details["reason_code"] == "readonly_blocks_write"
    assert result.error.details["tool_name"] == tool_name
    assert result.error.details["permission_mode"] == "readonly"
    assert "shift+tab" in result.error.message or "/permissions" in result.error.message


def test_readonly_blocks_blockchain_send_before_handler_or_broadcast() -> None:
    state = _make_state(permission_mode="readonly")
    command = _make_command(tool_name="blockchain.send_transaction")
    calls: list[object] = []
    runner = _make_runner()
    runner.tool_api = SimpleNamespace(
        execute=lambda *args, **kwargs: calls.append(args)
    )
    logger = SimpleNamespace(emit=lambda *args, **kwargs: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_BLOCKED
    assert result.error.code == "PERMISSION_DENIED_READONLY"
    assert calls == []


# ── other modes do NOT short-circuit the dispatch at the gate ────


@pytest.mark.parametrize("mode", ["default", "bypass"])
def test_non_readonly_modes_skip_the_gate(mode: str) -> None:
    state = _make_state(permission_mode=mode)
    command = _make_command(tool_name="file.write")
    runner = _make_runner()
    # Stub tool_api so the gate is the only short-circuit point.
    runner.tool_api = SimpleNamespace(
        execute=lambda command, session_id, trace_id: {
            "status": "success",
            "summary": "ok",
            "artifact_refs": [],
            "memory_refs": [],
        }
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)
    with pytest.raises(AttributeError, match="model_dump"):
        execute_action_dispatch(
            runner,
            state=state,
            command=command,
            logger=logger,
            sanitize_tool_command_args=lambda runner, command: ({}, []),
            execute_action_fn=None,
        )


def test_readonly_mode_with_read_tool_skips_the_gate() -> None:
    state = _make_state(permission_mode="readonly")
    command = _make_command(tool_name="file.read")  # read-only — gate skips
    runner = _make_runner()
    runner.tool_api = SimpleNamespace(
        execute=lambda command, session_id, trace_id: {
            "status": "success",
            "summary": "ok",
            "artifact_refs": [],
            "memory_refs": [],
        }
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)
    with pytest.raises(AttributeError, match="model_dump"):
        execute_action_dispatch(
            runner,
            state=state,
            command=command,
            logger=logger,
            sanitize_tool_command_args=lambda runner, command: ({}, []),
            execute_action_fn=None,
        )


def test_non_execution_outcome_blocks_write_even_with_bypass() -> None:
    state = _make_state(permission_mode="bypass")
    state.request_readiness = RequestReadiness(
        posture="direct",
        requested_outcome="answer_only",
        state="ready",
    )
    command = _make_command(tool_name="file.write")
    runner = _make_runner()
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_BLOCKED
    assert result.error.code == "REQUEST_OUTCOME_EFFECT_BLOCKED"
    assert result.error.details["requested_outcome"] == "answer_only"


def test_readonly_ceiling_blocks_plan_control_even_for_plan_only_request() -> None:
    state = _make_state(permission_mode="readonly")
    state.request_readiness = RequestReadiness(
        posture="brief_plan",
        requested_outcome="plan_only",
        state="ready",
    )
    command = _make_command(tool_name="plan.set")
    runner = _make_runner()
    runner.tool_api = SimpleNamespace(
        execute=lambda command, session_id, trace_id: {
            "status": "success",
            "summary": "ok",
            "artifact_refs": [],
            "memory_refs": [],
        }
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )
    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_BLOCKED


@pytest.mark.parametrize(
    ("mode", "args"),
    [
        ("sync", {"agent_id": "researcher", "instruction": "map the codebase"}),
        ("async", {"agent_id": "researcher", "instruction": "map the codebase"}),
        ("status", {"task_id": "task-1"}),
        ("resume", {"task_id": "task-1"}),
        ("cancel", {"task_id": "task-1"}),
        (
            "accept",
            {"child_artifact": {"artifact_id": "a1"}, "workspace_root": "/repo"},
        ),
        ("reject", {"child_artifact": {"artifact_id": "a1"}}),
    ],
)
def test_task_delegate_tool_dispatches_through_canonical_tool_path(
    mode: str, args: dict[str, object]
) -> None:
    state = _make_state(permission_mode="default")
    delegate_args = {"mode": mode, **args}
    command = ToolCommand(
        kind=BRAIN_COMMAND_KIND_TOOL,
        command_id="delegate-1",
        title="Tool call: task.delegate",
        tool_name="task.delegate",
        args=delegate_args,
        idempotency_key="idem-delegate-1",
    )
    calls: dict[str, object] = {}

    def _execute(**kwargs):
        calls.update(kwargs)
        return {"status": BRAIN_ACTION_STATUS_SUCCESS, "summary": "delegated ok"}

    runner = _make_runner()
    runner.tool_api = SimpleNamespace(execute=_execute)
    runner._normalize_execution_result = lambda **kwargs: (
        ActionResult(
            command_id=kwargs["command_id"],
            status=BRAIN_ACTION_STATUS_SUCCESS,
            summary=kwargs["raw"]["summary"],
        ),
        None,
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_SUCCESS
    assert calls["session_id"] == state.session_id
    payload = calls["command"]
    assert payload["kind"] == "tool"
    assert payload["tool_name"] == "task.delegate"
    assert payload["args"] == delegate_args


def test_per_tool_readonly_override_blocks_write_when_global_default() -> None:
    state = _make_state(permission_mode="default")
    state.permission_overrides = {"file.write": "readonly"}
    command = _make_command(tool_name="file.write")
    runner = _make_runner()
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_BLOCKED
    assert result.error.code == "PERMISSION_DENIED_READONLY"
    assert result.error.details["tool_name"] == "file.write"


def test_global_readonly_ceiling_blocks_per_tool_bypass_override() -> None:
    state = _make_state(permission_mode="readonly")
    state.permission_overrides = {"file.write": "bypass"}
    command = ToolCommand(
        kind=BRAIN_COMMAND_KIND_TOOL,
        command_id="write-1",
        title="Tool call: file.write",
        tool_name="file.write",
        args={"path": "x.txt", "content": "ok"},
        idempotency_key="idem-write-1",
    )
    calls: dict[str, object] = {}

    def _execute(**kwargs):
        calls.update(kwargs)
        return {"status": BRAIN_ACTION_STATUS_SUCCESS, "summary": "wrote"}

    runner = _make_runner()
    runner.tool_api = SimpleNamespace(execute=_execute)
    runner._normalize_execution_result = lambda **kwargs: (
        ActionResult(
            command_id=kwargs["command_id"],
            status=BRAIN_ACTION_STATUS_SUCCESS,
            summary=kwargs["raw"]["summary"],
        ),
        None,
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_BLOCKED
    assert result.error.code == "PERMISSION_DENIED_READONLY"
    assert calls == {}


def test_tool_progress_observer_failure_is_logged_and_counted() -> None:
    state = _make_state(permission_mode="default")
    state.trace_id = "trace-observer"
    command = ToolCommand(
        kind=BRAIN_COMMAND_KIND_TOOL,
        command_id="tool-observer-1",
        title="Tool call: file.read",
        tool_name="file.read",
        args={"path": "README.md"},
        idempotency_key="idem-tool-observer-1",
    )
    operations: list[dict[str, Any]] = []

    def _emit_progress(**kwargs):
        del kwargs
        raise RuntimeError("synthetic progress sink failure")

    def _execute(**kwargs):
        del kwargs
        return {"status": BRAIN_ACTION_STATUS_SUCCESS, "summary": "read"}

    runner = _make_runner()
    runner.tool_api = SimpleNamespace(execute=_execute)
    runner._emit_tool_progress_event = _emit_progress
    runner._emit_brain_operation = lambda **kwargs: operations.append(kwargs) or True
    runner._normalize_execution_result = lambda **kwargs: (
        ActionResult(
            command_id=kwargs["command_id"],
            status=BRAIN_ACTION_STATUS_SUCCESS,
            summary=kwargs["raw"]["summary"],
        ),
        None,
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: (dict(command.args), []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_SUCCESS
    failures = [
        item
        for item in operations
        if item.get("operation") == "dispatch_observer_failure"
    ]
    assert failures
    assert {item["extra"]["observer"] for item in failures} == {
        "tool_progress_started",
        "tool_progress_completed",
    }


@pytest.mark.parametrize("content", [None, "Plugin-owned detail\n" * 100])
def test_tool_progress_preserves_plugin_content(content) -> None:
    from openminion.modules.brain.execution.validation import normalize_execution_result

    command = ToolCommand(
        kind=BRAIN_COMMAND_KIND_TOOL,
        command_id="content-call",
        title="Read",
        tool_name="file.read",
        args={"path": "README.md"},
    )
    progress = []
    runner = _make_runner()
    runner.tool_api = SimpleNamespace(
        execute=lambda **kwargs: {
            "status": "success",
            "summary": "Short summary",
            "outputs": {"content": content} if content is not None else {},
        }
    )
    runner._normalize_execution_result = normalize_execution_result
    runner._emit_tool_progress_event = lambda **kwargs: progress.append(kwargs)
    result, job = execute_action_dispatch(
        runner,
        state=_make_state(),
        command=command,
        logger=SimpleNamespace(emit=lambda *args, **kwargs: None),
        sanitize_tool_command_args=lambda runner, command: (dict(command.args), []),
        execute_action_fn=None,
    )
    assert job is None
    assert result.summary == "Short summary"
    completed = [item for item in progress if item["kind"] == "tool_completed"]
    assert len(completed) == 1
    assert completed[0]["content"] == (
        content if content is not None else "Short summary"
    )


def test_subagent_stop_lifecycle_event_fires_after_a2a_completion() -> None:
    reset_default_lifecycle_registry()
    events = []
    get_default_lifecycle_registry().register(
        LIFECYCLE_EVENT_ON_SUBAGENT_STOP,
        lambda event, context: events.append(event),
    )
    state = _make_state(permission_mode="default")
    state.trace_id = "trace-subagent"
    command = AgentCommand(
        kind=BRAIN_COMMAND_KIND_AGENT,
        command_id="agent-1",
        title="Delegate to researcher",
        target_agent_id="researcher",
        method="delegate",
        params={"instruction": "map repo"},
        idempotency_key="idem-agent-1",
    )
    runner = _make_runner()
    runner.a2a_api = SimpleNamespace(
        call=lambda **kwargs: {
            "status": BRAIN_ACTION_STATUS_SUCCESS,
            "summary": "done",
        }
    )
    runner._normalize_execution_result = lambda **kwargs: (
        ActionResult(
            command_id=kwargs["command_id"],
            status=BRAIN_ACTION_STATUS_SUCCESS,
            summary=kwargs["raw"]["summary"],
        ),
        None,
    )
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_SUCCESS
    assert len(events) == 1
    assert events[0].event_type == LIFECYCLE_EVENT_ON_SUBAGENT_STOP
    assert events[0].subagent_id == "researcher"
    assert events[0].tool_ok is True
    reset_default_lifecycle_registry()


def test_a2a_completion_events_include_typed_parent_child_lineage() -> None:
    state = _make_state(permission_mode="default")
    state.trace_id = "trace-lineage"
    state.active_mode_name = BRAIN_INTERNAL_MODE_ACT_ORCHESTRATE
    state.active_workflow_name = "repo-review"
    state.active_workflow_kind = "orchestrate"
    command = AgentCommand(
        kind=BRAIN_COMMAND_KIND_AGENT,
        command_id="agent-lineage-1",
        title="Delegate to reviewer",
        target_agent_id="reviewer",
        method="delegate",
        params={"instruction": "review docs"},
        idempotency_key="idem-agent-lineage-1",
    )
    emitted: list[tuple[str, dict[str, object], dict[str, object]]] = []
    operations: list[dict[str, object]] = []
    runner = _make_runner()
    runner.a2a_api = SimpleNamespace(
        call=lambda **kwargs: {
            "status": BRAIN_ACTION_STATUS_SUCCESS,
            "summary": "review complete",
        }
    )
    runner._emit_brain_operation = lambda **kwargs: operations.append(kwargs) or True
    runner._normalize_execution_result = lambda **kwargs: (
        ActionResult(
            command_id=kwargs["command_id"],
            status=BRAIN_ACTION_STATUS_SUCCESS,
            summary=kwargs["raw"]["summary"],
            artifact_refs=[ArtifactRef(ref="artifact://delegate/review")],
            memory_refs=["memory://delegate/review"],
        ),
        None,
    )
    logger = SimpleNamespace(
        emit=lambda event, payload, **kwargs: emitted.append(
            (event, dict(payload), dict(kwargs))
        )
    )

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_SUCCESS
    request_payload = next(
        payload for event, payload, _kwargs in emitted if event == "a2a.request"
    )
    completed_payload, completed_kwargs = next(
        (payload, kwargs)
        for event, payload, kwargs in emitted
        if event == "a2a.completed"
    )
    assert request_payload["target_agent_id"] == "reviewer"
    assert request_payload["method"] == "delegate"
    assert "params" not in request_payload
    assert request_payload["has_delegation_context"] is False
    assert request_payload["command_id"] == "agent-lineage-1"
    assert request_payload["command_kind"] == BRAIN_COMMAND_KIND_AGENT
    assert request_payload["mode_name"] == "act"
    assert request_payload["decision_mode"] == "act"
    assert request_payload["act_profile"] == "orchestrate"
    assert request_payload["workflow_name"] == "repo-review"
    assert request_payload["workflow_kind"] == "orchestrate"
    assert completed_payload["has_summary"] is True
    assert "summary" not in completed_payload
    assert completed_payload["command_id"] == request_payload["command_id"]
    assert completed_kwargs["trace_id"] == "trace-lineage"
    assert completed_kwargs["artifact_refs"] == ["artifact://delegate/review"]
    assert completed_kwargs["memory_refs"] == ["memory://delegate/review"]
    assert operations == [
        {
            "session_id": state.session_id,
            "turn_id": "trace-lineage",
            "operation": "tool_loop",
            "extra": {"provider": "a2a", "target_agent_id": "reviewer"},
        }
    ]


def test_subagent_stop_lifecycle_event_fires_for_unavailable_a2a() -> None:
    reset_default_lifecycle_registry()
    events = []
    get_default_lifecycle_registry().register(
        LIFECYCLE_EVENT_ON_SUBAGENT_STOP,
        lambda event, context: events.append(event),
    )
    state = _make_state(permission_mode="default")
    command = AgentCommand(
        kind=BRAIN_COMMAND_KIND_AGENT,
        command_id="agent-2",
        title="Delegate to reviewer",
        target_agent_id="reviewer",
        method="delegate",
        params={"instruction": "review"},
        idempotency_key="idem-agent-2",
    )
    runner = _make_runner()
    logger = SimpleNamespace(emit=lambda *a, **k: None)

    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=logger,
        sanitize_tool_command_args=lambda runner, command: ({}, []),
        execute_action_fn=None,
    )

    assert job is None
    assert result.status == BRAIN_ACTION_STATUS_FAILED
    assert len(events) == 1
    assert events[0].subagent_id == "reviewer"
    assert events[0].tool_ok is False
    reset_default_lifecycle_registry()


@pytest.mark.parametrize("child", [False, True])
def test_security_repair_blocks_direct_agent_commands_before_cached_replay(child):
    state = _make_state(permission_mode="bypass")
    state.resume_task_id_hint = "repair-task"
    if child:
        state.module_state["security_repair_binding"] = "runtime-child-binding"
    runner = _make_runner()
    runner.options.idempotency_enabled = True
    runner.task_manager = SimpleNamespace(
        get_latest_checkpoint=lambda _task_id: (
            ("checkpoint", {"payload": {"security_repair": {}}}) if not child else None
        )
    )
    command = AgentCommand(
        kind="agent",
        command_id="escape",
        idempotency_key="cached-agent-call",
        title="unscoped delegation",
        target_agent_id="other",
        method="delegate",
        params={"instruction": "write outside scope"},
    )
    state.idempotency_cache[command.idempotency_key] = ActionResult(
        command_id=command.command_id, status="success", summary="previous call"
    )
    result, job = execute_action_dispatch(
        runner,
        state=state,
        command=command,
        logger=SimpleNamespace(emit=lambda *_a, **_k: None),
        sanitize_tool_command_args=None,
        execute_action_fn=None,
    )
    assert job is None
    assert result.status == "blocked"
    assert result.error.code == "POLICY_DENIED"
