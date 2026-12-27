from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from openminion.modules.brain.adapters.llm.runtime import LlmctlAdapter
from openminion.modules.brain.adapters.session import LocalSessionStore
from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.brain.diagnostics.usage import llm_usage_scope
from openminion.modules.llm.schemas import LLMResponse, UsageInfo
from openminion.services.brain.post_execution.usage import (
    collect_llm_call_events,
    summarize_llm_usage,
)
from openminion.modules.runtime.sync import await_with_cancel, raise_if_cancelled
from openminion.modules.brain.bootstrap.route_catalog import (
    available_routes,
    get_route_descriptor,
)
from openminion.modules.brain.bootstrap.resolve import ResolvedActRoute
from openminion.modules.brain.constants import BRAIN_INTERNAL_MODE_ACT_RESEARCH
from openminion.modules.brain.execution.dispatch import invoke_decision_direct
from openminion.modules.brain.execution.loop_contracts import (
    ExecutionContext,
    ExecutionResult,
)
from openminion.modules.brain.execution.orchestrate.handler import (
    ORCHESTRATE_MODE,
    OrchestrateMode,
)
from openminion.modules.brain.execution.orchestrate.parallel import (
    ContinueOnErrorPolicy,
    EvenSplitBudgetAllocator,
    ParallelExecutionStrategy,
)
from openminion.modules.brain.execution.orchestrate.strategies import (
    HeuristicPromoter,
    LLMSynthesizer,
    build_child_state,
)
from openminion.modules.brain.execution.targets.delegated.contracts import (
    DelegatePayload,
)
from openminion.modules.brain.execution.targets.delegated.strategies import (
    DirectStatusMapper,
)
from openminion.modules.brain.execution.worktree_children import (
    accept_child_worktree_artifact,
    allocate_child_worktree,
    bind_joined_worktrees,
    finalize_child_worktree,
    load_child_worktree_record,
)
from openminion.modules.brain.execution.child_tasks import (
    DecomposePayload,
    SubtaskResult,
    SubtaskSpec,
)
from openminion.modules.brain.schemas import (
    ActionMetrics,
    ActionResult,
    ActDecision,
    AdaptiveRevisionCheckpoint,
    AgentProfile,
    BudgetCounters,
    ExecutionTargetPayload,
    JobHandle,
    ModeProfileConfig,
    RespondDecision,
    ToolCommand,
    WorkingState,
    build_intent_execution_states,
    build_sub_intent_id,
)
from openminion.modules.brain.schemas.decisions import DecisionAdapter
from openminion.modules.brain.tools.executor.dispatch import _command_lineage_payload
from openminion.modules.brain.tools.executor.tool import (
    _prepared_tool_dispatch,
    _tool_dispatch_payload,
    execute_prepared_tool_dispatch,
)
from openminion.modules.task import TaskManager
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.services.runtime.a2a_delegate import A2aRuntimeDelegateAdapter
from openminion.tools.agent.plugin import _h_task_delegate
from tests.brain.runner_test_support import _profile
from tests.artifact.utils import artifact_ctl


def _run_git(repo, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init")
    _run_git(repo, "config", "user.email", "maer@example.invalid")
    _run_git(repo, "config", "user.name", "MAER Test")
    (repo / "seed.py").write_text("VALUE = 0\n", encoding="utf-8")
    (repo / "delete_me.txt").write_text("delete me\n", encoding="utf-8")
    (repo / "rename_me.txt").write_text("rename me\n", encoding="utf-8")
    _run_git(repo, "add", "seed.py")
    _run_git(repo, "add", "delete_me.txt")
    _run_git(repo, "add", "rename_me.txt")
    _run_git(repo, "commit", "-m", "seed")
    return repo


def _child_tool(
    ctl,
    record: dict[str, Any],
    mode: str,
    *,
    agent_id: str = "router-agent",
    trace_id: str = "trace-decompose",
    runtime_session_id: str | None = None,
    reviewer_agent_id: str = "readonly-reviewer",
    **artifact,
) -> dict[str, Any]:

    def _review_call(*, command, **_kwargs):
        assert command["params"]["permission_mode"] == "readonly"
        return {
            "status": "success",
            "outputs": {
                "child_agent_id": reviewer_agent_id,
                "findings": [],
                "passed": True,
                "target_digest": record["target_digest"],
                "verifier_refs": record["validation"]["verifier_refs"],
            },
        }

    adapter = ToolAdapter(
        workspace_root=Path(record["repository"]),
        agent_id=agent_id,
        artifactctl=ctl,
        agent_query=lambda: [{"agent_id": reviewer_agent_id}],
        a2a_delegate_api=A2aRuntimeDelegateAdapter(
            a2a_call=_review_call, parent_agent_id=agent_id
        ),
    )
    args = {
        "mode": mode,
        "child_artifact": {"record_alias": record["record_alias"], **artifact},
    }
    if mode == "review":
        args.update(
            agent_id=reviewer_agent_id,
            instruction="review child artifact",
            review_criteria=["no blocking findings"],
            repository_instructions="AGENTS.md",
        )
    state = _state()
    state.agent_id = agent_id
    state.trace_id = trace_id
    state.runtime_session_id = runtime_session_id
    command = ToolCommand(
        kind="tool",
        command_id=mode,
        idempotency_key=mode,
        title=mode,
        tool_name="task.delegate",
        args=args,
    )
    lineage = _command_lineage_payload(state=state, command=command)
    prepared = _prepared_tool_dispatch(
        command=command,
        original_command=command,
        state=state,
        tool_name=command.tool_name,
        lineage=lineage,
        permission_mode="bypass",
        payload=_tool_dispatch_payload(
            command=command, state=state, lineage=lineage, permission_mode="bypass"
        ),
    )
    assert prepared.session_id == state.session_id
    return execute_prepared_tool_dispatch(
        SimpleNamespace(tool_api=adapter), prepared
    ).raw_output


def _patch_orchestrate_child_invoke(monkeypatch, fake_invoke) -> None:
    monkeypatch.setattr(
        "openminion.modules.brain.execution.orchestrate.handler.invoke_decision_direct",
        lambda runner, *, state, decision, user_input, logger, depth=0: fake_invoke(
            runner,
            state=state,
            decision=decision,
            user_input=user_input,
            logger=logger,
            depth=depth,
        ),
    )


class _FakeLLMAPI:
    def __init__(
        self,
        answer: str = "synthesized summary",
        failure_decisions: list[dict[str, str]] | None = None,
    ) -> None:
        self.answer = answer
        self.failure_decisions = list(failure_decisions or [])
        self.calls: list[dict[str, Any]] = []

    def call_structured(
        self, *, model: str, purpose: str, context: dict[str, Any], schema
    ):
        self.calls.append(
            {
                "model": model,
                "purpose": purpose,
                "context": context,
                "schema": getattr(schema, "__name__", str(schema)),
            }
        )
        if getattr(schema, "__name__", "") == "ChildFailureDecision":
            if self.failure_decisions:
                return self.failure_decisions.pop(0)
            return {"disposition": "stop"}
        return {"answer": self.answer}


class _FakeSessionAPI:
    def has_pending_user_input(self, *args, **kwargs) -> bool:
        del args, kwargs
        return False


@dataclass
class _RecordingTelemetry:
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def emit_canonical_event(
        self, _session, _turn, event_type, payload, **_kwargs
    ) -> None:
        self.events.append((event_type, dict(payload)))


class _WorkspaceWritingToolAPI:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root
        self.policy = SimpleNamespace(
            raw={
                "workspace_root": str(workspace_root),
                "context_metadata": {
                    "workspace_root": str(workspace_root),
                    "cwd": str(workspace_root),
                },
            }
        )
        self.calls: list[dict[str, Any]] = []

    def execute(self, *, command, session_id: str, trace_id: str) -> dict[str, Any]:
        del session_id, trace_id
        workspace = Path(self.workspace_root)
        policy_workspace = self.policy.raw.get("workspace_root")
        metadata = self.policy.raw.get("context_metadata", {})
        value = command.get("args", {}).get("value", "tool")
        (workspace / "seed.py").write_text(f"VALUE = {value}\n", encoding="utf-8")
        call = {
            "workspace_root": str(workspace),
            "policy_workspace_root": str(policy_workspace),
            "metadata_workspace_root": str(metadata.get("workspace_root", "")),
            "metadata_cwd": str(metadata.get("cwd", "")),
        }
        self.calls.append(call)
        return {"status": "success", "summary": f"patched:{value}", "outputs": call}


@dataclass
class _FakeRunner:
    profile: AgentProfile
    llm_api: _FakeLLMAPI
    decisions: list[Any]
    session_api: _FakeSessionAPI = _FakeSessionAPI()
    agent_registry: dict[str, dict[str, Any]] = field(default_factory=dict)
    options: Any = field(
        default_factory=lambda: SimpleNamespace(decompose_cancel_requested=False)
    )
    command_calls: list[Any] = field(default_factory=list)
    status_events: list[dict[str, Any]] = field(default_factory=list)
    task_manager: TaskManager = field(
        default_factory=lambda: TaskManager.for_lifecycle_db(db_path=":memory:")
    )

    def _decide(self, *, state, user_input, logger):
        del state, user_input, logger
        if not self.decisions:
            return ActDecision(
                confidence=0.7,
                reason_code="default_child_act",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["fallback"],
            )
        return self.decisions.pop(0)

    def _emit_phase_status(self, **kwargs) -> None:
        self.status_events.append(dict(kwargs))

    def _direct_response(self, *, user_input, decision) -> str:
        del user_input
        return str(getattr(decision, "answer", "") or "").strip()

    def _act(self, *, state, command, logger):
        del state, logger
        self.command_calls.append(command)
        return (
            ActionResult(
                command_id="cmd-team-delegate",
                status="success",
                summary="team delegate marker",
                outputs={"answer": "team delegate marker"},
            ),
            None,
        )


@dataclass
class _FakeServices:
    runner: _FakeRunner
    statuses: list[dict[str, Any]]
    command_calls: list[Any] = field(default_factory=list)
    action_result: ActionResult = field(
        default_factory=lambda: ActionResult(
            command_id="cmd-team-delegate",
            status="success",
            summary="team delegate marker",
            outputs={"answer": "team delegate marker"},
        )
    )

    def save_state(self, *, state: WorkingState) -> None:
        del state

    def emit_phase_status(self, *, state: WorkingState, **kwargs) -> None:
        del state
        self.statuses.append(dict(kwargs))

    def respond_with_meta(
        self,
        *,
        state: WorkingState,
        logger: Any,
        message: str,
        status: str,
        action_result: ActionResult | None = None,
        kind: str = "assistant",
    ):
        del logger, kind
        state.status = status
        if action_result is not None:
            state.last_result = action_result
        return SimpleNamespace(
            session_id=state.session_id,
            status=status,
            message=message,
            working_state=state,
            action_result=action_result,
        )

    def direct_response(self, *, user_input, decision):
        del user_input, decision
        return ""

    def plan(self, *, state, user_input, logger, decision=None):
        del state, user_input, logger, decision
        raise AssertionError("ctx.plan() is not expected in orchestrate handler tests")

    def approve_command(self, *, state, command, logger):
        del state, logger
        return command

    def act_command(self, *, state, command, logger):
        del state, logger
        self.command_calls.append(command)
        return self.action_result, None

    def assess_plan_feasibility(self, *, state, user_input, logger):
        del state, user_input, logger
        return None

    def evaluate_meta(self, **kwargs):
        del kwargs
        return None

    def apply_meta_directive(self, **kwargs):
        del kwargs

    def meta_override_response(self, **kwargs):
        del kwargs
        return None

    def meta_tool_restriction_reason(self, *, command, directive):
        del command, directive
        return None

    def command_has_side_effects(self, *, command):
        del command
        return False

    def resolve_verification_mode(self, *, current, candidate):
        return candidate if candidate is not None else current

    def verify(self, *, state, command, action_result, mode, logger):
        del state, command, action_result, mode, logger
        return True

    def improve(self, *, state, report, logger):
        del state, report, logger

    def compact(self, *, state, logger, content=""):
        del state, logger, content

    def evaluate_turn_closure(self, **kwargs):
        del kwargs
        return None

    def apply_closure_judgment(self, *, state, judgment):
        del state, judgment
        return "close"

    def create_task(
        self,
        *,
        session_id: str,
        mode_name: str,
        goal: str,
        agent_id: str | None,
        metadata: dict[str, Any] | None = None,
        task_id: str | None = None,
    ):
        return self.runner.task_manager.create_task(
            session_id=session_id,
            mode_name=mode_name,
            goal=goal,
            agent_id=agent_id,
            metadata=metadata,
            task_id=task_id,
        )

    def get_task(self, *, task_id: str):
        return self.runner.task_manager.get_task(task_id)

    def list_open_tasks_for_session(
        self,
        *,
        session_id: str,
        mode_name: str | None = None,
        limit: int = 100,
    ):
        return self.runner.task_manager.list_open_tasks_for_session(
            session_id,
            mode_name=mode_name,
            limit=limit,
        )

    def save_checkpoint(
        self,
        *,
        task_id: str,
        checkpoint_id: str,
        state: dict[str, Any],
    ) -> None:
        self.runner.task_manager.save_checkpoint(task_id, checkpoint_id, state)

    def get_latest_checkpoint(self, *, task_id: str):
        return self.runner.task_manager.get_latest_checkpoint(task_id)

    def list_checkpoints(self, *, task_id: str):
        return self.runner.task_manager.list_checkpoints(task_id)

    def update_task_progress(self, *, task_id: str, progress: dict[str, Any]) -> None:
        self.runner.task_manager.update_progress(task_id, progress)

    def transition_task(
        self,
        *,
        task_id: str,
        to_state: str,
        failure_reason: str | None = None,
    ):
        return self.runner.task_manager.transition_task(
            task_id=task_id,
            to_state=to_state,
            failure_reason=failure_reason,
        )


def _state() -> WorkingState:
    return WorkingState(
        session_id="s-decompose",
        agent_id="router-agent",
        goal="Compare providers",
        budgets_remaining=BudgetCounters(
            ticks=12,
            tool_calls=6,
            a2a_calls=6,
            tokens=6000,
            time_ms=120000,
        ),
        trace_id="trace-decompose",
    )


def _ctx(
    *,
    subtasks: list[dict[str, Any]],
    decisions: list[Any] | None = None,
    failure_decisions: list[dict[str, str]] | None = None,
):
    runner = _FakeRunner(
        profile=_profile().model_copy(
            update={
                "mode_config": {
                    OrchestrateMode.mode_name: ModeProfileConfig(
                        max_subtasks=5, max_decompose_depth=1
                    )
                }
            }
        ),
        llm_api=_FakeLLMAPI(failure_decisions=failure_decisions),
        decisions=list(decisions or []),
    )
    services = _FakeServices(runner=runner, statuses=[])
    runner.command_calls = services.command_calls
    decision = SimpleNamespace(
        mode=OrchestrateMode.mode_name,
        confidence=0.9,
        reason_code="complex_request",
        subtasks=subtasks,
        sub_intents=[],
        rationale="",
        answer="",
        question=None,
    )
    return (
        ExecutionContext(
            state=_state(),
            decision=decision,
            user_input="Compare pricing for AWS, GCP, and Azure",
            logger=SimpleNamespace(emit=lambda *args, **kwargs: None),
            options=SimpleNamespace(decompose_cancel_requested=False),
            llm_adapter=runner.llm_api,
            command_executor=SimpleNamespace(),
            _services=services,
        ),
        runner,
        services,
    )


def _mode_result(
    state: WorkingState,
    message: str,
    *,
    failed: bool = False,
    tokens_used: int = 0,
    outputs: dict[str, Any] | None = None,
) -> ExecutionResult:
    action_result = ActionResult(
        command_id=f"cmd-{message}",
        status="failed" if failed else "success",
        summary=message,
        metrics=ActionMetrics(tokens_used=tokens_used),
        outputs=dict(outputs or {}),
    )
    return ExecutionResult(
        status="error" if failed else "done",
        working_state=state,
        message=message,
        action_result=action_result,
    )


def test_decompose_debits_child_a2a_and_token_usage(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "B", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code=label.lower(),
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=[label.lower()],
            )
            for label in ("A", "B")
        ],
    )

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, user_input, logger, depth
        state.budgets_remaining.a2a_calls -= 1
        state.llm_calls_used += 1
        return _mode_result(state, "child", tokens_used=781)

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)

    assert ctx.state.budgets_remaining.a2a_calls == 4
    assert ctx.state.llm_calls_used == 3
    assert ctx.state.budgets_remaining.tokens == 4_438
    assert result.action_result.metrics.tokens_used == 1_562


def test_decompose_does_not_complete_an_active_child(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "B", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="active_child",
                act_profile="coding",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["a"],
            )
        ],
    )

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, user_input, logger, depth
        state.budgets_remaining.ticks = 0
        return ExecutionResult(
            status="continue",
            working_state=state,
            message="Child needs another execution step.",
            action_result=ActionResult(
                command_id="cmd-active-child",
                status="success",
                summary="Child needs another execution step.",
            ),
        )

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)

    assert result.status == "failed"
    subtask_results = result.action_result.outputs["subtask_results"]
    assert subtask_results[0]["status"] == "failed"
    assert subtask_results[0]["error"] == "Child needs another execution step."


def test_decompose_resumes_an_active_child_within_its_budget(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "a", "goal": "A", "suggested_mode": "act"},
            {"subtask_id": "b", "goal": "B", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code=label,
                act_profile="coding",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=[label],
            )
            for label in ("a", "b")
        ],
    )
    calls: list[str | None] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, logger, depth
        calls.append(user_input)
        if len(calls) == 1:
            state.budgets_remaining.ticks = 1
            return ExecutionResult(
                status="continue",
                working_state=state,
                message="Continue verification.",
            )
        state.budgets_remaining.ticks = 0
        return _mode_result(state, "verified child")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)

    assert result.status == "done"
    assert calls[0]
    assert calls[1] is None
    assert all(
        item["status"] == "completed"
        for item in result.action_result.outputs["subtask_results"]
    )


def test_decompose_handler_collects_results_and_synthesizes(monkeypatch) -> None:
    ctx, runner, services = _ctx(
        subtasks=[
            {"goal": "Research AWS pricing", "suggested_mode": "act"},
            {"goal": "Research GCP pricing", "suggested_mode": "act"},
            {"goal": "Summarize differences", "suggested_mode": "respond"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="aws",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["aws"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="gcp",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["gcp"],
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="summary",
                sub_intents=["summary"],
                answer="summary",
            ),
        ],
    )
    child_states: list[WorkingState] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, user_input, logger, depth
        child_states.append(state)
        label = str(
            getattr(decision, "reason_code", "") or getattr(decision, "mode", "child")
        )
        return _mode_result(state, f"result:{label}")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    mode = OrchestrateMode()
    result = mode.execute(ctx)

    subtask_results = result.action_result.outputs["subtask_results"]
    assert len(subtask_results) == 3
    assert len(runner.llm_api.calls) == 1
    assert result.message == "synthesized summary"
    assert child_states and all(state is not ctx.state for state in child_states)
    assert services.statuses
    assert {"start", "execute_subtask", "synthesis", "done"}.issubset(
        {item.get("mode_state") for item in services.statuses}
    )
    policy = ctx.state.module_state["delegation_policy"]
    assert [item["flow"] for item in policy["projections"]] == [
        "orchestrate_inline",
        "orchestrate_inline",
        "orchestrate_inline",
    ]
    assert [
        item["decision"]["projected_budget"]["source_policy"]
        for item in policy["projections"]
    ] == [
        "split_fixed",
        "split_fixed",
        "split_fixed",
    ]
    assert policy["projections"][0]["decision"]["projected_budget"]["tokens"] == 2000
    aggregation = policy["aggregations"][0]["aggregation"]
    assert aggregation["source_policy"] == "structural_merge"
    assert aggregation["total_children"] == 3
    assert aggregation["success_count"] == 3
    assert aggregation["completed_required"] is True


def test_decompose_synthesis_receives_child_artifact() -> None:
    ctx, runner, _services = _ctx(subtasks=[])

    LLMSynthesizer().synthesize(
        ctx=ctx,
        results=[
            SubtaskResult(
                subtask_id="implement",
                goal="Implement the approved change",
                status="completed",
                mode_used="act",
                output="Implementation ready",
                child_artifact={
                    "status": "completed",
                    "integration_status": "pending_parent_review",
                    "record_alias": "a2a-child:session:trace:implement",
                    "target_digest": "digest-781",
                    "workspace": "/private/child-worktree",
                    "diff": "secret diff" * 1_000,
                    "touched_paths": ["src/change.py"],
                    "artifact": {
                        "status": "stored",
                        "manifest_ref": "artifact://manifest-781",
                        "bundle_sha256": "abc781",
                    },
                },
            )
        ],
    )

    synthesized_child = runner.llm_api.calls[-1]["context"]["subtasks"][0]
    assert synthesized_child["child_artifact"] == {
        "status": "completed",
        "integration_status": "pending_parent_review",
        "record_alias": "a2a-child:session:trace:implement",
        "target_digest": "digest-781",
        "touched_paths": ["src/change.py"],
        "artifact": {
            "status": "stored",
            "manifest_ref": "artifact://manifest-781",
            "bundle_sha256": "abc781",
        },
    }


def test_orchestrate_validation_does_not_fail_before_execution() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"goal": "Research AWS pricing", "suggested_mode": "act"},
            {"goal": "Research GCP pricing", "suggested_mode": "act"},
            {"goal": "Summarize differences", "suggested_mode": "respond"},
        ],
    )
    ctx.state.last_result = ActionResult(
        command_id="prior-general-act",
        status="success",
        summary="Prior act-loop result without orchestrate outputs.",
        outputs={"adaptive.termination_reason": "decompose_requested"},
    )

    validation = OrchestrateMode().validate(ctx)

    assert validation is None


def test_orchestrate_validation_fails_closed_after_orchestrate_result_loss() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"goal": "Research AWS pricing", "suggested_mode": "act"},
            {"goal": "Research GCP pricing", "suggested_mode": "act"},
            {"goal": "Summarize differences", "suggested_mode": "respond"},
        ],
    )
    ctx.state.active_mode_name = OrchestrateMode.mode_name
    ctx.state.last_result = ActionResult(
        command_id="orchestrate-result",
        status="success",
        summary="Synthesis without subtask result records.",
        outputs={},
    )

    validation = OrchestrateMode().validate(ctx)

    assert validation is not None
    assert validation.passed is False
    assert validation.code == "missing_subtask_results"
    assert validation.details == {"expected": 3, "actual": 0}


def test_decompose_child_state_does_not_inherit_parent_adaptive_plan_state() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[{"goal": "Research AWS pricing", "suggested_mode": "act"}]
    )
    intent_id = build_sub_intent_id("parent research", index=1)
    ctx.state.adaptive_satisfied_intent_ids = [intent_id]
    ctx.state.last_adaptive_revision_checkpoint = AdaptiveRevisionCheckpoint(
        action="replan",
        completed_intent_ids=[intent_id],
    )
    ctx.state.decision_sub_intents = ["parent research"]
    ctx.state.decision_sub_intent_refs = [
        {"id": intent_id, "description": "parent research"}
    ]
    ctx.state.intent_execution_states = build_intent_execution_states(
        ctx.state.decision_sub_intent_refs
    )

    mode = OrchestrateMode()
    ctx.decision.subtasks = [SubtaskSpec.model_validate(ctx.decision.subtasks[0])]
    child_state = build_child_state(
        parent_state=ctx.state,
        child_budget=ctx.state.budgets_remaining.model_copy(deep=True),
        child_context=mode._inheritance.build_child_context(
            parent_state=ctx.state,
            subtask=ctx.decision.subtasks[0],
        ),
    )

    assert child_state.adaptive_satisfied_intent_ids == []
    assert child_state.last_adaptive_revision_checkpoint is None
    assert child_state.decision_sub_intents == []
    assert child_state.decision_sub_intent_refs == []
    assert child_state.intent_execution_states == []


def test_decompose_child_state_resets_llm_call_usage() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[{"goal": "Research AWS pricing", "suggested_mode": "act"}]
    )
    ctx.state.llm_calls_used = 3

    mode = OrchestrateMode()
    ctx.decision.subtasks = [SubtaskSpec.model_validate(ctx.decision.subtasks[0])]
    child_state = build_child_state(
        parent_state=ctx.state,
        child_budget=ctx.state.budgets_remaining.model_copy(deep=True),
        child_context=mode._inheritance.build_child_context(
            parent_state=ctx.state,
            subtask=ctx.decision.subtasks[0],
        ),
    )

    assert child_state.llm_calls_used == 0


def test_decompose_children_receive_distinct_turn_scopes() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[{"goal": "Research AWS pricing", "suggested_mode": "act"}]
    )
    parent_trace_id = ctx.state.trace_id
    mode = OrchestrateMode()
    subtask = SubtaskSpec.model_validate(ctx.decision.subtasks[0])
    child_context = mode._inheritance.build_child_context(
        parent_state=ctx.state,
        subtask=subtask,
    )

    first = build_child_state(
        parent_state=ctx.state,
        child_budget=ctx.state.budgets_remaining.model_copy(deep=True),
        child_context=child_context,
    )
    second = build_child_state(
        parent_state=ctx.state,
        child_budget=ctx.state.budgets_remaining.model_copy(deep=True),
        child_context=child_context,
    )

    assert first.trace_id != parent_trace_id
    assert second.trace_id != parent_trace_id
    assert first.trace_id != second.trace_id
    assert ctx.state.trace_id == parent_trace_id


def test_orchestrate_rejects_recursive_child_decision() -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"goal": "Research AWS pricing", "suggested_mode": "act"},
            {"goal": "Research GCP pricing", "suggested_mode": "act"},
        ]
    )
    runner._decide = lambda **_kwargs: SimpleNamespace(mode=ORCHESTRATE_MODE)

    with pytest.raises(ValueError, match="cannot recursively select orchestrate"):
        OrchestrateMode().execute(ctx)


def test_orchestrate_normalizes_child_budget_floor_after_decompose_handoff(
    monkeypatch,
) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"goal": f"Research slice {index}", "suggested_mode": "act"}
            for index in range(5)
        ]
    )
    ctx.state.budgets_remaining = BudgetCounters(
        ticks=1,
        tool_calls=1,
        a2a_calls=0,
        tokens=5000,
        time_ms=60000,
    )
    seen_budgets: list[tuple[int, int]] = []

    def _record_decide(*, state, user_input, logger):
        del user_input, logger
        seen_budgets.append(
            (state.budgets_remaining.ticks, state.budgets_remaining.tool_calls)
        )
        return ActDecision(
            confidence=0.8,
            reason_code="child",
            act_profile="general",
            execution_target=ExecutionTargetPayload(kind="local"),
            sub_intents=["child"],
        )

    runner._decide = _record_decide

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, user_input, logger, depth
        return _mode_result(state, "child-result")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)

    assert result.status == "done"
    assert len(seen_budgets) == 5
    assert all(ticks >= 1 for ticks, _tool_calls in seen_budgets)
    assert all(tool_calls >= 1 for _ticks, tool_calls in seen_budgets)


def test_decompose_handler_fails_fast_and_preserves_partial_results(
    monkeypatch,
) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"goal": "Research X", "suggested_mode": "act"},
            {"goal": "Research Y", "suggested_mode": "act"},
            {"goal": "Research Z", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="x",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["x"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="y",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["y"],
            ),
            ActDecision(
                confidence=0.8,
                reason_code="z",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["z"],
            ),
        ],
    )
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, user_input, logger, depth
        label = str(getattr(decision, "reason_code", "") or "child")
        invoked.append(label)
        if label == "y":
            return _mode_result(state, "result:y", failed=True)
        return _mode_result(state, f"result:{label}")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)
    subtask_results = result.action_result.outputs["subtask_results"]

    assert invoked == ["x", "y"]
    assert [item["status"] for item in subtask_results] == ["completed", "failed"]
    assert result.action_result.error is not None
    aggregation = ctx.state.module_state["delegation_policy"]["aggregations"][0][
        "aggregation"
    ]
    assert aggregation["total_children"] == 2
    assert aggregation["success_count"] == 1
    assert aggregation["failure_count"] == 1
    assert aggregation["completed_required"] is False


def test_orchestrate_final_child_cancellation_is_not_success(monkeypatch) -> None:
    ctx, _runner, services = _ctx(
        subtasks=[
            {"subtask_id": "first", "goal": "First", "suggested_mode": "act"},
            {"subtask_id": "second", "goal": "Second", "suggested_mode": "act"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="first",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["first"],
            )
        ],
    )

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, user_input, logger, depth
        return _mode_result(state, "first complete")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)
    mode = OrchestrateMode(
        cancellation_policy=SimpleNamespace(
            should_cancel=lambda *, ctx, results, attempts: attempts == 2
        )
    )

    result = mode.execute(ctx)
    validation = mode.validate(ctx)

    assert result.status == "failed"
    assert result.action_result.status == "failed"
    assert [
        item["status"] for item in result.action_result.outputs["subtask_results"]
    ] == ["completed", "cancelled"]
    assert validation is not None
    assert validation.passed is False
    assert validation.code == "orchestrate_subtask_failed"
    assert services.statuses[-1]["mode_state"] == "failed"
    assert "failed: 1/2" in services.statuses[-1]["mode_label"]


@pytest.mark.parametrize(
    ("disposition", "expected_invocations", "expected_statuses"),
    [
        ("continue", ["x", "y"], ["failed", "completed"]),
        ("retry_once", ["x"], ["failed"]),
        ("stop", ["x"], ["failed"]),
    ],
)
def test_orchestrate_child_failure_dispositions_are_bounded(
    monkeypatch,
    disposition: str,
    expected_invocations: list[str],
    expected_statuses: list[str],
) -> None:
    decisions = [
        ActDecision(
            confidence=0.8,
            reason_code=reason,
            act_profile="general",
            execution_target=ExecutionTargetPayload(kind="local"),
            sub_intents=[reason],
        )
        for reason in ("x", "y")
    ]
    ctx, runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "x", "goal": "Research X", "suggested_mode": "act"},
            {"subtask_id": "y", "goal": "Research Y", "suggested_mode": "act"},
        ],
        decisions=decisions,
        failure_decisions=[{"disposition": disposition}],
    )
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, user_input, logger, depth
        label = str(getattr(decision, "reason_code", "") or "child")
        invoked.append(label)
        return _mode_result(state, label, failed=label == "x")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)

    assert invoked == expected_invocations
    assert [
        item["status"] for item in result.action_result.outputs["subtask_results"]
    ] == expected_statuses
    recovery = result.action_result.outputs["child_recovery"]
    assert recovery["disposition"] == disposition
    assert (
        sum(call["schema"] == "ChildFailureDecision" for call in runner.llm_api.calls)
        == 1
    )


@pytest.fixture(params=["sequential", "parallel"])
def orchestration_mode(request) -> OrchestrateMode:
    if request.param == "parallel":
        return OrchestrateMode(
            strategy=ParallelExecutionStrategy(),
            allocator=EvenSplitBudgetAllocator(),
        )
    return OrchestrateMode()


@pytest.mark.parametrize("pre_cancelled", [True, False], ids=["before-x", "after-x"])
def test_parent_stop_prevents_dispatch_recovery_and_synthesis(
    monkeypatch, orchestration_mode, pre_cancelled: bool
) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "x", "goal": "Read X"},
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
        ],
        failure_decisions=[{"disposition": "retry_once"}],
    )
    ctx.options.decompose_cancel_requested = pre_cancelled
    initial_tokens = ctx.state.budgets_remaining.tokens
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        ctx.options.decompose_cancel_requested = True
        return _mode_result(state, state.goal, tokens_used=10)

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = orchestration_mode.execute(ctx)

    assert invoked == ([] if pre_cancelled else ["Read X"])
    assert runner.llm_api.calls == []
    assert result.status == "failed"
    assert initial_tokens - ctx.state.budgets_remaining.tokens == 10 * len(invoked)
    outputs = result.action_result.outputs
    assert "child_recovery" not in outputs
    results = outputs["subtask_results"]
    assert [(item["subtask_id"], item["status"]) for item in results] == (
        [("x", "cancelled")]
        if pre_cancelled
        else [("x", "completed"), ("y", "cancelled")]
    )
    validation = orchestration_mode.validate(ctx)
    assert validation is not None
    assert not validation.passed
    assert not validation.should_retry


def _execute_until_runtime_stop(mode, ctx, stop):
    outcomes = []

    async def run():
        outcomes.append(mode.execute(ctx).action_result)

    with pytest.raises(RuntimeError, match="Turn cancelled"):
        asyncio.run(await_with_cancel(run(), timeout_s=5, cancel_event=stop))
    (outcome,) = outcomes
    assert outcome.error.code == "orchestrate_cancelled"
    return outcome


@pytest.mark.parametrize("stage", ["decision", "invoke", "completed"])
def test_runtime_stop_in_child_prevents_next_dispatch(
    monkeypatch, orchestration_mode, stage
):
    ctx, runner, _ = _ctx(
        subtasks=[
            {"subtask_id": "x", "goal": "Read X"},
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
        ]
    )
    stop = Event()
    invoked = []
    initial_tokens = ctx.state.budgets_remaining.tokens

    def interrupt(*, state, **kwargs):
        state.budgets_remaining.tokens -= 7
        stop.set()
        if stage != "completed":
            raise_if_cancelled()

    def invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        interrupt(state=state)
        return _mode_result(state, state.goal)

    if stage == "decision":
        monkeypatch.setattr(runner, "_decide", interrupt)
    _patch_orchestrate_child_invoke(monkeypatch, invoke)

    outcome = _execute_until_runtime_stop(orchestration_mode, ctx, stop)
    assert invoked == ([] if stage == "decision" else ["Read X"])
    assert runner.llm_api.calls == []
    assert outcome.outputs["subtask_results"][0]["status"] == (
        "completed" if stage == "completed" else "cancelled"
    )
    assert initial_tokens - ctx.state.budgets_remaining.tokens == 7


@pytest.mark.parametrize("failed", [True, False], ids=["recovery", "synthesis"])
def test_runtime_stop_in_parent_call_retains_child(
    monkeypatch, orchestration_mode, failed
):
    ctx, runner, _ = _ctx(
        subtasks=[
            {"subtask_id": "x", "goal": "Read X"},
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
        ]
    )
    stop = Event()

    def invoke(runner, *, state, **kwargs):
        return _mode_result(state, state.goal, failed=failed, tokens_used=7)

    def interrupt(**kwargs):
        runner.llm_api.calls.append(kwargs["purpose"])
        stop.set()
        raise_if_cancelled()

    _patch_orchestrate_child_invoke(monkeypatch, invoke)
    monkeypatch.setattr(runner.llm_api, "call_structured", interrupt)
    outcome = _execute_until_runtime_stop(orchestration_mode, ctx, stop)
    assert runner.llm_api.calls == ["act" if failed else "summarize"]
    children = outcome.outputs["subtask_results"]
    assert children[0]["status"] == ("failed" if failed else "completed")
    assert outcome.metrics.tokens_used == (7 if failed else 14)


def test_unrelated_child_cancellation_propagates(monkeypatch, orchestration_mode):
    ctx, _, _ = _ctx(subtasks=[{"goal": "Read X"}, {"goal": "Read Y"}])

    def interrupt(*args, **kwargs):
        raise asyncio.CancelledError

    _patch_orchestrate_child_invoke(monkeypatch, interrupt)
    with pytest.raises(asyncio.CancelledError):
        orchestration_mode.execute(ctx)


def test_parent_stop_after_decision_cancels_promoted_task(monkeypatch) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "x",
                "goal": "Research X",
                "suggested_mode": BRAIN_INTERNAL_MODE_ACT_RESEARCH,
            },
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
        ]
    )
    decide = runner._decide

    def _decide(**kwargs):
        decision = decide(**kwargs)
        ctx.options.decompose_cancel_requested = True
        return decision

    monkeypatch.setattr(runner, "_decide", _decide)
    _patch_orchestrate_child_invoke(
        monkeypatch, lambda *args, **kwargs: pytest.fail("invoked after stop")
    )

    result = OrchestrateMode(promoter=HeuristicPromoter()).execute(ctx)

    assert result.status == "failed"
    assert runner.llm_api.calls == []
    assert list(ctx.state.child_tasks) == ["x"]
    record = runner.task_manager.get_task(ctx.state.child_tasks["x"])
    assert record.state == "cancelled"
    assert record.metadata["progress"]["child_task_result"]["status"] == "cancelled"
    assert result.action_result.outputs["subtask_results"][0]["status"] == "cancelled"


@pytest.mark.parametrize("child_status", ["continue", "done"])
def test_parent_stop_drains_active_child_and_releases_worktree(
    monkeypatch, tmp_path, child_status
) -> None:
    repo = _git_repo(tmp_path)
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "x",
                "goal": "Patch X",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            },
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
        ]
    )
    runner.tool_api = _WorkspaceWritingToolAPI(repo)
    before = ctx.state.budgets_remaining.model_copy()
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        state.budgets_remaining.ticks -= 1
        runner.tool_api.execute(
            command={"tool_name": "file.write", "args": {"value": 1}},
            session_id=state.session_id,
            trace_id=state.trace_id,
        )
        ctx.options.decompose_cancel_requested = True
        result = _mode_result(
            state,
            "partial",
            tokens_used=17,
            outputs={
                "coding.verifier_verdict": "verified_complete",
                "coding.verifier_goal_id": "goal-1",
                "coding.verifier_result_count": 1,
            },
        )
        result.status = child_status
        return result

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        runner.artifactctl = ctl
        result = OrchestrateMode().execute(ctx)

    assert invoked == ["Patch X"]
    assert runner.llm_api.calls == []
    assert result.status == "failed"
    assert result.action_result.outputs["subtask_results"][0]["status"] == (
        "cancelled" if child_status == "continue" else "completed"
    )
    assert ctx.state.budgets_remaining.ticks == before.ticks - 1
    assert ctx.state.budgets_remaining.tokens == before.tokens - 17
    assert result.action_result.metrics.tokens_used == 17
    (record,) = ctx.state.module_state["worktree_children"]["children"]
    assert record["status"] == ("stopped" if child_status == "continue" else "done")
    assert record["cleaned_up"] is True
    assert not Path(record["workspace"]).exists()
    assert runner.tool_api.workspace_root == repo
    assert record["validation"]["passed"] is True
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        denied = _child_tool(ctl, record, "accept")
        assert denied["error"]["details"]["reason_code"] == "missing_review"
        assert _child_tool(ctl, record, "review")["outputs"]["status"] == "passed"
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        denied = _child_tool(ctl, record, "accept")
        assert _run_git(repo, "show", ":seed.py").stdout == "VALUE = 0\n"
        assert denied["error"]["code"] == "POLICY_DENIED"
        assert denied["error"]["details"]["reason_code"] == "child_not_assigned"
        stored = load_child_worktree_record(ctl, record["record_alias"])
        assert stored["integration_status"] == "pending_parent_review"
        assert stored["review_receipt"]["passed"] is True
        assert ctl.read_bytes(stored["artifact"]["bundle_ref"])
    assert not _run_git(repo, "status", "--porcelain").stdout


@pytest.mark.parametrize("on_retry", [False, True], ids=["initial", "retry"])
def test_delegated_stop_never_unlocks_dependent(
    monkeypatch, orchestration_mode, on_retry: bool, tmp_path
) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "x",
                "goal": "Read X",
                "suggested_mode": "execution_target_delegated",
                "inputs": {"target_agent_id": "agent.reader"},
            },
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
        ],
    )

    def receipt(tokens, text):
        return LLMResponse(
            ok=True,
            provider="fixture",
            model="local",
            output_text=text,
            usage=UsageInfo(input_tokens=tokens),
        )

    client = Mock()
    responses = [
        receipt(3, '{"disposition":"retry_once"}'),
        receipt(11, '{"kind":"delegated"}'),
        receipt(5, '{"answer":"Job ended."}'),
    ]
    client.call.side_effect = responses if on_retry else responses[1:]
    runner.session_api = LocalSessionStore(tmp_path)
    runner.llm_api = LlmctlAdapter(client)
    initial_tokens = ctx.state.budgets_remaining.tokens
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, decision, **kwargs):
        invoked.append(state.goal)
        if on_retry and len(invoked) == 1:
            return invoke_decision_direct(
                runner, state=state, decision=decision, **kwargs
            )
        state.llm_calls_used += 1
        runner.llm_api.call_structured(
            model="local", purpose="act", context={}, schema=ExecutionTargetPayload
        )
        state.budgets_remaining.tokens -= 11
        return DirectStatusMapper().map_job_status(
            ctx=SimpleNamespace(state=state),
            payload=DelegatePayload(
                target_agent_id=decision.target_agent_id, goal=state.goal
            ),
            resolved_agent_id=decision.target_agent_id,
            job_id="job-x",
            job_status="cancelled",
            summary="Job ended.",
        )

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    with llm_usage_scope(runner.session_api, "s", "trace", "run"):
        result = orchestration_mode.execute(ctx)

    assert invoked == (["Read X", "Read X"] if on_retry else ["Read X"])
    assert result.status == "failed"
    outputs = result.action_result.outputs
    (child,) = outputs["subtask_results"]
    assert (child["subtask_id"], child["status"], child["error"]) == (
        "x",
        "cancelled",
        "Job ended.",
    )
    assert child["tokens_used"] == result.action_result.metrics.tokens_used == 11
    assert initial_tokens - ctx.state.budgets_remaining.tokens == 11
    events = collect_llm_call_events(
        runner=runner, session_id="s", trace_id="trace", run_id="run"
    )
    assert len(events) == client.call.call_count == ctx.state.llm_calls_used
    assert len(events) == (3 if on_retry else 2)
    assert summarize_llm_usage(events)["total_tokens_used"] == (19 if on_retry else 16)
    assert all("cost_usd" not in e["payload"] for e in events)
    if on_retry:
        assert outputs["child_recovery"]["outcome"] == "cancelled"
    else:
        assert "child_recovery" not in outputs
    validation = orchestration_mode.validate(ctx)
    assert not validation.passed
    assert not validation.should_retry


@pytest.mark.parametrize("stop_at", ["failure", "retry_once", "reassign_exact"])
def test_parent_stop_blocks_child_recovery(monkeypatch, stop_at: str) -> None:
    recovery = {"disposition": "retry_once"}
    if stop_at == "reassign_exact":
        recovery = {"disposition": "reassign_exact", "target_agent_id": "agent.reader"}
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "x",
                "goal": "Read X",
                "inputs": {"target_agent_id": "agent.missing"},
            },
            {"subtask_id": "y", "goal": "Read Y"},
        ],
        failure_decisions=[recovery],
    )
    runner.agent_registry = {"agent.reader": {"state": "healthy"}}
    invoked: list[str] = []
    call_structured = runner.llm_api.call_structured

    def _fake_invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        failed = invoke_decision_direct(runner, state=state, **kwargs)
        state.budgets_remaining.tokens -= 7
        ctx.options.decompose_cancel_requested = stop_at == "failure"
        return failed

    def _stop_after_choice(**kwargs):
        decision = call_structured(**kwargs)
        ctx.options.decompose_cancel_requested = True
        return decision

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)
    monkeypatch.setattr(runner.llm_api, "call_structured", _stop_after_choice)

    result = OrchestrateMode().execute(ctx)

    assert invoked == ["Read X"]
    assert [call["schema"] for call in runner.llm_api.calls] == (
        [] if stop_at == "failure" else ["ChildFailureDecision"]
    )
    assert result.status == "failed"
    assert result.action_result.metrics.tokens_used == 7
    (child,) = result.action_result.outputs["subtask_results"]
    assert child["status"] == "failed"
    assert child["error"] == "Unknown delegate target agent: agent.missing"


def test_continue_skips_failed_prerequisite_dependents(
    monkeypatch, orchestration_mode
) -> None:
    ctx, runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "x", "goal": "Read X"},
            {"subtask_id": "y", "goal": "Use X", "depends_on": ["x"]},
            {"subtask_id": "z", "goal": "Read Z"},
        ],
        failure_decisions=[{"disposition": "continue"}],
    )
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        return _mode_result(state, state.goal, failed=state.goal == "Read X")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = orchestration_mode.execute(ctx)

    assert invoked == ["Read X", "Read Z"]
    assert result.status == "failed"
    outputs = result.action_result.outputs
    assert outputs["child_recovery"]["disposition"] == "continue"
    assert (
        sum(call["schema"] == "ChildFailureDecision" for call in runner.llm_api.calls)
        == 1
    )
    results = outputs["subtask_results"]
    assert [(item["subtask_id"], item["status"]) for item in results] == [
        ("x", "failed"),
        ("z", "completed"),
        ("y", "skipped"),
    ]


def _delegated_pair():
    return [
        {
            "subtask_id": "x",
            "goal": "Read X",
            "inputs": {"target_agent_id": "agent.reader"},
        },
        {
            "subtask_id": "y",
            "goal": "Use X",
            "inputs": {"target_agent_id": "agent.research"},
            "depends_on": ["x"],
        },
    ]


def test_missing_completed_child_cannot_be_replayed_on_continue() -> None:
    subtasks = _delegated_pair()
    subtasks[1]["depends_on"] = []
    ctx, runner, services = _ctx(
        subtasks=subtasks, failure_decisions=[{"disposition": "continue"}]
    )
    runner.agent_registry = {"agent.reader": {"state": "healthy"}}

    class MissingSuccess:
        def merge(self, *, results, original_order):
            assert results["x"].result.status == "completed"
            assert results["y"].result.status == "failed"
            return [results["y"]]

    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(result_merger=MissingSuccess())
    )
    result = mode.execute(ctx)

    assert [call.target_agent_id for call in services.command_calls] == ["agent.reader"]
    assert result.action_result.error.code == "invalid_subtask_result"
    assert not mode.validate(ctx).should_retry
    assert not runner.llm_api.calls


@pytest.mark.parametrize("remaining", [0, 1, 2])
def test_recovery_and_synthesis_share_parent_call_budget(remaining) -> None:
    ctx, runner, services = _ctx(
        subtasks=_delegated_pair(),
        failure_decisions=[
            {"disposition": "reassign_exact", "target_agent_id": "agent.research"}
        ],
    )
    runner.agent_registry = {"agent.research": {"state": "healthy"}}
    ctx.state.llm_calls_used = ctx.state.llm_calls_max - remaining

    mode = OrchestrateMode()
    result = mode.execute(ctx)

    assert [call["schema"] for call in runner.llm_api.calls] == [
        "ChildFailureDecision",
        "_SynthesisResponse",
    ][:remaining]
    assert ctx.state.llm_calls_used == ctx.state.llm_calls_max
    if remaining == 2:
        assert result.status == "done"
        assert len(services.command_calls) == 2
    else:
        assert not services.command_calls
        assert result.status == "failed"
        assert result.action_result.error.code == "BUDGET_EXCEEDED"
        (child,) = result.action_result.outputs["subtask_results"]
        assert child["status"] == "failed"
        assert not mode.validate(ctx).should_retry


def test_continue_stops_before_exhausted_local_decision(monkeypatch) -> None:
    ctx, runner, _ = _ctx(
        subtasks=[_delegated_pair()[0], {"goal": "Z"}, {"goal": "W"}],
        failure_decisions=[{"disposition": "continue"}],
    )
    ctx.state.llm_calls_used = ctx.state.llm_calls_max - 2
    decisions = []
    decide = runner._decide

    def local_decision(*, state, **kwargs):
        decisions.append((state.goal, state.llm_calls_max))
        state.llm_calls_used += 1
        return decide(state=state, **kwargs)

    def invoke(runner, *, state, **kwargs):
        if state.goal == "Read X":
            return invoke_decision_direct(runner, state=state, **kwargs)
        return _mode_result(state, state.goal)

    monkeypatch.setattr(runner, "_decide", local_decision)
    _patch_orchestrate_child_invoke(monkeypatch, invoke)
    result = OrchestrateMode().execute(ctx)

    assert decisions == [("Z", 1)]
    assert ctx.state.llm_calls_used == ctx.state.llm_calls_max
    assert [call["schema"] for call in runner.llm_api.calls] == ["ChildFailureDecision"]
    assert result.action_result.error.code == "BUDGET_EXCEEDED"
    children = result.action_result.outputs["subtask_results"]
    assert [child["goal"] for child in children] == ["Read X", "Z"]


@pytest.mark.parametrize(
    ("remaining", "cancel"), [(0, False), (1, False), (2, False), (2, True)]
)
def test_synthesis_retry_respects_remaining_calls(
    monkeypatch, remaining, cancel
) -> None:
    ctx, runner, services = _ctx(subtasks=_delegated_pair())
    runner.agent_registry = {
        "agent.reader": {"state": "healthy"},
        "agent.research": {"state": "healthy"},
    }
    initial_calls = ctx.state.llm_calls_max - remaining
    ctx.state.llm_calls_used = initial_calls
    call_structured = runner.llm_api.call_structured

    def retry_first(**kwargs):
        response = call_structured(**kwargs)
        if len(runner.llm_api.calls) == 1:
            ctx.options.decompose_cancel_requested = cancel
            return {"_structured_retryable": True}
        return response

    monkeypatch.setattr(runner.llm_api, "call_structured", retry_first)
    mode = OrchestrateMode()
    result = mode.execute(ctx)

    assert len(services.command_calls) == 2
    expected_calls = 1 if cancel else remaining
    assert len(runner.llm_api.calls) == expected_calls
    assert ctx.state.llm_calls_used == initial_calls + expected_calls
    assert result.action_result.outputs["completed_subtasks"] == 2
    if remaining == 2 and not cancel:
        assert result.status == "done"
    else:
        assert result.status == "failed"
        assert result.action_result.error.code == (
            "orchestrate_cancelled" if cancel else "BUDGET_EXCEEDED"
        )
        validation = mode.validate(ctx)
        assert not validation.passed
        assert not validation.should_retry


@pytest.mark.parametrize(
    "blocker",
    [
        "invalid_target",
        "parent_budget",
        "child_budget",
        "approval",
        "pending_job",
        "policy",
        "uncertain_write",
    ],
)
def test_recovery_requires_safe_dispatch_and_capacity(monkeypatch, blocker) -> None:
    ctx, runner, services = _ctx(
        subtasks=_delegated_pair(),
        failure_decisions=[
            {"disposition": "reassign_exact", "target_agent_id": "agent.research"}
        ],
    )
    if blocker != "invalid_target":
        runner.agent_registry = {"agent.research": {"state": "healthy"}}
    invoked: list[str] = []

    def _invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        if blocker == "uncertain_write":
            return _mode_result(
                state, "No receipt", failed=True, outputs={"idempotency_key": "key"}
            )
        result = invoke_decision_direct(runner, state=state, **kwargs)
        if blocker == "parent_budget":
            ctx.state.budgets_remaining.a2a_calls = 0
        elif blocker == "child_budget":
            state.budgets_remaining.tokens = 0
        elif blocker == "approval":
            result.status = "waiting_user"
            state.pending_policy_approval_id = "approval-x"
        elif blocker == "pending_job":
            state.pending_jobs = [
                JobHandle(
                    task_id="job-x", command_id="x", provider="a2actl", status="running"
                )
            ]
        elif blocker == "policy":
            result.action_result.status = "blocked"
        return result

    _patch_orchestrate_child_invoke(monkeypatch, _invoke)

    result = OrchestrateMode().execute(ctx)

    assert invoked == ["Read X"]
    assert services.command_calls == []
    assert result.status == "failed"
    outputs = result.action_result.outputs
    assert outputs["child_recovery"]["outcome"] == "stopped"
    (child,) = outputs["subtask_results"]
    assert (child["subtask_id"], child["status"]) == ("x", "failed")


def test_retry_does_not_replay_a_second_failed_child(monkeypatch) -> None:
    subtasks = _delegated_pair()
    subtasks[1]["depends_on"] = []
    ctx, runner, services = _ctx(
        subtasks=subtasks, failure_decisions=[{"disposition": "retry_once"}]
    )
    invoked: list[str] = []

    def _invoke(runner, *, state, **kwargs):
        invoked.append(state.goal)
        result = invoke_decision_direct(runner, state=state, **kwargs)
        if len(invoked) == 2:
            runner.agent_registry["agent.reader"] = {"state": "healthy"}
        return result

    _patch_orchestrate_child_invoke(monkeypatch, _invoke)

    result = OrchestrateMode(failure_policy=ContinueOnErrorPolicy()).execute(ctx)

    assert invoked == ["Read X", "Use X", "Read X"]
    assert [call.target_agent_id for call in services.command_calls] == ["agent.reader"]
    assert result.status == "failed"
    children = result.action_result.outputs["subtask_results"]
    assert [(item["subtask_id"], item["status"]) for item in children] == [
        ("x", "completed"),
        ("y", "failed"),
    ]
    schemas = [call["schema"] for call in runner.llm_api.calls]
    assert schemas.count("ChildFailureDecision") == 1


def test_parallel_retry_runs_unexecuted_dependent(monkeypatch) -> None:
    ctx, runner, services = _ctx(
        subtasks=_delegated_pair(),
        failure_decisions=[{"disposition": "retry_once"}],
    )
    runner.agent_registry = {"agent.research": {"state": "healthy"}}
    attempts = []

    def _invoke(runner, *, state, **kwargs):
        attempts.append((state.goal, state.budgets_remaining.tokens))
        result = invoke_decision_direct(runner, state=state, **kwargs)
        if len(attempts) == 1:
            assert result.action_result.error.code == "DELEGATE_TARGET_INVALID"
            assert not services.command_calls
            state.budgets_remaining.tokens -= 17
            runner.agent_registry["agent.reader"] = {"state": "healthy"}
        return result

    _patch_orchestrate_child_invoke(monkeypatch, _invoke)
    mode = OrchestrateMode(
        strategy=ParallelExecutionStrategy(),
        allocator=EvenSplitBudgetAllocator(),
    )

    result = mode.execute(ctx)

    assert attempts == [("Read X", 3000), ("Read X", 2983), ("Use X", 3000)]
    assert [call.target_agent_id for call in services.command_calls] == [
        "agent.reader",
        "agent.research",
    ]
    assert ctx.state.budgets_remaining.tokens == 5983
    assert result.action_result.metrics.tokens_used == 17
    assert result.status == "done"
    assert [
        item["status"] for item in result.action_result.outputs["subtask_results"]
    ] == ["completed", "completed"]


def test_orchestrate_reassigns_failed_child_to_one_exact_target() -> None:
    ctx, runner, services = _ctx(
        subtasks=_delegated_pair(),
        failure_decisions=[
            {"disposition": "reassign_exact", "target_agent_id": "agent.research"}
        ],
    )
    runner.agent_registry = {"agent.research": {"state": "healthy"}}

    result = OrchestrateMode().execute(ctx)

    assert result.status == "done"
    commands = [
        (call.target_agent_id, call.params["goal"]) for call in services.command_calls
    ]
    assert commands == [
        ("agent.research", "Read X"),
        ("agent.research", "Use X"),
    ]
    assert result.action_result.outputs["child_recovery"] == {
        "disposition": "reassign_exact",
        "failed_subtask_id": "x",
        "target_agent_id": "agent.research",
        "outcome": "completed",
    }
    recovery_call = next(
        call
        for call in runner.llm_api.calls
        if call["schema"] == "ChildFailureDecision"
    )
    recovery_facts = json.loads(recovery_call["context"]["messages"][1]["content"])
    assert recovery_facts["available_agent_ids"] == ["agent.research"]
    assert recovery_facts["failed_subtask"]["subtask_id"] == "x"


def test_orchestrate_exact_delegate_assignment_runs_existing_delegate_path() -> None:
    ctx, runner, services = _ctx(
        subtasks=[
            {
                "subtask_id": "weather-child",
                "goal": "Ask weather specialist",
                "suggested_mode": "execution_target_delegated",
                "inputs": {
                    "target_agent_id": "agent.weather",
                    "goal": "Return a target marker.",
                    "constraints": "Use the exact marker.",
                },
            },
            {"subtask_id": "summary", "goal": "Summarize", "suggested_mode": "respond"},
        ],
        decisions=[
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="summary",
                sub_intents=["summary"],
                answer="summary",
            ),
        ],
    )
    runner.agent_registry = {"agent.weather": {"state": "healthy"}}

    result = OrchestrateMode().execute(ctx)

    assert result.status == "done"
    assert len(services.command_calls) == 1
    command = services.command_calls[0]
    assert command.target_agent_id == "agent.weather"
    assert command.params["goal"] == "Return a target marker."
    assert command.params["constraints"] == ["Use the exact marker."]
    subtask_results = result.action_result.outputs["subtask_results"]
    assert subtask_results[0]["status"] == "completed"
    assert subtask_results[0]["output"] == "team delegate marker"
    policy = ctx.state.module_state["delegation_policy"]
    assert [item["flow"] for item in policy["projections"][:2]] == [
        "orchestrate_inline",
        "a2a_sync",
    ]
    assert policy["aggregations"][-1]["aggregation"]["success_count"] == 2


def test_orchestrate_unknown_delegate_assignment_fails_structurally() -> None:
    ctx, _runner, services = _ctx(
        subtasks=[
            {
                "subtask_id": "missing-child",
                "goal": "Ask missing specialist",
                "suggested_mode": "execution_target_delegated",
                "inputs": {"target_agent_id": "agent.missing"},
            },
            {"subtask_id": "summary", "goal": "Summarize", "suggested_mode": "respond"},
        ]
    )

    result = OrchestrateMode().execute(ctx)

    assert result.status == "failed"
    assert result.action_result.status == "failed"
    assert services.command_calls == []
    subtask_results = result.action_result.outputs["subtask_results"]
    assert subtask_results == [
        {
            "subtask_id": "missing-child",
            "goal": "Ask missing specialist",
            "status": "failed",
            "mode_used": "execution_target_delegated",
            "output": "Unknown delegate target agent: agent.missing",
            "error": "Unknown delegate target agent: agent.missing",
            "tokens_used": 0,
        }
    ]
    validation = OrchestrateMode().validate(ctx)
    assert validation is not None
    assert validation.passed is False


@pytest.mark.parametrize("join", ["normal", "swapped", "stopped", "distinct_sessions"])
def test_orchestrate_code_children_use_isolated_worktrees_and_report_conflict(
    tmp_path,
    monkeypatch,
    join,
) -> None:
    repo = _git_repo(tmp_path)
    decisions = [
        ActDecision(
            confidence=0.8,
            reason_code=label,
            act_profile="general",
            execution_target=ExecutionTargetPayload(kind="local"),
            sub_intents=[label],
        )
        for label in ("patch_a", "patch_b")
    ]
    for decision in decisions:
        decision._pre_resolved_act_route = ResolvedActRoute(
            act_profile="general",
            execution_target=ExecutionTargetPayload(kind="local"),
            source="entry",
        )
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "patch-a",
                "goal": "Patch seed A",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            },
            {
                "subtask_id": "patch-b",
                "goal": "Patch seed B",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            },
        ],
        decisions=decisions,
    )
    tool_api = _WorkspaceWritingToolAPI(repo)
    runner.tool_api = tool_api
    if join == "distinct_sessions":
        ctx.state.runtime_session_id = "focus-session"
    child_profiles: list[tuple[str, str]] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del user_input, logger, depth
        child_profiles.append(
            (decision.act_profile, decision._pre_resolved_act_route.act_profile)
        )
        value = 1 if getattr(decision, "reason_code", "") == "patch_a" else 2
        runner.tool_api.execute(
            command={"tool_name": "file.write", "args": {"value": value}},
            session_id="s-decompose",
            trace_id="trace-decompose",
        )
        return _mode_result(
            state,
            f"patched:{value}",
            outputs={
                "coding.verifier_verdict": "verified_complete",
                "coding.verifier_goal_id": f"goal-{value}",
                "coding.verifier_result_count": 1,
            },
        )

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    def swapped(results):
        left, right = (item.result for item in results)
        left.child_artifact, right.child_artifact = (
            right.child_artifact,
            left.child_artifact,
        )
        return [left, right]

    def stop_at_synthesis(**kwargs):
        ctx.options.decompose_cancel_requested = True
        return {"answer": "Both children completed."}

    if join == "stopped":
        monkeypatch.setattr(runner.llm_api, "call_structured", stop_at_synthesis)
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        runner.artifactctl = ctl
        collector = SimpleNamespace(collect=swapped) if join == "swapped" else None
        result = OrchestrateMode(collector=collector).execute(ctx)

    if join in {"swapped", "stopped"}:
        assert result.status == "failed"
        assert result.action_result.error.code == (
            "invalid_subtask_result" if join == "swapped" else "orchestrate_cancelled"
        )
        children = ctx.state.module_state["worktree_children"]["children"]
        assert [child["status"] for child in children] == ["done", "done"]
        with artifact_ctl(tmp_path / ".openminion") as ctl:
            for child in children:
                review = _child_tool(ctl, child, "review")
                assert review["outputs"]["status"] == "passed"
                denied = _child_tool(ctl, child, "accept")
                assert denied["error"]["details"]["reason_code"] == "child_not_assigned"
        assert _run_git(repo, "show", ":seed.py").stdout == "VALUE = 0\n"
        assert not _run_git(repo, "status", "--porcelain").stdout
        return
    assert result.status == "done"
    seen_worktrees = [call["workspace_root"] for call in tool_api.calls]
    assert len(set(seen_worktrees)) == 2
    assert all(
        call["workspace_root"] == call["policy_workspace_root"]
        for call in tool_api.calls
    )
    assert all(
        call["workspace_root"] == call["metadata_workspace_root"]
        for call in tool_api.calls
    )
    assert all(
        call["workspace_root"] == call["metadata_cwd"] for call in tool_api.calls
    )
    assert child_profiles == [("coding", "coding"), ("coding", "coding")]
    assert tool_api.workspace_root == repo
    assert tool_api.policy.raw["workspace_root"] == str(repo)
    assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 0\n"
    bucket = ctx.state.module_state["worktree_children"]
    assert [child["subtask_id"] for child in bucket["children"]] == [
        "patch-a",
        "patch-b",
    ]
    assert all(child["touched_paths"] == ["seed.py"] for child in bucket["children"])
    assert all(child["cleaned_up"] is True for child in bucket["children"])
    assert [child["validation"]["verifier_refs"] for child in bucket["children"]] == [
        ["coding-verifier:goal-1"],
        ["coding-verifier:goal-2"],
    ]
    assert all(not Path(path).exists() for path in seen_worktrees)
    assert bucket["conflicts"] == [
        {"path": "seed.py", "subtask_ids": ["patch-a", "patch-b"]}
    ]
    public_results = result.action_result.outputs["subtask_results"]
    assert [item["child_artifact"]["subtask_id"] for item in public_results] == [
        "patch-a",
        "patch-b",
    ]
    assert all(
        item["child_artifact"]["artifact"]["status"] == "stored"
        for item in public_results
    )
    first, second = bucket["children"]
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        if join == "distinct_sessions":
            assert ctx.state.session_id != ctx.state.runtime_session_id
            for mode in ("review", "accept"):
                output = _child_tool(
                    ctl, first, mode, runtime_session_id=ctx.state.runtime_session_id
                )
                assert output["status"] == "success", output
            assert _run_git(repo, "show", ":seed.py").stdout == "VALUE = 1\n"
            return
        for mode in ("review", "reject"):
            for caller in ({"agent_id": "other-parent"}, {"trace_id": "other-trace"}):
                denied = _child_tool(ctl, first, mode, **caller)
                assert denied["status"] != "success", (mode, caller)
                assert denied["error"]["code"] == "POLICY_DENIED"
                assert "review_receipt" not in load_child_worktree_record(
                    ctl, first["record_alias"]
                )
                assert load_child_worktree_record(ctl, first["record_alias"]) == first
        for child in (first, second):
            assert _child_tool(ctl, child, "review")["outputs"]["status"] == "passed"
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        for override, reason in (
            ({"record_alias": "a2a-child:missing"}, "child_artifact_record_not_found"),
            ({"agent_id": "other-parent"}, "child_parent_mismatch"),
            ({"trace_id": "other-execution"}, "child_parent_mismatch"),
            ({"target_digest": second["target_digest"]}, "target_digest_mismatch"),
        ):
            denied = _child_tool(ctl, first, "accept", **override)
            assert _run_git(repo, "show", ":seed.py").stdout == "VALUE = 0\n", override
            assert denied["error"]["details"]["reason_code"] == reason
            assert not _run_git(repo, "status", "--porcelain").stdout
        accepted = _child_tool(ctl, first, "accept")
        assert accepted["outputs"]["status"] == "accepted"
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        duplicate = _child_tool(ctl, first, "accept")
        assert (
            duplicate["error"]["details"]["reason_code"] == "artifact_already_disposed"
        )
        conflict = _child_tool(ctl, second, "accept")
        assert conflict["error"]["details"]["reason_code"] == "dirty_affected_paths"
    assert _run_git(repo, "show", ":seed.py").stdout == "VALUE = 1\n"
    assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_child_worktree_artifact_accept_applies_complete_change_set_after_restart(
    tmp_path,
) -> None:
    repo = _git_repo(tmp_path)
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "artifact-child",
                "goal": "Create durable artifact",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            }
        ]
    )
    subtask = SubtaskSpec.model_validate(ctx.decision.subtasks[0])
    child_state = _state()
    ctx.state.runtime_session_id = "focus-session"
    artifact_root = tmp_path / ".openminion"
    with artifact_ctl(artifact_root) as ctl:
        runner.artifactctl = ctl
        lease = allocate_child_worktree(subtask=subtask, child_state=child_state)
        assert lease is not None
        (lease.worktree / "seed.py").write_text("VALUE = 9\n", encoding="utf-8")

        finalize_child_worktree(
            ctx,
            lease=lease,
            status="done",
            validation={
                "passed": True,
                "verifier_refs": ["pytest:child-artifact"],
            },
        )

        record = ctx.state.module_state["worktree_children"]["children"][0]
        assert record["session_id"] == "focus-session"
        bind_joined_worktrees(ctx, [record])
        artifact = record["artifact"]
        assert artifact["status"] == "stored"
        assert artifact["bundle_ref"].startswith("artifact://sha256/")
        assert artifact["manifest_ref"].startswith("artifact://sha256/")
        assert record["diff"]
        assert record["target_digest"] == artifact["target_digest"]
        manifest = json.loads(ctl.read_bytes(artifact["manifest_ref"]))
        assert manifest["target_digest"] == record["target_digest"]
        assert record["touched_paths"] == ["seed.py"]
        assert not Path(record["workspace"]).exists()
        assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 0\n"

        corrected_record: dict[str, Any] | None = None
        delegate_calls: list[tuple[str, str]] = []

        def _review_call(*, command, session_id, trace_id):
            nonlocal corrected_record
            del session_id, trace_id
            target = command["target_agent_id"]
            permission_mode = command["params"]["permission_mode"]
            delegate_calls.append((target, permission_mode))
            if target == "correction-agent":
                assert "Set VALUE to 10" in command["params"]["goal"]
                assert record["target_digest"] in command["params"]["goal"]
                corrected_subtask = subtask.model_copy(
                    update={
                        "subtask_id": "corrected-artifact-child",
                        "goal": "Correct reviewed child artifact",
                    }
                )
                corrected_lease = allocate_child_worktree(
                    subtask=corrected_subtask,
                    child_state=_state(),
                )
                assert corrected_lease is not None
                (corrected_lease.worktree / "seed.py").write_text(
                    "VALUE = 10\n", encoding="utf-8"
                )
                (corrected_lease.worktree / "new.txt").write_text(
                    "new file\n", encoding="utf-8"
                )
                (corrected_lease.worktree / "image.bin").write_bytes(
                    b"\x00\x01openminion"
                )
                (corrected_lease.worktree / "delete_me.txt").unlink()
                (corrected_lease.worktree / "rename_me.txt").rename(
                    corrected_lease.worktree / "renamed.txt"
                )
                finalize_child_worktree(
                    ctx,
                    lease=corrected_lease,
                    status="done",
                    validation={
                        "passed": True,
                        "verifier_refs": ["pytest:corrected-child"],
                    },
                )
                corrected_record = ctx.state.module_state["worktree_children"][
                    "children"
                ][-1]
                bind_joined_worktrees(ctx, [corrected_record])
                return {
                    "status": "success",
                    "summary": "correction complete",
                    "outputs": {
                        "child_artifact": {
                            "record_alias": corrected_record["record_alias"],
                            "target_digest": corrected_record["target_digest"],
                        }
                    },
                }

            reviewed_record = (
                corrected_record if target == "readonly-reviewer" else record
            )
            assert reviewed_record is not None
            passed = target == "readonly-reviewer"
            return {
                "status": "success",
                "summary": "review complete",
                "outputs": {
                    "child_agent_id": target,
                    "findings": []
                    if passed
                    else [
                        {
                            "priority": "P1",
                            "owner": "child patch",
                            "message": (
                                "Set VALUE to 10 and preserve the required file changes."
                            ),
                        }
                    ],
                    "passed": passed,
                    "target_digest": reviewed_record["target_digest"],
                    "verifier_refs": reviewed_record["validation"]["verifier_refs"],
                },
            }

        telemetry = _RecordingTelemetry()
        seam = A2aRuntimeDelegateAdapter(
            a2a_call=_review_call,
            parent_agent_id="parent",
            telemetryctl=telemetry,
        )
        review_ctx = SimpleNamespace(
            a2a_delegate_api=seam,
            artifactctl=ctl,
            agent_id=ctx.state.agent_id,
            trace_id=ctx.state.trace_id,
            policy=SimpleNamespace(raw={}),
            workspace=repo,
            session_id=ctx.state.session_id,
            telemetry_session_id=ctx.state.runtime_session_id,
            telemetry_turn_id="turn-review",
            telemetryctl=telemetry,
        )
        with pytest.raises(ToolRuntimeError) as denied:
            _h_task_delegate(
                {
                    "mode": "accept",
                    "child_artifact": {
                        "record_alias": record["record_alias"],
                        "review_receipt": {"passed": True},
                    },
                },
                review_ctx,
            )
        assert denied.value.details["reason_code"] == "missing_review"
        assert [event for event, _payload in telemetry.events] == [
            "agent.handoff.started",
            "agent.handoff.failed",
        ]
        assert telemetry.events[-1][1]["target_digest"] == record["target_digest"]
        assert telemetry.events[-1][1]["disposition_outcome"] == "denied"
        telemetry.events.clear()

        def _review_with(agent_id: str, record_alias: str) -> dict[str, Any]:
            return _h_task_delegate(
                {
                    "mode": "review",
                    "agent_id": agent_id,
                    "instruction": "review child artifact",
                    "review_criteria": ["no blocking findings"],
                    "repository_instructions": "AGENTS.md",
                    "child_artifact": {"record_alias": record_alias},
                },
                review_ctx,
            )

        first_review = _review_with("initial-reviewer", record["record_alias"])
        assert first_review["status"] == "correction_required"
        finding = first_review["review_receipt"]["findings"][0]["message"]
        correction = _h_task_delegate(
            {
                "mode": "sync",
                "agent_id": "correction-agent",
                "instruction": (
                    f"{finding} Correct child artifact {record['target_digest']}."
                ),
            },
            review_ctx,
        )
        assert correction["status"] == "success"
        assert corrected_record is not None
        corrected_alias = correction["outputs"]["child_artifact"]["record_alias"]
        assert corrected_alias == corrected_record["record_alias"]
        assert corrected_record["target_digest"] != record["target_digest"]
        assert corrected_record["validation"]["verifier_refs"] == [
            "pytest:corrected-child"
        ]
        assert (
            corrected_record["validation"]["target_digest"]
            == corrected_record["target_digest"]
        )
        review = _review_with("readonly-reviewer", corrected_alias)
        assert review["status"] == "passed"
        assert delegate_calls == [
            ("initial-reviewer", "readonly"),
            ("correction-agent", "ask"),
            ("readonly-reviewer", "readonly"),
        ]
        assert [
            payload["review_outcome"]
            for event, payload in telemetry.events
            if event == "agent.handoff.completed" and "review_outcome" in payload
        ] == ["correction_required", "passed"]

    with artifact_ctl(artifact_root) as ctl:
        denied = accept_child_worktree_artifact(
            repo_root=repo,
            record={
                **load_child_worktree_record(ctl, corrected_alias),
                "touched_paths": ["seed.py"],
            },
            artifactctl=ctl,
            allowed_paths=("seed.py",),
        )
        assert denied == {"ok": False, "status": "write_scope_mismatch"}
        assert (repo / "seed.py").read_text() == "VALUE = 0\n"
        assert not (repo / "new.txt").exists()
        assert not subprocess.check_output(
            ["git", "for-each-ref", "refs/openminion/child/"], cwd=repo, text=True
        ).strip()
        telemetry.events.clear()
        accepted = _h_task_delegate(
            {
                "mode": "accept",
                "workspace_root": str(tmp_path / "model-supplied-repo"),
                "child_artifact": {
                    "record_alias": corrected_alias,
                    "review_receipt": {"passed": True},
                    "validation": {"passed": True},
                },
            },
            SimpleNamespace(
                artifactctl=ctl,
                session_id=ctx.state.session_id,
                agent_id=ctx.state.agent_id,
                trace_id=ctx.state.trace_id,
                workspace=repo,
                telemetry_session_id=ctx.state.runtime_session_id,
                telemetry_turn_id="turn-accept",
                telemetryctl=telemetry,
            ),
        )
        assert accepted["ok"] is True
        assert accepted["status"] == "accepted"
        assert accepted["target_digest"] == corrected_record["target_digest"]
        assert accepted["reviewer_agent_id"] == "readonly-reviewer"
        assert accepted["verifier_refs"] == ["pytest:corrected-child"]
        assert accepted["touched_paths"] == corrected_record["touched_paths"]
        assert [event for event, _payload in telemetry.events] == [
            "agent.handoff.started",
            "agent.handoff.completed",
        ]
        assert telemetry.events[-1][1]["disposition_outcome"] == "accept"
        assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 10\n"
        assert (repo / "new.txt").read_text(encoding="utf-8") == "new file\n"
        assert (repo / "image.bin").read_bytes() == b"\x00\x01openminion"
        assert not (repo / "delete_me.txt").exists()
        assert not (repo / "rename_me.txt").exists()
        assert (repo / "renamed.txt").read_text(encoding="utf-8") == "rename me\n"

    with artifact_ctl(artifact_root) as ctl:
        persisted = load_child_worktree_record(ctl, corrected_alias)
        assert persisted["integration_status"] == "accepted"
        with pytest.raises(ToolRuntimeError) as duplicate:
            _h_task_delegate(
                {
                    "mode": "accept",
                    "child_artifact": {"record_alias": corrected_alias},
                },
                SimpleNamespace(
                    artifactctl=ctl,
                    session_id=ctx.state.session_id,
                    agent_id=ctx.state.agent_id,
                    trace_id=ctx.state.trace_id,
                    workspace=repo,
                    telemetry_session_id=ctx.state.runtime_session_id,
                    telemetry_turn_id="turn-duplicate-accept",
                    telemetryctl=telemetry,
                ),
            )
        assert duplicate.value.details["reason_code"] == "artifact_already_disposed"


def test_child_worktree_artifact_failure_preserves_recoverable_worktree(
    tmp_path, monkeypatch
) -> None:
    repo = _git_repo(tmp_path)
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "artifact-failure-child",
                "goal": "Preserve failed artifact work",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            }
        ]
    )
    subtask = SubtaskSpec.model_validate(ctx.decision.subtasks[0])
    lease = allocate_child_worktree(subtask=subtask, child_state=_state())
    assert lease is not None
    marker = lease.worktree / "new.txt"
    marker.write_text("recover me\n", encoding="utf-8")
    monkeypatch.setattr(
        "openminion.modules.brain.execution.worktree_children._artifactctl_from_context",
        lambda ctx: nullcontext(None),
    )
    try:
        record = finalize_child_worktree(ctx, lease=lease, status="done")

        assert record is not None
        assert record["artifact"]["status"] == "artifact_unavailable"
        assert record["integration_status"] == "artifact_failed"
        assert record["cleaned_up"] is False
        assert Path(record["workspace"]).exists()
        assert marker.read_text(encoding="utf-8") == "recover me\n"
    finally:
        lease.isolator.release()


def test_child_worktree_artifact_reject_leaves_parent_unchanged(tmp_path) -> None:
    repo = _git_repo(tmp_path)
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "reject-child",
                "goal": "Reject artifact",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            }
        ]
    )
    subtask = SubtaskSpec.model_validate(ctx.decision.subtasks[0])
    child_state = _state()
    artifact_root = tmp_path / ".openminion"
    with artifact_ctl(artifact_root) as ctl:
        runner.artifactctl = ctl
        lease = allocate_child_worktree(subtask=subtask, child_state=child_state)
        assert lease is not None
        (lease.worktree / "seed.py").write_text("VALUE = 5\n", encoding="utf-8")

        finalize_child_worktree(ctx, lease=lease, status="done")
        record = ctx.state.module_state["worktree_children"]["children"][0]
        bundle_ref = record["artifact"]["bundle_ref"]
        record_alias = record["record_alias"]

    telemetry = _RecordingTelemetry()
    with artifact_ctl(artifact_root) as ctl:
        rejected = _h_task_delegate(
            {
                "mode": "reject",
                "child_artifact": {"record_alias": record_alias},
            },
            SimpleNamespace(
                artifactctl=ctl,
                session_id=ctx.state.session_id,
                agent_id=ctx.state.agent_id,
                trace_id=ctx.state.trace_id,
                workspace=repo,
                telemetryctl=telemetry,
                telemetry_session_id=ctx.state.session_id,
                telemetry_turn_id="turn-reject",
            ),
        )
        rejected_ref = ctl.alias_resolve(record_alias).ref

    assert rejected == {
        "ok": True,
        "mode": "reject",
        "status": "rejected",
        "target_digest": record["target_digest"],
        "bundle_ref": bundle_ref,
        "artifact_refs": [rejected_ref],
    }
    assert [event for event, _payload in telemetry.events] == [
        "agent.handoff.started",
        "agent.handoff.completed",
    ]
    assert telemetry.events[-1][1]["disposition_outcome"] == "reject"
    assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 0\n"

    with artifact_ctl(artifact_root) as ctl:
        persisted = load_child_worktree_record(ctl, record_alias)
        assert persisted["integration_status"] == "rejected"
        assert json.loads(ctl.read_bytes(rejected_ref)) == persisted
        assert ctl.read_bytes(bundle_ref)
        with pytest.raises(ToolRuntimeError) as duplicate:
            _h_task_delegate(
                {
                    "mode": "reject",
                    "child_artifact": {"record_alias": record_alias},
                },
                SimpleNamespace(
                    artifactctl=ctl,
                    session_id=ctx.state.session_id,
                    agent_id=ctx.state.agent_id,
                    trace_id=ctx.state.trace_id,
                    workspace=repo,
                    telemetry_session_id=ctx.state.session_id,
                    telemetry_turn_id="turn-duplicate-reject",
                    telemetryctl=telemetry,
                ),
            )
        assert duplicate.value.details["reason_code"] == "artifact_already_disposed"


def test_project_child_worktree_requires_bound_cycle(tmp_path) -> None:
    child_state = _state()
    child_state.resume_task_id_hint = "project-1"
    subtask = SubtaskSpec(
        goal="Patch seed",
        inputs={"code_bearing": True, "workspace_root": str(_git_repo(tmp_path))},
    )
    with pytest.raises(ToolRuntimeError) as denied:
        allocate_child_worktree(subtask=subtask, child_state=child_state)
    assert denied.value.details["reason_code"] == "child_parent_mismatch"


def test_child_worktree_accept_blocks_stale_base_and_dirty_paths(tmp_path) -> None:
    repo = _git_repo(tmp_path)
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "blocked-child",
                "goal": "Blocked artifact",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            }
        ]
    )
    subtask = SubtaskSpec.model_validate(ctx.decision.subtasks[0])
    child_state = _state()
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        runner.artifactctl = ctl
        lease = allocate_child_worktree(subtask=subtask, child_state=child_state)
        assert lease is not None
        (lease.worktree / "seed.py").write_text("VALUE = 7\n", encoding="utf-8")
        finalize_child_worktree(
            ctx,
            lease=lease,
            status="done",
            validation={
                "passed": True,
                "verifier_refs": ["pytest:child-artifact"],
            },
        )
        record = ctx.state.module_state["worktree_children"]["children"][0]
        bind_joined_worktrees(ctx, [record])
        record["review_receipt"] = _child_tool(ctl, record, "review")["outputs"][
            "review_receipt"
        ]

        foreign = accept_child_worktree_artifact(
            repo_root=tmp_path, record=record, artifactctl=ctl
        )
        assert foreign["status"] == "child_parent_mismatch"
        (repo / "seed.py").write_text("dirty\n", encoding="utf-8")
        dirty = accept_child_worktree_artifact(
            repo_root=repo, record=record, artifactctl=ctl
        )
        assert dirty["status"] == "dirty_affected_paths"
        _run_git(repo, "checkout", "--", "seed.py")
        (repo / "other.txt").write_text("parent commit\n", encoding="utf-8")
        _run_git(repo, "add", "other.txt")
        _run_git(repo, "commit", "-m", "parent moved")

        stale = accept_child_worktree_artifact(
            repo_root=repo, record=record, artifactctl=ctl
        )

    assert stale["status"] == "stale_base"
    assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 0\n"


def test_child_worktree_accept_requires_current_review_and_passing_verifier(
    tmp_path,
) -> None:
    repo = _git_repo(tmp_path)
    ctx, runner, _services = _ctx(
        subtasks=[
            {
                "subtask_id": "reviewed-child",
                "goal": "Review exact artifact",
                "suggested_mode": "act",
                "inputs": {"code_bearing": True, "workspace_root": str(repo)},
            }
        ]
    )
    subtask = SubtaskSpec.model_validate(ctx.decision.subtasks[0])
    with artifact_ctl(tmp_path / ".openminion") as ctl:
        runner.artifactctl = ctl
        lease = allocate_child_worktree(subtask=subtask, child_state=_state())
        assert lease is not None
        (lease.worktree / "seed.py").write_text("VALUE = 11\n", encoding="utf-8")
        finalize_child_worktree(
            ctx,
            lease=lease,
            status="done",
            validation={
                "passed": True,
                "verifier_refs": ["pytest:child-artifact"],
            },
        )
        record = ctx.state.module_state["worktree_children"]["children"][0]
        bind_joined_worktrees(ctx, [record])
        record["review_receipt"] = _child_tool(
            ctl, record, "review", reviewer_agent_id="reviewer-1"
        )["outputs"]["review_receipt"]

        record["review_receipt"]["passed"] = False
        requested_correction = accept_child_worktree_artifact(
            repo_root=repo, record=record, artifactctl=ctl
        )
        assert requested_correction["status"] == "review_failed"

        record["review_receipt"]["passed"] = True
        record["review_receipt"]["target_digest"] = "stale-digest"
        stale = accept_child_worktree_artifact(
            repo_root=repo, record=record, artifactctl=ctl
        )
        assert stale["status"] == "stale_review"

        record["review_receipt"] = _child_tool(
            ctl, record, "review", reviewer_agent_id="reviewer-2"
        )["outputs"]["review_receipt"]
        record["validation"]["passed"] = False
        failed = accept_child_worktree_artifact(
            repo_root=repo, record=record, artifactctl=ctl
        )
        assert failed["status"] == "verification_failed"

        record["validation"]["passed"] = True
        accepted = accept_child_worktree_artifact(
            repo_root=repo, record=record, artifactctl=ctl
        )

    assert accepted["status"] == "accepted"
    assert accepted["reviewer_agent_id"] == "reviewer-2"
    assert (repo / "seed.py").read_text(encoding="utf-8") == "VALUE = 11\n"


def test_orchestrate_read_only_child_does_not_allocate_worktree(monkeypatch) -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"subtask_id": "read-a", "goal": "Read A", "suggested_mode": "act"},
            {"subtask_id": "read-b", "goal": "Read B", "suggested_mode": "respond"},
        ],
        decisions=[
            ActDecision(
                confidence=0.8,
                reason_code="read_a",
                act_profile="general",
                execution_target=ExecutionTargetPayload(kind="local"),
                sub_intents=["read-a"],
            ),
            RespondDecision(
                respond_kind="answer",
                confidence=0.8,
                reason_code="read_b",
                sub_intents=["read-b"],
                answer="read",
            ),
        ],
    )

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, user_input, logger, depth
        assert "worktree_children" not in state.module_state
        return _mode_result(state, "read-only")

    _patch_orchestrate_child_invoke(monkeypatch, _fake_invoke)

    result = OrchestrateMode().execute(ctx)

    assert result.status == "done"
    assert "worktree_children" not in ctx.state.module_state


def test_decompose_prepare_rejects_subtask_count_over_limit() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[{"goal": f"Task {index}"} for index in range(6)]
    )

    preparation = OrchestrateMode().prepare(ctx)

    assert preparation.mode_result is not None
    assert "at most 5 subtasks" in str(preparation.mode_result.message)


def test_decompose_prepare_rejects_unrepresentable_dependency_fan_in() -> None:
    predecessors = [
        {"subtask_id": f"dependency-{index}", "goal": f"Task {index}"}
        for index in range(19)
    ]
    ctx, _runner, _services = _ctx(
        subtasks=[
            *predecessors,
            {
                "subtask_id": "final",
                "goal": "Combine dependencies",
                "depends_on": [item["subtask_id"] for item in predecessors],
            },
        ]
    )
    mode = OrchestrateMode()
    mode._max_subtasks = 20

    preparation = mode.prepare(ctx)

    assert preparation.mode_result is not None
    assert "dependency identifiers exceed" in str(preparation.mode_result.message)
    assert ctx.state.child_task_order == []


def test_decompose_prepare_falls_back_from_decompose_suggested_mode() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {"goal": "Nested", "suggested_mode": "decompose"},
            {"goal": "Other"},
        ]
    )

    preparation = OrchestrateMode().prepare(ctx)

    assert preparation.mode_result is None
    subtasks = ctx.decision.subtasks
    # "decompose" is an unknown mode — should fall back to "act"
    assert subtasks[0].suggested_mode in ("act", None, "")


def test_decompose_prepare_accepts_legacy_subtask_ids_and_drops_nested_trees() -> None:
    ctx, _runner, _services = _ctx(
        subtasks=[
            {
                "intent_id": "research",
                "description": "Research current travel requirements",
                "kind": "research",
            },
            {
                "id": "1",
                "goal": "Plan Tokyo days",
                "subtasks": [{"id": "1.1", "goal": "Nested detail"}],
            },
        ]
    )

    preparation = OrchestrateMode().prepare(ctx)

    assert preparation.mode_result is None
    assert [item.subtask_id for item in ctx.decision.subtasks] == ["research", "1"]
    assert [item.goal for item in ctx.decision.subtasks] == [
        "Research current travel requirements",
        "Plan Tokyo days",
    ]
    assert all(isinstance(item, SubtaskSpec) for item in ctx.decision.subtasks)


def test_decompose_payload_rejects_empty_or_single_subtask_lists() -> None:
    with pytest.raises(Exception):
        DecomposePayload(subtasks=[])
    with pytest.raises(Exception):
        DecomposePayload(subtasks=[SubtaskSpec(goal="Only one")])


def test_mode_profile_config_serializes_with_decompose_fields() -> None:
    config = ModeProfileConfig(max_subtasks=3, max_decompose_depth=1, enabled=True)
    dumped = config.model_dump(mode="python")
    loaded = ModeProfileConfig.model_validate(dumped)

    assert loaded.max_subtasks == 3
    assert loaded.max_decompose_depth == 1
    assert loaded.enabled is True


def test_orchestrate_mode_applies_shared_budget_fields() -> None:
    mode = OrchestrateMode()
    mode.apply_mode_config(
        config=ModeProfileConfig(
            parallel_enabled=True,
            parallel_writes_enabled=True,
            max_parallel_workers=4,
            max_subtasks=6,
            max_decompose_depth=2,
        ),
        runner=None,
        profile=None,
    )

    assert mode._parallel_enabled is True
    assert mode._parallel_writes_enabled is True
    assert mode._max_parallel_workers == 4
    assert mode._max_subtasks == 6
    assert mode._max_decompose_depth == 2


def test_orchestrate_registration_is_internal_only_and_schema_keeps_subtasks() -> None:
    available = available_routes()
    schema = DecisionAdapter.json_schema()

    assert available == ["act", "respond"]
    assert get_route_descriptor("orchestrate") is None
    assert "subtasks" in schema["properties"]


def test_decision_schema_compat_bridge_rewrites_plan_to_act_orchestrate() -> None:
    decision = DecisionAdapter.validate_python(
        {
            "mode": "plan",
            "confidence": 0.9,
            "reason_code": "compat_test",
            "subtasks": [{"goal": "first"}, {"goal": "second"}],
        }
    )

    assert decision.mode == "act"
    assert decision.act_profile == "orchestrate"
    assert len(decision.subtasks) == 2
