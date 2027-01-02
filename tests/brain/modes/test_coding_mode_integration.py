"""Coding-mode integration tests."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
import json
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from openminion.modules.brain.loop.strategies.coding import CodingMode
from openminion.modules.brain.loop.strategies.coding import runtime as coding_runtime
from openminion.modules.brain.loop.strategies.coding.contracts import (
    CODING_ALLOWED_TOOLS,
)
from openminion.modules.brain.loop.strategies.coding.loop_state import CodingLoopState
from openminion.modules.brain.loop.tools import (
    ADAPTIVE_TERM_CIRCULAR_PATTERN,
    AdaptiveToolLoopOutcome,
    AdaptiveToolLoopState,
)
from openminion.modules.brain.loop.tools.confirmation import (
    attach_confirmation_replay_queue,
    confirmation_required_user_message,
)
from openminion.modules.brain.loop.tools.runtime import _exec_run_description
from openminion.modules.brain.loop.tools.contracts import PreparedToolDispatch
from openminion.modules.brain.loop.strategies.coding.verification import (
    CODING_VERIFIER_VERDICT_BUDGET_EXHAUSTED,
    CODING_VERIFIER_VERDICT_COMPLETE,
    CODING_VERIFIER_VERDICT_INCOMPLETE,
    coerce_coding_verifier_verdict,
    evaluate_coding_verifier,
    serialize_verifier_candidate,
)
from openminion.modules.brain.execution.loop_contracts import (
    ExecutionContext,
    ExecutionResult,
)
from openminion.modules.brain.constants import (
    BRAIN_ACT_PROFILE_GENERAL,
    BRAIN_INTERNAL_MODE_ACT_ADAPTIVE,
)
from openminion.modules.brain.schemas import (
    ActionError,
    ActionResult,
    AskUserCommand,
    ArtifactRef,
    BudgetCounters,
    Deliverable,
    Goal,
    ModeProfileConfig,
    SuccessCriterion,
    ToolCommand,
    WorkingState,
    new_uuid,
)
from openminion.modules.brain.schemas.closure import ClosureJudgment
from openminion.modules.brain.adapters.session import LocalSessionStore
from openminion.modules.brain.tools.executor.command_executor import (
    RunnerCommandExecutor,
)
from openminion.modules.brain.tools.executor import CommandExecutionOutcome
from openminion.modules.llm.schemas import LLMRequest, LLMResponse, ToolCall, UsageInfo
from openminion.modules.session import SQLiteSessionStore
from openminion.modules.brain.execution.worktree_children import child_verifier_evidence
from openminion.modules.brain.runtime.reconciliation import (
    apply_plan_reconciliation_to_judgment,
    evaluate_plan_reconciliation,
)
from openminion.modules.llm.transcript import validate_tool_transcript
from openminion.services.runtime.turn_input import TurnInputIntent, TurnInputQueue
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.runtime.policy import Policy

_PLANNER_CONTEXT_TOOLS = frozenset(
    {"code.repo_index", "code.repo_map", "code.symbol_find"}
)


def test_coding_loop_state_telemetry_preserves_tool_results_for_closure() -> None:
    loop = CodingLoopState(
        scratchpad={
            "tool_schema_shortlisting.candidate_count": 19,
            "tool_schema_shortlisting.active_count": 7,
            "tool_schema_shortlisting.inactive_tools": ["web.fetch"],
            "tool_schema_shortlisting.requested_tools": ["web.fetch"],
            "adaptive.tool_results": [
                {
                    "tool_name": "file.write",
                    "verified": True,
                    "data": {"path": "demo/pyproject.toml", "bytes_written": 128},
                },
                {
                    "tool_name": "exec.run",
                    "verified": True,
                    "data": {"argv": ["pytest", "-q"], "exit_code": 0},
                },
            ],
        }
    )

    payload = loop.telemetry_payload(frozenset({"file.write", "exec.run"}))

    assert payload["tool_execution_count"] == 2
    assert payload["tool_verified"] is True
    assert payload["tool_schema_shortlisting.candidate_count"] == 19
    assert payload["tool_schema_shortlisting.active_count"] == 7
    assert payload["tool_schema_shortlisting.inactive_tools"] == ["web.fetch"]
    assert payload["tool_schema_shortlisting.requested_tools"] == ["web.fetch"]
    assert payload["tool_results"][0]["data"]["path"] == "demo/pyproject.toml"
    assert payload["tool_results"][1]["data"]["exit_code"] == 0


def _patch_child_dispatch(monkeypatch, fake_invoke) -> None:
    monkeypatch.setattr(
        "openminion.modules.brain.loop.strategies.coding.handler.invoke_decision_direct",
        lambda runner, *, state, decision, user_input, logger, depth=0: fake_invoke(
            runner,
            state=state,
            decision=decision,
            user_input=user_input,
            logger=logger,
            depth=depth,
        ),
    )


# Fakes


@dataclass
class _FakeLLMClient:
    """Fake LLMClient that returns responses from a queue."""

    responses: list[LLMResponse] = field(default_factory=list)
    calls: list[Any] = field(default_factory=list)
    _index: int = 0

    def complete(self, messages, tools=None, **overrides) -> LLMResponse:
        self.calls.append(
            {"messages": messages, "tools": tools, "overrides": overrides}
        )
        if self._index < len(self.responses):
            resp = self.responses[self._index]
            self._index += 1
            return resp
        # Default: final text with no tool calls
        return LLMResponse(
            ok=True,
            provider="fake",
            model=overrides.get("model", "fake-model"),
            output_text="done",
        )


@dataclass
class _FakeCommandExecutor:
    """Fake CommandExecutor; records calls and returns preset outcomes."""

    outcomes: list[CommandExecutionOutcome] = field(default_factory=list)
    calls: list[Any] = field(default_factory=list)
    context_calls: list[Any] = field(default_factory=list)
    _index: int = 0
    include_reflect_values: list[bool] = field(default_factory=list)

    def prepare_tool_dispatch(
        self, *, state, command, logger, include_reflect=True
    ) -> PreparedToolDispatch:
        del logger, include_reflect
        return PreparedToolDispatch(
            approved_command=command,
            original_command=command,
            command_id=command.command_id,
            tool_name=command.tool_name,
            validated_args=dict(command.args),
            session_id=state.session_id,
            trace_id=state.trace_id,
            agent_id=state.agent_id,
            lineage={},
            permission_mode=state.permission_mode,
            payload={},
        )

    def execute_command(
        self,
        *,
        state: WorkingState,
        command: Any,
        logger: Any,
        preapproved: bool = False,
        approve_only: bool = False,
        include_reflect: bool = True,
    ) -> CommandExecutionOutcome:
        tool_name = str(getattr(command, "tool_name", "") or "").strip()
        if tool_name == "code.repo_index":
            self.context_calls.append(command)
            return CommandExecutionOutcome(
                approved_command=command,
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="repo index",
                    outputs={
                        "repo_index": {
                            "root": "/workspace",
                            "files": [
                                {
                                    "path": "src/auth.py",
                                    "language": "python",
                                    "top_level_symbols": ["AuthService"],
                                    "imports": ["time"],
                                }
                            ],
                            "symbols": [
                                {
                                    "name": "AuthService",
                                    "kind": "class",
                                    "file": "src/auth.py",
                                    "start_line": 1,
                                    "end_line": 20,
                                }
                            ],
                            "imports": [
                                {
                                    "importer": "src/auth.py",
                                    "module": "time",
                                    "imported_names": [],
                                }
                            ],
                        }
                    },
                ),
            )
        if tool_name == "code.repo_map":
            self.context_calls.append(command)
            return CommandExecutionOutcome(
                approved_command=command,
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="repo map",
                    outputs={"repo_map": "src/\n  auth.py :: AuthService"},
                ),
            )
        if tool_name == "code.symbol_find":
            self.context_calls.append(command)
            symbol = str(getattr(command, "args", {}).get("symbol", "") or "")
            return CommandExecutionOutcome(
                approved_command=command,
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary=f"found {symbol}",
                    outputs={
                        "matches": [
                            {
                                "file": "src/auth.py",
                                "start_line": 10,
                                "end_line": 24,
                                "kind": "class",
                            }
                        ]
                    },
                ),
            )
        self.calls.append(command)
        self.include_reflect_values.append(include_reflect)
        if self._index < len(self.outcomes):
            outcome = self.outcomes[self._index]
            self._index += 1
            return outcome
        outputs = {"content": "file content"}
        artifact_refs: list[ArtifactRef] = []
        if tool_name == "exec.run":
            outputs = {"report": "ok"}
            artifact_refs = [ArtifactRef(ref="runtime://exec-run.txt")]
        return CommandExecutionOutcome(
            approved_command=command,
            action_result=ActionResult(
                command_id=new_uuid(),
                status="success",
                summary="ok",
                outputs=outputs,
                artifact_refs=artifact_refs,
            ),
        )

    def advance_after_action(
        self, *, state, action_result, force_replan=False, logger=None
    ):
        pass


@dataclass
class _TimedCommandExecutor(_FakeCommandExecutor):
    delays_by_path: dict[str, float] = field(default_factory=dict)
    call_windows: list[tuple[str, float, float]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def execute_command(
        self,
        *,
        state: WorkingState,
        command: Any,
        logger: Any,
        preapproved: bool = False,
        approve_only: bool = False,
        include_reflect: bool = True,
    ) -> CommandExecutionOutcome:
        del preapproved, approve_only
        tool_name = str(getattr(command, "tool_name", "") or "").strip()
        if tool_name in _PLANNER_CONTEXT_TOOLS:
            return super().execute_command(
                state=state,
                command=command,
                logger=logger,
                include_reflect=include_reflect,
            )
        path = str(getattr(command, "args", {}).get("path", "") or "")
        started = time.monotonic()
        delay = float(self.delays_by_path.get(path, 0.0) or 0.0)
        if delay > 0:
            time.sleep(delay)
        result = super().execute_command(
            state=state,
            command=command,
            logger=logger,
            include_reflect=include_reflect,
        )
        finished = time.monotonic()
        with self._lock:
            self.call_windows.append((path, started, finished))
        return result


@dataclass
class _FakeServices:
    statuses: list[dict[str, Any]] = field(default_factory=list)
    runner: Any = None
    closure_judgment: ClosureJudgment | None = None
    closure_disposition: str | None = None

    def save_state(self, *, state: WorkingState) -> None:
        pass

    def emit_phase_status(self, *, state: WorkingState, **kwargs) -> None:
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
    ) -> Any:
        state.status = status
        del kind
        return SimpleNamespace(
            session_id=state.session_id,
            status=status,
            message=message,
            working_state=state,
            action_result=action_result,
        )

    def direct_response(self, *, user_input, decision):
        return ""

    def plan(self, **kwargs):
        raise AssertionError("coding mode should not call plan()")

    def approve_command(self, *, state, command, logger):
        return command

    def act_command(self, *, state, command, logger):
        return ActionResult(command_id=new_uuid(), status="success", summary="ok"), None

    def assess_plan_feasibility(self, **kwargs):
        return None

    def evaluate_meta(self, **kwargs):
        return None

    def apply_meta_directive(self, **kwargs):
        pass

    def meta_override_response(self, **kwargs):
        return None

    def meta_tool_restriction_reason(self, **kwargs):
        return None

    def command_has_side_effects(self, *, command):
        return True

    def resolve_verification_mode(self, *, current, candidate):
        return candidate if candidate is not None else current

    def verify(self, **kwargs):
        return True

    def improve(self, **kwargs):
        pass

    def compact(self, **kwargs):
        pass

    def evaluate_turn_closure(self, **kwargs) -> ClosureJudgment:
        if self.closure_judgment is not None:
            return self.closure_judgment
        return ClosureJudgment(satisfied=True, next_action="close")

    def apply_closure_judgment(self, *, state, judgment) -> str:
        del state, judgment
        if self.closure_disposition is not None:
            return self.closure_disposition
        return "close"

    def extract_success_memories(self, **kwargs) -> list[str]:
        return []

    def create_task(self, **kwargs):
        del kwargs
        return SimpleNamespace(task_id="coding-task-1")

    def get_task(self, **kwargs):
        return None

    def list_open_tasks_for_session(self, **kwargs):
        return []

    def save_checkpoint(self, **kwargs):
        pass

    def get_latest_checkpoint(self, **kwargs):
        return None

    def list_checkpoints(self, **kwargs):
        return []

    def update_task_progress(self, **kwargs):
        pass

    def transition_task(self, **kwargs):
        pass


def _state(
    tool_calls: int = 10,
    tokens: int = 50000,
    llm_calls_max: int = 20,
) -> WorkingState:
    return WorkingState(
        session_id="s-coding",
        agent_id="test-agent",
        goal="inspect the repo",
        budgets_remaining=BudgetCounters(
            ticks=20,
            tool_calls=tool_calls,
            a2a_calls=0,
            tokens=tokens,
            time_ms=120000,
        ),
        llm_calls_max=llm_calls_max,
    )


def _llm_adapter(client: _FakeLLMClient) -> Any:
    return SimpleNamespace(client=client)


def _coding_runtime_schemas() -> list[dict[str, Any]]:
    return [
        {"name": name, "parameters": {"type": "object"}}
        for name in CODING_ALLOWED_TOOLS
    ]


@pytest.fixture(autouse=True)
def _registered_coding_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        coding_runtime,
        "collect_runtime_tool_schemas",
        lambda _runner, *, metadata=None: _coding_runtime_schemas(),
    )


def _decision() -> Any:
    return SimpleNamespace(
        mode="coding",
        confidence=0.9,
        reason_code="coding_task",
        sub_intents=[],
        rationale="",
        question=None,
        answer=None,
        objective="inspect repo",
        success_criteria={},
    )


def _ctx(
    llm_client: _FakeLLMClient,
    executor: _FakeCommandExecutor,
    state: WorkingState | None = None,
    services: _FakeServices | None = None,
    user_input: str = "find where auth is implemented",
) -> ExecutionContext:
    services = services or _FakeServices()
    if services.runner is None:
        services.runner = SimpleNamespace(
            tool_api=SimpleNamespace(),
            turn_input_queue=None,
        )
    elif not hasattr(services.runner, "turn_input_queue"):
        services.runner.turn_input_queue = None
    return ExecutionContext(
        state=state or _state(),
        decision=_decision(),
        user_input=user_input,
        logger=MagicMock(),
        options=SimpleNamespace(profile=None),
        llm_adapter=_llm_adapter(llm_client),
        command_executor=executor,
        _services=services,
    )


def _plan_response(payload: str) -> LLMResponse:
    return LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        output_text=payload,
        finish_reason="stop",
    )


def _read_only_plan_response() -> LLMResponse:
    return _plan_response(
        json.dumps(
            {
                "goal": "inspect the workspace",
                "phases": [{"name": "implement", "status": "active"}],
                "current_phase": "implement",
                "requires_file_change": False,
            }
        )
    )


def _coding_resume_payload() -> dict[str, Any]:
    verifier_command = ToolCommand(
        title="Run tests",
        tool_name="exec.run",
        args={"argv": ["pytest", "-q"]},
        verification_target_kind="criterion",
        verification_target_id="criterion-1",
    )
    verifier_result = ActionResult(
        command_id=new_uuid(),
        status="success",
        summary="tests passed",
        outputs={"report": "ok"},
        artifact_refs=[ArtifactRef(ref="runtime://pytest-report.txt")],
    )
    deliverable_command = ToolCommand(
        title="Read report",
        tool_name="file.read",
        args={"path": "pytest-report.txt"},
        verification_target_kind="deliverable",
        verification_target_id="deliverable-1",
    )
    deliverable_result = verifier_result.model_copy(
        update={"command_id": deliverable_command.command_id},
        deep=True,
    )
    verifier_payload = serialize_verifier_candidate(
        command=verifier_command,
        action_result=verifier_result,
    )
    deliverable_payload = serialize_verifier_candidate(
        command=deliverable_command,
        action_result=deliverable_result,
    )
    return {
        "messages": [
            {
                "role": "user",
                "content": "fix the parser",
                "meta": {},
            }
        ],
        "iteration": 1,
        "llm_calls": 1,
        "tool_calls_made": ["exec.run"],
        "total_tool_calls": 1,
        "termination_reason": "final_text",
        "seen_signatures": [],
        "coding_plan": {
            "goal": "fix the parser",
            "phases": [
                {
                    "name": "plan",
                    "status": "done",
                    "steps": ["restate the target"],
                    "output": "parser plan",
                },
                {
                    "name": "implement",
                    "status": "done",
                    "steps": ["edit parser"],
                    "output": "patched parser",
                },
                {
                    "name": "verify",
                    "status": "active",
                    "steps": ["run tests"],
                    "output": "",
                },
            ],
            "current_phase": "verify",
            "scratchpad": [],
            "completed_steps": [],
            "open_issues": [],
            "subtasks": [],
            "verifier_goal": _coding_verifier_goal().model_dump(mode="json"),
        },
        "scratchpad": {
            "coding.plan_phases_executed": ["plan", "implement", "verify"],
            "coding.current_phase": "verify",
            "coding.open_issues_count": 0,
            "coding.last_verifier_candidate": verifier_payload,
            "coding.verifier_candidates": {
                "criterion:criterion-1": verifier_payload,
                "deliverable:deliverable-1": deliverable_payload,
            },
        },
    }


def _coding_verifier_goal() -> Goal:
    return Goal(
        goal_id="coding-goal-1",
        description="Confirm the coding task produced structured proof.",
        success_criteria=[
            SuccessCriterion(
                criterion_id="criterion-1",
                description="verification command produced structured evidence",
                structural_check="structured_evidence_present",
            )
        ],
        deliverables=[
            Deliverable(
                deliverable_id="deliverable-1",
                description="verification artifact produced",
                verification_hint="artifact_presence",
            )
        ],
    )


def _bound_verification_tool_calls() -> list[ToolCall]:
    return [
        ToolCall(
            id="tc-verify-criterion",
            name="exec.run",
            arguments={
                "argv": ["pytest", "-q"],
                "verification_target_kind": "criterion",
                "verification_target_id": "criterion-1",
            },
        ),
        ToolCall(
            id="tc-verify-deliverable",
            name="exec.run",
            arguments={
                "argv": ["python", "-m", "pytest", "-q"],
                "verification_target_kind": "deliverable",
                "verification_target_id": "deliverable-1",
            },
        ),
    ]


def _typed_verifier_failure_summary() -> str:
    return (
        "Typed verifier did not confirm coding completion: "
        "Structural verify(...) reported failure.; "
        "Missing artifact_refs for artifact_presence verifier."
    )


def _subtask_plan_response(
    *,
    first_target: str = "src/a.py",
    second_target: str = "src/b.py",
) -> LLMResponse:
    return _plan_response(
        f"""
        {{
          "goal": "split work",
          "phases": [
            {{"name": "implement", "status": "active", "steps": ["fan out subtasks"], "output": ""}},
            {{"name": "verify", "status": "pending", "steps": ["run tests"], "output": ""}}
          ],
          "current_phase": "implement",
          "scratchpad": [],
          "completed_steps": [],
          "open_issues": [],
          "verifier_goal": {json.dumps(_coding_verifier_goal().model_dump(mode="json"))},
          "subtasks": [
            {{"goal": "patch alpha", "target_files": ["{first_target}"], "success_criteria": "alpha done", "status": "pending"}},
            {{"goal": "patch beta", "target_files": ["{second_target}"], "success_criteria": "beta done", "status": "pending"}}
          ]
        }}
        """
    )


# Happy path: one tool call then final text


def test_coding_loop_single_tool_then_final_text() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            # First call: LLM requests file.read
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1", name="file.read", arguments={"path": "/src/auth.py"}
                    )
                ],
                finish_reason="tool_calls",
            ),
            # Second call: final answer
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="Auth is implemented in /src/auth.py",
                finish_reason="stop",
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)
    result = handler.execute(ctx)

    assert result.status == "done"
    assert "auth.py" in (result.message or "")
    # Tool was called exactly once
    assert len(executor.calls) == 1
    assert executor.calls[0].tool_name == "file.read"
    # include_reflect was False for every tool call
    assert all(not v for v in executor.include_reflect_values)
    # One planning call plus the tool and final-answer calls.
    assert len(llm_client.calls) == 3
    initial_tool_names = [spec.name for spec in llm_client.calls[1]["tools"]]
    assert initial_tool_names == [
        "file.list_dir",
        "file.read",
        "file.write",
        "code.grep",
        "code.patch",
        "exec.run",
        "exec.poll",
        "tool.request",
        "plan",
    ]
    assert (
        handler._loop_state.scratchpad["tool_schema_shortlisting.candidate_count"] == 19
    )
    assert handler._loop_state.scratchpad["tool_schema_shortlisting.active_count"] == 7


def test_coding_loop_delivers_steering_after_seeded_tool_before_next_call() -> None:
    state = _state().model_copy(update={"trace_id": "trace-steering"})
    queue_ids = iter(("steer-1", "steer-2"))
    queue = TurnInputQueue(id_factory=lambda: next(queue_ids))
    for text in ("Inspect the parser too.", "Keep the patch minimal."):
        queue.enqueue(
            session_id=state.session_id,
            agent_id=state.agent_id,
            text=text,
            intent=TurnInputIntent.STEER_CURRENT,
            steer_supported=True,
            target_trace_id=state.trace_id,
        )
    session_api = MagicMock()
    services = _FakeServices(
        runner=SimpleNamespace(
            tool_api=SimpleNamespace(),
            turn_input_queue=queue,
            session_api=session_api,
        )
    )
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    ctx = _ctx(
        llm_client,
        _FakeCommandExecutor(),
        state=state,
        services=services,
    )
    ctx.decision._entry_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="steer-read",
                name="file.read",
                arguments={"path": "src/auth.py"},
            )
        ],
        finish_reason="tool_calls",
    )

    result = CodingMode().execute(ctx)

    assert result.status == "done"
    final_messages = llm_client.calls[1]["messages"]
    assert [
        message.content
        for message in final_messages
        if message.meta.get("turn_input_intent") == "steer_current"
    ] == ["Inspect the parser too.", "Keep the patch minimal."]
    tool_index = next(
        index for index, message in enumerate(final_messages) if message.role == "tool"
    )
    steering_index = next(
        index
        for index, message in enumerate(final_messages)
        if message.content == "Inspect the parser too."
    )
    assert tool_index < steering_index
    assert {
        entry.status.value for entry in queue.list_entries(session_id=state.session_id)
    } == {"completed"}
    session_api.emit_canonical_event.assert_called_once()
    assert session_api.emit_canonical_event.call_args.args[1] == (
        "turn_input.steer_applied"
    )


def test_coding_loop_consumes_entry_response_once_across_phases() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                json.dumps(
                    {
                        "goal": "inspect auth",
                        "phases": [
                            {"name": "explore", "status": "active"},
                            {"name": "plan", "status": "pending"},
                        ],
                        "current_phase": "explore",
                    }
                )
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="explore complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="plan complete",
                finish_reason="stop",
            ),
        ]
    )
    ctx = _ctx(llm_client, executor)
    ctx.decision._entry_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="entry-read",
                name="file.read",
                arguments={"path": "src/auth.py"},
            )
        ],
        finish_reason="tool_calls",
    )

    result = CodingMode().execute(ctx)

    assert result.status == "done"
    assert [call.tool_name for call in executor.calls] == ["file.read"]
    assert len(llm_client.calls) == 3


def test_coding_loop_exec_run_cmd_alias_reaches_final_text() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-exec",
                        name="exec.run",
                        arguments={"cmd": "pytest -q tests/test_report.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="fixed and verified",
                finish_reason="stop",
            ),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor))

    assert result.status == "done"
    assert result.message == "fixed and verified"
    assert len(executor.calls) == 1
    assert executor.calls[0].tool_name == "exec.run"
    assert executor.calls[0].args["cmd"] == "pytest -q tests/test_report.py"


def test_coding_loop_preserves_tool_transcript_shape_for_follow_up_round() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1", name="file.read", arguments={"path": "/src/auth.py"}
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)

    result = handler.execute(ctx)

    assert result.status == "done"
    second_call_messages = llm_client.calls[2]["messages"]
    tool_message = next(
        message for message in reversed(second_call_messages) if message.role == "tool"
    )
    assert tool_message.role == "tool"
    assert "tool_name" not in tool_message.meta
    assert tool_message.tool_call_id == "tc-1"
    assert tool_message.content == (
        '{"status": "success", "summary": "ok", "outputs": {"content": "file content"}}'
    )


def test_coding_loop_executes_all_plan_phases_in_order() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                json.dumps(
                    {
                        "goal": "inspect auth",
                        "phases": [
                            {
                                "name": "explore",
                                "status": "active",
                                "steps": ["inspect files"],
                                "output": "",
                            },
                            {
                                "name": "plan",
                                "status": "pending",
                                "steps": ["choose edits"],
                                "output": "",
                            },
                            {
                                "name": "implement",
                                "status": "pending",
                                "steps": ["apply edits"],
                                "output": "",
                            },
                            {
                                "name": "verify",
                                "status": "pending",
                                "steps": ["run tests"],
                                "output": "",
                            },
                        ],
                        "current_phase": "explore",
                        "scratchpad": [],
                        "completed_steps": [],
                        "open_issues": [],
                        "subtasks": [],
                        "verifier_goal": _coding_verifier_goal().model_dump(
                            mode="json"
                        ),
                    }
                )
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="explore complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="plan complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-write",
                        name="file.write",
                        arguments={
                            "path": "src/auth.py",
                            "content": "class AuthService:\n    pass\n",
                        },
                    ),
                    ToolCall(
                        id="tc-run",
                        name="exec.run",
                        arguments={"argv": ["pytest", "-q"]},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=_bound_verification_tool_calls(),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="verification complete",
                finish_reason="stop",
            ),
        ]
    )
    services = _FakeServices()

    result = CodingMode().execute(_ctx(llm_client, executor, services=services))

    assert result.status == "done"
    assert result.message == "verification complete"
    assert result.action_result is not None
    assert result.action_result.outputs["coding.plan_phases_executed"] == [
        "explore",
        "plan",
        "implement",
        "verify",
    ]
    phase_updates = [
        status.get("detail_text")
        for status in services.statuses
        if status.get("source_phase") == "coding.plan"
    ]
    assert "[act:coding] phase: explore" in phase_updates
    assert "[act:coding] phase: plan" in phase_updates
    assert "[act:coding] phase: implement" in phase_updates
    assert "[act:coding] phase: verify" in phase_updates
    for call in llm_client.calls[1:]:
        directories = [
            message
            for message in call["messages"]
            if message.role == "system"
            and message.meta.get("tool_schema_shortlisting") == "inactive_directory"
        ]
        assert len(directories) <= 1


def test_coding_loop_fails_closed_when_plan_json_is_invalid() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response("{not valid json"),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor))

    assert result.status == "error"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "coding_plan_invalid"
    assert executor.calls == []


def test_coding_loop_rejects_planner_tool_calls_before_tool_execution() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response("{not valid json"),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-read",
                        name="file.read",
                        arguments={"path": "src/auth.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor))

    assert result.status == "error"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "coding_plan_invalid"
    assert executor.calls == []


def test_coding_loop_fails_closed_on_invalid_phase_order() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                """
                {
                  "goal": "inspect auth",
                  "phases": [
                    {"name": "explore", "status": "active", "steps": [], "output": ""},
                    {"name": "implement", "status": "pending", "steps": [], "output": ""}
                  ],
                  "current_phase": "explore",
                  "scratchpad": [],
                      "completed_steps": [],
                      "open_issues": [],
                      "subtasks": []
                }
                """
            ),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor))

    assert result.status == "error"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "coding_plan_invalid"


def test_coding_loop_enters_verify_then_runs_bound_verifiers() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                json.dumps(
                    {
                        "goal": "inspect auth",
                        "phases": [
                            {
                                "name": "implement",
                                "status": "active",
                                "steps": ["edit"],
                                "output": "",
                            },
                            {
                                "name": "verify",
                                "status": "pending",
                                "steps": ["test"],
                                "output": "",
                            },
                        ],
                        "current_phase": "implement",
                        "scratchpad": [],
                        "completed_steps": [],
                        "open_issues": [],
                        "subtasks": [],
                        "verifier_goal": _coding_verifier_goal().model_dump(
                            mode="json"
                        ),
                    }
                )
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=_bound_verification_tool_calls(),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation checked",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="verification complete",
                finish_reason="stop",
            ),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor))

    assert result.status == "done"
    assert [command.tool_name for command in executor.calls] == [
        "exec.run",
        "exec.run",
    ]
    user_messages = [
        message.content
        for call in llm_client.calls
        for message in call["messages"]
        if message.role == "user"
    ]
    assert any(
        "Verification targets:" in content
        and "criterion:criterion-1" in content
        and "deliverable:deliverable-1" in content
        for content in user_messages
    )


def test_coding_planner_does_not_preexecute_repo_context() -> None:
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                """
                {
                  "goal": "Update AuthService",
                  "phases": [
                    {"name": "implement", "status": "active", "steps": ["patch AuthService"], "output": ""}
                  ],
                  "current_phase": "implement",
                  "scratchpad": [],
                  "completed_steps": [],
                  "open_issues": [],
                  "subtasks": []
                }
                """
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )

    executor = _FakeCommandExecutor()
    result = CodingMode().execute(
        _ctx(llm_client, executor, user_input="Update AuthService to support retries")
    )

    assert result.status == "done"
    system_prompt = llm_client.calls[0]["messages"][0].content
    assert "[REPO INDEX]" not in system_prompt
    assert "[REPO MAP" not in system_prompt
    assert executor.context_calls == []


def test_coding_plan_skips_repo_context_when_user_says_not_to_inspect_first() -> None:
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                """
                {
                  "goal": "Create a scratch module",
                  "phases": [
                    {"name": "implement", "status": "active", "steps": ["write module"], "output": ""}
                  ],
                  "current_phase": "implement",
                  "scratchpad": [],
                  "completed_steps": [],
                  "open_issues": [],
                  "requires_file_change": true,
                  "subtasks": []
                }
                """
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    executor = _FakeCommandExecutor()

    result = CodingMode().execute(
        _ctx(
            llm_client,
            executor,
            user_input=(
                "Begin by using file.write for `demo.py`; do not inspect the "
                "repo first."
            ),
        )
    )

    assert result.status == "waiting_user"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "verify_cap_exceeded"
    system_prompt = llm_client.calls[0]["messages"][0].content
    assert "[REPO INDEX]" not in system_prompt
    assert "[REPO MAP" not in system_prompt
    assert executor.context_calls == []


def test_coding_plan_persists_to_module_state_and_resumes_on_continue() -> None:
    from openminion.modules.brain.schemas import JobHandle, iso_now

    pending_job = JobHandle(
        task_id="job-1",
        command_id=new_uuid(),
        provider="tool",
        status="pending",
        poll_after_ms=1000,
        created_at=iso_now(),
    )
    first_llm = _FakeLLMClient(
        responses=[
            _plan_response(
                json.dumps(
                    {
                        "goal": "inspect auth",
                        "phases": [
                            {
                                "name": "implement",
                                "status": "active",
                                "steps": ["read source"],
                                "output": "",
                            },
                            {
                                "name": "verify",
                                "status": "pending",
                                "steps": ["summarize evidence"],
                                "output": "",
                            },
                        ],
                        "current_phase": "implement",
                        "scratchpad": [],
                        "completed_steps": [],
                        "open_issues": [],
                        "subtasks": [],
                    }
                )
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-read",
                        name="file.read",
                        arguments={"path": "/src/auth.py"},
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    first_executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=MagicMock(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="job started",
                ),
                job=pending_job,
            )
        ]
    )
    first_ctx = _ctx(
        first_llm,
        first_executor,
        state=_state(tool_calls=2),
    )
    first_result = CodingMode().execute(first_ctx)

    assert first_result.status == "job_pending"
    assert first_ctx.state.module_state["coding"]["coding_plan"]["current_phase"] == (
        "implement"
    )
    assert (
        first_ctx.state.task_backed_resume_state["coding_plan"]["current_phase"]
        == "implement"
    )
    assert int(first_ctx.state.task_backed_resume_state["resume_count"]) == 0

    resumed_state = first_ctx.state.model_copy(deep=True)
    resumed_state.budgets_remaining.tool_calls = 5
    second_executor = _FakeCommandExecutor()
    second_ctx = _ctx(
        _FakeLLMClient(
            responses=[
                _plan_response(
                    json.dumps(
                        {
                            "goal": "inspect auth",
                            "phases": [
                                {
                                    "name": "verify",
                                    "status": "active",
                                    "steps": ["summarize evidence"],
                                    "output": "",
                                }
                            ],
                            "current_phase": "verify",
                            "scratchpad": [],
                            "completed_steps": ["read source"],
                            "open_issues": [],
                            "subtasks": [],
                        }
                    )
                ),
                LLMResponse(
                    ok=True,
                    provider="fake",
                    model="fake-model",
                    output_text="resumed from module state",
                    finish_reason="stop",
                ),
            ]
        ),
        second_executor,
        state=resumed_state,
        user_input="continue",
    )
    second_ctx.decision._entry_response = LLMResponse(
        ok=True,
        provider="fake",
        model="fake-model",
        tool_calls=[
            ToolCall(
                id="stale-entry-read",
                name="file.read",
                arguments={"path": "src/auth.py"},
            )
        ],
        finish_reason="tool_calls",
    )
    second_result = CodingMode().execute(second_ctx)

    assert second_result.status == "done"
    assert second_result.message == "resumed from module state"
    assert second_executor.calls == []
    assert "coding" not in resumed_state.module_state


def test_coding_resume_hook_mirrors_module_state_into_task_backed_surface() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    mode = CodingMode()

    workflow = mode.resume(
        _ctx(
            _FakeLLMClient(),
            _FakeCommandExecutor(),
            state=state,
            user_input="continue",
        )
    )

    assert workflow is not None
    assert workflow.has_next_step()
    assert state.task_backed_resume_state["coding_plan"]["current_phase"] == "verify"
    assert int(state.task_backed_resume_state["resume_count"]) == 1
    assert int(mode.snapshot_state()["resume_count"]) == 1


def test_coding_resume_replans_on_non_continue_user_input() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    services = _FakeServices()

    result = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="replanned",
                        finish_reason="stop",
                    )
                ]
            ),
            _FakeCommandExecutor(),
            state=state,
            services=services,
            user_input="switch to parser cleanup",
        )
    )

    assert result.status == "done"
    assert result.message == "replanned"
    assert not any(
        status.get("detail_text") == "[act:coding] phase: plan"
        for status in services.statuses
    )


def test_coding_resume_hook_rehydrates_plan_from_module_state() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    mode = CodingMode()

    workflow = mode.resume(
        _ctx(
            _FakeLLMClient(),
            _FakeCommandExecutor(),
            state=state,
            user_input="continue",
        )
    )

    assert workflow is not None
    assert workflow.has_next_step()
    assert mode.snapshot_state()["coding_plan"]["current_phase"] == "verify"
    assert int(mode.snapshot_state()["resume_count"]) == 1


def test_coding_resume_rejects_invalid_persisted_plan_before_tool_execution() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    state.module_state["coding"]["coding_plan"]["goal"] = ""
    llm_client = _FakeLLMClient()
    executor = _FakeCommandExecutor()

    result = CodingMode().execute(
        _ctx(
            llm_client,
            executor,
            state=state,
            user_input="continue",
        )
    )

    assert result.status == "error"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "coding_plan_invalid"
    assert llm_client.calls == []
    assert executor.calls == []


def test_coding_cancel_clears_module_state_and_emits_stop() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    ctx = _ctx(_FakeLLMClient(), _FakeCommandExecutor(), state=state)

    result = CodingMode().cancel(ctx, "stop coding")

    assert result.status == "stopped"
    assert "stop coding" in str(result.message or "")
    assert "coding" not in state.module_state


def test_coding_verify_failure_returns_continue_and_records_self_correction() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    services = _FakeServices()
    executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    title="Run tests",
                    tool_name="exec.run",
                    args={"argv": ["pytest", "-q"]},
                    verification_target_kind="criterion",
                    verification_target_id="criterion-1",
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="tests failed",
                ),
            )
        ]
    )

    result = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-run",
                                name="exec.run",
                                arguments={"argv": ["pytest", "-q"]},
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ),
            executor,
            state=state,
            services=services,
            user_input="continue",
        )
    )

    assert result.status == "continue"
    assert result.action_result is not None
    assert result.action_result.outputs["coding.self_corrections"] == 1
    assert state.module_state["coding"]["coding_plan"]["current_phase"] == "implement"
    assert any(
        "[act:coding] self-correcting: attempt 1/7"
        in str(status.get("detail_text") or "")
        for status in services.statuses
    )


def test_coding_self_correction_continues_then_finishes_without_user_input() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    first_result = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-run",
                                name="exec.run",
                                arguments={"argv": ["pytest", "-q"]},
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ),
            _FakeCommandExecutor(
                outcomes=[
                    CommandExecutionOutcome(
                        approved_command=ToolCommand(
                            title="Run tests",
                            tool_name="exec.run",
                            args={"argv": ["pytest", "-q"]},
                        ),
                        action_result=ActionResult(
                            command_id=new_uuid(),
                            status="failed",
                            summary="tests failed",
                        ),
                    )
                ]
            ),
            state=state,
            user_input="continue",
        )
    )

    assert first_result.status == "continue"
    follow_up = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-run-fixed",
                                name="exec.run",
                                arguments={"argv": ["pytest", "-q"]},
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="implementation fixed",
                        finish_reason="stop",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="verified",
                        finish_reason="stop",
                    ),
                ]
            ),
            _FakeCommandExecutor(),
            state=first_result.working_state,
            user_input="",
        )
    )

    assert follow_up.status == "done"
    assert follow_up.message == "verified"
    assert follow_up.action_result is not None
    assert follow_up.action_result.outputs["coding.self_corrections"] == 1


def test_coding_read_only_continue_preserves_state_and_resumes_without_user_input() -> (
    None
):
    services = _FakeServices(
        closure_judgment=ClosureJudgment(
            satisfied=False,
            next_action="continue",
            reason="Only pyproject.toml was inspected.",
        ),
        closure_disposition="continue",
    )
    first_result = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    _read_only_plan_response(),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-pyproject",
                                name="file.read",
                                arguments={
                                    "path": "/workspace/pyproject.toml",
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="Inspected pyproject.toml.",
                        finish_reason="stop",
                    ),
                ]
            ),
            _FakeCommandExecutor(),
            services=services,
            user_input="inspect a scratch project",
        )
    )

    assert first_result.status == "continue"
    assert "coding" in first_result.working_state.module_state
    resume_messages = first_result.working_state.module_state["coding"]["messages"]
    assert any(
        "Continue the coding task in phase" in str(message.get("content") or "")
        for message in resume_messages
    )

    follow_up = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-readme",
                                name="file.read",
                                arguments={
                                    "path": "/workspace/README.md",
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="Scratch project inspection completed.",
                        finish_reason="stop",
                    ),
                ]
            ),
            _FakeCommandExecutor(),
            state=first_result.working_state,
            user_input="",
        )
    )

    assert follow_up.status == "done"
    assert follow_up.message == "Scratch project inspection completed."


def test_coding_verify_failure_blocks_when_self_correction_cap_is_exceeded() -> None:
    state = _state()
    payload = _coding_resume_payload()
    payload["scratchpad"] = {
        **dict(payload["scratchpad"]),
        "coding.self_corrections": 1,
        "coding.last_failure_summary": "previous failure",
    }
    state.module_state["coding"] = payload
    mode = CodingMode()
    mode.apply_mode_config(
        config={"max_self_corrections": 1},
        runner=None,
        profile=None,
    )

    result = mode.execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-run",
                                name="exec.run",
                                arguments={"argv": ["pytest", "-q"]},
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ),
            _FakeCommandExecutor(
                outcomes=[
                    CommandExecutionOutcome(
                        approved_command=ToolCommand(
                            title="Run tests",
                            tool_name="exec.run",
                            args={"argv": ["pytest", "-q"]},
                        ),
                        action_result=ActionResult(
                            command_id=new_uuid(),
                            status="failed",
                            summary="new failure",
                        ),
                    )
                ]
            ),
            state=state,
            user_input="continue",
        )
    )

    assert result.status == "waiting_user"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "blocked_cap"


def test_mode_profile_config_round_trips_max_self_corrections() -> None:
    config = ModeProfileConfig(
        max_adaptive_iterations=12,
        max_self_corrections=3,
    )

    dumped = config.model_dump(mode="python")
    restored = ModeProfileConfig.model_validate(dumped)

    assert restored.max_adaptive_iterations == 12
    assert restored.max_self_corrections == 3


def test_coding_verifier_verdict_rejects_non_enum_values() -> None:
    with pytest.raises(ValueError, match="Coding verifier verdict must be one of"):
        coerce_coding_verifier_verdict("done")


@pytest.mark.parametrize(
    ("phase", "evidence"),
    [
        ("explore", kind)
        for kind in ("bound", "unbound", "mismatched", "stale", "pending", "no_goal")
    ]
    + [("implement", "bound"), ("verify", "bound")],
)
def test_coding_budget_closeout_preserves_unresolved_plan(
    tmp_path: Path,
    phase: str,
    evidence: str,
) -> None:
    state = _state(tokens=19644)
    goal = _coding_verifier_goal()
    phases = ["explore", "plan", "implement", "verify"]
    plan = {
        "goal": "Repair and verify the module",
        "phases": [{"name": name} for name in phases[phases.index(phase) :]],
        "current_phase": phase,
        "verifier_goal": goal.model_dump(mode="json")
        if evidence != "no_goal"
        else None,
    }
    write = ToolCall(
        id="write",
        name="file.write",
        arguments={"path": "src/auth.py", "content": "value = 1\n"},
    )
    calls = _bound_verification_tool_calls()
    if evidence == "unbound":
        calls = [
            ToolCall(
                id="unrelated", name="exec.run", arguments={"argv": ["python", "-V"]}
            )
        ]
    elif evidence == "mismatched":
        for call in calls:
            call.arguments["verification_target_id"] = "another-target"
    if phase != "verify":
        calls.insert(0, write)
    if evidence == "stale":
        calls.append(
            ToolCall(
                id="later-write",
                name="file.write",
                arguments={"path": "src/auth.py", "content": "value = 2\n"},
            )
        )
    executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    command_id=call.id,
                    title=call.name,
                    tool_name=call.name,
                    args=call.arguments,
                    verification_target_kind=call.arguments.get(
                        "verification_target_kind"
                    ),
                    verification_target_id=call.arguments.get("verification_target_id"),
                ),
                action_result=ActionResult(
                    command_id=call.id,
                    status="success",
                    summary="operation completed",
                    outputs=(
                        {"status": "running", "session_id": "verification-1"}
                        if evidence == "pending" and call.id == "tc-verify-criterion"
                        else {"path": "src/auth.py"}
                        if call.name == "file.write"
                        else {"exit_code": 0, "stdout": "test passed"}
                    ),
                    artifact_refs=[ArtifactRef(ref="runtime://verification.txt")],
                ),
            )
            for call in calls
        ]
    )
    client = _FakeLLMClient(
        responses=[
            _plan_response(json.dumps(plan)),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                tool_calls=calls,
                finish_reason="tool_calls",
                usage=UsageInfo(
                    input_tokens=11000, output_tokens=186, total_tokens=11186
                ),
            ),
        ]
    )
    with closing(SQLiteSessionStore(tmp_path / "sessions.db")) as store:
        store.create_session(
            session_id=state.session_id, initial_agent_id=state.agent_id
        )
        store.append_event(
            state.session_id,
            "task_plan.declared",
            {
                "plan": {
                    "plan_id": "plan-1",
                    "objective": plan["goal"],
                    "root_goal_id": goal.goal_id,
                    "criterion_ids": ["criterion-1"],
                    "steps": [
                        {
                            "step_id": "verify",
                            "description": "Verify the change",
                            "status": "pending",
                        },
                        {
                            "step_id": "deliver",
                            "description": "Deliver the result",
                            "status": "pending",
                        },
                    ],
                }
            },
        )
        active_plan = store.get_active_task_plan(state.session_id)
        services = _FakeServices(
            runner=SimpleNamespace(
                tool_api=SimpleNamespace(), session_api=store, turn_input_queue=None
            ),
            closure_disposition="continue",
        )

        judgments = []

        def evaluate_closure(**kwargs):
            action = kwargs["action_result"]
            assert action.outputs["coding.verifier_verdict"] in {
                "verified_blocked",
                "verification_unbound",
            }
            judgment = ClosureJudgment(
                satisfied=True, next_action="close", final_answer="Done"
            )
            judgment = apply_plan_reconciliation_to_judgment(
                judgment,
                evaluate_plan_reconciliation(
                    store.get_active_task_plan(state.session_id)
                ),
                state=state,
            )
            judgments.append(judgment)
            return judgment

        services.evaluate_turn_closure = MagicMock(side_effect=evaluate_closure)
        mode = CodingMode()
        result = mode.execute(_ctx(client, executor, state=state, services=services))
        assert result.status == "waiting_user"
        assert result.action_result.error.code == "coding_budget_exhausted"
        assert "unresolved plan steps: verify, deliver" in result.message
        assert "Completion is not confirmed" in result.message
        assert child_verifier_evidence(result) == {}
        assert store.get_active_task_plan(state.session_id) == active_plan
        assert not store.list_events(state.session_id, event_type="task_plan.completed")
        assert not store.list_events(
            state.session_id, event_type="task_plan.step_completed"
        )
        assert len(client.calls) == 2
        assert len(executor.calls) == len(calls)
        assert state.budgets_remaining.tokens == 8458
        assert state.budgets_remaining.tool_calls == 10 - len(calls)
        services.evaluate_turn_closure.assert_called_once()
        assert len(judgments) == 1
        assert judgments[0].next_action == "continue"
        assert judgments[0].final_answer is None
        assert not judgments[0].satisfied
        if evidence == "bound":
            assert (
                "Recorded verification passed for: criterion-1, deliverable-1."
                in result.message
            )
            assert result.action_result.outputs["coding.verifier_result_count"] == 2
        elif evidence == "no_goal":
            assert "Verification unavailable: no typed goal is bound." in result.message
        else:
            assert (
                "Missing current verification evidence for: criterion:criterion-1, deliverable:deliverable-1."
                in result.message
            )
            assert "Recorded verification passed" not in result.message
        if evidence == "pending":
            assert "Verification is still running." in result.message
            assert mode._loop_state.scratchpad["coding.pending_verifier_sessions"]
        store.put_working_state(
            state.session_id, state_inline=state.model_dump(mode="json")
        )
    with closing(SQLiteSessionStore(tmp_path / "sessions.db")) as reopened:
        restored = WorkingState.model_validate(
            reopened.get_latest_working_state(state.session_id)["state_inline"]
        )
        assert reopened.get_active_task_plan(state.session_id) == active_plan
        assert (
            restored.module_state["coding"]["scratchpad"]["coding.verifier_verdict"]
            == result.action_result.outputs["coding.verifier_verdict"]
        )
        assert (
            restored.module_state["coding"]["coding_plan"]["current_phase"]
            == mode._coding_plan.current_phase
        )


@pytest.mark.parametrize("later_success", [False, True])
def test_coding_incomplete_plan_summary_preserves_verifier_failure(
    later_success: bool,
) -> None:
    mode = CodingMode()
    mode.restore_state(_coding_resume_payload())
    candidates = mode._bound_verifier_candidates()
    command, successful = candidates[0]
    failed = successful.model_copy(
        update={"status": "failed", "summary": "tests failed"}
    )
    mode._record_verifier_candidate(command, failed)
    if later_success:
        mode._record_verifier_candidate(command, successful)
    mode._loop_state.scratchpad["adaptive.tool_results"] = [
        {"call_id": item.command_id, "tool_name": item.tool_name, "ok": True}
        for item, _result in candidates
    ]
    ctx = _ctx(_FakeLLMClient(), _FakeCommandExecutor())

    summary = mode._incomplete_plan_verification_summary(ctx)

    assert "An earlier verification failure remains unresolved." in summary
    assert (
        mode._loop_state.scratchpad["coding.unresolved_verifier_failure"][
            "action_result"
        ]["status"]
        == "failed"
    )
    assert mode._loop_state.scratchpad["coding.verifier_verdict"] == "verified_blocked"
    assert mode._coding_plan.current_phase == "verify"
    if not later_success:
        assert "Verification failed for: criterion-1." in summary


def test_coding_verifier_closes_confirmed_work_when_budget_is_exhausted() -> None:
    criterion_command = ToolCommand(
        title="Run tests",
        tool_name="exec.run",
        args={"argv": ["pytest", "-q"]},
        verification_target_kind="criterion",
        verification_target_id="criterion-1",
    )
    deliverable_command = ToolCommand(
        title="Read report",
        tool_name="file.read",
        args={"path": "report.txt"},
        verification_target_kind="deliverable",
        verification_target_id="deliverable-1",
    )
    evaluation = evaluate_coding_verifier(
        goal=_coding_verifier_goal(),
        candidates=(
            (
                criterion_command,
                ActionResult(
                    command_id=criterion_command.command_id,
                    status="success",
                    summary="tests passed",
                    outputs={"report": "ok"},
                ),
            ),
            (
                deliverable_command,
                ActionResult(
                    command_id=deliverable_command.command_id,
                    status="success",
                    summary="report read",
                    artifact_refs=[ArtifactRef(ref="runtime://pytest-report.txt")],
                ),
            ),
        ),
        state=_state(),
        logger=SimpleNamespace(emit=lambda *args, **kwargs: None),
        budget_exhausted=True,
    )

    assert evaluation.verdict == CODING_VERIFIER_VERDICT_COMPLETE


def test_coding_verifier_keeps_unconfirmed_exhausted_work_open() -> None:
    command = ToolCommand(
        title="Run tests",
        tool_name="exec.run",
        args={"argv": ["pytest", "-q"]},
        verification_target_kind="criterion",
        verification_target_id="criterion-1",
    )
    evaluation = evaluate_coding_verifier(
        goal=_coding_verifier_goal(),
        candidates=(
            (
                command,
                ActionResult(
                    command_id=command.command_id,
                    status="success",
                    summary="tests passed without an artifact",
                    outputs={"report": "ok"},
                ),
            ),
        ),
        state=_state(),
        logger=SimpleNamespace(emit=lambda *args, **kwargs: None),
        budget_exhausted=True,
    )

    assert evaluation.verdict == CODING_VERIFIER_VERDICT_BUDGET_EXHAUSTED
    assert evaluation.missing_targets == ("deliverable:deliverable-1",)


@pytest.mark.parametrize(
    ("target_kind", "target_id"),
    (
        ("criterion", "unknown-criterion"),
        ("deliverable", "criterion-1"),
    ),
)
def test_coding_verifier_keeps_unknown_or_mismatched_binding_open(
    target_kind: str,
    target_id: str,
) -> None:
    command = ToolCommand(
        title="Run tests",
        tool_name="exec.run",
        args={"argv": ["pytest", "-q"]},
        verification_target_kind=target_kind,
        verification_target_id=target_id,
    )

    evaluation = evaluate_coding_verifier(
        goal=_coding_verifier_goal(),
        candidates=(
            (
                command,
                ActionResult(
                    command_id=command.command_id,
                    status="success",
                    summary="tests passed",
                    outputs={"report": "ok"},
                    artifact_refs=[ArtifactRef(ref="runtime://pytest-report.txt")],
                ),
            ),
        ),
        state=_state(),
        logger=SimpleNamespace(emit=lambda *args, **kwargs: None),
    )

    assert evaluation.verdict == CODING_VERIFIER_VERDICT_INCOMPLETE
    assert set(evaluation.missing_targets) == {
        "criterion:criterion-1",
        "deliverable:deliverable-1",
    }


def test_coding_verify_gate_blocks_when_bound_verification_is_missing() -> None:
    state = _state()
    payload = _coding_resume_payload()
    payload["tool_calls_made"] = ["file.write"]
    payload["scratchpad"] = {
        "coding.plan_phases_executed": ["plan", "implement"],
        "coding.current_phase": "implement",
        "coding.open_issues_count": 0,
        "adaptive.tool_results": [
            {
                "tool_name": "file.write",
                "ok": True,
                "data": {"path": "src/parser.py", "bytes_written": 128},
            }
        ],
    }
    payload["coding_plan"]["phases"] = [
        {
            "name": "plan",
            "status": "done",
            "steps": ["restate the target"],
            "output": "parser plan",
        },
        {
            "name": "implement",
            "status": "active",
            "steps": ["edit parser"],
            "output": "patched parser",
        },
        {
            "name": "verify",
            "status": "pending",
            "steps": ["run tests"],
            "output": "",
        },
    ]
    payload["coding_plan"]["current_phase"] = "implement"
    payload["coding_plan"]["requires_file_change"] = True
    state.module_state["coding"] = payload
    mode = CodingMode()
    mode.apply_mode_config(
        config={"max_self_corrections": 1},
        runner=None,
        profile=None,
    )
    services = _FakeServices()

    result = mode.execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="implementation complete",
                        finish_reason="stop",
                    )
                ]
            ),
            _FakeCommandExecutor(),
            state=state,
            services=services,
            user_input="continue",
        )
    )

    assert result.status == "waiting_user"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "verification_unbound"
    assert any(
        status.get("payload", {}).get("coding.verify_gate_reason")
        == "verification_unbound"
        for status in services.statuses
    )


def test_coding_verify_phase_blocks_when_verifier_goal_is_unbound() -> None:
    executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    title="Write auth implementation",
                    tool_name="file.write",
                    args={
                        "path": "src/auth.py",
                        "content": "class AuthService: pass\n",
                    },
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="auth implementation written",
                    outputs={"path": "src/auth.py"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    title="Run tests",
                    tool_name="exec.run",
                    args={"argv": ["pytest", "-q"]},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="tests passed",
                    outputs={"report": "ok"},
                    artifact_refs=[ArtifactRef(ref="runtime://pytest-report.txt")],
                ),
            ),
        ]
    )
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                """
                {
                  "goal": "inspect auth",
                  "phases": [
                    {"name": "implement", "status": "active", "steps": ["apply edits"], "output": ""},
                    {"name": "verify", "status": "pending", "steps": ["run tests"], "output": ""}
                  ],
                  "current_phase": "implement",
                  "scratchpad": [],
                  "completed_steps": [],
                  "open_issues": [],
                  "requires_file_change": true,
                  "subtasks": []
                }
                """
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-write",
                        name="file.write",
                        arguments={
                            "path": "src/auth.py",
                            "content": "class AuthService:\n    pass\n",
                        },
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="verification complete",
                finish_reason="stop",
            ),
        ]
    )
    services = _FakeServices()

    result = CodingMode().execute(_ctx(llm_client, executor, services=services))

    assert result.status == "waiting_user"
    assert result.action_result.outputs["coding.verifier_verdict"] == (
        "verification_unbound"
    )
    assert any(
        status.get("payload", {}).get("coding.verify_gate_reason")
        == "verification_unbound"
        for status in services.statuses
    )


def test_coding_verify_phase_uses_typed_verifier_before_done() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                json.dumps(
                    {
                        "goal": "inspect auth",
                        "phases": [
                            {
                                "name": "implement",
                                "status": "active",
                                "steps": ["apply edits"],
                                "output": "",
                            },
                            {
                                "name": "verify",
                                "status": "pending",
                                "steps": ["run tests"],
                                "output": "",
                            },
                        ],
                        "current_phase": "implement",
                        "scratchpad": [],
                        "completed_steps": [],
                        "open_issues": [],
                        "subtasks": [],
                        "verifier_goal": _coding_verifier_goal().model_dump(
                            mode="json"
                        ),
                    }
                )
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-write",
                        name="file.write",
                        arguments={
                            "path": "src/auth.py",
                            "content": "class AuthService:\n    pass\n",
                        },
                    ),
                    ToolCall(
                        id="tc-run",
                        name="exec.run",
                        arguments={"argv": ["pytest", "-q"]},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation complete",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=_bound_verification_tool_calls(),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="verification complete",
                finish_reason="stop",
            ),
        ]
    )
    services = _FakeServices()

    result = CodingMode().execute(_ctx(llm_client, executor, services=services))

    assert result.status == "done"
    assert result.message == "verification complete"
    assert any(
        status.get("payload", {}).get("coding.verifier_verdict") == "verified_complete"
        for status in services.statuses
    )
    assert any(
        status.get("payload", {}).get("coding.verifier_goal_id") == "coding-goal-1"
        for status in services.statuses
    )


def test_coding_verify_failure_blocks_on_repeated_identical_error() -> None:
    state = _state()
    payload = _coding_resume_payload()
    payload["scratchpad"] = {
        **dict(payload["scratchpad"]),
        "coding.self_corrections": 1,
        "coding.last_failure_summary": (
            "Typed verifier did not confirm coding completion: "
            "Structural verify(...) reported failure."
        ),
    }
    state.module_state["coding"] = payload

    result = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="tc-run",
                                name="exec.run",
                                arguments={
                                    "argv": ["pytest", "-q"],
                                    "verification_target_kind": "criterion",
                                    "verification_target_id": "criterion-1",
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ),
            _FakeCommandExecutor(
                outcomes=[
                    CommandExecutionOutcome(
                        approved_command=ToolCommand(
                            title="Run tests",
                            tool_name="exec.run",
                            args={"argv": ["pytest", "-q"]},
                            verification_target_kind="criterion",
                            verification_target_id="criterion-1",
                        ),
                        action_result=ActionResult(
                            command_id=new_uuid(),
                            status="failed",
                            summary="tests failed",
                        ),
                    )
                ]
            ),
            state=state,
            user_input="continue",
        )
    )

    assert result.status == "waiting_user"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "blocked_novel_failure"


def test_coding_subtasks_dispatch_serially_and_synthesize_outputs(monkeypatch) -> None:
    call_windows: list[tuple[str, float, float]] = []
    child_routes: list[tuple[str, str]] = []
    lock = threading.Lock()

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, user_input, logger, depth
        started = time.monotonic()
        time.sleep(0.08)
        finished = time.monotonic()
        with lock:
            call_windows.append((str(decision.objective), started, finished))
            child_routes.append((str(decision.route), str(decision.act_profile)))
        return ExecutionResult(
            status="done",
            working_state=state,
            message=f"{decision.objective} complete",
            action_result=ActionResult(
                command_id=new_uuid(),
                status="success",
                summary=f"{decision.objective} complete",
                outputs={"diff": f"diff -- {decision.objective}"},
            ),
        )

    _patch_child_dispatch(monkeypatch, _fake_invoke)
    services = _FakeServices(
        runner=SimpleNamespace(profile=SimpleNamespace(mode_config={}))
    )
    llm_client = _FakeLLMClient(
        responses=[
            _subtask_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-run",
                        name="exec.run",
                        arguments={"argv": ["pytest", "-q"]},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation synthesized",
                finish_reason="stop",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=_bound_verification_tool_calls(),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="verified",
                finish_reason="stop",
            ),
        ]
    )

    state = _state()
    result = CodingMode().execute(
        _ctx(
            llm_client,
            _FakeCommandExecutor(),
            services=services,
            state=state,
            user_input="split work",
        )
    )

    assert result.status == "done"
    assert len(call_windows) == 2
    assert child_routes == [
        (BRAIN_INTERNAL_MODE_ACT_ADAPTIVE, BRAIN_ACT_PROFILE_GENERAL),
        (BRAIN_INTERNAL_MODE_ACT_ADAPTIVE, BRAIN_ACT_PROFILE_GENERAL),
    ]
    assert call_windows[0][2] <= call_windows[1][1]
    synthesized_prompts = [
        message.content
        for message in llm_client.calls[1]["messages"]
        if message.role == "user"
    ]
    assert any("Subtask synthesis:" in item for item in synthesized_prompts)
    assert any("diff -- patch alpha" in item for item in synthesized_prompts)
    assert any("diff -- patch beta" in item for item in synthesized_prompts)
    assert state.budgets_remaining.tokens == 50000
    assert state.budgets_remaining.time_ms == 120000


def test_coding_subtasks_receive_target_and_success_contract(monkeypatch) -> None:
    child_prompts: list[str] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, decision, logger, depth
        child_prompts.append(user_input)
        return ExecutionResult(
            status="done",
            working_state=state,
            message="complete",
        )

    _patch_child_dispatch(monkeypatch, _fake_invoke)
    services = _FakeServices(
        runner=SimpleNamespace(profile=SimpleNamespace(mode_config={}))
    )
    CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    _subtask_plan_response(),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="implementation complete",
                        finish_reason="stop",
                    ),
                ]
            ),
            _FakeCommandExecutor(),
            services=services,
            user_input="split work",
        )
    )

    assert child_prompts == [
        "Goal: patch alpha\nTarget files: src/a.py\nSuccess criteria: alpha done",
        "Goal: patch beta\nTarget files: src/b.py\nSuccess criteria: beta done",
    ]


def test_docker_like_recovery_requires_matching_verification_before_done(
    tmp_path,
) -> None:
    with patch(
        "openminion.modules.brain.loop.tools.runtime.platform.system",
        return_value="Darwin",
    ):
        guidance = _exec_run_description()
    assert "Use macOS commands, not Linux service managers" in guidance
    assert "open -a Docker" in guidance

    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text("version: 1\n", encoding="utf-8")
    with pytest.raises(ToolRuntimeError) as denied:
        Policy.load(policy_path).ensure_command_allowed(["rm", "html/index.html"])
    assert denied.value.code == "POLICY_DENIED"
    assert denied.value.details["suggested_tool"] == "file.trash"

    plan = {
        "goal": "serve a tiny nginx page",
        "phases": [
            {
                "name": "implement",
                "status": "active",
                "steps": ["write the page"],
                "output": "",
            },
            {
                "name": "verify",
                "status": "pending",
                "steps": ["check the HTTP response"],
                "output": "",
            },
        ],
        "current_phase": "implement",
        "scratchpad": [],
        "completed_steps": [],
        "open_issues": [],
        "requires_file_change": True,
        "subtasks": [],
        "verifier_goal": {
            "goal_id": "nginx-goal",
            "description": "Confirm the page is reachable.",
            "success_criteria": [
                {
                    "criterion_id": "http-response",
                    "description": "HTTP verification produced structured evidence",
                    "structural_check": "structured_evidence_present",
                }
            ],
            "deliverables": [
                {
                    "deliverable_id": "container-evidence",
                    "description": "container inspection artifact produced",
                    "verification_hint": "artifact_presence",
                }
            ],
            "failure_conditions": [],
            "status": "active",
        },
    }
    first_executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    title="write page",
                    tool_name="file.write",
                    args={"path": "html/index.html", "content": "hello\n"},
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="page written",
                    outputs={"path": "html/index.html"},
                ),
            ),
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    title="check page",
                    tool_name="exec.run",
                    args={"argv": ["curl", "http://127.0.0.1:8080"]},
                    verification_target_kind="criterion",
                    verification_target_id="http-response",
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="failed",
                    summary="connection refused",
                ),
            ),
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    title="inspect container",
                    tool_name="exec.run",
                    args={"argv": ["docker", "inspect", "hello-nginx"]},
                    verification_target_kind="deliverable",
                    verification_target_id="container-evidence",
                ),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="container exists",
                    outputs={"status": "created"},
                    artifact_refs=[ArtifactRef(ref="runtime://container.json")],
                ),
            ),
        ]
    )
    state = _state()
    first = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    _plan_response(json.dumps(plan)),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="write-page",
                                name="file.write",
                                arguments={
                                    "path": "html/index.html",
                                    "content": "hello\n",
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="implementation complete",
                        finish_reason="stop",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="check-page-failed",
                                name="exec.run",
                                arguments={
                                    "argv": ["curl", "http://127.0.0.1:8080"],
                                    "verification_target_kind": "criterion",
                                    "verification_target_id": "http-response",
                                },
                            ),
                            ToolCall(
                                id="inspect-container",
                                name="exec.run",
                                arguments={
                                    "argv": ["docker", "inspect", "hello-nginx"],
                                    "verification_target_kind": "deliverable",
                                    "verification_target_id": "container-evidence",
                                },
                            ),
                        ],
                        finish_reason="tool_calls",
                    ),
                ]
            ),
            first_executor,
            state=state,
            user_input="serve a tiny nginx page",
        )
    )

    assert first.status == "continue"
    assert first_executor.calls[0].args["path"] == "html/index.html"
    assert (
        state.module_state["coding"]["scratchpad"]["coding.verifier_verdict"]
        == "verified_incomplete"
    )

    second = CodingMode().execute(
        _ctx(
            _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="repair-container",
                                name="exec.run",
                                arguments={"argv": ["docker", "start", "hello-nginx"]},
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="container corrected",
                        finish_reason="stop",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="",
                        tool_calls=[
                            ToolCall(
                                id="check-page-passed",
                                name="exec.run",
                                arguments={
                                    "argv": ["curl", "http://127.0.0.1:8080"],
                                    "verification_target_kind": "criterion",
                                    "verification_target_id": "http-response",
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        output_text="page is reachable",
                        finish_reason="stop",
                    ),
                ]
            ),
            _FakeCommandExecutor(),
            state=state,
            user_input="continue",
        )
    )

    assert second.status == "done"
    assert second.message == "page is reachable"
    assert second.action_result.outputs["coding.verifier_verdict"] == (
        "verified_complete"
    )


def test_coding_subtasks_stop_when_parent_budget_is_exhausted(monkeypatch) -> None:
    invoked: list[str] = []

    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, user_input, logger, depth
        invoked.append(str(decision.objective))
        state.budgets_remaining.tokens = 0
        return ExecutionResult(
            status="done",
            working_state=state,
            message=f"{decision.objective} complete",
        )

    _patch_child_dispatch(monkeypatch, _fake_invoke)
    state = _state(tokens=1)
    services = _FakeServices(
        runner=SimpleNamespace(profile=SimpleNamespace(mode_config={}))
    )
    llm_client = _FakeLLMClient(
        responses=[
            _subtask_plan_response(first_target="src/a.py", second_target="src/a.py"),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation complete",
                finish_reason="stop",
            ),
        ]
    )

    result = CodingMode().execute(
        _ctx(
            llm_client,
            _FakeCommandExecutor(),
            state=state,
            services=services,
            user_input="split work",
        )
    )

    assert result.status in {"active", "done", "continue", "waiting_user"}
    assert invoked == ["patch alpha"]


def test_coding_subtask_failure_escalates_to_open_issues(monkeypatch) -> None:
    def _fake_invoke(runner, *, state, decision, user_input, logger, depth=0):
        del runner, user_input, logger, depth
        if str(decision.objective) == "patch alpha":
            return ExecutionResult(
                status="error",
                working_state=state,
                message="alpha failed",
            )
        return ExecutionResult(
            status="done",
            working_state=state,
            message="beta complete",
        )

    _patch_child_dispatch(monkeypatch, _fake_invoke)
    state = _state()
    services = _FakeServices(
        runner=SimpleNamespace(profile=SimpleNamespace(mode_config={}))
    )
    llm_client = _FakeLLMClient(
        responses=[
            _subtask_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="implementation complete",
                finish_reason="stop",
            ),
        ]
    )

    result = CodingMode().execute(
        _ctx(
            llm_client,
            _FakeCommandExecutor(),
            state=state,
            services=services,
            user_input="split work",
        )
    )

    assert result.status in {"active", "done", "continue", "waiting_user"}
    assert any(
        "patch alpha: alpha failed" in issue
        for issue in state.module_state["coding"]["coding_plan"]["open_issues"]
    )


def test_coding_loop_parallelizes_two_independent_reads() -> None:
    executor = _TimedCommandExecutor(
        delays_by_path={"/src/alpha.py": 0.2, "/src/beta.py": 0.2}
    )
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="file.read",
                        arguments={"path": "/src/alpha.py"},
                    ),
                    ToolCall(
                        id="tc-2",
                        name="file.read",
                        arguments={"path": "/src/beta.py"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)

    started = time.monotonic()
    result = handler.execute(ctx)
    elapsed = time.monotonic() - started

    assert result.status == "done"
    assert elapsed < 0.35
    payload = result.action_result.outputs if result.action_result else {}
    assert payload["coding.parallel_fan_out_count"] == 2
    assert payload["coding.tool_calls_parallel"] == 2
    assert payload["coding.tool_calls_sequential"] == 0


def test_coding_loop_parallel_telemetry_is_emitted_in_status_event() -> None:
    executor = _TimedCommandExecutor(
        delays_by_path={"/src/alpha.py": 0.05, "/src/beta.py": 0.05}
    )
    services = _FakeServices()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="file.read",
                        arguments={"path": "/src/alpha.py"},
                    ),
                    ToolCall(
                        id="tc-2",
                        name="file.read",
                        arguments={"path": "/src/beta.py"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor, services=services))

    assert result.status == "done"
    payloads = [
        status.get("payload") or {}
        for status in services.statuses
        if status.get("source_phase") == "coding.loop"
    ]
    assert payloads
    assert any(
        payload.get("coding.parallel_fan_out_count") == 2
        and payload.get("coding.tool_calls_parallel") == 2
        and payload.get("coding.tool_calls_sequential") == 0
        for payload in payloads
    )


def test_coding_loop_serializes_write_then_read_same_path() -> None:
    executor = _TimedCommandExecutor(delays_by_path={"/src/alpha.py": 0.1})
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="file.write",
                        arguments={"path": "/src/alpha.py", "content": "updated"},
                    ),
                    ToolCall(
                        id="tc-2",
                        name="file.read",
                        arguments={"path": "/src/alpha.py"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)

    result = handler.execute(ctx)

    assert result.status == "waiting_user"
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "verification_unbound"
    write_call = next(
        item for item in executor.call_windows if item[0] == "/src/alpha.py"
    )
    read_call = executor.call_windows[-1]
    assert write_call[2] <= read_call[1]
    payload = result.action_result.outputs if result.action_result else {}
    assert payload["coding.tool_calls_sequential"] == 2


@pytest.mark.parametrize("dependent", [False, True])
def test_coding_loop_merges_parallel_results_in_tool_call_order(dependent) -> None:
    executor = _TimedCommandExecutor(
        delays_by_path={"/src/slow.py": 0.2, "/src/fast.py": 0.01}
    )
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-slow",
                        name="file.read",
                        arguments={"path": "/src/slow.py"},
                        depends_on=["tc-fast"] if dependent else [],
                    ),
                    ToolCall(
                        id="tc-fast",
                        name="file.read",
                        arguments={"path": "/src/fast.py"},
                    ),
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
                finish_reason="stop",
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)

    result = handler.execute(ctx)

    assert result.status == "done"
    if dependent:
        assert [cmd.command_id for cmd in executor.calls] == ["tc-fast", "tc-slow"]
        assert executor.call_windows[0][2] <= executor.call_windows[1][1]
    second_call_messages = llm_client.calls[2]["messages"]
    tool_messages = [
        message for message in second_call_messages if message.role == "tool"
    ]
    assert [message.meta["tool_call_id"] for message in tool_messages[-2:]] == [
        "tc-slow",
        "tc-fast",
    ]


# Disallowed tool → fail-closed


def test_coding_loop_disallowed_tool_exits_with_error() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="browser",
                        arguments={"url": "https://example.com"},
                    )
                ],
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)
    result = handler.execute(ctx)

    assert result.status == "error"
    assert result.action_result is not None
    assert result.action_result.status == "blocked"
    assert "browser" in (result.message or "")
    # Executor should NOT have been called — allowlist check happens before execute
    assert len(executor.calls) == 0


# needs_user exit


def test_coding_loop_stops_on_needs_user() -> None:
    executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=MagicMock(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="needs_user",
                    summary="Please confirm deletion.",
                ),
            )
        ]
    )
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1", name="exec.run", arguments={"cmd": "rm -rf /build"}
                    )
                ],
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)
    result = handler.execute(ctx)

    assert result.status == "waiting_user"
    assert "confirm" in (result.message or "").lower()


def test_coding_missing_sandbox_preserves_checkpoint_and_rechecks_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from copy import deepcopy

    from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
    from openminion.modules.brain.execution.validation import normalize_execution_result

    saved_file = tmp_path / "parser.py"
    saved_file.write_text("value = 1\n", encoding="utf-8")
    state = _state(tool_calls=10)
    payload = _coding_resume_payload()
    payload["coding_plan"]["requires_file_change"] = False
    expected_plan = deepcopy(payload["coding_plan"])
    payload["scratchpad"]["coding.verifier_candidates"] = {}
    payload["scratchpad"].pop("coding.last_verifier_candidate", None)
    state.module_state["coding"] = payload
    with closing(SQLiteSessionStore(tmp_path / "sessions.db")) as store:
        store.create_session(
            session_id=state.session_id, initial_agent_id=state.agent_id
        )
    adapter = ToolAdapter(workspace_root=tmp_path)
    executor = _FakeCommandExecutor()
    execute_command = executor.execute_command

    def execute(**kwargs):
        command = kwargs["command"]
        if command.tool_name != "exec.run":
            return execute_command(**kwargs)
        executor.calls.append(command)
        raw = adapter.execute(
            command={"tool_name": command.tool_name, "args": command.args},
            session_id=state.session_id,
            trace_id=state.trace_id,
        )
        action_result, job = normalize_execution_result(
            command_id=command.command_id,
            raw=raw,
            provider="tool",
            tool_name=command.tool_name,
        )
        return CommandExecutionOutcome(
            approved_command=command, action_result=action_result, job=job
        )

    monkeypatch.setattr(executor, "execute_command", execute)
    try:
        for turn in range(2):
            client = _FakeLLMClient(
                responses=[
                    LLMResponse(
                        ok=True,
                        provider="fake",
                        model="fake-model",
                        tool_calls=[
                            ToolCall(
                                id=f"verify-{turn}-{index}",
                                name="exec.run",
                                arguments={"command": command},
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                    for index, command in enumerate(
                        ["python -m unittest -v", "python -m unittest -q"]
                    )
                ]
            )
            services = _FakeServices(closure_disposition="continue")
            result = CodingMode().execute(
                _ctx(
                    client,
                    executor,
                    state=state,
                    services=services,
                    user_input="continue",
                )
            )
            assert result.status == "waiting_user"
            assert result.action_result.error.code == "SANDBOX_UNAVAILABLE"
            assert "configure a sandbox" in result.message
            assert len(client.calls) == 1
            assert len(executor.calls) == turn + 1
            assert state.pending_confirmation_command is None
            assert state.pending_policy_approval_id is None
            assert state.module_state["coding"]["coding_plan"] == expected_plan
            assert state.task_backed_resume_state["coding_plan"] == expected_plan
            assert saved_file.read_text(encoding="utf-8") == "value = 1\n"
            assert any(
                "waiting for user input" in status.get("detail_text", "")
                for status in services.statuses
            )
            assert not any(
                "waiting for approval" in status.get("detail_text", "")
                for status in services.statuses
            )
            with closing(SQLiteSessionStore(tmp_path / "sessions.db")) as store:
                store.put_working_state(
                    state.session_id, state_inline=state.model_dump(mode="json")
                )
            with closing(SQLiteSessionStore(tmp_path / "sessions.db")) as store:
                state = WorkingState.model_validate(
                    store.get_latest_working_state(state.session_id)["state_inline"]
                )
                assert state.status == "waiting_user"
    finally:
        adapter.close()


def test_coding_loop_preserves_confirmation_replay_state() -> None:
    class _ConfirmRequiredExecutor(_FakeCommandExecutor):
        def execute_command(
            self,
            *,
            state: WorkingState,
            command: Any,
            logger: Any,
            preapproved: bool = False,
            approve_only: bool = False,
            include_reflect: bool = True,
        ) -> CommandExecutionOutcome:
            del state, logger, preapproved, approve_only
            self.calls.append(command)
            self.include_reflect_values.append(include_reflect)
            return CommandExecutionOutcome(
                approved_command=command,
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="needs_user",
                    summary="Denied by policy: operation requires explicit confirmation",
                    error=ActionError(
                        code="CONFIRM_REQUIRED",
                        message=(
                            "Denied by policy: operation requires explicit confirmation"
                        ),
                        details={"tool": command.tool_name},
                    ),
                ),
            )

    state = _state()
    executor = _ConfirmRequiredExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="exec.run",
                        arguments={"command": "python --version"},
                    )
                ],
            ),
        ]
    )

    result = CodingMode().execute(_ctx(llm_client, executor, state=state))

    assert result.status == "waiting_user"
    assert state.pending_confirmation_command is not None
    assert state.pending_confirmation_command.tool_name == "exec.run"
    assert state.pending_confirmation_command.args == {"command": "python --version"}
    assert (
        "Reply exactly yes or allow_once to allow once, session or allow_session "
        "to allow this tool for the session, or no or deny to cancel."
        in state.post_action_user_message
    )
    assert "command=python --version" in state.post_action_user_message
    assert result.message == state.post_action_user_message


def test_coding_loop_replays_confirmed_pending_tool_without_llm_yes() -> None:
    class _PolicyAPI:
        def __init__(self) -> None:
            self.grant_calls = 0

        def parse_confirmation_response(self, text: str) -> str:
            return "affirm" if text == "yes" else "unclear"

        def grant_once_from_confirmation(self, **kwargs) -> str:
            self.grant_calls += 1
            return "grant-1"

    state = _state()
    payload = _coding_resume_payload()
    payload["messages"] = [{"role": "user", "content": "verify python", "meta": {}}]
    payload["tool_calls_made"] = []
    payload["scratchpad"] = {
        **dict(payload["scratchpad"]),
        "coding.plan_phases_executed": ["plan", "implement"],
    }
    state.module_state["coding"] = payload
    state.pending_confirmation_command = ToolCommand(
        title="exec.run",
        tool_name="exec.run",
        args={"command": "python --version"},
    )
    state.status = "waiting_user"
    state.post_action_user_message = (
        "Policy confirmation required.\n"
        "exec.run (command=python --version)\n"
        "Reply exactly yes to confirm or exactly no to cancel."
    )
    policy_api = _PolicyAPI()
    services = _FakeServices(runner=SimpleNamespace(policy_api=policy_api))
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="verified",
                finish_reason="stop",
            )
        ]
    )

    result = CodingMode().execute(
        _ctx(
            llm_client,
            executor,
            state=state,
            services=services,
            user_input="yes",
        )
    )

    assert result.status == "done"
    assert state.pending_confirmation_command is None
    assert executor.calls[0].tool_name == "exec.run"
    assert executor.calls[0].inputs["confirmation_source"] == "policy_replay"
    assert (
        executor.calls[0]
        .inputs["confirmation_grant_id"]
        .startswith("local-confirmation-")
    )
    assert policy_api.grant_calls == 0
    first_llm_messages = llm_client.calls[0]["messages"]
    assert all(message.content != "yes" for message in first_llm_messages)
    assert any(message.role == "tool" for message in first_llm_messages)


@pytest.mark.parametrize("prepared", [False, True])
def test_coding_replay_persists_distinct_next_confirmation(
    tmp_path: Path, prepared: bool
) -> None:
    first = ToolCommand(title="first", tool_name="exec.run", args={"command": "first"})
    question = "Approve the second command?"
    policy_executor = RunnerCommandExecutor(
        SimpleNamespace(
            _approve=lambda **kwargs: AskUserCommand(
                title="approval", question=question
            ),
            _memory_write_allowed_for_turn=True,
        )
    )

    class _NextConfirmationExecutor(_FakeCommandExecutor):
        def execute_command(self, *, state, command, logger, **kwargs):
            if command.args == {"command": "second"}:
                self.calls.append(command)
                return policy_executor.execute_command(
                    state=state, command=command, logger=logger
                )
            return super().execute_command(
                state=state, command=command, logger=logger, **kwargs
            )

        def prepare_tool_dispatch(self, *, state, command, logger, **kwargs):
            self.calls.append(command)
            return policy_executor.prepare_tool_dispatch(
                state=state, command=command, logger=logger, **kwargs
            )

        def execute_prepared_tool_dispatch(self, **kwargs):
            pytest.fail("Unapproved second command must not execute")

        def finalize_tool_result(self, **kwargs):
            pytest.fail("Unapproved second command has no execution result")

    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    state.pending_confirmation_command = first
    state.status = "waiting_user"
    executor = _NextConfirmationExecutor()
    if not prepared:
        executor.execute_prepared_tool_dispatch = None
    llm = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(
                        id="second-call",
                        name="exec.run",
                        arguments={"command": "second"},
                    )
                ],
            )
        ]
    )
    result = CodingMode().execute(
        _ctx(llm, executor, state=state, user_input="allow_once")
    )

    assert result.status == "waiting_user"
    assert executor.calls[0].args == first.args
    assert executor.calls[0].inputs["confirmation_source"] == "policy_replay"
    second = executor.calls[1]
    assert second.command_id != first.command_id
    assert "confirmation_grant_id" not in second.inputs
    store = LocalSessionStore(tmp_path / "sessions")
    store.put_working_state(
        state.session_id, state_inline=result.working_state.model_dump(mode="json")
    )
    saved = WorkingState.model_validate(
        store.get_latest_working_state(state.session_id)["state_inline"]
    )
    assert saved.pending_confirmation_command == second
    assert saved.post_action_user_message == question

    approved_executor = _FakeCommandExecutor()
    done = CodingMode().execute(
        _ctx(
            _FakeLLMClient(responses=[]),
            approved_executor,
            state=saved,
            user_input="allow_once",
        )
    )
    assert done.status == "done"
    assert saved.pending_confirmation_command is None
    assert [command.args for command in approved_executor.calls] == [second.args]
    assert approved_executor.calls[0].inputs["confirmation_source"] == "policy_replay"


def test_coding_loop_does_not_session_grant_pending_blockchain_send() -> None:
    state = _state()
    state.module_state["coding"] = _coding_resume_payload()
    state.pending_confirmation_command = ToolCommand(
        title="send transaction",
        tool_name="blockchain.send_transaction",
        args={"transaction": "first"},
    )
    state.status = "waiting_user"
    state.post_action_user_message = "Reply exactly yes to allow once, or no to cancel."
    services = _FakeServices(
        runner=SimpleNamespace(
            policy_api=SimpleNamespace(
                parse_confirmation_response=lambda _text: "affirm"
            )
        )
    )
    executor = _FakeCommandExecutor()

    result = CodingMode().execute(
        _ctx(
            _FakeLLMClient(responses=[]),
            executor,
            state=state,
            services=services,
            user_input="session",
        )
    )

    assert result.status == "waiting_user"
    assert state.pending_confirmation_command is not None
    assert "blockchain.send_transaction" not in state.permission_overrides
    assert executor.calls == []


def test_coding_loop_replays_confirmed_pending_tool_batch_without_llm_yes() -> None:
    class _PolicyAPI:
        def __init__(self) -> None:
            self._grant_ids = ["grant-1", "grant-2"]

        def parse_confirmation_response(self, text: str) -> str:
            return "affirm" if text == "yes" else "unclear"

        def grant_once_from_confirmation(self, **kwargs) -> str:
            del kwargs
            return self._grant_ids.pop(0)

    state = _state()
    payload = _coding_resume_payload()
    payload["messages"] = [{"role": "user", "content": "scaffold project", "meta": {}}]
    payload["tool_calls_made"] = []
    payload["scratchpad"] = {
        **dict(payload["scratchpad"]),
        "coding.plan_phases_executed": ["plan", "implement"],
    }
    state.module_state["coding"] = payload
    pending = ToolCommand(
        title="file.write",
        tool_name="file.write",
        args={"path": "demo/pyproject.toml", "body": "[project]"},
        inputs={"path": "demo/pyproject.toml", "body": "[project]"},
    )
    sibling = ToolCommand(
        title="file.write",
        tool_name="file.write",
        args={"path": "demo/README.md", "body": "# demo"},
        inputs={"path": "demo/README.md", "body": "# demo"},
    )
    state.pending_confirmation_command = attach_confirmation_replay_queue(
        pending, [sibling]
    )
    state.status = "waiting_user"
    state.post_action_user_message = confirmation_required_user_message(
        state.pending_confirmation_command
    )
    policy_api = _PolicyAPI()
    services = _FakeServices(runner=SimpleNamespace(policy_api=policy_api))

    class _StateAwareExecutor(_FakeCommandExecutor):
        def execute_command(
            self,
            *,
            state: WorkingState,
            command: Any,
            logger: Any,
            preapproved: bool = False,
            approve_only: bool = False,
            include_reflect: bool = True,
        ) -> CommandExecutionOutcome:
            assert state.status == "active"
            return super().execute_command(
                state=state,
                command=command,
                logger=logger,
                preapproved=preapproved,
                approve_only=approve_only,
                include_reflect=include_reflect,
            )

    executor = _StateAwareExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="batch verified",
                finish_reason="stop",
            )
        ]
    )

    result = CodingMode().execute(
        _ctx(
            llm_client,
            executor,
            state=state,
            services=services,
            user_input="yes",
        )
    )

    assert result.status == "done"
    assert state.pending_confirmation_command is None
    assert [command.args["path"] for command in executor.calls[:2]] == [
        "demo/pyproject.toml",
        "demo/README.md",
    ]
    assert all(
        command.inputs["confirmation_grant_id"].startswith("local-confirmation-")
        for command in executor.calls[:2]
    )
    assert policy_api._grant_ids == ["grant-1", "grant-2"]
    assert all(
        command.inputs["confirmation_source"] == "policy_replay"
        for command in executor.calls[:2]
    )
    first_llm_messages = llm_client.calls[0]["messages"]
    assert all(message.content != "yes" for message in first_llm_messages)
    assert sum(1 for message in first_llm_messages if message.role == "tool") >= 2
    assert validate_tool_transcript(LLMRequest(messages=first_llm_messages)) == (
        "canonical_events"
    )
    assert any(
        "do not repeat the same confirmed tool calls" in message.content
        for message in first_llm_messages
        if message.role == "user"
    )
    assert result.action_result is not None
    assert result.action_result.outputs["tool_execution_count"] >= 2
    assert [
        item["tool_name"] for item in result.action_result.outputs["tool_results"][:2]
    ] == ["file.write", "file.write"]


def test_coding_loop_replays_confirmed_batch_without_policy_grant_api() -> None:
    state = _state()
    payload = _coding_resume_payload()
    payload["messages"] = [{"role": "user", "content": "scaffold project", "meta": {}}]
    payload["tool_calls_made"] = []
    payload["scratchpad"] = {
        **dict(payload["scratchpad"]),
        "coding.plan_phases_executed": ["plan", "implement"],
    }
    state.module_state["coding"] = payload
    pending = ToolCommand(
        title="file.write",
        tool_name="file.write",
        args={"path": "demo/pyproject.toml", "body": "[project]"},
        inputs={"path": "demo/pyproject.toml", "body": "[project]"},
    )
    sibling = ToolCommand(
        title="file.write",
        tool_name="file.write",
        args={"path": "demo/README.md", "body": "# demo"},
        inputs={"path": "demo/README.md", "body": "# demo"},
    )
    state.pending_confirmation_command = attach_confirmation_replay_queue(
        pending, [sibling]
    )
    state.status = "waiting_user"
    state.post_action_user_message = confirmation_required_user_message(
        state.pending_confirmation_command
    )

    class _GrantRequiredExecutor(_FakeCommandExecutor):
        def execute_command(
            self,
            *,
            state: WorkingState,
            command: Any,
            logger: Any,
            preapproved: bool = False,
            approve_only: bool = False,
            include_reflect: bool = True,
        ) -> CommandExecutionOutcome:
            inputs = dict(getattr(command, "inputs", {}) or {})
            assert inputs.get("confirmation_source") == "policy_replay"
            assert str(inputs.get("confirmation_grant_id", "")).startswith(
                "local-confirmation-"
            )
            return super().execute_command(
                state=state,
                command=command,
                logger=logger,
                preapproved=preapproved,
                approve_only=approve_only,
                include_reflect=include_reflect,
            )

    executor = _GrantRequiredExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="batch verified",
                finish_reason="stop",
            )
        ]
    )

    result = CodingMode().execute(
        _ctx(llm_client, executor, state=state, user_input="yes")
    )

    assert result.status == "done"
    assert state.pending_confirmation_command is None
    assert [command.args["path"] for command in executor.calls[:2]] == [
        "demo/pyproject.toml",
        "demo/README.md",
    ]


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("task.delegate", {"mode": "sync"}),
        ("task.delegate", {"mode": "review"}),
        ("file.find", {"pattern": "*.py"}),
    ],
)
def test_project_confirmation_replay_preserves_context_in_provider_request(
    monkeypatch: pytest.MonkeyPatch, tool_name: str, args: dict[str, Any]
) -> None:
    from openminion.modules.brain.loop.strategies.coding import handler
    from openminion.modules.brain.runner.tick.context import (
        _apply_pending_confirmation_metadata_for_replay,
    )
    from openminion.modules.llm.providers.base import ProviderResponse
    from openminion.services.brain.client import OpenMinionLLMClient
    from openminion.tools.agent.plugin import TaskDelegateArgs
    from openminion.tools.file.plugin import FileFindArgs

    schema_model = TaskDelegateArgs if tool_name == "task.delegate" else FileFindArgs
    schema = schema_model.model_json_schema()
    monkeypatch.setattr(
        coding_runtime,
        "collect_runtime_tool_schemas",
        lambda _, *, metadata=None: [
            {**item, "parameters": schema} if item["name"] == tool_name else item
            for item in _coding_runtime_schemas()
        ],
    )
    state = _state()
    state.goal = "allow_once"
    state.pending_confirmation_goal = (
        "Repair app.py only; review the child before acceptance. No exec.run."
    )
    state.pending_confirmation_last_user_input = state.pending_confirmation_goal
    _apply_pending_confirmation_metadata_for_replay(state)
    state.module_state["adaptive_loop"] = {
        "message_transcript": [{"role": "user", "content": "stale plan and task"}]
    }
    plan = {
        "plan_id": "approved-repair-plan",
        "objective": "Repair authorization",
        "steps": [
            {"step_id": "implement", "description": "Implement", "status": "completed"},
            {"step_id": "review", "description": "Review", "status": "in_progress"},
            {"step_id": "accept", "description": "Accept", "status": "pending"},
        ],
    }
    monkeypatch.setattr(handler, "_canonical_project_plan", lambda _: (plan, True))
    payloads = []

    async def record(request):
        from openminion.modules.llm.client_call import provider_request_payload

        payloads.append(provider_request_payload(request))
        return ProviderResponse(text="Awaiting the next project step.")

    client = OpenMinionLLMClient(
        SimpleNamespace(name="recording"), invoke_provider_request=record
    )
    command = ToolCommand(title="Confirmed tool", tool_name=tool_name, args=args)
    action = ActionResult(
        command_id=command.command_id,
        status="success",
        summary="Verified isolated child; parent unchanged until acceptance.",
        outputs={
            "child_artifact": {"record_alias": "child-artifact-1"},
            "status": "passed",
        },
    )
    executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(approved_command=command, action_result=action)
        ]
    )
    ctx = _ctx(client, executor, state=state, user_input=None)
    ctx.decision.reason_code = "confirmation_replay"
    ctx.decision._seeded_commands = [command]

    CodingMode().execute(ctx)

    messages, tools, _metadata = payloads[0]
    visible_schema = next(
        tool["input_schema"] for tool in tools if tool["name"] == tool_name
    )
    assert visible_schema == schema
    rendered = json.dumps(messages)
    assert rendered.count(state.goal) == 1
    assert rendered.count(plan["plan_id"]) == 1
    assert "stale plan and task" not in rendered
    assert json.dumps(plan, sort_keys=True) in messages[0]["content"]
    tool_index = next(
        i for i, message in enumerate(messages) if message["role"] == "tool"
    )
    assert messages[tool_index - 1]["tool_calls"][0]["id"] == command.command_id
    result = json.loads(messages[tool_index]["content"])
    assert result["summary"] == action.summary
    assert result["outputs"]["child_artifact"] == {"record_alias": "child-artifact-1"}
    assert [call.command_id for call in executor.calls] == [command.command_id]


def test_coding_loop_replays_seeded_confirmation_decision_without_llm_regeneration() -> (
    None
):
    state = _state()
    payload = _coding_resume_payload()
    payload["messages"] = [{"role": "user", "content": "scaffold project", "meta": {}}]
    payload["tool_calls_made"] = []
    payload["scratchpad"] = {
        **dict(payload["scratchpad"]),
        "coding.plan_phases_executed": ["plan", "implement"],
    }
    state.module_state["coding"] = payload
    state.status = "active"
    seeded = ToolCommand(
        title="file.write",
        tool_name="file.write",
        args={"path": "demo/README.md", "body": "# demo"},
        inputs={
            "path": "demo/README.md",
            "body": "# demo",
            "confirmation_source": "policy_replay",
            "confirmation_grant_id": "grant-seeded",
        },
    )
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="seeded write verified",
                finish_reason="stop",
            )
        ]
    )
    ctx = _ctx(llm_client, executor, state=state, user_input=None)
    ctx.decision.reason_code = "confirmation_replay"
    ctx.decision._seeded_commands = [seeded]

    result = CodingMode().execute(ctx)

    assert result.status == "done"
    assert [command.args["path"] for command in executor.calls[:1]] == [
        "demo/README.md"
    ]
    assert executor.calls[0].inputs["confirmation_source"] == "policy_replay"
    assert executor.calls[0].inputs["confirmation_grant_id"] == "grant-seeded"
    first_llm_messages = llm_client.calls[0]["messages"]
    assert any(message.role == "tool" for message in first_llm_messages)
    assert any(
        "do not repeat the same confirmed tool calls" in message.content
        for message in first_llm_messages
        if message.role == "user"
    )
    assert all(message.content != "yes" for message in first_llm_messages)
    assert result.action_result is not None
    assert result.action_result.outputs["tool_execution_count"] >= 1
    assert result.action_result.outputs["tool_results"][0]["tool_name"] == "file.write"


# job_pending exit


def test_coding_loop_stops_on_job_pending() -> None:
    from openminion.modules.brain.schemas import JobHandle, iso_now

    job = JobHandle(
        task_id="job-1",
        command_id=new_uuid(),
        provider="tool",
        status="pending",
        poll_after_ms=1000,
        created_at=iso_now(),
    )
    executor = _FakeCommandExecutor(
        outcomes=[
            CommandExecutionOutcome(
                approved_command=MagicMock(),
                action_result=ActionResult(
                    command_id=new_uuid(),
                    status="success",
                    summary="job started",
                ),
                job=job,
            )
        ]
    )
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="tc-1", name="exec.run", arguments={"cmd": "make test"})
                ],
            ),
        ]
    )
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)
    result = handler.execute(ctx)

    assert result.status == "job_pending"


def test_coding_loop_circular_pattern_returns_recoverable_result() -> None:
    llm_client = _FakeLLMClient()
    executor = _FakeCommandExecutor()
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)
    outcome = AdaptiveToolLoopOutcome(
        profile_name="coding_v1",
        mode_name="act_loop_adaptive",
        state=AdaptiveToolLoopState(),
        termination_reason=ADAPTIVE_TERM_CIRCULAR_PATTERN,
        allowed_tools=frozenset({"file.write", "exec.run"}),
        error_message="circular pattern",
    )

    result = handler._result_from_outcome(
        ctx,
        outcome=outcome,
        allowed_tools=frozenset({"file.write", "exec.run"}),
    )

    assert result.status == "waiting_user"
    assert "repeated the same tool pattern" in (result.message or "")
    assert result.action_result is not None
    assert result.action_result.error is not None
    assert result.action_result.error.code == "coding_circular_tool_pattern"


# LLM error response


def test_coding_loop_stops_on_llm_not_ok() -> None:
    from openminion.modules.llm.schemas import ResponseError

    llm_client = _FakeLLMClient(
        responses=[
            LLMResponse(
                ok=False,
                provider="fake",
                model="fake-model",
                output_text="",
                error=ResponseError(code="PROVIDER_ERROR", message="upstream error"),
            )
        ]
    )
    executor = _FakeCommandExecutor()
    handler = CodingMode()
    ctx = _ctx(llm_client, executor)
    result = handler.execute(ctx)

    assert result.status == "error"


# Runtime unavailable → prepare fails cleanly


def test_prepare_fails_when_no_raw_client() -> None:
    executor = _FakeCommandExecutor()
    services = _FakeServices()
    state = _state()
    ctx = ExecutionContext(
        state=state,
        decision=_decision(),
        user_input="test",
        logger=MagicMock(),
        options=SimpleNamespace(profile=None),
        llm_adapter=SimpleNamespace(),  # no .client attribute
        command_executor=executor,
        _services=services,
    )
    handler = CodingMode()
    prep = handler.prepare(ctx)
    assert prep.mode_result is not None
    assert prep.mode_result.status == "error"
    assert "llmclient" in (prep.mode_result.message or "").lower()


# prepare succeeds when client is present


def test_prepare_succeeds_with_valid_adapter() -> None:
    llm_client = _FakeLLMClient()
    executor = _FakeCommandExecutor()
    services = _FakeServices()
    state = _state()
    ctx = ExecutionContext(
        state=state,
        decision=_decision(),
        user_input="test",
        logger=MagicMock(),
        options=SimpleNamespace(profile=None),
        llm_adapter=_llm_adapter(llm_client),
        command_executor=executor,
        _services=services,
    )
    handler = CodingMode()
    prep = handler.prepare(ctx)
    assert prep.mode_result is None
    assert "started" in " ".join(s.get("detail_text", "") for s in services.statuses)


# Final text path emits telemetry with correct fields


def test_coding_loop_emits_telemetry_on_done() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _plan_response(
                json.dumps(
                    {
                        "goal": "finish task",
                        "phases": [{"name": "implement", "status": "active"}],
                        "current_phase": "implement",
                    }
                )
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="all done",
            ),
        ]
    )
    services = _FakeServices()
    state = _state()
    ctx = _ctx(llm_client, executor, state=state, services=services)
    handler = CodingMode()
    result = handler.execute(ctx)

    assert result.status == "done"
    # Telemetry should be in the action result outputs
    assert result.action_result is not None
    tel = result.action_result.outputs
    assert "coding.loop_iterations" in tel
    assert "coding.termination_reason" in tel
    assert tel["coding.termination_reason"] == "final_text"
    assert "coding.allowed_tools" in tel


def test_coding_loop_emits_adaptive_status_payload_during_execution() -> None:
    executor = _FakeCommandExecutor()
    llm_client = _FakeLLMClient(
        responses=[
            _read_only_plan_response(),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="",
                tool_calls=[
                    ToolCall(id="tc-1", name="file.read", arguments={"path": "a.py"})
                ],
            ),
            LLMResponse(
                ok=True,
                provider="fake",
                model="fake-model",
                output_text="done",
            ),
        ]
    )
    services = _FakeServices()
    ctx = _ctx(llm_client, executor, services=services)

    result = CodingMode().execute(ctx)

    assert result.status == "done"
    adaptive_payloads = [item.get("payload") or {} for item in services.statuses]
    assert any(
        payload.get("adaptive.profile") == "coding_v1" for payload in adaptive_payloads
    )
    assert any(payload.get("adaptive.mode") == "act" for payload in adaptive_payloads)
    assert any(
        payload.get("adaptive.tool_calls_total") == 1 for payload in adaptive_payloads
    )
    assert any(
        payload.get("tool_schema_shortlisting.candidate_count") == 19
        and payload.get("tool_schema_shortlisting.active_count") == 7
        for payload in adaptive_payloads
    )
