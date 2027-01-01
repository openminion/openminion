from __future__ import annotations

from dataclasses import dataclass, field
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from openminion.modules.brain.loop.tools import (
    ADAPTIVE_TERM_JOB_PENDING,
    ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY,
    engine,
    run_adaptive_tool_loop,
)
from openminion.modules.brain.loop.tools.profiler import LoopProfiler
from openminion.modules.brain.loop.tools.parallel import execute_parallel_tool_batch
from openminion.modules.brain.loop.tools.contracts import (
    AdaptiveToolLoopProfile,
    CommandExecutionOutcome,
    PreparedToolDispatch,
    PrepareOutcome,
    RawToolResult,
)
from openminion.modules.brain.schemas import (
    ActionResult,
    JobHandle,
    ToolCommand,
    iso_now,
)
from openminion.modules.llm.schemas import LLMResponse, Message, ToolCall
from tests.brain.tool_loops.test_engine import (
    _FakeRuntime,
    _LoopContext,
    _profile,
    _state,
    _tool_specs,
)


# Fake infrastructure


@dataclass
class _FakeTool:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


@dataclass
class _FakeOutcome:
    summary: str
    action_result: Any = None
    job: Any = None


@dataclass
class _FakeCtx:
    call_order: list[str] = field(default_factory=list)
    command_ids: list[str] = field(default_factory=list)
    state: Any = None

    def execute_command(
        self, *, command, include_reflect: bool = False
    ) -> _FakeOutcome:
        tool_name = str(getattr(command, "tool_name", "") or "")
        self.call_order.append(tool_name)
        self.command_ids.append(command.command_id)
        return _FakeOutcome(summary=f"result of {tool_name}")

    def emit_status(self, **_: Any) -> None:
        pass


@dataclass
class _PreparedCtx:
    prepared_calls: list[str] = field(default_factory=list)
    worker_calls: list[str] = field(default_factory=list)
    finalized_calls: list[str] = field(default_factory=list)
    immediate_calls: list[str] = field(default_factory=list)
    state: Any = None

    def prepare_tool_dispatch(
        self,
        *,
        command,
        include_reflect: bool = False,
    ) -> PreparedToolDispatch | PrepareOutcome:
        del include_reflect
        tool_name = str(getattr(command, "tool_name", "") or "")
        self.prepared_calls.append(tool_name)
        if tool_name == "weather":
            return PrepareOutcome(
                approved_command=command,
                original_command=command,
                command_id="cmd-weather",
                tool_name=tool_name,
                disposition="ask_user",
                action_result=ActionResult(
                    command_id="cmd-weather",
                    status="needs_user",
                    summary="need approval",
                ),
            )
        return PreparedToolDispatch(
            approved_command=command,
            original_command=command,
            command_id=f"cmd-{tool_name}",
            tool_name=tool_name,
            validated_args=dict(getattr(command, "args", {}) or {}),
            session_id="s",
            trace_id="t",
            agent_id="a",
            lineage={},
            permission_mode="ask",
            payload={"tool_name": tool_name},
        )

    def execute_prepared_tool_dispatch(self, *, prepared_dispatch) -> RawToolResult:
        self.worker_calls.append(prepared_dispatch.tool_name)
        return RawToolResult(
            command_id=prepared_dispatch.command_id,
            tool_name=prepared_dispatch.tool_name,
            raw_output={"summary": f"ran {prepared_dispatch.tool_name}"},
        )

    def finalize_tool_result(
        self,
        *,
        prepared_dispatch,
        raw_result,
    ) -> CommandExecutionOutcome:
        self.finalized_calls.append(prepared_dispatch.tool_name)
        return CommandExecutionOutcome(
            approved_command=prepared_dispatch.approved_command,
            action_result=ActionResult(
                command_id=raw_result.command_id,
                status="success",
                summary=str(raw_result.raw_output.get("summary", "")),
            ),
        )

    def finalize_prepare_outcome(
        self,
        *,
        prepare_outcome,
    ) -> CommandExecutionOutcome:
        self.immediate_calls.append(prepare_outcome.tool_name)
        return CommandExecutionOutcome(
            approved_command=prepare_outcome.approved_command,
            action_result=prepare_outcome.action_result,
        )

    def emit_status(self, **_: Any) -> None:
        pass


def _read_tool(path: str) -> _FakeTool:
    return _FakeTool(name="file.read", arguments={"path": path}, id=f"call:{path}")


def _independent_reads(count: int) -> list[_FakeTool]:
    return [_read_tool(f"/src/file{i}.py") for i in range(count)]


def _run_graph(loop_ctx, calls: list[ToolCall]):
    names = frozenset(call.name for call in calls)
    return run_adaptive_tool_loop(
        loop_ctx,
        profile=_profile(
            allowed_tools=names,
            provider_parallel_tool_capacity=2,
            allow_llm_recovery_after_tool_failure=False,
        ),
        runtime=_FakeRuntime(
            responses=[
                LLMResponse(
                    ok=True,
                    provider="fake",
                    model="local",
                    output_text="",
                    tool_calls=calls,
                )
            ]
        ),
        model="local",
        initial_messages=[Message(role="user", content="Run the requested tools.")],
        tool_specs=_tool_specs(*names),
    )


@pytest.mark.parametrize("pending", [True, False], ids=["job", "timeout"])
def test_graph_skipped_dependent_never_masks_or_charges_before_prerequisite(
    pending: bool,
) -> None:
    job = (
        JobHandle(
            task_id="job-1",
            command_id="X",
            provider="tool",
            status="pending",
            poll_after_ms=1000,
            created_at=iso_now(),
        )
        if pending
        else None
    )
    result = ActionResult(
        command_id="X",
        status="success" if pending else "timeout",
        summary="started" if pending else "timeout",
    )
    ctx = _LoopContext(
        state=_state(),
        outcomes=[
            CommandExecutionOutcome(
                approved_command=ToolCommand(
                    command_id="X", title="run", tool_name="exec.run"
                ),
                action_result=result,
                job=job,
            )
        ],
    )
    calls = [
        ToolCall(
            id="Y", name="file.read", arguments={"path": "b.txt"}, depends_on=["X"]
        ),
        ToolCall(id="X", name="exec.run", arguments={"cmd": "build"}),
    ]
    with (
        patch.object(LoopProfiler, "record_tool_call") as profile,
        patch.object(
            engine, "_build_tool_failure_recovery_message", return_value=None
        ) as recover,
    ):
        outcome = _run_graph(ctx, calls)

    assert [command.command_id for command in ctx.commands] == ["X"]
    assert outcome.termination_reason == (
        ADAPTIVE_TERM_JOB_PENDING if pending else ADAPTIVE_TERM_TOOL_FAILURE_NO_RECOVERY
    )
    assert outcome.job is job
    assert outcome.action_result is result
    assert ctx.state.budgets_remaining.tool_calls == 4
    assert outcome.state.total_tool_calls == 1
    assert outcome.state.tool_calls_made == ["exec.run"]
    profile.assert_called_once_with("exec.run", 0)
    assert [c.kwargs["tool_name"] for c in recover.call_args_list] == (
        [] if pending else ["exec.run"]
    )
    messages = [m for m in outcome.state.messages if m.role == "tool"]
    assert [m.tool_call_id for m in messages] == ["Y", "X"]
    assert messages[0].tool_error["code"] == "DEPENDENCY_FAILED"


# Test 1: Capacity=1 serializes all independent reads


def test_capacity_1_serializes_all() -> None:
    ctx = _FakeCtx()
    tools = _independent_reads(3)

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=tools,
        include_reflect=False,
        provider_parallel_tool_capacity=1,
    )

    # With capacity=1 all calls go sequential, no parallel fan-out
    assert result.parallel_fan_out_count == 0
    assert result.tool_calls_sequential == 3
    assert result.tool_calls_parallel == 0
    assert len(result.ordered_results) == 3
    assert ctx.command_ids == [f"call:/src/file{index}.py" for index in range(3)]


# Test 2: Capacity=2 sub-batches a group of 4 into two parallel runs of 2


def test_capacity_2_sub_batches_group_of_4() -> None:
    ctx = _FakeCtx()
    tools = _independent_reads(4)

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=tools,
        include_reflect=False,
        provider_parallel_tool_capacity=2,
    )

    # Two sub-batches of 2 → 2 fan-out events, 4 parallel calls
    assert result.parallel_fan_out_count == 2
    assert result.tool_calls_parallel == 4
    assert result.tool_calls_sequential == 0
    assert len(result.ordered_results) == 4


# Test 3: Default capacity (0) preserves unlimited parallelism


def test_default_capacity_unlimited_preserves_parallel() -> None:
    ctx = _FakeCtx()
    tools = _independent_reads(3)

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=tools,
        include_reflect=False,
        provider_parallel_tool_capacity=0,  # unlimited
    )

    # Should fan out as a single group of 3
    assert result.parallel_fan_out_count == 1
    assert result.tool_calls_parallel == 3
    assert result.tool_calls_sequential == 0


def test_seeded_tool_command_preserves_confirmation_replay_inputs() -> None:
    captured_inputs: list[dict[str, Any]] = []

    @dataclass
    class _CaptureCtx(_FakeCtx):
        def execute_command(
            self, *, command, include_reflect: bool = False
        ) -> _FakeOutcome:
            captured_inputs.append(dict(getattr(command, "inputs", {}) or {}))
            return super().execute_command(
                command=command,
                include_reflect=include_reflect,
            )

    ctx = _CaptureCtx()
    command = ToolCommand(
        title="write file",
        tool_name="file.write",
        args={"path": "README.md", "content": "ok"},
        inputs={
            "confirmation_source": "policy_replay",
            "confirmation_grant_id": "grant-123",
        },
    )

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=[command],
        include_reflect=False,
        provider_parallel_tool_capacity=1,
    )

    assert result.tool_calls_sequential == 1
    assert captured_inputs == [
        {
            "confirmation_source": "policy_replay",
            "confirmation_grant_id": "grant-123",
        }
    ]


# Test 4: Profile field defaults to 1 (serial guardrail)


def test_profile_default_capacity_is_serial_guardrail() -> None:
    profile = AdaptiveToolLoopProfile(
        profile_name="test",
        mode_name="act",
        tool_exposure_policy="explicit_allowlist",
        allowed_tools=frozenset({"tool_a"}),
    )
    assert profile.provider_parallel_tool_capacity == 1


# Test 5: Capacity=3 allows a group of 3 to fully parallelize


def test_capacity_3_allows_full_parallel_for_group_of_3() -> None:
    ctx = _FakeCtx()
    tools = _independent_reads(3)

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=tools,
        include_reflect=False,
        provider_parallel_tool_capacity=3,
    )

    assert result.parallel_fan_out_count == 1
    assert result.tool_calls_parallel == 3
    assert result.tool_calls_sequential == 0


# Test 6: Ordered results preserve input index order regardless of capacity


def test_ordered_results_preserve_index_order() -> None:
    ctx = _FakeCtx()
    tools = _independent_reads(4)

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=tools,
        include_reflect=False,
        provider_parallel_tool_capacity=2,
    )

    assert len(result.ordered_results) == len(tools)
    for i, (tc, outcome) in enumerate(result.ordered_results):
        assert tc is tools[i]


def test_prepare_outcome_bypasses_worker_pool_and_preserves_order() -> None:
    ctx = _PreparedCtx()
    tools = [
        _FakeTool(name="weather", arguments={"location": "SF"}),
        _read_tool("/src/file1.py"),
    ]

    result = execute_parallel_tool_batch(
        loop_state=SimpleNamespace(scratchpad={}),
        loop_ctx=ctx,
        tool_calls=tools,
        include_reflect=False,
        provider_parallel_tool_capacity=2,
    )

    assert ctx.prepared_calls == ["weather", "file.read"]
    assert ctx.worker_calls == ["file.read"]
    assert ctx.immediate_calls == ["weather"]
    assert ctx.finalized_calls == ["file.read"]
    assert [tc.name for tc, _ in result.ordered_results] == ["weather", "file.read"]


def test_parallel_workers_receive_distinct_copied_contexts() -> None:
    marker: ContextVar[str] = ContextVar("parallel_marker", default="missing")

    @dataclass
    class _ContextCtx(_FakeCtx):
        seen: list[str] = field(default_factory=list)

        def execute_command(
            self, *, command, include_reflect: bool = False
        ) -> _FakeOutcome:
            self.seen.append(marker.get())
            return super().execute_command(
                command=command,
                include_reflect=include_reflect,
            )

    ctx = _ContextCtx()
    token = marker.set("turn-a")
    try:
        execute_parallel_tool_batch(
            loop_state=SimpleNamespace(scratchpad={}),
            loop_ctx=ctx,
            tool_calls=_independent_reads(2),
            include_reflect=False,
            provider_parallel_tool_capacity=2,
        )
    finally:
        marker.reset(token)

    assert ctx.seen == ["turn-a", "turn-a"]


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("failed_index", [0, 1])
def test_cancelled_batch_persists_completed_siblings(
    tmp_path, prepared, capacity, failed_index
):
    import asyncio
    from threading import Barrier

    from openminion.modules.brain.adapters.session.runtime import SessctlAdapter
    from openminion.modules.brain.loop.tools.transcript import (
        persist_requested_tool_calls,
        replay_tool_messages,
    )
    from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore

    store = SQLiteSessionStore(tmp_path / "parallel.db")
    try:
        session_id = store.create_session(initial_agent_id="main", profile_version="1")
        ctx = _PreparedCtx() if prepared else _FakeCtx()
        ctx.session_api = SessctlAdapter(store)
        ctx.state = SimpleNamespace(session_id=session_id, trace_id="turn")
        loop_state = SimpleNamespace(scratchpad={})
        calls = [
            ToolCall(id=f"call-{i}", name="file.read", arguments={"path": f"/{i}"})
            for i in range(2)
        ]
        persist_requested_tool_calls(
            ctx, loop_state=loop_state, turn_scope_id="turn", tool_calls=calls
        )
        entered = []
        barrier = Barrier(2)

        def execute(command):
            index = int(command.args["path"].removeprefix("/"))
            entered.append(index)
            if capacity == 2:
                barrier.wait(timeout=2)
            if index == failed_index:
                raise asyncio.CancelledError("handler cancelled")
            return RawToolResult(
                command_id=command.command_id,
                tool_name=command.tool_name,
                raw_output={"summary": f"completed {index}"},
            )

        def execute_command(*, command, include_reflect):
            raw = execute(command)
            return CommandExecutionOutcome(
                approved_command=command,
                action_result=ActionResult(
                    command_id=command.command_id,
                    status="success",
                    summary=raw.raw_output["summary"],
                ),
            )

        if prepared:
            ctx.execute_prepared_tool_dispatch = lambda *, prepared_dispatch: execute(
                prepared_dispatch.approved_command
            )
        else:
            ctx.execute_command = execute_command
        with pytest.raises(asyncio.CancelledError, match="handler cancelled"):
            execute_parallel_tool_batch(
                loop_ctx=ctx,
                loop_state=loop_state,
                tool_calls=calls,
                include_reflect=False,
                provider_parallel_tool_capacity=capacity,
            )
        expected = [1 - failed_index] if capacity == 2 or failed_index == 1 else []
        assert sorted(entered) == (
            [0, 1] if capacity == 2 or failed_index == 1 else [0]
        )
        transcript = store.get_tool_transcript(session_id)
        terminals = [
            e for e in transcript["events"] if e["event_type"] == "tool.call.completed"
        ]
        assert [e["payload"]["call_id"] for e in terminals] == [
            f"call-{i}" for i in expected
        ]
        messages = replay_tool_messages(ctx.session_api, session_id)
        assert len(messages) == 3
        assert sum(m.tool_error is None for m in messages[1:]) == len(expected)
    finally:
        store.close()
