"""SDK tool boundaries through real runtime and local provider requests."""

import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from typing import Annotated

import pydantic
import pytest
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator

from openminion import Agent, APIRuntime, Handoff, tool
from openminion.api.queries.runs import list_run_events, list_runs
from openminion.modules.tool.framework import build_registrar
from openminion.base.config import OpenMinionConfig, save_config
from openminion.base.config.core import ActionPolicyRuleConfig, ActionPolicyMatchConfig
from openminion.modules.policy.runtime.action_policy import derive_tool_risk_registry
from tests._csc_fixtures import _csc_install_default_agent

_SERIALIZE_BY_ALIAS_CONFIG = "serialize_by_alias" in ConfigDict.__annotations__


@pytest.fixture
def sdk_tools(tmp_path, monkeypatch):
    requests = []
    state = {"tool_sent": False, "unsolicited": False, "tool_name": "lookup_order"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            tool_choice = request.get("tool_choice")
            forced_name = (
                tool_choice.get("function", {}).get("name")
                if isinstance(tool_choice, dict)
                else ""
            )
            submit_tool = next(
                (
                    item
                    for item in request.get("tools", [])
                    if item["function"]["name"] == "submit_output"
                ),
                None,
            )
            special_arguments = None
            if forced_name == "submit_output" and submit_tool is not None:
                schema = submit_tool["function"].get("parameters", {})
                title = schema.get("title")
                if title == "ClosureJudgment":
                    special_arguments = {"satisfied": True, "next_action": "close"}
                elif title == "FinalizationStatus":
                    special_arguments = {
                        "status": "final_answer",
                        "reasoning": "answered",
                    }
            if special_arguments is not None:
                body = json.dumps(
                    {
                        "id": "local-response",
                        "object": "chat.completion",
                        "model": "local",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "local-submit",
                                            "type": "function",
                                            "function": {
                                                "name": "submit_output",
                                                "arguments": json.dumps(
                                                    special_arguments
                                                ),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 5,
                            "completion_tokens": 5,
                            "total_tokens": 10,
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            names = [item["function"]["name"] for item in request.get("tools", [])]
            name = next(
                (
                    name
                    for name in names
                    if name
                    in {
                        state["tool_name"],
                        "transfer_to_child",
                        state.get("child_tool_name"),
                    }
                ),
                None,
            )
            if state["unsolicited"] and not names:
                name = "lookup_order"
            message = {"role": "assistant", "content": '{"answer":"LOCAL_MARKER"}'}
            if state.get("echo_tool_result"):
                results = [
                    m["content"] for m in request["messages"] if m["role"] == "tool"
                ]
                if results:
                    message["content"] = json.dumps({"answer": results[-1]})
            finish = "stop"
            sent_key = (
                "child_tool_sent"
                if name == state.get("child_tool_name")
                else "tool_sent"
            )
            if name and not state.get(sent_key, False):
                state[sent_key] = True
                arguments = (
                    state.get("tool_arguments", {"order_id": "A-104"})
                    if name != "transfer_to_child"
                    else {"message": "Return LOCAL_MARKER."}
                )
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "local-call",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            body = json.dumps(
                {
                    "id": "local-response",
                    "object": "chat.completion",
                    "model": "local",
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": finish}
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 5,
                        "total_tokens": 10,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LOCAL_SDK_KEY", "dummy-local")
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="openai")
    config.providers.openai.api_key_env = "LOCAL_SDK_KEY"
    config.providers.openai.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    config.action_policy.rules = [
        ActionPolicyRuleConfig(
            match=ActionPolicyMatchConfig(tool_name="lookup_order"), mode="ask"
        )
    ]
    config.runtime.process_mode = "single-process"
    config.runtime.daemon_auto_start = False
    config.storage.path = str(tmp_path / "state.db")
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    runtime = APIRuntime.from_config_path(
        str(config_path), home_root=tmp_path, data_root=tmp_path / "data"
    )
    try:
        yield runtime, requests, state
    finally:
        runtime.close()
        server.shutdown()
        server.server_close()
        thread.join()


class Answer(BaseModel):
    answer: str


@pytest.mark.parametrize("tools", [None, []])
def test_empty_tools_differs_from_defaults(sdk_tools, tools):
    runtime, requests, _state = sdk_tools
    result = Agent(runtime=runtime, tools=tools, output_type=Answer).run("Say hello.")
    assert result.output.answer == "LOCAL_MARKER"
    execution_schemas = [
        t["function"]["name"]
        for request in requests
        for t in request.get("tools", [])
        if t["function"]["name"] != "submit_output"
    ]
    assert bool(execution_schemas) is (tools is None)


@pytest.mark.parametrize(
    "decision",
    ["allow", "async", "deny", "error", "cancel", "cancel_deny", "interactive"],
)
def test_action_policy_callback_controls_execution(sdk_tools, decision):
    runtime, _requests, _state = sdk_tools
    calls, approvals = [], []
    cancelled = Event()
    session_id = f"callback-policy-{decision}"

    @tool(dangerous=True)
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return "ready"

    def approve(name, args, approval_id):
        approvals.append((name, args, approval_id))
        if decision == "error":
            raise RuntimeError("fixture callback failed")
        if decision in {"cancel", "cancel_deny"}:
            cancelled.set()
        return decision in {"allow", "async", "cancel"}

    async def approve_async(*args):
        return approve(*args)

    callback = approve_async if decision == "async" else approve
    agent = Agent(
        runtime=runtime,
        session_id=session_id,
        tools=[lookup_order],
        forced_tools=["lookup_order"],
        output_type=Answer if decision in {"allow", "async"} else str,
    )
    if decision in {"cancel", "cancel_deny"}:
        with pytest.raises(RuntimeError, match="cancelled"):
            agent.run("Check A-104", approval_callback=approve, cancel_event=cancelled)
        runs = list_runs(None, session_id=session_id, runtime=runtime)["runs"]
        assert len(runs) == 1 and runs[0]["state"] == "failed"
        events = list_run_events(
            None, session_id=session_id, run_id=runs[0]["run_id"], runtime=runtime
        )["events"]
        assert events[-1]["event_type"] == "run.failed"
        assert events[-1]["payload"]["error_code"] == "CancelledError"
    else:
        result = agent.run(
            "Check A-104",
            approval_callback=None if decision == "interactive" else callback,
        )
        if decision in {"allow", "async"}:
            assert result.output.answer == "LOCAL_MARKER"
        if decision == "error":
            assert result.metadata["brain_status"] == "error"
            assert result.metadata["error_message"] == "fixture callback failed"
        if decision == "interactive":
            assert "CONFIG_RULE_ASK" in result.text
    assert len(approvals) == (0 if decision == "interactive" else 1)
    if approvals:
        assert approvals[0][0] == "lookup_order"
        assert approvals[0][1] == {"order_id": "A-104"}
        assert approvals[0][2]
    assert calls == (["A-104"] if decision in {"allow", "async"} else [])
    if decision in {"allow", "async"}:
        _state["tool_sent"] = False
        followup = Agent(
            runtime=runtime,
            session_id=session_id,
            tools=[lookup_order],
            forced_tools=["lookup_order"],
        )
        result = followup.run("Check A-104 again.")
        assert "CONFIG_RULE_ASK" in result.text
        assert len(approvals) == 1
        assert calls == ["A-104"]


@pytest.mark.parametrize("decision", ["allow_once", "deny", "cancel"])
def test_submitted_turn_delivers_policy_approval(sdk_tools, decision):
    runtime, _requests, _state = sdk_tools
    calls = []
    session_id = f"stream-policy-{decision}"

    @tool(dangerous=True)
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return "ready"

    build_registrar(lookup_order.tool_family_spec()).register(runtime.tools)
    runtime.tools.get("lookup_order").prompt_visible_runtime_name = True
    handle = runtime.submit_turn(
        payload={
            "message": "Check A-104",
            "session_id": session_id,
            "allowed_tools": ["lookup_order"],
            "forced_tools": ["lookup_order"],
            "timeout_seconds": 10,
        }
    )
    requested = []
    for chunk in handle.stream(timeout_s=15):
        if chunk.kind != "approval" or chunk.data["phase"] != "requested":
            continue
        requested.append(chunk.data)
        assert calls == []
        assert chunk.data["tool_name"] == "lookup_order"
        if decision == "cancel":
            assert handle.cancel()
        else:
            assert handle.resolve_approval(
                approval_id=chunk.data["approval_id"], decision=decision
            )
    response = handle.result(timeout_s=2)
    assert len(requested) == 1
    assert calls == (["A-104"] if decision == "allow_once" else [])
    assert not handle.resolve_approval(
        approval_id=requested[0]["approval_id"], decision="allow_once"
    )
    runs = list_runs(None, session_id=session_id, runtime=runtime)["runs"]
    assert len(runs) == 1
    events = list_run_events(
        None, session_id=session_id, run_id=runs[0]["run_id"], runtime=runtime
    )["events"]
    terminal_events = [
        event
        for event in events
        if event["event_type"] in {"run.completed", "run.failed", "run.cancelled"}
    ]
    assert terminal_events == [events[-1]]
    if decision == "cancel":
        assert response.final_text == ""
        assert response.errors and response.errors[0].code == "cancelled"
        assert runs[0]["state"] == "failed"
        assert events[-1]["event_type"] == "run.failed"
        assert events[-1]["payload"]["error_code"] == "CancelledError"
    else:
        assert response.errors == []
        assert runs[0]["state"] == "completed"
        assert events[-1]["event_type"] == "run.completed"


def test_submitted_turn_cancel_races_never_persist_completed_or_run_tool(
    sdk_tools, monkeypatch
):
    from openminion.services.runtime.manager import TurnHandle

    runtime, _requests, state = sdk_tools
    calls = []
    post_allow_cancels = []
    race_session = "stream-allow-then-cancel"

    @tool(dangerous=True)
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return "ready"

    build_registrar(lookup_order.tool_family_spec()).register(runtime.tools)
    runtime.tools.get("lookup_order").prompt_visible_runtime_name = True
    state["tool_sent"] = False

    base_request_approval = TurnHandle.request_approval

    def request_approval_then_cancel(handle: TurnHandle, **kwargs):
        approved = base_request_approval(handle, **kwargs)
        if approved and handle.session_id == race_session:
            post_allow_cancels.append(handle.cancel())
        return approved

    monkeypatch.setattr(TurnHandle, "request_approval", request_approval_then_cancel)
    race_handle = runtime.submit_turn(
        payload={
            "message": "Check A-104",
            "session_id": race_session,
            "allowed_tools": ["lookup_order"],
            "forced_tools": ["lookup_order"],
            "timeout_seconds": 10,
        }
    )
    requested = []
    for chunk in race_handle.stream(timeout_s=15):
        if chunk.kind == "approval" and chunk.data["phase"] == "requested":
            requested.append(chunk.data)
            assert race_handle.resolve_approval(
                approval_id=chunk.data["approval_id"], decision="allow_once"
            )
    race_response = race_handle.result(timeout_s=2)
    assert len(requested) == 1
    assert post_allow_cancels == [True]
    assert calls == []
    assert race_response.final_text == ""
    assert race_response.errors and race_response.errors[0].code == "cancelled"
    race_runs = list_runs(None, session_id=race_session, runtime=runtime)["runs"]
    assert len(race_runs) == 1 and race_runs[0]["state"] == "failed"
    events = list_run_events(
        None, session_id=race_session, run_id=race_runs[0]["run_id"], runtime=runtime
    )["events"]
    terminal_events = [
        event
        for event in events
        if event["event_type"] in {"run.completed", "run.failed", "run.cancelled"}
    ]
    assert terminal_events == [events[-1]]
    assert events[-1]["event_type"] == "run.failed"
    assert events[-1]["payload"]["error_code"] == "CancelledError"


@pytest.mark.parametrize("forced", [False, True])
def test_empty_tools_blocks_unsolicited_provider_calls(sdk_tools, forced):
    runtime, requests, state = sdk_tools
    calls = []

    @tool
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return "ready"

    build_registrar(lookup_order.tool_family_spec()).register(runtime.tools)
    runtime.tools.get("lookup_order").prompt_visible_runtime_name = True
    state["unsolicited"] = True
    Agent(
        runtime=runtime, tools=[], forced_tools=["lookup_order"] if forced else []
    ).run("Check A-104")
    assert calls == []
    assert all(
        t["function"]["name"] == "submit_output"
        for request in requests
        for t in request.get("tools", [])
    )


def test_explicit_handoff_remains_available_with_empty_tools(sdk_tools):
    runtime, requests, _state = sdk_tools
    child = Agent(runtime=runtime, name="child", tools=[])
    parent = Agent(runtime=runtime, tools=[], handoffs=[Handoff(target=child)])
    parent.run("Say hello.", approval_callback=lambda *_args: True)
    assert any(
        t["function"]["name"] == "transfer_to_child"
        for request in requests
        for t in request.get("tools", [])
    )


@pytest.mark.parametrize("callback", [None, "allow", "deny"])
@pytest.mark.parametrize("rule", [None, "ask", "block"])
@pytest.mark.parametrize(
    "kind", ["format_report", "lookup_order", "dangerous", "handoff"]
)
def test_declared_tools_enforce_policy_and_approval(sdk_tools, callback, rule, kind):
    runtime, requests, state = sdk_tools
    calls, approvals = [], []
    name = "transfer_to_child" if kind == "handoff" else kind
    state.update(tool_name=name, echo_tool_result=True)
    runtime.config.action_policy.rules = (
        [
            ActionPolicyRuleConfig(
                match=ActionPolicyMatchConfig(tool_name=name), mode=rule
            )
        ]
        if rule
        else []
    )

    @tool(
        name=name,
        min_scope="READ_ONLY",
        idempotent=True,
        dangerous=kind == "dangerous",
    )
    def handler(order_id: str) -> str:
        calls.append(order_id)
        return "HANDLER_RESULT"

    child = Agent(runtime=runtime, name="child", tools=[])
    agent = Agent(
        runtime=runtime,
        tools=[] if kind == "handoff" else [handler],
        handoffs=[Handoff(target=child)] if kind == "handoff" else [],
    )

    def approve(tool_name, args, approval_id):
        approvals.append((tool_name, args, approval_id))
        return callback == "allow"

    result = agent.run(
        "Check A-104",
        approval_callback=approve if callback else None,
    )
    needs_approval = rule == "ask" or kind in {"dangerous", "handoff"}
    should_run = rule != "block" and (not needs_approval or callback == "allow")
    assert len(approvals) == int(bool(callback) and needs_approval and rule != "block")
    if approvals:
        assert approvals[0][0] == name
        assert approvals[0][1] == (
            {"message": "Return LOCAL_MARKER."}
            if kind == "handoff"
            else {"order_id": "A-104"}
        )
        assert approvals[0][2]
    child_requests = [
        request
        for request in requests
        if not request.get("tools")
        and any(
            m.get("role") == "user" and "Return LOCAL_MARKER." in str(m.get("content"))
            for m in request["messages"]
        )
    ]
    if kind == "handoff":
        assert bool(child_requests) is should_run
        if should_run:
            assert "LOCAL_MARKER" in result.text
    else:
        assert calls == (["A-104"] if should_run else [])
        if should_run:
            assert "HANDLER_RESULT" in result.text
    if needs_approval and callback is None and rule != "block":
        assert (
            f"Risk: {'write' if kind == 'handoff' else 'destructive' if kind == 'dangerous' else 'read'}"
            in result.text
        )
        if kind == "handoff":
            assert "Side effects: local" in result.text
            assert "Reversibility: unknown" in result.text
    if rule == "block":
        assert "configured exact-tool rule" in result.text


def test_handoff_approval_does_not_authorize_child_tools(sdk_tools):
    runtime, _requests, state = sdk_tools
    calls, approvals = [], []
    state.update(
        tool_name="transfer_to_child",
        child_tool_name="lookup_order",
        echo_tool_result=True,
    )
    runtime.config.action_policy.rules = []

    @tool(dangerous=True)
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return "CHILD_HANDLER_RESULT"

    build_registrar(lookup_order.tool_family_spec()).register(runtime.tools)
    spec = runtime.tools.get("lookup_order")
    spec.prompt_visible_runtime_name = True
    for key, risk in derive_tool_risk_registry({"lookup_order": spec}).items():
        runtime.action_policy.register_risk(key, risk)
    child = Agent(
        runtime=runtime,
        name="child",
        tools=["lookup_order"],
    )

    def approve(name, _args, _approval_id):
        approvals.append(name)
        return True

    result = Agent(runtime=runtime, tools=[], handoffs=[Handoff(target=child)]).run(
        "delegate",
        approval_callback=approve,
    )
    assert approvals == ["transfer_to_child"]
    assert calls == []
    assert "Risk: destructive" in result.text


@pytest.mark.parametrize(
    ("parent_decision", "child_decision"),
    [
        ("deny", "allow"),
        ("allow", "none"),
        ("allow", "allow"),
        ("allow", "async"),
        ("allow", "deny"),
        ("allow", "error"),
    ],
)
def test_handoff_child_approval_callback_controls_child_tools_distinct_from_parent(
    sdk_tools,
    parent_decision: str,
    child_decision: str,
):
    runtime, _requests, state = sdk_tools
    calls, parent_approvals, child_approvals = [], [], []
    state.update(
        tool_name="transfer_to_child",
        child_tool_name="lookup_order",
        echo_tool_result=True,
    )
    runtime.config.action_policy.rules = []

    @tool(dangerous=True)
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return "CHILD_HANDLER_RESULT"

    build_registrar(lookup_order.tool_family_spec()).register(runtime.tools)
    spec = runtime.tools.get("lookup_order")
    spec.prompt_visible_runtime_name = True
    for key, risk in derive_tool_risk_registry({"lookup_order": spec}).items():
        runtime.action_policy.register_risk(key, risk)
    child = Agent(runtime=runtime, name="child", tools=["lookup_order"])

    def approve_child(name, args, approval_id):
        child_approvals.append((name, args, approval_id))
        if child_decision == "error":
            raise RuntimeError("child callback failed")
        return child_decision in {"allow", "async"}

    async def approve_child_async(name, args, approval_id):
        return approve_child(name, args, approval_id)

    child_callback = (
        None
        if child_decision == "none"
        else (approve_child_async if child_decision == "async" else approve_child)
    )
    parent = Agent(
        runtime=runtime,
        tools=[],
        handoffs=[Handoff(target=child, approval_callback=child_callback)],
    )

    def approve_parent(name, args, approval_id):
        parent_approvals.append((name, args, approval_id))
        return parent_decision == "allow"

    result = parent.run("delegate", approval_callback=approve_parent)

    assert len(parent_approvals) == 1
    assert parent_approvals[0][0] == "transfer_to_child"
    assert parent_approvals[0][1] == {"message": "Return LOCAL_MARKER."}
    assert parent_approvals[0][2]
    assert "transfer_to_child" not in runtime.tools.list()

    if parent_decision == "deny":
        assert child_approvals == []
        assert calls == []
        assert "Confirmation denied. The action was not run." in result.text
        return

    if child_decision == "none":
        assert child_approvals == []
        assert calls == []
        assert "Policy confirmation required." in result.text
        assert "Risk: destructive" in result.text
        return

    assert len(child_approvals) == 1
    assert child_approvals[0][0] == "lookup_order"
    assert child_approvals[0][1] == {"order_id": "A-104"}
    assert child_approvals[0][2]

    if child_decision in {"allow", "async"}:
        assert calls == ["A-104"]
        assert "CHILD_HANDLER_RESULT" in result.text
    elif child_decision == "deny":
        assert calls == []
        assert "Confirmation denied. The action was not run." in result.text
    elif child_decision == "error":
        assert calls == []
        assert "child callback failed" in result.text
        tool_results = json.loads(result.metadata["tool_results"])
        tool_data = tool_results[0]["data"]["data"]
        assert tool_data["run_state"] == "failed"


@pytest.mark.parametrize("bad_timeout", [0, -5.0, "bad"])
@pytest.mark.parametrize("use_subagent_bound", [False, True])
def test_handoff_invalid_timeout_rejected_by_ingress_owner(
    sdk_tools,
    bad_timeout: object,
    use_subagent_bound: bool,
):
    from openminion.api.handoff import build_delegate_tool, subagent
    from openminion.services.runtime.ingress.types import TurnRequestError

    runtime, _requests, state = sdk_tools
    state.update(tool_name="transfer_to_child", echo_tool_result=True)
    runtime.config.action_policy.rules = []

    base_parent = Agent(runtime=runtime, name="parent", tools=[])
    child = (
        subagent(base_parent, name="child", timeout_seconds=37)
        if use_subagent_bound
        else Agent(runtime=runtime, name="child", tools=[])
    )
    handoff = Handoff(target=child, timeout_seconds=bad_timeout)  # type: ignore[arg-type]
    decl = build_delegate_tool(handoff)
    with pytest.raises(TurnRequestError, match="greater than zero"):
        decl.handler(decl.args_model(message="Return LOCAL_MARKER."))

    parent = Agent(runtime=runtime, tools=[], handoffs=[handoff])
    result = parent.run("delegate", approval_callback=lambda *_args: True)
    assert "transfer_to_child" not in runtime.tools.list()
    tool_results = json.loads(result.metadata["tool_results"])
    error_details = tool_results[0]["data"]["error_details"]
    assert error_details["error_type"] == "TurnRequestError"


def test_handoff_timeout_request_boundary_tightens_accepted_resolver_inputs(sdk_tools):
    from decimal import Decimal
    from unittest.mock import patch

    import openminion.services.runtime.ingress as ingress_mod
    from openminion.api.handoff import build_delegate_tool, subagent
    from openminion.services.runtime.ingress.types import TurnRequestError

    runtime, _requests, _state = sdk_tools
    runtime.config.action_policy.rules = []
    captured_requests = []
    original_builder = ingress_mod.runtime_turn_request_from_payload

    def capture_request(**kwargs):
        req = original_builder(**kwargs)
        captured_requests.append(req)
        return req

    base_parent = Agent(runtime=runtime, name="parent", tools=[])
    bounded_cases = [
        (None, 37.0),
        (120.0, 37.0),
        ("120", 37.0),
        (Decimal("120"), 37.0),
        (15.0, 15.0),
        ("15", 15.0),
    ]
    with patch.object(
        ingress_mod,
        "runtime_turn_request_from_payload",
        side_effect=capture_request,
    ):
        for raw_timeout, expected_timeout in bounded_cases:
            captured_requests.clear()
            bounded_child = subagent(base_parent, name="child", timeout_seconds=37)
            decl = build_delegate_tool(
                Handoff(target=bounded_child, timeout_seconds=raw_timeout)  # type: ignore[arg-type]
            )
            decl.handler(decl.args_model(message="Return LOCAL_MARKER."))
            assert len(captured_requests) == 1
            assert captured_requests[0].timeout_seconds == expected_timeout
            assert captured_requests[0].trusted_subagent_context is not None
            assert captured_requests[0].trusted_subagent_context.timeout_seconds == 37

        for raw_timeout, expected_timeout in [("120", 120.0), (120.0, 120.0)]:
            captured_requests.clear()
            unbounded_child = Agent(runtime=runtime, name="plain", tools=[])
            decl = build_delegate_tool(
                Handoff(target=unbounded_child, timeout_seconds=raw_timeout)  # type: ignore[arg-type]
            )
            decl.handler(decl.args_model(message="Return LOCAL_MARKER."))
            assert len(captured_requests) == 1
            assert captured_requests[0].timeout_seconds == expected_timeout
            assert captured_requests[0].trusted_subagent_context is None

        captured_requests.clear()
        Agent(runtime=runtime, name="direct", tools=[]).run("Return LOCAL_MARKER.")
        assert len(captured_requests) == 1
        assert captured_requests[0].timeout_seconds == float(
            runtime.config.runtime.chat_turn_timeout_seconds
        )

    for bad_timeout in (0, -5.0, "bad"):
        bounded_child = subagent(base_parent, name="child", timeout_seconds=37)
        decl = build_delegate_tool(
            Handoff(target=bounded_child, timeout_seconds=bad_timeout)  # type: ignore[arg-type]
        )
        with pytest.raises(TurnRequestError, match="greater than zero"):
            decl.handler(decl.args_model(message="Return LOCAL_MARKER."))


class _Window(BaseModel):
    start: int
    end: int


@dataclass
class _Limits:
    max_items: int
    strict: bool = False


def test_sdk_tool_receives_structured_arguments_as_instances(sdk_tools):
    runtime, _requests, state = sdk_tools
    runtime.config.action_policy.rules = []
    state.update(
        tool_name="summarize_window",
        echo_tool_result=True,
        tool_arguments={"window": {"start": 1, "end": 4}, "limits": {"max_items": 3}},
    )
    received = []

    @tool(name="summarize_window", min_scope="READ_ONLY", idempotent=True)
    def summarize_window(window: _Window, limits: _Limits, label: str = "all") -> str:
        received.append((window, limits, label))
        return f"WINDOW {window.start}-{window.end} max={limits.max_items} {label}"

    result = Agent(runtime=runtime, tools=[summarize_window]).run("Summarize.")

    assert received == [(_Window(start=1, end=4), _Limits(max_items=3), "all")]
    assert type(received[0][0]) is _Window
    assert type(received[0][1]) is _Limits
    assert "WINDOW 1-4 max=3 all" in result.text


class _AliasedFilter(BaseModel):
    min_total: int = Field(alias="minTotal", ge=0)
    status: str = "open"


class _StrictAliasedFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_total: int = Field(alias="minTotal", ge=0)


def test_sdk_tool_receives_nested_alias_model_argument(sdk_tools):
    runtime, _requests, state = sdk_tools
    runtime.config.action_policy.rules = []
    state.update(
        tool_name="filter_orders",
        echo_tool_result=True,
        tool_arguments={"query": {"minTotal": 7}},
    )
    received = []

    @tool(name="filter_orders", min_scope="READ_ONLY", idempotent=True)
    def filter_orders(query: _AliasedFilter) -> str:
        received.append(query)
        return f"FILTER min={query.min_total} status={query.status}"

    result = Agent(runtime=runtime, tools=[filter_orders]).run("Filter.")

    assert received == [_AliasedFilter(minTotal=7)]
    assert type(received[0]) is _AliasedFilter
    assert "FILTER min=7 status=open" in result.text


def _run_alias_tool(sdk_tools, tool_name, arguments, fn):
    runtime, _requests, state = sdk_tools
    runtime.config.action_policy.rules = []
    state.update(tool_name=tool_name, echo_tool_result=True, tool_arguments=arguments)
    return Agent(runtime=runtime, tools=[fn]).run("Run.")


def test_sdk_tool_receives_top_level_alias_argument(sdk_tools):
    received = []

    @tool(name="scale_value", min_scope="READ_ONLY", idempotent=True)
    def scale_value(value: Annotated[int, Field(alias="external_value")]) -> str:
        received.append(value)
        return f"VALUE {value}"

    result = _run_alias_tool(
        sdk_tools, "scale_value", {"external_value": 3}, scale_value
    )

    assert received == [3]
    assert "VALUE 3" in result.text


def test_sdk_tool_without_aliases_keeps_name_keyed_arguments(sdk_tools):
    received = []

    @tool(name="plain_value", min_scope="READ_ONLY", idempotent=True)
    def plain_value(value: int, label: str = "x") -> str:
        received.append((value, label))
        return f"PLAIN {value} {label}"

    result = _run_alias_tool(sdk_tools, "plain_value", {"value": 5}, plain_value)

    assert received == [(5, "x")]
    assert "PLAIN 5 x" in result.text


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"query": {"minTotal": -1}}, id="constraint"),
        pytest.param({"query": {"minTotal": 7, "extra": 1}}, id="nested-extra"),
        pytest.param({"query": {}}, id="missing-nested"),
        pytest.param({"query": {"min_total": 7}}, id="field-name-not-alias"),
    ],
)
def test_sdk_tool_rejects_invalid_nested_alias_argument(sdk_tools, arguments):
    received = []

    @tool(name="filter_orders", min_scope="READ_ONLY", idempotent=True)
    def filter_orders(query: _StrictAliasedFilter) -> str:
        received.append(query)
        return "FILTER_RAN"

    result = _run_alias_tool(sdk_tools, "filter_orders", arguments, filter_orders)

    assert received == []
    assert "FILTER_RAN" not in result.text


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"external_value": "not-an-int"}, id="type"),
        pytest.param({}, id="missing"),
        pytest.param({"value": 3}, id="field-name-not-alias"),
    ],
)
def test_sdk_tool_rejects_invalid_top_level_alias_argument(sdk_tools, arguments):
    received = []

    @tool(name="scale_value", min_scope="READ_ONLY", idempotent=True)
    def scale_value(value: Annotated[int, Field(alias="external_value")]) -> str:
        received.append(value)
        return "VALUE_RAN"

    result = _run_alias_tool(sdk_tools, "scale_value", arguments, scale_value)

    assert received == []
    assert "VALUE_RAN" not in result.text


class _SerializationAliasedQuery(BaseModel):
    value: int = Field(serialization_alias="output_value")


class _SplitAliasedQuery(BaseModel):
    value: int = Field(
        validation_alias="in_value", serialization_alias="out_value", ge=0
    )


def test_sdk_tool_serialization_alias_is_not_an_input_key(sdk_tools):
    received = []

    @tool(name="serialization_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(
        value: Annotated[int, Field(serialization_alias="output_value")],
    ) -> str:
        received.append(value)
        return f"VALUE {value}"

    result = _run_alias_tool(sdk_tools, "serialization_probe", {"value": 7}, operation)

    assert received == [7]
    assert "VALUE 7" in result.text


def test_sdk_tool_nested_serialization_alias_is_not_an_input_key(sdk_tools):
    received = []

    @tool(name="nested_serialization_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(query: _SerializationAliasedQuery) -> str:
        received.append(query)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools, "nested_serialization_probe", {"query": {"value": 7}}, operation
    )

    assert received == [_SerializationAliasedQuery(value=7)]
    assert "VALUE 7" in result.text


def test_sdk_tool_nested_serialize_by_alias_config_preserves_input_keys(sdk_tools):
    if not _SERIALIZE_BY_ALIAS_CONFIG:
        return

    class _Query(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True, extra="forbid")

        value: int = Field(serialization_alias="output_value")

    received = []

    @tool(
        name="nested_config_serialization_probe",
        min_scope="READ_ONLY",
        idempotent=True,
    )
    def operation(query: _Query) -> str:
        received.append(query)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools,
        "nested_config_serialization_probe",
        {"query": {"value": 7}},
        operation,
    )

    assert received == [_Query(value=7)]
    assert "VALUE 7" in result.text


def test_sdk_tool_nested_serialize_alias_input_preserves_transform(sdk_tools):
    if not _SERIALIZE_BY_ALIAS_CONFIG:
        return

    class _Query(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True, extra="forbid")

        value: int = Field(alias="external_value")

        @field_validator("value")
        @classmethod
        def increment(cls, value):
            return value + 1

    received = []

    @tool(
        name="nested_valid_alias_probe",
        min_scope="READ_ONLY",
        idempotent=True,
    )
    def operation(query: _Query) -> str:
        received.append(query.value)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools,
        "nested_valid_alias_probe",
        {"query": {"external_value": 1}},
        operation,
    )

    assert received == [4]
    assert "VALUE 4" in result.text


def test_sdk_tool_nested_excluded_defaulted_alias_preserves_transform(sdk_tools):
    class _Query(BaseModel):
        model_config = ConfigDict(extra="forbid")

        value: int
        hidden: int = Field(default=0, alias="external_hidden", exclude=True)

        @field_validator("value")
        @classmethod
        def increment(cls, value):
            return value + 1

    received = []

    @tool(
        name="nested_excluded_default_alias_probe",
        min_scope="READ_ONLY",
        idempotent=True,
    )
    def operation(query: _Query) -> str:
        received.append(query.value)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools,
        "nested_excluded_default_alias_probe",
        {"query": {"value": 1}},
        operation,
    )

    assert received == [4]
    assert "VALUE 4" in result.text


def test_sdk_tool_nested_serialize_by_alias_config_rejects_output_key(sdk_tools):
    if not _SERIALIZE_BY_ALIAS_CONFIG:
        return

    class _Query(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True, extra="forbid")

        value: int = Field(serialization_alias="output_value")

    received = []

    @tool(
        name="nested_config_serialization_probe",
        min_scope="READ_ONLY",
        idempotent=True,
    )
    def operation(query: _Query) -> str:
        received.append(query)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools,
        "nested_config_serialization_probe",
        {"query": {"output_value": 7}},
        operation,
    )

    assert received == []
    assert "VALUE 7" not in result.text


def test_sdk_tool_respects_nested_serialize_by_alias_override(sdk_tools):
    if not _SERIALIZE_BY_ALIAS_CONFIG:
        return

    class _Inner(BaseModel):
        model_config = ConfigDict(serialize_by_alias=False, extra="forbid")

        value: Annotated[int, Field(serialization_alias="output_value")]

        @field_validator("value")
        @classmethod
        def increment(cls, value):
            return value + 1

    class _Query(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True, extra="forbid")

        inner: _Inner

    received = []

    @tool(name="nested_override_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(query: _Query) -> str:
        received.append(query.inner.value)
        return f"VALUE {query.inner.value}"

    result = _run_alias_tool(
        sdk_tools,
        "nested_override_probe",
        {"query": {"inner": {"value": 1}}},
        operation,
    )

    assert received == [4]
    assert "VALUE 4" in result.text


def test_sdk_tool_validation_and_serialization_alias_top_level(sdk_tools):
    received = []

    @tool(name="split_alias_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(
        value: Annotated[
            int, Field(validation_alias="in_value", serialization_alias="out_value")
        ],
    ) -> str:
        received.append(value)
        return f"VALUE {value}"

    result = _run_alias_tool(sdk_tools, "split_alias_probe", {"in_value": 4}, operation)

    assert received == [4]
    assert "VALUE 4" in result.text


def test_sdk_tool_validation_and_serialization_alias_nested(sdk_tools):
    received = []

    @tool(name="nested_split_alias_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(query: _SplitAliasedQuery) -> str:
        received.append(query)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools, "nested_split_alias_probe", {"query": {"in_value": 4}}, operation
    )

    assert received == [_SplitAliasedQuery(in_value=4)]
    assert "VALUE 4" in result.text


class _Numbers(RootModel[list[int]]):
    pass


def test_sdk_tool_receives_nested_root_model_argument_shape(sdk_tools):
    received = []

    @tool(name="root_model_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(query: _Numbers) -> str:
        received.append(query)
        return f"SUM {sum(query.root)}"

    result = _run_alias_tool(
        sdk_tools, "root_model_probe", {"query": [1, 2]}, operation
    )

    assert received == [_Numbers([1, 2])]
    assert type(received[0]) is _Numbers
    assert "SUM 3" in result.text


_VALIDATE_BY_CONFIG = tuple(int(part) for part in pydantic.VERSION.split(".")[:2]) >= (
    2,
    11,
)


@pytest.mark.skipif(
    not _VALIDATE_BY_CONFIG,
    reason="validate_by_alias/validate_by_name config exists from pydantic 2.11",
)
def test_sdk_tool_honours_nested_name_only_validation_config(sdk_tools):
    class _NameOnly(BaseModel):
        model_config = ConfigDict(validate_by_alias=False, validate_by_name=True)

        value: int = Field(alias="external")

    received = []

    @tool(name="name_only_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(query: _NameOnly) -> str:
        received.append(query)
        return f"VALUE {query.value}"

    result = _run_alias_tool(
        sdk_tools, "name_only_probe", {"query": {"value": 7}}, operation
    )

    assert [item.value for item in received] == [7]
    assert type(received[0]) is _NameOnly
    assert "VALUE 7" in result.text

    received.clear()
    rejected = _run_alias_tool(
        sdk_tools, "name_only_probe", {"query": {"external": 7}}, operation
    )

    assert received == []
    assert "VALUE 7" not in rejected.text


def test_sdk_tool_preserves_transforming_validator_semantics(sdk_tools):
    calls = []

    class _TransformingQuery(BaseModel):
        values: list[int]

        @field_validator("values", mode="before")
        @classmethod
        def append_marker(cls, value):
            calls.append(1)
            value.append(99)
            return value

    received = []

    @tool(name="transforming_probe", min_scope="READ_ONLY", idempotent=True)
    def operation(query: _TransformingQuery) -> str:
        received.append(query.values)
        return f"VALUES {query.values}"

    result = _run_alias_tool(
        sdk_tools, "transforming_probe", {"query": {"values": [1]}}, operation
    )

    assert received == [[1, 99, 99, 99]]
    assert len(calls) == 3
    assert "VALUES [1, 99, 99, 99]" in result.text
