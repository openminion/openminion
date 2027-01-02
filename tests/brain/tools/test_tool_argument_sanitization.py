from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from openminion.modules.brain.runner.delegates import _approve_delegate
from openminion.modules.brain.schemas import PolicyDecision, ToolCommand, WorkingState
from openminion.modules.brain.tools.executor.arguments import sanitize_tool_command_args
from openminion.modules.tool import ToolRegistry
from openminion.tools.blockchain.plugin import register as register_blockchain_tools
from openminion.tools.commerce import REGISTRAR as commerce_registrar
from openminion.tools.exec.plugin import register as register_exec_tools
from openminion.tools.gws.plugin import register as register_gws_tools
from openminion.tools.task.plugin import register as register_task_tools
from openminion.tools.weather.plugin import register as register_weather_tools


@pytest.fixture
def runner():
    registry = ToolRegistry()
    register_exec_tools(registry)
    register_blockchain_tools(registry)
    commerce_registrar.register(registry)
    register_gws_tools(registry)
    register_task_tools(registry)
    register_weather_tools(registry)
    schemas = [
        {"name": name, "parameters": spec.args_model.model_json_schema()}
        for name, spec in registry.list().items()
    ]
    return SimpleNamespace(
        tool_api=SimpleNamespace(registry=registry, list_tools=lambda: schemas)
    )


def _approve(runner, command, expected):
    state = WorkingState(
        session_id="s",
        agent_id="a",
        budgets_remaining=dict(
            ticks=1, tool_calls=1, a2a_calls=0, tokens=1000, time_ms=1000
        ),
    )

    def evaluate(*, command, **kwargs):
        assert command.args == expected
        return PolicyDecision(outcome="ALLOW", explanation="fixture")

    runner.policy_api = SimpleNamespace(evaluate=evaluate)
    return _approve_delegate(runner, state=state, command=command, logger=Mock())


def test_sanitizer_canonicalizes_registered_model_aliases_before_filtering(
    runner,
) -> None:
    command = ToolCommand(
        title="compile",
        tool_name="exec.run",
        args={"command_line": "python -m py_compile example.py"},
    )

    sanitized, removed = sanitize_tool_command_args(runner, command=command)

    assert sanitized["command"] == "python -m py_compile example.py"
    assert "command_line" not in sanitized
    assert removed == []


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("task.list", {"name": "other", "arguments": {"limit": 7}}),
        ("weather", {"name": "other", "arguments": {"location": "Tokyo"}}),
        ("weather", {"name": "weather", "arguments": {"unknown": "Tokyo"}}),
        (
            "gws.call",
            {
                "name": "gws.call",
                "arguments": {"service": "drive", "method": "list", "dry_run": 1},
            },
        ),
        ("task.list", {"name": "task.list", "arguments": {"unknown": 7}}),
        ("task.list", {"name": "task.list", "arguments": {"limit": 7, "extra": 1}}),
        ("exec.list", {"name": "other", "arguments": {"include_exited": True}}),
        (
            "task.show",
            {"name": "task.show", "arguments": {"task_id": "a", "runs_limit": []}},
        ),
        ("blockchain.send_transaction", {"tool_calls": [{"name": "other"}]}),
        (
            "blockchain.send_transaction",
            {
                "name": "blockchain.send_transaction",
                "arguments": {"preparation_digest": "bad"},
            },
        ),
        (
            "blockchain.send_transaction",
            {
                "name": "blockchain.send_transaction",
                "arguments": {},
                "preparation_digest": "sha256:" + "a" * 64,
            },
        ),
    ],
)
def test_invalid_registered_args_cannot_be_filtered_into_valid_defaults(
    runner, name, args
):
    command = ToolCommand(title="invalid", tool_name=name, args=args)
    rejected = _approve(runner, command, args)
    assert rejected.disposition == "policy_denied"
    assert command.args == args


@pytest.mark.parametrize(
    "alias", [{"alias": "minTotal"}, {"validation_alias": "minTotal"}]
)
def test_wrapped_nested_alias_cannot_revert_to_default_after_policy(runner, alias):
    class Filter(BaseModel):
        min_total: int = Field(default=0, **alias)

    class Search(BaseModel):
        query: Filter

    runner.tool_api.registry = {"search": SimpleNamespace(args_model=Search)}
    args = {"name": "search", "arguments": {"query": {"minTotal": 7}}}
    command = ToolCommand(title="search", tool_name="search", args=args)
    assert _approve(runner, command, args).disposition == "policy_denied"
    assert command.args == args


def test_wrapped_unpublished_field_name_cannot_be_filtered_out(runner):
    class Search(BaseModel):
        model_config = ConfigDict(populate_by_name=True)
        min_total: int = Field(default=0, alias="minTotal")

    runner.tool_api.registry = {"search": SimpleNamespace(args_model=Search)}
    args = {"name": "search", "arguments": {"min_total": 7}}
    command = ToolCommand(title="search", tool_name="search", args=args)
    assert _approve(runner, command, args).disposition == "policy_denied"
    assert command.args == args


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_mutating_envelope_validator_cannot_rewrite_policy_inputs(
    runner, nested, reject
):
    calls = []

    class Search(BaseModel):
        limit: int
        query: dict[str, int]

        @model_validator(mode="before")
        @classmethod
        def increment_limit(cls, data):
            values = data["query"] if nested else data
            calls.append(values["limit"])
            values["limit"] += 1
            if reject:
                raise ValueError("Rejected after mutation")
            return data

    runner.tool_api.registry = {"search": SimpleNamespace(args_model=Search)}
    runner.policy_api = SimpleNamespace(
        evaluate=Mock(
            return_value=PolicyDecision(outcome="ALLOW", explanation="fixture")
        )
    )
    args = {"name": "search", "arguments": {"limit": 1, "query": {"limit": 1}}}
    command = ToolCommand(title="search", tool_name="search", args=args)
    state = WorkingState(
        session_id="s",
        agent_id="a",
        budgets_remaining=dict(
            ticks=1, tool_calls=1, a2a_calls=0, tokens=1000, time_ms=1000
        ),
    )

    denied = _approve_delegate(runner, state=state, command=command, logger=Mock())

    assert denied.disposition == "policy_denied"
    runner.policy_api.evaluate.assert_not_called()
    assert (
        command.args
        == args
        == {"name": "search", "arguments": {"limit": 1, "query": {"limit": 1}}}
    )
    assert calls == [1]


def test_preapproved_invalid_send_cannot_be_filtered_into_latest(runner):
    name = "blockchain.send_transaction"
    args = {"name": name, "arguments": {"preparation_digest": "bad"}}
    command = ToolCommand(title="invalid", tool_name=name, args=args)
    sanitized, removed = sanitize_tool_command_args(runner, command=command)

    assert sanitized == command.args == args
    assert removed == []
    with pytest.raises(ValidationError):
        runner.tool_api.registry.get(name).args_model.model_validate(command.args)


def test_contract_arguments_are_not_a_call_envelope(runner):
    args = {
        "action": "resolved_contract_call",
        "resolution_digest": "sha256:" + "b" * 64,
        "function_signature": "quote(uint256)",
        "arguments": [7],
    }
    command = ToolCommand(title="quote", tool_name="blockchain.inspect", args=args)
    command = _approve(runner, command, args)
    assert sanitize_tool_command_args(runner, command=command) == (args, [])


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("exec.list", {"include_exited": True}),
        ("task.list", {"limit": 7}),
        ("weather", {"location": "Tokyo"}),
        ("commerce.inspect", {"kind": "product", "product_id": "p1"}),
        ("blockchain.inspect", {"action": "chain_summary"}),
        ("blockchain.send_transaction", {"preparation_digest": "sha256:" + "c" * 64}),
    ],
)
def test_policy_and_dispatch_see_the_same_unwrapped_arguments(runner, name, args):
    command = ToolCommand(
        title="wrapped", tool_name=name, args={"name": name, "arguments": args}
    )
    approved = _approve(runner, command, args)
    sanitized, removed = sanitize_tool_command_args(runner, command=approved)
    assert args.items() <= sanitized.items()
    assert removed == []


def test_tool_preserves_published_json_alias(runner):
    args = {"service": "drive", "method": "list", "json": {"fields": "id"}}
    command = ToolCommand(
        title="list",
        tool_name="gws.call",
        args={"name": "gws.call", "arguments": args},
    )
    direct = ToolCommand(title="list", tool_name="gws.call", args=args)
    sanitized, removed = sanitize_tool_command_args(runner, command=direct)
    assert sanitized["json"] == args["json"]
    assert "json_payload" not in sanitized
    assert removed == []
    if "serialize_by_alias" not in ConfigDict.__annotations__:
        assert _approve(runner, command, command.args).disposition == "policy_denied"
        return
    approved = _approve(runner, command, args)
    sanitized, removed = sanitize_tool_command_args(runner, command=approved)
    assert sanitized["json"] == args["json"]
    assert removed == []


def test_unwrapped_unknown_sibling_still_filtered(runner):
    command = ToolCommand(
        title="list", tool_name="exec.list", args={"include_exited": True, "unknown": 1}
    )
    assert sanitize_tool_command_args(runner, command=command) == (
        {"include_exited": True},
        ["unknown"],
    )


def test_no_unwrapping_without_registered_schema(runner):
    args = {"name": "custom.lookup", "arguments": {"id": 1}}
    command = ToolCommand(title="lookup", tool_name="custom.lookup", args=args)
    assert _approve(runner, command, args).args == args
