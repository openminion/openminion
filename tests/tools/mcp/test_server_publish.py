from __future__ import annotations

import io
import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from openminion.base.config.mcp import (
    coerce_mcp_publish_config,
    mcp_publish_config_to_dict,
)
from openminion.modules.tool.registry import ToolRegistry, ToolSpec
from openminion.tools.exec.plugin import register as register_exec
from openminion.tools.mcp.server import (
    MCPServerError,
    PublishedTool,
    build_runtime_published_tools,
    handle_published_mcp_request,
    invoke_published_tool,
    render_tools_list_payload,
    serve_published_stdio,
)
from openminion.tools.mcp.contracts import (
    MCP_MODERN_PROTOCOL_VERSION,
    MCP_PROTOCOL_VERSION,
    MCP_SUPPORTED_PROTOCOL_VERSIONS,
)


def _modern_meta(version: str = MCP_MODERN_PROTOCOL_VERSION) -> dict[str, object]:
    return {
        "_meta": {
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
    }


def _legacy_initialize_params(version: str = MCP_PROTOCOL_VERSION) -> dict[str, object]:
    return {
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": {"name": "fixture", "version": "1.0.0"},
    }


def _contract_tools() -> list[PublishedTool]:
    def _stub(args: dict) -> dict:
        return {"status": "stub", "request": dict(args)}

    return [
        PublishedTool(
            name="openminion.memory.export",
            description="Export memory.",
            input_schema={"type": "object", "additionalProperties": False},
            handler=_stub,
        ),
        PublishedTool(
            name="openminion.plan.show",
            description="Show plan.",
            input_schema={
                "type": "object",
                "properties": {"session_id": {"type": "string"}},
                "required": ["session_id"],
                "additionalProperties": False,
            },
            handler=_stub,
        ),
        PublishedTool(
            name="openminion.todo.list",
            description="List todos.",
            input_schema={"type": "object", "additionalProperties": False},
            handler=_stub,
        ),
        PublishedTool(
            name="openminion.search.web",
            description="Search web.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=_stub,
        ),
        PublishedTool(
            name="openminion.fetch.url",
            description="Fetch URL.",
            input_schema={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
                "additionalProperties": False,
            },
            handler=_stub,
        ),
    ]


def test_contract_catalog_has_expected_minimum_four_families() -> None:
    tools = _contract_tools()
    names = {t.name for t in tools}
    assert "openminion.memory.export" in names
    assert "openminion.plan.show" in names
    assert "openminion.todo.list" in names
    assert "openminion.search.web" in names
    assert "openminion.fetch.url" in names
    assert len(tools) >= 4


def test_render_tools_list_payload_matches_mcp_shape() -> None:
    tools = _contract_tools()
    payload = render_tools_list_payload(tools)
    assert set(payload.keys()) == {"tools"}
    entry0 = payload["tools"][0]
    assert "name" in entry0
    assert "description" in entry0
    assert "inputSchema" in entry0
    # Round-trip through JSON to verify wire-shape stability.
    text = json.dumps(payload)
    re_parsed = json.loads(text)
    assert re_parsed == payload


def test_invoke_dispatches_to_matching_tool() -> None:
    captured: dict = {}

    def handler(args):
        captured.update(args)
        return {"echo": args}

    custom = PublishedTool(
        name="custom",
        description="t",
        input_schema={"type": "object", "additionalProperties": True},
        handler=handler,
    )
    result = invoke_published_tool([custom], name="custom", arguments={"x": 1})
    assert captured == {"x": 1}
    assert result["content"][0]["type"] == "text"
    parsed = json.loads(result["content"][0]["text"])
    assert parsed == {"echo": {"x": 1}}


def test_invoke_returns_declared_structured_content() -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    tool = PublishedTool(
        name="structured",
        description="t",
        input_schema={"type": "object"},
        output_schema=schema,
        handler=lambda _args: {"value": 3},
    )

    listed = render_tools_list_payload([tool])
    result = invoke_published_tool([tool], name="structured", arguments={})

    assert listed["tools"][0]["outputSchema"] == schema
    assert result["structuredContent"] == {"value": 3}
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]


def test_invoke_rejects_structured_content_that_breaks_declared_schema() -> None:
    tool = PublishedTool(
        name="structured",
        description="t",
        input_schema={"type": "object"},
        output_schema={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        },
        handler=lambda _args: {"value": "not-an-integer"},
    )

    result = invoke_published_tool([tool], name="structured", arguments={})

    assert result["isError"] is True
    assert "output schema mismatch" in result["content"][0]["text"]
    assert "structuredContent" not in result


def test_invoke_unknown_tool_raises_mcp_server_error() -> None:
    tools = _contract_tools()
    with pytest.raises(MCPServerError, match="unknown MCP tool"):
        invoke_published_tool(tools, name="nope", arguments={})


def test_invoke_handler_exception_returns_mcp_tool_error_result() -> None:
    def raiser(_args):
        raise RuntimeError("boom")

    tool = PublishedTool(
        name="boom",
        description="t",
        input_schema={"type": "object", "additionalProperties": True},
        handler=raiser,
    )
    result = invoke_published_tool([tool], name="boom", arguments={})

    assert result["isError"] is True
    assert result["content"] == [{"type": "text", "text": "boom"}]


def test_stdio_adapter_handles_initialize_list_and_call() -> None:
    requests = "\n".join(
        json.dumps(payload)
        for payload in (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": _legacy_initialize_params(),
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": _modern_meta(),
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    **_modern_meta(),
                    "name": "openminion.plan.show",
                    "arguments": {"session_id": "s1"},
                },
            },
        )
    )
    output = io.StringIO()

    serve_published_stdio(
        _contract_tools(),
        input_stream=io.StringIO(requests),
        output_stream=output,
    )

    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [item["id"] for item in responses] == [1, 2, 3]
    assert responses[2]["result"]["isError"] is False


def test_stdio_adapter_runs_across_a_process_boundary() -> None:
    program = """
import sys
from openminion.tools.mcp.server import PublishedTool, serve_published_stdio
serve_published_stdio(
    [PublishedTool(name='echo', description='echo', input_schema={'type': 'object'}, handler=lambda args: args)],
    input_stream=sys.stdin,
    output_stream=sys.stdout,
)
"""
    request = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                **_modern_meta(),
                "name": "echo",
                "arguments": {"text": "hello"},
            },
        }
    )

    completed = subprocess.run(
        [sys.executable, "-c", program],
        input=request,
        text=True,
        capture_output=True,
        check=True,
    )

    response = json.loads(completed.stdout)
    assert response["result"]["isError"] is False
    assert '"text": "hello"' in response["result"]["content"][0]["text"]


def test_invoke_returns_plain_text_for_string_result() -> None:
    tool = PublishedTool(
        name="t",
        description="t",
        input_schema={"type": "object"},
        handler=lambda _: "hello",
    )
    result = invoke_published_tool([tool], name="t", arguments={})
    assert result["content"][0]["text"] == "hello"


def test_default_tools_have_valid_json_schema_for_args() -> None:

    for tool in _contract_tools():
        assert tool.input_schema.get("type") == "object"
        # Tools that require an argument must declare it in `required`.
        if tool.name in (
            "openminion.plan.show",
            "openminion.search.web",
            "openminion.fetch.url",
        ):
            assert "required" in tool.input_schema
            assert len(tool.input_schema["required"]) >= 1


class _EchoArgs(BaseModel):
    x: int


@pytest.mark.parametrize(
    "mcp_publish",
    [{}, {"enabled": False, "include_tools": ["*"]}],
)
def test_runtime_publish_is_opt_in(mcp_publish: dict[str, object]) -> None:
    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="utility.echo",
            args_model=dict,
            min_scope="READ_ONLY",
            handler=lambda _args, _ctx: {"ok": True},
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(runtime=SimpleNamespace(mcp_publish=mcp_publish)),
        tools=registry,
    )

    assert build_runtime_published_tools(runtime) == []


@pytest.mark.parametrize(
    "mcp_publish",
    [
        {"enabled": True},
        {"enabled": True, "include_tools": []},
        {"enabled": True, "include_tools": ["*"]},
        mcp_publish_config_to_dict(coerce_mcp_publish_config({"enabled": True})),
    ],
)
def test_runtime_publish_treats_omitted_empty_and_star_include_alike(
    mcp_publish: dict[str, object],
) -> None:
    registry = ToolRegistry()
    for name in ("file.read", "time.now"):
        registry.add(
            ToolSpec(
                name=name,
                args_model=dict,
                min_scope="READ_ONLY",
                handler=lambda _args, _ctx: {"ok": True},
            )
        )
    runtime = SimpleNamespace(
        config=SimpleNamespace(runtime=SimpleNamespace(mcp_publish=mcp_publish)),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )

    published = build_runtime_published_tools(runtime)

    assert [tool.runtime_tool_name for tool in published] == ["file.read", "time.now"]


def test_runtime_publish_invokes_real_tool_registry() -> None:
    captured: dict[str, object] = {}

    def handler(args, ctx):
        captured["args"] = dict(args)
        captured["origin"] = ctx.policy.raw["context_metadata"]["origin"]
        return {
            "ok": True,
            "content": f"x={args['x']}",
            "data": {"value": args["x"]},
            "verified": True,
        }

    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="utility.echo",
            args_model=_EchoArgs,
            min_scope="READ_ONLY",
            handler=handler,
            parameters_schema=_EchoArgs.model_json_schema(),
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            runtime=SimpleNamespace(
                mcp_publish={
                    "enabled": True,
                    "include_tools": ["utility.*"],
                    "exclude_tools": [],
                }
            )
        ),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )

    tools = build_runtime_published_tools(runtime)
    assert [tool.name for tool in tools] == ["openminion.tool.utility.echo"]

    result = invoke_published_tool(
        tools,
        name="openminion.tool.utility.echo",
        arguments={"x": 7},
    )
    payload = json.loads(result["content"][0]["text"])
    assert payload["tool"] == "utility.echo"
    assert payload.get("status") != "stub"
    assert payload["content"] == "x=7"
    assert payload["verified"] is True
    assert payload["data"]["value"] == 7
    assert captured == {
        "args": {"x": 7},
        "origin": "mcp.server.publish",
    }


def test_runtime_publish_honors_include_exclude_scope() -> None:
    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="file.read",
            args_model=dict,
            min_scope="READ_ONLY",
            handler=lambda _args, _ctx: {"ok": True, "content": "read"},
            idempotent=True,
        )
    )
    registry.add(
        ToolSpec(
            name="file.write",
            args_model=dict,
            min_scope="WRITE_SAFE",
            handler=lambda _args, _ctx: {"ok": True, "content": "write"},
            idempotent=False,
        )
    )
    registry.add(
        ToolSpec(
            name="file.delete",
            args_model=dict,
            min_scope="POWER_USER",
            handler=lambda _args, _ctx: {"ok": True, "content": "delete"},
            dangerous=True,
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            runtime=SimpleNamespace(
                mcp_publish={
                    "enabled": True,
                    "include_tools": ["file.*"],
                    "exclude_tools": ["*.delete"],
                }
            )
        ),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )

    published = build_runtime_published_tools(runtime)
    assert [tool.runtime_tool_name for tool in published] == ["file.read", "file.write"]
    rendered = {
        item["name"]: item["annotations"]
        for item in render_tools_list_payload(published)["tools"]
    }
    assert rendered["openminion.tool.file.read"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
    }
    assert rendered["openminion.tool.file.write"]["readOnlyHint"] is False
    assert rendered["openminion.tool.file.write"]["idempotentHint"] is False


@pytest.mark.parametrize("include_tools", [["financial.*"], ["*"]])
def test_runtime_publish_omits_tools_requiring_policy_confirmation(
    include_tools: list[str],
) -> None:
    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="financial.status",
            args_model=dict,
            min_scope="READ_ONLY",
            handler=lambda _args, _ctx: {"ok": True},
        )
    )
    registry.add(
        ToolSpec(
            name="financial.send",
            args_model=dict,
            min_scope="POWER_USER",
            handler=lambda _args, _ctx: {"ok": True},
            dangerous=True,
            confirmation_preview=lambda _args: {},
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            runtime=SimpleNamespace(
                mcp_publish={"enabled": True, "include_tools": include_tools}
            )
        ),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )

    published = build_runtime_published_tools(runtime)

    assert [tool.runtime_tool_name for tool in published] == ["financial.status"]


def test_runtime_publish_uses_canonical_policy_service_predicate(monkeypatch) -> None:
    from openminion.modules.tool.runtime import registry_toolspec

    registry = ToolRegistry()
    registry.add(
        ToolSpec(
            name="utility.echo",
            args_model=dict,
            min_scope="READ_ONLY",
            handler=lambda _args, _ctx: {"ok": True},
        )
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            runtime=SimpleNamespace(
                mcp_publish={"enabled": True, "include_tools": ["utility.*"]}
            )
        ),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )
    observed: list[str] = []

    def requires_policy_service(tool) -> bool:
        observed.append(tool.name)
        return True

    monkeypatch.setattr(
        registry_toolspec,
        "requires_policy_service",
        requires_policy_service,
    )

    assert build_runtime_published_tools(runtime) == []
    assert observed == ["utility.echo"]


def test_published_mcp_jsonrpc_handler_supports_tools_list_and_call() -> None:
    tool = PublishedTool(
        name="custom",
        description="custom tool",
        input_schema={"type": "object"},
        handler=lambda args: {"echo": args},
    )

    listed = handle_published_mcp_request(
        [tool],
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": _modern_meta(),
        },
    )
    assert listed is not None
    assert listed["result"]["tools"] == render_tools_list_payload([tool])["tools"]
    assert listed["result"]["resultType"] == "complete"
    assert listed["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == (
        "openminion"
    )

    called = handle_published_mcp_request(
        [tool],
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                **_modern_meta(),
                "name": "custom",
                "arguments": {"x": 1},
            },
        },
    )
    assert called is not None
    assert called["jsonrpc"] == "2.0"
    assert called["id"] == 2
    assert called["result"]["content"][0]["type"] == "text"
    assert json.loads(called["result"]["content"][0]["text"]) == {"echo": {"x": 1}}
    assert called["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == (
        "openminion"
    )


def test_published_server_supports_modern_discovery_and_request_metadata() -> None:
    tools = [
        PublishedTool(
            name="zeta",
            description="last",
            input_schema={"type": "object"},
            handler=lambda _args: "z",
        ),
        PublishedTool(
            name="alpha",
            description="first",
            input_schema={"type": "object"},
            handler=lambda _args: "a",
        ),
    ]
    discovered = handle_published_mcp_request(
        tools,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": _modern_meta(),
        },
    )
    assert discovered is not None
    assert MCP_MODERN_PROTOCOL_VERSION in discovered["result"]["supportedVersions"]
    assert (
        discovered["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"]
        == "openminion"
    )

    meta = _modern_meta()
    listed = handle_published_mcp_request(
        tools,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": meta},
    )
    assert listed is not None
    assert [item["name"] for item in listed["result"]["tools"]] == ["alpha", "zeta"]
    assert listed["result"]["resultType"] == "complete"
    assert listed["result"]["cacheScope"] == "private"


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("2025-03-26", "2025-03-26"),
        ("2025-06-18", "2025-06-18"),
        ("2025-11-25", "2025-11-25"),
        ("2099-01-01", MCP_PROTOCOL_VERSION),
    ],
)
def test_published_server_selects_legacy_initialize_version(
    requested: str, expected: str
) -> None:
    initialized = handle_published_mcp_request(
        [],
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": _legacy_initialize_params(requested),
        },
    )

    assert initialized is not None
    assert initialized["result"]["protocolVersion"] == expected
    listed = handle_published_mcp_request(
        [],
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        legacy=True,
    )
    assert listed == {"jsonrpc": "2.0", "id": 2, "result": {"tools": []}}


def test_published_stdio_requires_initialized_notification_for_legacy_calls() -> None:
    requests = "\n".join(
        json.dumps(payload)
        for payload in (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": _legacy_initialize_params(),
            },
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            },
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
        )
    )
    output = io.StringIO()

    serve_published_stdio([], input_stream=io.StringIO(requests), output_stream=output)

    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [1, 2, 3]
    assert responses[1]["error"]["code"] == -32022
    assert responses[2]["result"] == {"tools": []}


@pytest.mark.parametrize(
    "params",
    [
        None,
        {},
        {"protocolVersion": MCP_PROTOCOL_VERSION},
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": [],
            "clientInfo": {},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": "fixture",
        },
    ],
)
def test_published_server_rejects_malformed_initialize(params: object) -> None:
    response = handle_published_mcp_request(
        [],
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params},
    )

    assert response is not None
    assert response["error"]["code"] == -32602


def test_published_server_rejects_unsupported_discovery_version() -> None:
    response = handle_published_mcp_request(
        [],
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": _modern_meta("2099-01-01"),
        },
    )
    assert response is not None
    assert response["error"]["code"] == -32022


def test_published_server_rejects_modern_request_without_client_capabilities() -> None:
    response = handle_published_mcp_request(
        [],
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": {
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": (
                        MCP_MODERN_PROTOCOL_VERSION
                    )
                }
            },
        },
    )

    assert response is not None
    assert response["error"]["code"] == -32602
    assert "clientCapabilities" in response["error"]["message"]


@pytest.mark.parametrize(
    ("params", "requested"),
    [({}, None), (_modern_meta("2026-01-01"), "2026-01-01")],
)
def test_published_server_rejects_missing_or_unsupported_protocol_metadata(
    params: dict[str, object], requested: str | None
) -> None:
    response = handle_published_mcp_request(
        [],
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": params},
    )

    assert response == {
        "jsonrpc": "2.0",
        "id": 1,
        "error": {
            "code": -32022,
            "message": "unsupported MCP protocol version",
            "data": {
                "requested": requested,
                "supported": list(MCP_SUPPORTED_PROTOCOL_VERSIONS),
            },
        },
    }


def _call_once(**extra: Any) -> tuple[dict, int]:
    calls = {"n": 0}

    def _handler(_: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        return {"ok": True}

    tool = PublishedTool(
        name="counted",
        description="counted",
        input_schema={"type": "object"},
        handler=_handler,
    )
    params = {**_modern_meta(), "name": "counted", **extra}
    response = handle_published_mcp_request(
        [tool],
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params},
    )
    return response, calls["n"]


def test_an_omitted_argument_object_still_invokes_the_tool() -> None:
    response, invocations = _call_once()

    assert invocations == 1
    assert "result" in response


def test_an_empty_argument_object_still_invokes_the_tool() -> None:
    response, invocations = _call_once(arguments={})

    assert invocations == 1
    assert "result" in response


@pytest.mark.parametrize("malformed", [None, False, 0, "", []])
def test_a_supplied_malformed_argument_value_never_invokes_the_tool(
    malformed: Any,
) -> None:
    response, invocations = _call_once(arguments=malformed)

    assert invocations == 0
    assert response["error"]["code"] == -32602


@pytest.mark.parametrize("legacy", [False, True])
def test_published_exec_refuses_unconfirmed_calls(legacy):
    registry = ToolRegistry()
    register_exec(registry)
    handler = Mock(return_value={"status": "ok"})
    registry.get("exec.run").handler = handler
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            runtime=SimpleNamespace(
                mcp_publish={
                    "enabled": True,
                    "include_tools": ["exec.run"],
                }
            )
        ),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )
    tools = build_runtime_published_tools(runtime)
    assert len(tools) == 1

    response = handle_published_mcp_request(
        tools,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": tools[0].name,
                "arguments": {"command": "python3.11 -c 'print(1)'"},
                **({} if legacy else _modern_meta()),
            },
        },
        legacy=legacy,
    )

    assert response["result"]["isError"] is True
    assert "confirm" in response["result"]["content"][0]["text"].lower()
    handler.assert_not_called()
