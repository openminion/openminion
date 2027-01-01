from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openminion.api.operations.tools import execute_tool_run
from openminion.base.config.core import AgentProfileConfig, OpenMinionConfig
from openminion.base.config.mcp import MCPPublishConfig
from openminion.base.config.runtime.tools import BlockchainToolRuntimeConfig
from openminion.cli.interactive.runtime.messages import RuntimeMessageMixin
from openminion.modules.llm.providers.base import ProviderToolCall
from openminion.modules.tool.base import ToolExecutionContext
from openminion.modules.tool.registry import ToolRegistry
from openminion.modules.tool.runtime.registry_toolspec import execute_tool_spec_call
from openminion.modules.tool.runtime.routing import build_runtime_tool_routing_metadata
from openminion.tools.blockchain import plugin as blockchain_plugin
from openminion.tools.blockchain import resolved_operations
from openminion.tools.blockchain.preparations import claim_operation_record
from openminion.tools.blockchain.resolved_schemas import OperationStatusData
from openminion.tools.blockchain.transaction_schemas import (
    operation_digest,
    validate_operation_record,
)
from openminion.tools.mcp.server import (
    build_runtime_published_tools,
    invoke_published_tool,
)


_RPC_URL = "https://rpc.invalid/v2/endpoint-key-sentinel"
_STATES = (
    "pending",
    "confirming",
    "succeeded",
    "reverted",
    "reorged",
    "postcondition_failed",
    "broadcast_unknown",
)


def _store_operation(state: str) -> tuple[dict, dict]:
    has_receipt = state not in {"pending", "broadcast_unknown"}
    failed_postcondition = state == "postcondition_failed"
    postcondition = {
        "function_signature": "note(string)",
        "arguments": ["private-payload-sentinel"],
        "expected_result": ["expected"],
        "actual_result": ["private-result-sentinel"],
        "matched": False,
        "error_code": None,
    }
    operation: dict[str, object] = {
        "schema_version": 1,
        "preparation_digest": "sha256:" + "1" * 64,
        "resolution_digest": "sha256:" + "2" * 64,
        "operation_digest": "sha256:" + "0" * 64,
        "transaction_hash": "0x" + "3" * 64,
        "submission_started": True,
        "broadcast_attempts": 1,
        "state": state,
        "receipt_block_number": "10" if has_receipt else None,
        "receipt_block_hash": "0x" + "5" * 64 if has_receipt else None,
        "receipt_status": 0 if state == "reverted" else 1 if has_receipt else None,
        "confirmations": 1 if state == "confirming" else 2 if has_receipt else 0,
        "confirmation_depth": 2,
        "gas_used": "21000" if has_receipt else None,
        "effective_gas_price_wei": "1" if has_receipt else None,
        "postconditions": [],
        "postcondition_results": [postcondition] if failed_postcondition else [],
        "last_error_code": "POSTCONDITION_FAILED" if failed_postcondition else None,
    }
    operation["operation_digest"] = operation_digest(operation)
    operation = validate_operation_record(operation)
    assert claim_operation_record(
        operation,
        SimpleNamespace(session_id="owner"),
        validator=validate_operation_record,
        digester=operation_digest,
    )
    return operation, {
        "action": "operation_status",
        "preparation_digest": operation["preparation_digest"],
    }


@pytest.fixture
def status_runtime(tmp_path) -> SimpleNamespace:
    registry = ToolRegistry()
    blockchain_plugin.register(registry)
    config = OpenMinionConfig(agents={"test": AgentProfileConfig()})
    config.runtime.tools.blockchain = BlockchainToolRuntimeConfig(enabled=True)
    config.runtime.tool_workspace_root = str(tmp_path)
    config.runtime.mcp_publish = MCPPublishConfig(
        enabled=True,
        include_tools=["blockchain.inspect", "blockchain.send_transaction"],
    )
    return SimpleNamespace(
        config=config,
        home_root=tmp_path,
        data_root=tmp_path / ".openminion",
        sessions=SimpleNamespace(
            resolve_session=lambda **request: SimpleNamespace(id=request["session_id"]),
            append_event=Mock(),
        ),
        tools=registry,
        authored_tools=None,
        sandbox_runner=None,
    )


def _api_status(status_runtime, arguments: dict, session_id: str) -> tuple[int, dict]:
    status, payload, returned_session_id = execute_tool_run(
        runtime=status_runtime,
        tool_name="blockchain.inspect",
        arguments=arguments,
        request_id="request-1",
        channel="console",
        target="test",
        requested_session_id=session_id,
    )
    assert returned_session_id == session_id
    tool = payload["tool"]
    assert payload["trace_id"] == tool["call_id"] == "request-1"
    assert tool["source"] == "daemon_api"
    status_runtime.sessions.append_event.assert_called_once_with(
        session_id=session_id,
        event_type="tool.run",
        payload={
            "trace_id": tool["call_id"],
            "tool": "blockchain.inspect",
            "ok": tool["ok"],
            "verified": tool["verified"],
            "artifact_refs": payload["artifact_refs"],
        },
    )
    assert "sentinel" not in json.dumps(payload["artifact_refs"])
    assert "endpoint-key-sentinel" not in json.dumps(payload)
    return status, tool


@pytest.fixture
def status_rpc(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(
        resolved_operations,
        "_load_operation_status_facts",
        lambda digest, context: (
            resolved_operations._load_operation(digest, context),
            {"rpc_url": _RPC_URL},
            {"block_number": "10", "block_hash": "0x" + "5" * 64},
            None,
        ),
    )
    rpc = Mock(return_value=None)
    monkeypatch.setattr(resolved_operations, "rpc_call", rpc)
    return rpc


@pytest.fixture(params=_STATES)
def seeded_status(request, status_rpc) -> tuple[dict, dict]:
    operation, arguments = _store_operation(request.param)
    if request.param == "confirming":
        receipt = {
            "transactionHash": operation["transaction_hash"],
            "blockNumber": "0xa",
            "blockHash": operation["receipt_block_hash"],
            "status": "0x1",
            "gasUsed": "0x5208",
            "effectiveGasPrice": "0x1",
        }
        block = {"number": "0xa", "hash": operation["receipt_block_hash"]}
        responses = {
            "eth_getTransactionReceipt": receipt,
            "eth_getBlockByNumber": block,
        }
        status_rpc.side_effect = lambda record, method, params: responses[method]
    expected = OperationStatusData.model_validate(
        {key: operation[key] for key in OperationStatusData.model_fields}
    ).model_dump(mode="json")
    return arguments, expected


def test_seeded_operation_status_projects_to_toolspec_api_and_cli(
    status_runtime, seeded_status
) -> None:
    arguments, expected = seeded_status
    result = execute_tool_spec_call(
        tool=status_runtime.tools.get("blockchain.inspect"),
        arguments=arguments,
        context=ToolExecutionContext(
            channel="python",
            target="test",
            session_id="owner",
            metadata=build_runtime_tool_routing_metadata(
                status_runtime.config.runtime.tools
            ),
        ),
    )
    assert result.ok is True
    assert result.data == expected
    assert "endpoint-key-sentinel" not in result.content

    status, api_tool = _api_status(status_runtime, arguments, "owner")
    assert status == 200
    assert json.loads(api_tool["content"]) == expected
    assert {key: api_tool["data"][key] for key in expected} == expected

    adapter = object.__new__(RuntimeMessageMixin)
    event = adapter._tool_event_from_payload(api_tool)
    assert event is not None
    assert event.call_id == api_tool["call_id"]
    assert json.loads(event.content) == expected


def test_foreign_session_cannot_read_operation(status_runtime) -> None:
    operation, arguments = _store_operation("postcondition_failed")
    status, tool = _api_status(status_runtime, arguments, "foreign")
    assert status == 400
    assert tool["ok"] is False
    assert tool["data"]["error_code"] == "OPERATION_UNAVAILABLE"
    event = object.__new__(RuntimeMessageMixin)._tool_event_from_payload(tool)
    assert event is not None
    assert json.loads(event.content)["error_code"] == "OPERATION_UNAVAILABLE"

    exposed = json.dumps([tool, event.full_content])
    assert "sentinel" not in exposed
    for key in (
        "preparation_digest",
        "resolution_digest",
        "operation_digest",
        "transaction_hash",
    ):
        assert operation[key] not in exposed


def test_mcp_excludes_native_send_even_when_requested(status_runtime) -> None:
    assert "blockchain.send_transaction" in status_runtime.tools.list()
    published = build_runtime_published_tools(status_runtime)
    assert [tool.runtime_tool_name for tool in published] == ["blockchain.inspect"]


def _mcp_status(status_runtime, arguments: dict) -> dict:
    published = build_runtime_published_tools(status_runtime)
    return invoke_published_tool(
        published,
        name=published[0].name,
        arguments={**arguments, "_session_id": "owner"},
    )


def test_mcp_status_returns_only_disabled_error(status_runtime) -> None:
    _, arguments = _store_operation("postcondition_failed")
    assert _mcp_status(status_runtime, arguments) == {
        "isError": True,
        "content": [{"type": "text", "text": "Blockchain capability is disabled."}],
    }


def test_mcp_projection_only_with_injected_enabled_runtime_tools(
    status_runtime, seeded_status, monkeypatch
) -> None:
    arguments, expected = seeded_status
    execute = status_runtime.tools.execute_calls
    routing = build_runtime_tool_routing_metadata(status_runtime.config.runtime.tools)

    def execute_with_routing(calls, *, context):
        context.metadata.update(routing)
        return execute(calls, context=context)

    monkeypatch.setattr(status_runtime.tools, "execute_calls", execute_with_routing)
    result = _mcp_status(status_runtime, arguments)
    payload = result["structuredContent"]
    assert payload == json.loads(result["content"][0]["text"])
    assert payload["tool"] == "blockchain.inspect"
    assert payload["source"] == "mcp_server_publish"
    assert {key: payload["data"][key] for key in expected} == expected
    assert "endpoint-key-sentinel" not in json.dumps(result)


def test_status_telemetry_correlates_without_reporting_a_receipt(
    status_runtime, status_rpc
) -> None:
    operation, arguments = _store_operation("broadcast_unknown")
    telemetry = Mock()
    call = ProviderToolCall(
        name="blockchain.inspect", arguments=arguments, id="call-1", source="inproc"
    )
    context = ToolExecutionContext(
        channel="python",
        target="test",
        session_id="owner",
        telemetryctl=telemetry,
        metadata={
            "trace_id": "trace-1",
            "turn_id": "turn-1",
            "invocation_id": "invocation-1",
            **build_runtime_tool_routing_metadata(status_runtime.config.runtime.tools),
        },
    )
    (result,) = status_runtime.tools.execute_calls([call], context=context).results
    assert result.ok is True
    assert result.data["operation_digest"] == operation["operation_digest"]
    assert result.data["state"] == "broadcast_unknown"
    assert result.data["receipt_status"] is None
    assert result.data["broadcast_attempts"] == 1
    status_rpc.assert_called_once_with(
        {"rpc_url": _RPC_URL},
        "eth_getTransactionReceipt",
        [operation["transaction_hash"]],
    )
    assert "sentinel" not in json.dumps([result.content, result.data, result.error])

    events = telemetry.emit_canonical_event.call_args_list
    assert [event.args[2] for event in events] == [
        "tool.execution.started",
        "tool.execution.completed",
    ]
    for event in events:
        assert event.args[:2] == ("owner", "turn-1")
        assert event.kwargs["trace_id"] == "trace-1"
        facts = event.args[3]
        assert "receipt_status" not in facts
        assert facts["invocation_id"] == "invocation-1"
        assert facts["tool_call_id"] == result.call_id == call.id
        assert facts["source"] == result.source == call.source
        assert facts["tool_name"] == result.tool_name == call.name
    emitted = str(telemetry.mock_calls)
    assert "sentinel" not in emitted
    for key in ("preparation_digest", "transaction_hash"):
        assert operation[key] not in emitted
