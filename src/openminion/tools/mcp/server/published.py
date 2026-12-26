"""Published-tool registry shape for the OpenMinion MCP server."""

import fnmatch
import json
from dataclasses import dataclass, field
from typing import Any, Callable, TextIO
from uuid import uuid4

from openminion.base.config.mcp import MCPPublishConfig, coerce_mcp_publish_config
from openminion.base.version import OPENMINION_VERSION
from openminion.modules.tool.base import ToolExecutionContext
from openminion.modules.tool.contracts import ProviderToolCall
from openminion.modules.tool.registry import ToolRegistry, ToolSpec

from ..constants import (
    MCP_INITIALIZE_METHOD,
    MCP_INITIALIZED_NOTIFICATION,
    MCP_SERVER_DISCOVER_METHOD,
    MCP_TOOLS_CALL_METHOD,
    MCP_TOOLS_LIST_METHOD,
)
from ..contracts import (
    MCP_MODERN_PROTOCOL_VERSION,
    MCP_PROTOCOL_VERSION,
    MCP_SUPPORTED_PROTOCOL_VERSIONS,
)
from ..schemas import MCPArgumentValidationError, validate_mcp_value


class MCPServerError(RuntimeError):
    """Raised by :func:`invoke_published_tool` for unknown / failed tools."""


@dataclass
class PublishedTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    output_schema: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    runtime_tool_name: str = ""
    dangerous: bool = False
    idempotent: bool = False
    min_scope: str = "READ_ONLY"


def render_tools_list_payload(
    tools: list[PublishedTool],
) -> dict[str, Any]:
    """Produce the MCP ``tools/list`` response shape.

    Each tool includes its input schema and its output schema when declared.
    """

    return {
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
                **({"outputSchema": tool.output_schema} if tool.output_schema else {}),
                "annotations": _published_tool_annotations(tool),
            }
            for tool in tools
        ]
    }


def invoke_published_tool(
    tools: list[PublishedTool],
    *,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch an MCP ``tools/call`` request to the matching tool."""

    by_name = {tool.name: tool for tool in tools}
    if name not in by_name:
        raise MCPServerError(f"unknown MCP tool: {name!r}")
    tool = by_name[name]
    try:
        result = tool.handler(arguments)
    except Exception as exc:  # noqa: BLE001 - remote tool failures are MCP results
        return {
            "content": [{"type": "text", "text": str(exc) or exc.__class__.__name__}],
            "isError": True,
        }
    response = {
        "content": [
            {
                "type": "text",
                "text": _coerce_text(result),
            }
        ],
        "isError": False,
    }
    if tool.output_schema:
        try:
            validate_mcp_value(
                schema=tool.output_schema,
                value=result,
                value_path="structuredContent",
            )
        except MCPArgumentValidationError as exc:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"published tool output schema mismatch: {exc}",
                    }
                ],
                "isError": True,
            }
        response["structuredContent"] = result
    return response


def handle_published_mcp_request(
    tools: list[PublishedTool],
    request: dict[str, Any],
    *,
    legacy: bool = False,
) -> dict[str, Any] | None:
    """Handle the JSON-RPC methods needed by stdio/HTTP MCP adapters.

    Transport adapters can use this function for both stdio and streamable HTTP
    surfaces so publication dispatch stays in one place.
    """

    method = str(request.get("method") or "").strip()
    request_id = request.get("id")
    if not method:
        return _jsonrpc_error(request_id, code=-32600, message="method is required")
    requested_version = _request_protocol_version(request)
    if method == MCP_SERVER_DISCOVER_METHOD:
        if requested_version != MCP_MODERN_PROTOCOL_VERSION:
            return _unsupported_version_error(request_id, requested_version)
        if not _has_client_capabilities(request):
            return _missing_client_capabilities_error(request_id)
        return _jsonrpc_result(
            request_id,
            {
                "supportedVersions": list(MCP_SUPPORTED_PROTOCOL_VERSIONS),
                "_meta": _modern_server_meta(),
                "capabilities": {"tools": {}},
                "resultType": "complete",
                "ttlMs": 0,
                "cacheScope": "private",
            },
        )
    if method == MCP_INITIALIZE_METHOD:
        return _initialize_result(request_id, request)
    if method == MCP_INITIALIZED_NOTIFICATION:
        return None
    modern = requested_version == MCP_MODERN_PROTOCOL_VERSION
    if not modern and not legacy:
        return _unsupported_version_error(request_id, requested_version)
    if modern and not _has_client_capabilities(request):
        return _missing_client_capabilities_error(request_id)
    if method == MCP_TOOLS_LIST_METHOD:
        result = render_tools_list_payload(sorted(tools, key=lambda tool: tool.name))
        if modern:
            result.update(
                {
                    "resultType": "complete",
                    "ttlMs": 0,
                    "cacheScope": "private",
                    "_meta": _modern_server_meta(),
                }
            )
        return _jsonrpc_result(request_id, result)
    if method == MCP_TOOLS_CALL_METHOD:
        params = request.get("params")
        if not isinstance(params, dict):
            return _jsonrpc_error(
                request_id, code=-32602, message="tools/call params must be an object"
            )
        name = str(params.get("name") or "").strip()
        # Default only an omitted field: a supplied falsey value is malformed and must
        # be refused below instead of running the tool as if nothing was passed.
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _jsonrpc_error(
                request_id,
                code=-32602,
                message="tools/call arguments must be an object",
            )
        try:
            result = invoke_published_tool(tools, name=name, arguments=arguments)
        except MCPServerError as exc:
            return _jsonrpc_error(request_id, code=-32602, message=str(exc))
        if modern:
            result["resultType"] = "complete"
            result["_meta"] = _modern_server_meta()
        return _jsonrpc_result(request_id, result)
    return _jsonrpc_error(
        request_id,
        code=-32601,
        message=f"unsupported MCP server method: {method}",
    )


def _initialize_result(request_id: Any, request: dict[str, Any]) -> dict[str, Any]:
    params = request.get("params")
    if not isinstance(params, dict):
        return _jsonrpc_error(
            request_id, code=-32602, message="initialize params must be an object"
        )
    requested = str(params.get("protocolVersion", "") or "").strip()
    if (
        not requested
        or not isinstance(params.get("capabilities"), dict)
        or not isinstance(params.get("clientInfo"), dict)
    ):
        return _jsonrpc_error(
            request_id,
            code=-32602,
            message=(
                "initialize requires protocolVersion, capabilities, and clientInfo"
            ),
        )
    selected = (
        requested
        if requested in MCP_SUPPORTED_PROTOCOL_VERSIONS
        and requested != MCP_MODERN_PROTOCOL_VERSION
        else MCP_PROTOCOL_VERSION
    )
    return _jsonrpc_result(
        request_id,
        {
            "protocolVersion": selected,
            "serverInfo": {"name": "openminion", "version": OPENMINION_VERSION},
            "capabilities": {"tools": {}},
        },
    )


def serve_published_stdio(
    tools: list[PublishedTool],
    *,
    input_stream: TextIO,
    output_stream: TextIO,
) -> None:
    """Serve newline-delimited MCP JSON-RPC over stdio."""

    legacy_initialize_seen = False
    legacy_initialized = False
    for line in input_stream:
        if not line.strip():
            continue
        request = json.loads(line)
        if not isinstance(request, dict):
            raise MCPServerError("MCP stdio request must be a JSON object")
        response = handle_published_mcp_request(
            tools, request, legacy=legacy_initialized
        )
        if request.get("method") == MCP_INITIALIZE_METHOD and response is not None:
            legacy_initialize_seen = "result" in response
        elif (
            request.get("method") == MCP_INITIALIZED_NOTIFICATION
            and legacy_initialize_seen
        ):
            legacy_initialized = True
        if response is not None:
            output_stream.write(json.dumps(response, separators=(",", ":")) + "\n")
            output_stream.flush()


def _request_protocol_version(request: dict[str, Any]) -> str:
    params = request.get("params", {})
    if not isinstance(params, dict):
        return ""
    meta = params.get("_meta", {})
    if not isinstance(meta, dict):
        return ""
    return str(meta.get("io.modelcontextprotocol/protocolVersion", "") or "").strip()


def _has_client_capabilities(request: dict[str, Any]) -> bool:
    params = request.get("params", {})
    if not isinstance(params, dict):
        return False
    meta = params.get("_meta", {})
    return isinstance(meta, dict) and isinstance(
        meta.get("io.modelcontextprotocol/clientCapabilities"), dict
    )


def _missing_client_capabilities_error(request_id: Any) -> dict[str, Any]:
    return _jsonrpc_error(
        request_id,
        code=-32602,
        message="modern MCP requests require clientCapabilities metadata",
    )


def _unsupported_version_error(request_id: Any, requested: str) -> dict[str, Any]:
    return _jsonrpc_error(
        request_id,
        code=-32022,
        message="unsupported MCP protocol version",
        data={
            "requested": requested or None,
            "supported": list(MCP_SUPPORTED_PROTOCOL_VERSIONS),
        },
    )


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    return str(value)


def _modern_server_meta() -> dict[str, Any]:
    return {
        "io.modelcontextprotocol/serverInfo": {
            "name": "openminion",
            "version": OPENMINION_VERSION,
        }
    }


def _published_tool_annotations(tool: PublishedTool) -> dict[str, bool]:
    return {
        "readOnlyHint": tool.min_scope == "READ_ONLY" and not tool.dangerous,
        "destructiveHint": tool.dangerous,
        "idempotentHint": tool.idempotent,
    }


def _jsonrpc_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _jsonrpc_error(
    request_id: Any,
    *,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": error,
    }


def build_runtime_published_tools(
    runtime: Any,
    *,
    publish_config: MCPPublishConfig | dict[str, Any] | None = None,
) -> list[PublishedTool]:
    """Build an opt-in MCP publication catalog backed by ``runtime.tools``.

    This intentionally publishes nothing unless ``runtime.mcp_publish.enabled``
    (or an explicit enabled ``publish_config``) is true. The handlers execute
    through the normal ToolRegistry path, preserving policy, validation,
    telemetry, and tool-result normalization.
    """

    config = _resolve_publish_config(runtime, publish_config)
    if not config.enabled:
        return []
    from openminion.modules.tool.runtime.registry_toolspec import (
        requires_policy_service,
    )

    registry: ToolRegistry = runtime.tools
    runtime_tools = registry.list()
    published: list[PublishedTool] = []
    for runtime_name, tool in runtime_tools.items():
        if not _tool_allowed_by_publish_config(runtime_name, config):
            continue
        if requires_policy_service(tool):
            continue
        provider_spec = registry.provider_spec_for_name(runtime_name)
        if provider_spec is None:
            raise MCPServerError(
                f"OpenMinion tool {runtime_name!r} has no provider schema."
            )
        published_name = _published_tool_name(runtime_name, prefix=config.name_prefix)
        dangerous, min_scope, idempotent = _tool_posture(
            registry, runtime_name, runtime_tool=tool
        )
        published.append(
            PublishedTool(
                name=published_name,
                description=str(provider_spec.description or runtime_name),
                input_schema=dict(provider_spec.parameters),
                output_schema=_runtime_tool_output_schema(),
                handler=_runtime_tool_handler(
                    registry=registry,
                    authored_tools=runtime.authored_tools,
                    sandbox_runner=runtime.sandbox_runner,
                    runtime_tool_name=runtime_name,
                    published_name=published_name,
                ),
                tags=["openminion", "runtime"],
                runtime_tool_name=runtime_name,
                dangerous=dangerous,
                idempotent=idempotent,
                min_scope=min_scope,
            )
        )
    return published


def _runtime_tool_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "tool": {"type": "string"},
            "content": {"type": "string"},
            "verified": {"type": "boolean"},
            "data": {"type": "object"},
            "source": {"type": "string"},
        },
        "required": ["tool", "content", "verified", "data", "source"],
        "additionalProperties": False,
    }


def _resolve_publish_config(
    runtime: Any,
    publish_config: MCPPublishConfig | dict[str, Any] | None,
) -> MCPPublishConfig:
    if publish_config is not None:
        return coerce_mcp_publish_config(publish_config)
    return coerce_mcp_publish_config(runtime.config.runtime.mcp_publish)


def _tool_allowed_by_publish_config(
    runtime_name: str,
    config: MCPPublishConfig,
) -> bool:
    if config.include_tools and not any(
        fnmatch.fnmatch(runtime_name, pattern) for pattern in config.include_tools
    ):
        return False
    if config.exclude_tools and any(
        fnmatch.fnmatch(runtime_name, pattern) for pattern in config.exclude_tools
    ):
        return False
    return True


def _published_tool_name(runtime_name: str, *, prefix: str) -> str:
    safe = rejoin_tool_name(runtime_name)
    return f"{prefix}{safe}"


def rejoin_tool_name(runtime_name: str) -> str:
    return runtime_name.strip().replace(" ", "_")


def _runtime_tool_handler(
    *,
    registry: ToolRegistry,
    authored_tools: Any | None,
    sandbox_runner: Any | None,
    runtime_tool_name: str,
    published_name: str,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(arguments: dict[str, Any]) -> dict[str, Any]:
        call_arguments = dict(arguments)
        session_id = str(call_arguments.pop("_session_id", "") or "").strip()
        context = ToolExecutionContext(
            channel="mcp-server",
            target="external-mcp-client",
            session_id=session_id,
            authored_tools_api=authored_tools,
            sandbox_runner=sandbox_runner,
            metadata={
                "origin": "mcp.server.publish",
                "published_tool": published_name,
                "runtime_tool": runtime_tool_name,
                "trace_id": f"mcp-publish-{uuid4().hex}",
            },
        )
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name=runtime_tool_name,
                    arguments=call_arguments,
                    id=str(context.metadata["trace_id"]),
                    source="mcp_server_publish",
                )
            ],
            context=context,
        )
        results = batch.results
        if not results:
            raise MCPServerError(
                f"OpenMinion tool {runtime_tool_name!r} returned no result."
            )
        result = results[0]
        if not result.ok:
            raise MCPServerError(result.error or "published tool call failed")
        return {
            "tool": runtime_tool_name,
            "content": result.content,
            "verified": result.verified,
            "data": dict(result.data),
            "source": result.source,
        }

    return _handler


def _tool_posture(
    registry: ToolRegistry, runtime_name: str, *, runtime_tool: Any
) -> tuple[bool, str, bool]:
    if isinstance(runtime_tool, ToolSpec):
        return (
            bool(runtime_tool.dangerous),
            str(runtime_tool.min_scope or "WRITE_SAFE").strip().upper(),
            bool(runtime_tool.idempotent),
        )
    policy = registry.policy_for(runtime_name)
    dangerous = policy.risk == "high"
    scope_tokens = set(policy.required_scopes_all)
    min_scope = "POWER_USER" if "tool.execute.elevated" in scope_tokens else "READ_ONLY"
    return dangerous, min_scope, False
