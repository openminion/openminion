"""Stable metadata assembly for provider trace results."""

import json
import logging
import re
from typing import Any, cast

from openminion.modules.telemetry.usage.coverage import (
    INPUT_TOKEN_KEYS,
    OUTPUT_TOKEN_KEYS,
    REASONING_TOKEN_KEYS,
    CACHE_READ_TOKEN_KEYS,
    CACHE_WRITE_TOKEN_KEYS,
    TOTAL_TOKEN_KEYS,
)

_SENSITIVE_FIELDS = frozenset(
    {
        "active_state_full",
        "active_state_prompt_view",
        "adaptive.finalization_status",
        "assistant_body",
        "assistant_text",
        "body",
        "content",
        "error_text",
        "final_text",
        "message",
        "prompt",
        "raw_prompt",
        "raw_response",
        "response",
        "summary",
        "system_prompt",
        "system_instructions",
        "text",
        "user_message",
        "history",
        "input_messages",
        "output_messages",
        "output_text",
        "arguments",
        "args",
        "result",
        "tool_definitions",
        "file_path",
        "path",
        "command",
        "diff_body",
        "itinerary_details",
        "raw_source",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.tool.definitions",
    }
)
_INHERITED_SENSITIVE_FIELDS = frozenset({"content", "text"})
_SENSITIVE_TEXT_FIELDS = frozenset(
    {
        "goal",
        "intent",
        "last_user_input",
        "latest_user_message",
        "summary",
        "task_description",
    }
)
_PROHIBITED_FIELDS = frozenset(
    {
        "api_key",
        "access_token",
        "approval_token",
        "auth_header",
        "authorization",
        "cookie",
        "credentials",
        "environment",
        "endpoint",
        "env",
        "headers",
        "host",
        "hostname",
        "hidden_reasoning",
        "hidden_chain_of_thought",
        "private_key",
        "password",
        "pid",
        "process_id",
        "refresh_token",
        "raw_env",
        "reasoning_content",
        "reasoning_summary",
        "thinking",
        "thinking_blocks",
        "user",
        "username",
        "gen_ai.reasoning",
    }
)
_STRUCTURAL_SECURITY_FIELDS = frozenset(
    {
        "act.allowed_tools",
        "act.profile",
        "actor_type",
        "adaptive.allowed_tools",
        "adaptive.llm_calls",
        "adaptive.loop_iterations",
        "adaptive.mode",
        "adaptive.profile",
        "adaptive.termination_reason",
        "adaptive.tool_calls",
        "adaptive.tool_calls_total",
        "agent_id",
        "artifact_count",
        "input_sha256",
        "target_kind",
        "target_lineage_sha256",
        "config_sha256",
        "database_sha256",
        "scan_mode",
        "isolation_mode",
        "cleanup_completed",
        "truncated",
        "artifact_refs",
        "assessment_id",
        "candidate_count",
        "check_count",
        "command_kind",
        "duration_ms",
        "error_code",
        "execution_id",
        "finding_count",
        "invocation_id",
        "kind",
        "mode_name",
        "mode_state",
        "operation",
        "permission_mode",
        "rejected_count",
        "report_published",
        "result_status",
        "route",
        "scanner",
        "scanner_version",
        "schema_version",
        "source_phase",
        "status",
        "status_key",
        "terminal",
        "tool_execution_count",
        "tool_call_id",
        "tool_name",
        "tool_results",
        "total_findings",
        "trace_id",
        "llm_call_id",
        "provider",
        "provider_name",
        "model",
        "purpose",
        "provider_calls_total",
        "provider_input_tokens",
        "provider_output_tokens",
    }
)


_STRUCTURAL_TOOL_RESULT_FIELDS = frozenset(
    {
        "call_id",
        "data",
        "error_code",
        "ok",
        "source",
        "structural_only",
        "tool_name",
        "verified",
    }
)
_STRUCTURAL_TOOL_DATA_FIELDS = frozenset(
    {
        "artifact_count",
        "input_sha256",
        "target_kind",
        "target_lineage_sha256",
        "config_sha256",
        "database_sha256",
        "scan_mode",
        "isolation_mode",
        "cleanup_completed",
        "truncated",
        "artifact_refs",
        "assessment_id",
        "candidate_count",
        "check_count",
        "duration_ms",
        "finding_count",
        "redaction_count",
        "rejected_count",
        "result_status",
        "returned_findings",
        "total_findings",
    }
)
_CANONICAL_ARTIFACT_REF = re.compile(r"^artifact://sha256/[0-9a-f]{64}$")


def warn_trace_write_failure(
    logger: logging.Logger,
    artifact_kind: str,
    exc: Exception,
) -> None:
    logger.warning(
        "exact trace write failed artifact_kind=%s error_type=%s",
        artifact_kind,
        type(exc).__name__,
    )


def _canonical_artifact_refs(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [
        item
        for item in value
        if isinstance(item, str) and _CANONICAL_ARTIFACT_REF.fullmatch(item)
    ]


def source_report_fields(data: dict[str, Any]) -> dict[str, str]:
    ref = data.get("source_report_ref")
    if isinstance(ref, str) and _CANONICAL_ARTIFACT_REF.fullmatch(ref):
        return {"source_report_ref": ref}
    return {}


def _structural_tool_results(items: list[Any]) -> list[dict[str, Any]]:
    results = []
    for item in items:
        if not isinstance(item, dict) or item.get("structural_only") is not True:
            continue
        result = {
            key: value
            for key, value in item.items()
            if key in _STRUCTURAL_TOOL_RESULT_FIELDS
        }
        data = item.get("data")
        result["data"] = (
            {
                key: (
                    _canonical_artifact_refs(value) if key == "artifact_refs" else value
                )
                for key, value in data.items()
                if key in _STRUCTURAL_TOOL_DATA_FIELDS
            }
            if isinstance(data, dict)
            else {}
        )
        if isinstance(data, dict):
            result["data"].update(source_report_fields(data))
        results.append(result)
    return results


def structural_tool_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("structural_only") is not True:
        return payload
    structural = {
        key: value
        for key, value in payload.items()
        if key in _STRUCTURAL_SECURITY_FIELDS or key == "structural_only"
    }
    usage = payload.get("usage")
    if isinstance(usage, dict):
        structural["usage"] = {
            key: value
            for key, value in usage.items()
            if key
            in (
                *INPUT_TOKEN_KEYS,
                *OUTPUT_TOKEN_KEYS,
                *REASONING_TOKEN_KEYS,
                *CACHE_READ_TOKEN_KEYS,
                *CACHE_WRITE_TOKEN_KEYS,
                *TOTAL_TOKEN_KEYS,
            )
            and type(value) is int
            and value >= 0
        }
    attempts = payload.get("provider_attempts")
    if isinstance(attempts, list):
        structural["provider_attempts"] = [
            {
                key: item[key]
                for key in (
                    "logical_call_id",
                    "semantic_purpose",
                    "attempt",
                    "provider",
                    "model",
                    "latency_ms",
                    "outcome",
                )
                if key in item
            }
            for item in attempts
            if isinstance(item, dict)
        ]
    if "artifact_refs" in structural:
        structural["artifact_refs"] = _canonical_artifact_refs(
            structural["artifact_refs"]
        )
    structural.update(source_report_fields(payload))
    tool_results = structural.get("tool_results")
    if not isinstance(tool_results, list):
        return structural
    structural["tool_results"] = _structural_tool_results(tool_results)
    published = next(
        (
            item
            for item in reversed(structural["tool_results"])
            if item.get("tool_name") == "security.publish_report"
            and item.get("ok") is True
        ),
        None,
    )
    if published is not None:
        structural["report_published"] = True
        report_data = published["data"]
        structural["result_status"] = report_data.get("result_status", "")
        structural["assessment_id"] = report_data.get("assessment_id", "")
    return structural


def apply_content_policy(
    payload: dict[str, Any],
    *,
    allow_sensitive_content: bool,
    allowed_sensitive_fields: frozenset[str] = frozenset(),
    max_string_length: int = 4096,
) -> dict[str, Any]:
    removed: list[str] = []
    truncated: list[dict[str, int | str]] = []

    def clean(value: Any, path: str, *, parent_sensitive_allowed: bool = False) -> Any:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for raw_key, item in value.items():
                key = str(raw_key)
                field = key.lower()
                item_path = f"{path}.{key}" if path else key
                if field == "error" and not allow_sensitive_content:
                    if isinstance(item, dict):
                        structural = {
                            nested_key: nested_value
                            for nested_key, nested_value in item.items()
                            if str(nested_key).lower() in {"code", "type", "category"}
                        }
                        if structural:
                            result[key] = clean(structural, item_path)
                    else:
                        removed.append(item_path)
                    continue
                if field in _PROHIBITED_FIELDS or field.endswith("_secret"):
                    removed.append(item_path)
                    continue
                field_allowed = item_path.lower() in allowed_sensitive_fields
                parent_allows_field = (
                    parent_sensitive_allowed and field in _INHERITED_SENSITIVE_FIELDS
                )
                if (
                    field in _SENSITIVE_FIELDS
                    and not allow_sensitive_content
                    and not field_allowed
                    and not parent_allows_field
                ):
                    removed.append(item_path)
                    continue
                if (
                    field in _SENSITIVE_TEXT_FIELDS
                    and isinstance(item, str)
                    and not allow_sensitive_content
                    and not field_allowed
                    and not parent_sensitive_allowed
                ):
                    removed.append(item_path)
                    continue
                result[key] = clean(
                    item,
                    item_path,
                    parent_sensitive_allowed=field_allowed or parent_allows_field,
                )
            return result
        if isinstance(value, list):
            return [
                clean(
                    item,
                    f"{path}[]",
                    parent_sensitive_allowed=parent_sensitive_allowed,
                )
                for item in value
            ]
        if isinstance(value, str) and len(value) > max_string_length:
            truncated.append(
                {
                    "field": path,
                    "original_size": len(value),
                    "retained_size": max_string_length,
                }
            )
            return value[:max_string_length]
        return value

    cleaned = clean(dict(payload or {}), "")
    policy = cleaned.get("_telemetry_policy")
    cleaned["_telemetry_policy"] = {
        **(policy if isinstance(policy, dict) else {}),
        "sensitive_content": "included" if allow_sensitive_content else "omitted",
        "removed_fields": sorted(set(removed)),
        "truncations": truncated,
    }
    return cast(dict[str, Any], cleaned)


def merge_trace_metadata(
    metadata: dict[str, str],
    *,
    model: str | None,
    provider_name: str,
    inference_steps: int,
    untrusted_metadata: dict[str, str],
    untrusted_events: list[dict[str, str]],
    self_improvement_metadata: dict[str, str],
) -> dict[str, str]:
    merged = dict(metadata)
    merged.setdefault("model_tool_name", "")
    merged.setdefault("runtime_binding_id", "")
    merged.setdefault("runtime_tool_name", "")
    merged.setdefault("runtime_fallback_chain", "[]")
    merged.setdefault("runtime_fallback_used", "false")
    merged.setdefault("runtime_resolution_source", "")
    if model and not merged.get("model"):
        merged["model"] = str(model)
    merged.setdefault("provider", provider_name)
    merged["inference_steps"] = str(inference_steps)
    merged.update(untrusted_metadata)
    merged.update(self_improvement_metadata)
    events: list[dict[str, str]] = []
    raw_events = str(merged.get("security_events", "")).strip()
    if raw_events:
        try:
            parsed = json.loads(raw_events)
        except json.JSONDecodeError:
            parsed = []
        if isinstance(parsed, list):
            events.extend(
                {str(key): str(value) for key, value in item.items()}
                for item in parsed
                if isinstance(item, dict)
            )
    events.extend(untrusted_events)
    if events:
        merged["security_events"] = json.dumps(events, sort_keys=True)
    return merged


__all__ = [
    "apply_content_policy",
    "merge_trace_metadata",
    "structural_tool_payload",
]
