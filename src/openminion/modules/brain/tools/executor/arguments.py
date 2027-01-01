"""Sanitize tool commands against their registered argument contract."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from ...constants import BRAIN_COMMAND_KIND_TOOL
from ...schemas.commands import Command, ToolCommand
from ...tool_catalog import RunnerToolCatalog
from ...tool_catalog.runtime import _schema_payload as _spec_like_payload

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...runner import BrainRunner


_JSON_SCHEMA_TOP_LEVEL_KEYS = frozenset(
    {
        "$defs",
        "$schema",
        "additionalProperties",
        "allOf",
        "anyOf",
        "description",
        "oneOf",
        "properties",
        "required",
        "title",
        "type",
    }
)


def _parameter_keys_from_spec_payload(spec_payload: dict[str, Any] | None) -> set[str]:
    if not isinstance(spec_payload, dict):
        return set()
    raw_parameters = spec_payload.get("parameters")
    if not isinstance(raw_parameters, dict) or not raw_parameters:
        return set()
    properties = raw_parameters.get("properties")
    if isinstance(properties, dict) and properties:
        return {str(key).strip() for key in properties.keys() if str(key or "").strip()}
    if any(key in raw_parameters for key in _JSON_SCHEMA_TOP_LEVEL_KEYS):
        return set()
    return {str(key).strip() for key in raw_parameters.keys() if str(key or "").strip()}


def resolve_tool_spec_payload(
    runner: "BrainRunner",
    *,
    tool_name: str,
) -> dict[str, Any] | None:
    return RunnerToolCatalog(runner).get_tool_schema(tool_name)


def normalize_tool_call_envelope(runner: "BrainRunner", command: ToolCommand) -> bool:
    args = command.args
    envelope_keys = args.keys() & {"arguments", "tool_calls"}
    if not envelope_keys:
        return True
    model = RunnerToolCatalog(runner).get_tool_args_model(command.tool_name)
    if not isinstance(model, type) or not issubclass(model, BaseModel):
        return True

    # Extra fields can be silently ignored or retained without being native inputs.
    fields = model.model_json_schema().get("properties", {})
    if envelope_keys.issubset(fields) and ("name" not in args or "name" in fields):
        return True
    if (
        args.keys() != {"name", "arguments"}
        or args["name"] != command.tool_name
        or not isinstance(args["arguments"], dict)
    ):
        return False
    inner = args["arguments"]
    if fields and inner.keys() - fields.keys():
        return False
    try:
        original = json.dumps(inner, sort_keys=True)
        parsed = model.model_validate(deepcopy(inner))
        # Compare JSON, not Python values: 1 and true must not be interchangeable.
        validated = parsed.model_dump(mode="json", exclude_unset=True)
        if parsed.model_extra or json.dumps(validated, sort_keys=True) != original:
            return False
    except (TypeError, ValueError):
        return False
    command.args = inner
    return True


def sanitize_tool_command_args(
    runner: "BrainRunner",
    *,
    command: Command,
) -> tuple[dict[str, Any], list[str]]:
    if command.kind != BRAIN_COMMAND_KIND_TOOL or not isinstance(command, ToolCommand):
        return {}, []
    existing_args = getattr(command, "args", {})
    if not isinstance(existing_args, dict):
        return {}, []
    tool_name = str(getattr(command, "tool_name", "") or "")
    catalog = RunnerToolCatalog(runner)
    args_model = catalog.get_tool_args_model(tool_name)
    known_keys = _parameter_keys_from_spec_payload(
        resolve_tool_spec_payload(runner, tool_name=tool_name)
    )
    model_validate = getattr(args_model, "model_validate", None)
    if callable(model_validate):
        # Lazy import: tool -> brain -> tool circular import.
        try:
            validated = model_validate(existing_args)
            from openminion.modules.tool.runtime.argument_repair import (
                accepted_tool_args,
            )

            existing_args = accepted_tool_args(
                validated,
                existing_args,
                input_keys=known_keys or None,
            )
            command.args = dict(existing_args)
        except ValidationError:
            # Never turn a rejected call envelope into a call with defaults.
            if "arguments" in existing_args or "tool_calls" in existing_args:
                return dict(existing_args), []
    if not known_keys:
        return dict(existing_args), []
    sanitized = {
        key: value for key, value in existing_args.items() if key in known_keys
    }
    removed = [str(key) for key in existing_args.keys() if key not in known_keys]
    if removed:
        command.args = dict(sanitized)
    return dict(command.args), removed


__all__ = [
    "_JSON_SCHEMA_TOP_LEVEL_KEYS",
    "_parameter_keys_from_spec_payload",
    "_spec_like_payload",
    "normalize_tool_call_envelope",
    "resolve_tool_spec_payload",
    "sanitize_tool_command_args",
]
