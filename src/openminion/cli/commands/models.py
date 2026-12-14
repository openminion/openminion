"""Read-only view over configured model profiles and curated model facts.

The command answers which configured profile/provider/model pairs exist, their
local posture, and what curated metadata is known about them. It does not route,
enforce capabilities, budget context or contact a provider.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Final

from openminion.base.config import AgentProfileConfig, OpenMinionConfig
from openminion.cli.config import load_cli_config_from_args
from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload
from openminion.modules.llm.model_connections import (
    canonical_provider_name,
    legacy_model_connection,
)
from openminion.modules.llm.setup_catalog import (
    ModelMetadata,
    SetupCatalogError,
    get_setup_preset,
    model_metadata,
)

SCHEMA_VERSION: Final = "openminion.models.v1"
_CAPABILITIES: Final = (
    "tools",
    "vision",
    "json",
    "streaming",
    "prompt_caching",
)
_REQUIRABLE: Final = frozenset(_CAPABILITIES)


_TABLE_KEYS: Final = (
    "profile_id",
    "provider",
    "model",
    "local",
    "context_window",
    "max_output",
    "tools",
    "vision",
    "json",
    "streaming",
    "prompt_caching",
    "input_cost",
    "output_cost",
    "cached_cost",
    "auth_ref",
)


class ModelsCommandError(Exception):
    """A refused models operation with its shell exit code."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class _ModelRow:
    profile_id: str
    provider: str
    model: str
    local: bool
    auth_ref: bool
    metadata: ModelMetadata | None
    vision: bool | None
    configured: bool = True


def _provider_config(config: OpenMinionConfig, provider: str) -> object | None:
    return getattr(config.providers, provider, None)


def _auth_ref_present(
    config: OpenMinionConfig, provider: str, route: dict[str, object]
) -> bool:
    if any(str(route.get(key) or "").strip() for key in ("api_key", "api_key_env")):
        return True
    provider_config = _provider_config(config, provider)
    return any(
        str(getattr(provider_config, key, "") or "").strip()
        for key in ("api_key", "api_key_env")
    )


def _is_local(provider: str) -> bool:
    try:
        return bool(get_setup_preset(provider).is_local)
    except SetupCatalogError:
        return False


def _profile_connections(
    config: OpenMinionConfig,
    profile: AgentProfileConfig,
) -> list[tuple[str, list[str], dict[str, object]]]:
    """Return configured connections using the existing ownership precedence.

    Named connections own the profile route when present; the legacy provider
    route is used only for profiles without named connections, matching the
    agent/model connection catalog.
    """

    connections: list[tuple[str, list[str], dict[str, object]]] = []
    if profile.model_connections:
        for connection in profile.model_connections.values():
            if not isinstance(connection, dict):
                continue
            provider = canonical_provider_name(str(connection.get("provider") or ""))
            models = [
                str(item) for item in connection.get("models", []) if str(item).strip()
            ]
            if provider and models:
                route = dict(connection.get("provider_config_overrides") or {})
                connections.append((provider, models, route))
        return connections
    legacy = legacy_model_connection(config, profile)
    if legacy is not None:
        provider, route = legacy
        models = [str(item) for item in route.get("models", []) if str(item).strip()]
        if models:
            connections.append((provider, models, dict(route)))
    return connections


def _configured_rows(config: OpenMinionConfig) -> list[_ModelRow]:
    rows: list[_ModelRow] = []
    seen: set[tuple[str, str, str]] = set()
    for profile_id in sorted(config.agents):
        profile = config.agents[profile_id]
        for provider, models, route in _profile_connections(config, profile):
            local = _is_local(provider)
            auth_ref = (not local) and _auth_ref_present(config, provider, route)
            for model in models:
                marker = (profile_id, provider, model)
                if marker in seen:
                    continue
                seen.add(marker)
                metadata = model_metadata(provider, model)
                rows.append(
                    _ModelRow(
                        profile_id=profile_id,
                        provider=provider,
                        model=model,
                        local=local,
                        auth_ref=auth_ref,
                        metadata=metadata,
                        vision=None if metadata is None else metadata.supports_vision,
                    )
                )
    rows.sort(key=lambda row: (row.provider, row.model, row.profile_id))
    return rows


def _metadata_value(metadata: ModelMetadata | None, field: str) -> object:
    return None if metadata is None else getattr(metadata, field, None)


def _row_payload(row: _ModelRow) -> dict[str, object]:
    metadata = row.metadata
    return {
        "profile_id": row.profile_id,
        "provider": row.provider,
        "model": row.model,
        "local": row.local,
        "context_window": _metadata_value(metadata, "context_window"),
        "max_output": _metadata_value(metadata, "max_output_tokens"),
        "tools": _metadata_value(metadata, "supports_tools"),
        "vision": row.vision,
        "json": _metadata_value(metadata, "supports_json"),
        "streaming": _metadata_value(metadata, "supports_streaming"),
        "prompt_caching": _metadata_value(metadata, "supports_prompt_caching"),
        "input_cost": _metadata_value(metadata, "input_cost_per_1k"),
        "output_cost": _metadata_value(metadata, "output_cost_per_1k"),
        "cached_cost": _metadata_value(metadata, "cached_input_cost_per_1k"),
        "reasoning": _metadata_value(metadata, "reasoning"),
        "configured": row.configured,
        "auth_ref": row.auth_ref,
    }


def _format_cell(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _row_cells(row: _ModelRow) -> tuple[str, ...]:
    payload = _row_payload(row)
    return tuple(_format_cell(payload[key]) for key in _TABLE_KEYS)


def _print_model_table(rows: list[_ModelRow]) -> None:
    headers = (
        "PROFILE",
        "PROVIDER",
        "MODEL",
        "LOCAL",
        "CTX",
        "MAX",
        "TOOLS",
        "VISION",
        "JSON",
        "STREAM",
        "CACHE",
        "IN",
        "OUT",
        "CACHED",
        "AUTH_REF",
    )
    table = [_row_cells(row) for row in rows]
    widths = [
        max([len(headers[index]), *(len(row[index]) for row in table)])
        for index in range(len(headers))
    ]
    print(
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    )
    for row in table:
        print("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))


def _resolve_row(rows: list[_ModelRow], model: str) -> _ModelRow:
    requested = model.strip()
    if not requested:
        raise ModelsCommandError("A model reference is required.", 2)
    exact_profile = [row for row in rows if row.profile_id == requested]
    if len(exact_profile) == 1:
        return exact_profile[0]
    if len(exact_profile) > 1:
        raise ModelsCommandError(_ambiguous_message(requested, exact_profile), 2)
    exact_pair = [
        row
        for row in rows
        if f"{row.provider}:{row.model}".lower() == requested.lower()
    ]
    if len(exact_pair) == 1:
        return exact_pair[0]
    if len(exact_pair) > 1:
        raise ModelsCommandError(_ambiguous_message(requested, exact_pair), 2)
    exact_model = [row for row in rows if row.model.lower() == requested.lower()]
    if len(exact_model) == 1:
        return exact_model[0]
    if len(exact_model) > 1:
        raise ModelsCommandError(_ambiguous_message(requested, exact_model), 2)
    suggestions = sorted(
        {
            candidate
            for row in rows
            for candidate in (row.profile_id, f"{row.provider}:{row.model}", row.model)
            if candidate.lower().startswith(requested.lower())
        }
    )
    message = f"Unknown model {requested!r}."
    if suggestions:
        message += "\nDid you mean: " + ", ".join(suggestions[:5])
    message += "\nRun `openminion models list` to list configured models."
    raise ModelsCommandError(message, 2)


def _ambiguous_message(requested: str, rows: list[_ModelRow]) -> str:
    lines = [f"Model reference {requested!r} is ambiguous. Matches:"]
    lines.extend(f"  {row.profile_id}: {row.provider}:{row.model}" for row in rows)
    return "\n".join(lines)


def _describe_local(row: _ModelRow) -> str:
    if not row.local:
        return "hosted"
    try:
        label = get_setup_preset(row.provider).display_label
    except SetupCatalogError:
        label = row.provider
    return f"local ({label})"


def _capability_payload(row: _ModelRow) -> dict[str, object]:
    payload = _row_payload(row)
    return {capability: payload[capability] for capability in _CAPABILITIES}


def _verdict(a: _ModelRow, b: _ModelRow) -> list[str]:
    parts: list[str] = []
    a_capabilities = _capability_payload(a)
    b_capabilities = _capability_payload(b)
    for capability in _CAPABILITIES:
        a_value = a_capabilities[capability]
        b_value = b_capabilities[capability]
        if a_value is True and b_value is False:
            parts.append(f"b lacks {capability}")
        elif b_value is True and a_value is False:
            parts.append(f"a lacks {capability}")
        elif a_value is True and b_value is None:
            parts.append(f"b {capability} unknown")
        elif b_value is True and a_value is None:
            parts.append(f"a {capability} unknown")
    a_context = _metadata_value(a.metadata, "context_window")
    b_context = _metadata_value(b.metadata, "context_window")
    if (
        isinstance(a_context, int)
        and isinstance(b_context, int)
        and a_context != b_context
    ):
        bigger = "a" if a_context > b_context else "b"
        ratio = max(a_context, b_context) / min(a_context, b_context)
        parts.append(f"{bigger} has {ratio:.0f}x context")
    if a.local != b.local:
        parts.append(f"a: {_describe_local(a)}; b: {_describe_local(b)}")
    return parts


def _print_compare(a: _ModelRow, b: _ModelRow) -> None:
    a_payload = _row_payload(a)
    b_payload = _row_payload(b)
    fields = (
        "profile_id",
        "provider",
        "model",
        "local",
        "context_window",
        "max_output",
        "tools",
        "vision",
        "json",
        "streaming",
        "prompt_caching",
        "input_cost",
        "output_cost",
        "cached_cost",
        "configured",
        "auth_ref",
        "reasoning",
    )
    width = max(len(field) for field in fields) + 2
    print(f"{'FIELD'.ljust(width)} {'A'.ljust(24)} B")
    for field in fields:
        marker = "*" if a_payload[field] != b_payload[field] else " "
        print(
            f"{marker} {field.ljust(width - 2)} "
            f"{_format_cell(a_payload[field]).ljust(24)} {_format_cell(b_payload[field])}"
        )
    verdict = _verdict(a, b)
    print()
    print(
        "verdict: "
        + ("; ".join(verdict) if verdict else "equivalent on the compared facts")
    )


def _parse_requirements(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    requirements: list[str] = []
    for item in raw.split(","):
        capability = item.strip().lower()
        if not capability:
            continue
        if capability not in _REQUIRABLE:
            raise ModelsCommandError(
                f"Unknown requirement {capability!r}; supported: "
                + ", ".join(sorted(_REQUIRABLE))
            )
        requirements.append(capability)
    return tuple(requirements)


def _requirements_met(
    rows: list[_ModelRow],
    requirements: tuple[str, ...],
) -> bool:
    for row in rows:
        payload = _capability_payload(row)
        if any(payload[capability] is not True for capability in requirements):
            return False
    return True


def run_models(args: argparse.Namespace) -> int:
    try:
        config = load_cli_config_from_args(args)
        rows = _configured_rows(config)
        command = str(getattr(args, "models_command", "") or "")
        as_json = bool(getattr(args, "json", False))
        if command == "list":
            if bool(getattr(args, "local", False)):
                rows = [row for row in rows if row.local]
            if as_json:
                print_json_payload(
                    {
                        "schema": SCHEMA_VERSION,
                        "models": [_row_payload(row) for row in rows],
                    }
                )
            else:
                _print_model_table(rows)
            return 0
        if command == "show":
            row = _resolve_row(rows, str(getattr(args, "model", "") or ""))
            if as_json:
                print_json_payload(_row_payload(row))
            else:
                for key, value in _row_payload(row).items():
                    print(f"{key}: {_format_cell(value)}")
            return 0
        if command == "compare":
            first = _resolve_row(rows, str(getattr(args, "first", "") or ""))
            second = _resolve_row(rows, str(getattr(args, "second", "") or ""))
            requirements = _parse_requirements(str(getattr(args, "require", "") or ""))
            met = _requirements_met([first, second], requirements)
            if as_json:
                print_json_payload(
                    {
                        "schema": SCHEMA_VERSION,
                        "a": _row_payload(first),
                        "b": _row_payload(second),
                        "differences": _verdict(first, second),
                        "requirements_met": met,
                    }
                )
            else:
                _print_compare(first, second)
            return 0 if met else 1
        raise RuntimeError("Unknown models command")
    except ModelsCommandError as exc:
        print(f"openminion: {exc}", file=sys.stderr)
        return exc.exit_code


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    models = subparsers.add_parser("models", help="Inspect configured model profiles")
    model_subparsers = models.add_subparsers(dest="models_command", required=True)

    list_parser = model_subparsers.add_parser("list", help="List configured models")
    list_parser.add_argument(
        "--local",
        action="store_true",
        help="Only models whose provider is local.",
    )
    add_json_output_flag(list_parser)
    list_parser.set_defaults(handler=run_models, needs_app=False)

    show_parser = model_subparsers.add_parser("show", help="Show one configured model")
    show_parser.add_argument(
        "model", help="Profile id, provider:model, or unique model."
    )
    add_json_output_flag(show_parser)
    show_parser.set_defaults(handler=run_models, needs_app=False)

    compare_parser = model_subparsers.add_parser(
        "compare", help="Compare two configured models"
    )
    compare_parser.add_argument(
        "first", help="First profile id, provider:model or model."
    )
    compare_parser.add_argument(
        "second", help="Second profile id, provider:model or model."
    )
    compare_parser.add_argument(
        "--require",
        default="",
        metavar="CAPS",
        help="Comma-separated capabilities both models must declare; exits 1 if missing.",
    )
    add_json_output_flag(compare_parser)
    compare_parser.set_defaults(handler=run_models, needs_app=False)
