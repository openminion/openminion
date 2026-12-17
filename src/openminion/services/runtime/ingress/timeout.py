"""Timeout and profile override helpers for runtime ingress."""

import math
from collections.abc import Mapping
from typing import Any

from openminion.base.config import (
    ConfigError,
    OpenMinionConfig,
    RunProfileOverrides,
    RuntimeConfig,
    resolve_runtime_profile,
    run_profile_overrides_from_mapping,
)

from .types import TurnRequestError

_DEFAULT_CHAT_TURN_TIMEOUT_SECONDS = float(RuntimeConfig.chat_turn_timeout_seconds)


def resolve_timeout_seconds(
    *,
    payload: dict[str, Any],
    default_seconds: int,
    config: OpenMinionConfig | None = None,
    agent_id: str | None = None,
    run_profile_overrides: RunProfileOverrides | None = None,
) -> float:
    override = payload.get("timeout_seconds")
    effective_default = float(default_seconds)
    if override is None and config is not None:
        effective_default = max(
            effective_default,
            _minimum_api_turn_timeout_for_provider(
                config,
                agent_id=agent_id,
                run_profile_overrides=run_profile_overrides,
                default_seconds=effective_default,
            ),
        )
    raw_value = override if override is not None else effective_default
    try:
        timeout = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise TurnRequestError(
            "`timeout_seconds` must be a number greater than zero."
        ) from exc
    if timeout <= 0:
        raise TurnRequestError("`timeout_seconds` must be greater than zero.")
    return timeout


def _explicit_provider_timeout_seconds(
    config: OpenMinionConfig,
    provider_name: str,
) -> int | float | None:
    providers = config.providers
    if provider_name == "openai":
        return providers.openai.timeout_seconds
    if provider_name == "anthropic":
        return providers.anthropic.timeout_seconds
    if provider_name == "openrouter":
        return providers.openrouter.timeout_seconds
    if provider_name == "cerebras":
        return providers.cerebras.timeout_seconds
    if provider_name == "groq":
        return providers.groq.timeout_seconds
    if provider_name == "ollama":
        return providers.ollama.timeout_seconds
    return None


def _minimum_api_turn_timeout_for_provider(
    config: OpenMinionConfig,
    *,
    agent_id: str | None = None,
    run_profile_overrides: RunProfileOverrides | None = None,
    default_seconds: float | None = None,
) -> float:
    profile = resolve_runtime_profile(
        config,
        agent_id=agent_id,
        overrides=run_profile_overrides,
    )
    provider_name = (profile.provider or "").strip().lower()
    if provider_name == "cortensor":
        cortensor = config.providers.cortensor
        completion_timeout = max(
            int(cortensor.timeout_seconds),
            int(cortensor.precommit_timeout_seconds),
        )
        buffer_seconds = max(0, int(cortensor.transport_timeout_buffer_seconds))
        return float(completion_timeout + buffer_seconds + 5)

    # Do not raise an operator's intentionally shorter chat turn budget (< 90s).
    if (
        default_seconds is not None
        and default_seconds < _DEFAULT_CHAT_TURN_TIMEOUT_SECONDS
    ):
        return 0.0

    provider_timeout = _explicit_provider_timeout_seconds(config, provider_name)
    if (
        not isinstance(provider_timeout, bool)
        and isinstance(provider_timeout, (int, float))
        and math.isfinite(provider_timeout)
        and provider_timeout > 0
    ):
        return float(provider_timeout)
    return 0.0


def _parse_run_profile_overrides(payload: Mapping[str, Any]) -> RunProfileOverrides:
    try:
        return run_profile_overrides_from_mapping(payload)
    except ConfigError as exc:
        raise TurnRequestError(str(exc)) from exc
