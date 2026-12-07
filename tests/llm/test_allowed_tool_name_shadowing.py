from __future__ import annotations

import pytest

from openminion.modules.llm.providers.tool_calling import (
    _resolve_allowed_tool_name,
    extract_fallback_tool_calls_from_text,
)


@pytest.mark.parametrize("name", ["git_log", "memory_search", "plan_set"])
def test_exactly_allowed_application_tool_is_not_shadowed_by_builtin(name: str) -> None:
    assert _resolve_allowed_tool_name(name, allowed_tool_names={name}) == name


def test_sanitized_builtin_name_still_resolves_when_only_builtin_is_allowed() -> None:
    assert _resolve_allowed_tool_name("git_log", allowed_tool_names={"git.log"}) == "git.log"


def test_application_tool_wins_over_builtin_alias_in_fallback_payload() -> None:
    payload = '{"tool_calls":[{"name":"git_log","arguments":{"from_ref":"v1","to_ref":"v2"}}]}'

    calls = extract_fallback_tool_calls_from_text(
        payload,
        provider_name="openai",
        model_name="application-tool-guard",
        allowed_tool_names={"git_log"},
    )

    assert len(calls) == 1
    assert calls[0].name == "git_log"
    assert calls[0].arguments == {"from_ref": "v1", "to_ref": "v2"}
