from typing import Annotated

import pytest
from pydantic import BaseModel, ConfigDict, Field

from openminion import tool
from openminion.modules.tool.runtime.argument_repair import (
    missing_simple_required_fields,
    synthesize_simple_tool_arguments,
    validate_model_tool_args,
)


def test_web_search_missing_required_fields_accepts_q_alias() -> None:
    missing = missing_simple_required_fields(
        tool_name="web.search",
        arguments={"q": "latest Iran news 2025"},
    )
    assert missing == ()


def test_web_search_synthesizes_query_from_q_alias_and_count_alias() -> None:
    repaired = synthesize_simple_tool_arguments(
        tool_name="web.search",
        user_input="ignored because q already exists",
        existing_args={"q": "latest Iran news 2025", "count": 10},
    )
    assert repaired == {
        "q": "latest Iran news 2025",
        "count": 10,
        "query": "latest Iran news 2025",
        "max_results": 10,
    }


def test_weather_location_is_optional_for_current_location_lookup() -> None:
    assert missing_simple_required_fields(tool_name="weather", arguments={}) == ()
    assert (
        synthesize_simple_tool_arguments(
            tool_name="weather",
            user_input="what is the weather here?",
        )
        == {}
    )


def test_weather_synthesis_preserves_explicit_location() -> None:
    assert synthesize_simple_tool_arguments(
        tool_name="weather",
        user_input="what is the weather in San Francisco?",
    ) == {"location": "San Francisco"}


class _FilterSpec(BaseModel):
    env: str


def test_validate_model_tool_args_decodes_optional_container_json_strings() -> None:
    @tool(min_scope="READ_ONLY", idempotent=True)
    def inspect_targets(
        paths: list[str],
        ignore_patterns: list[str] | None = None,
        labels: dict[str, str] | None = None,
        filter_spec: _FilterSpec | None = None,
    ) -> str:
        return f"{paths}:{ignore_patterns}:{labels}:{filter_spec}"

    args_model = inspect_targets.tool_decl.args_model
    validated = validate_model_tool_args(
        {
            "paths": '["src/app.py"]',
            "ignore_patterns": '["*.pyc", "__pycache__"]',
            "labels": '{"tier": "ci"}',
            "filter_spec": '{"env": "staging"}',
        },
        args_model,
        "inspect_targets",
    )

    assert validated == {
        "paths": ["src/app.py"],
        "ignore_patterns": ["*.pyc", "__pycache__"],
        "labels": {"tier": "ci"},
        "filter_spec": {"env": "staging"},
    }


def test_validate_model_tool_args_decodes_aliased_container_and_handles_invalid_json() -> (
    None
):
    class _AliasedArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", populate_by_name=True)

        ignore_patterns: Annotated[list[str] | None, Field(alias="ignorePatterns")] = (
            None
        )

    validated = validate_model_tool_args(
        {"ignorePatterns": '["*.tmp"]'},
        _AliasedArgs,
        "aliased_tool",
    )
    assert validated == {"ignore_patterns": ["*.tmp"]}

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        validate_model_tool_args(
            {"ignorePatterns": "[invalid json"},
            _AliasedArgs,
            "aliased_tool",
        )


def test_execute_tool_spec_call_coerces_optional_container_args(
    tmp_path, monkeypatch
) -> None:
    from openminion.modules.tool.base import ToolExecutionContext
    from openminion.modules.tool.framework import derive_tool_specs
    from openminion.modules.tool.runtime.registry_toolspec import execute_tool_spec_call

    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / ".openminion"))

    @tool(min_scope="READ_ONLY", idempotent=True)
    def triage_check(
        paths: list[str],
        ignore_patterns: list[str] | None = None,
        labels: dict[str, str] | None = None,
    ) -> dict[str, object]:
        return {
            "ok": True,
            "data": {
                "paths": paths,
                "ignore_patterns": ignore_patterns,
                "labels": labels,
            },
        }

    spec = derive_tool_specs(triage_check.tool_family_spec())[0]
    result = execute_tool_spec_call(
        tool=spec,
        arguments={
            "paths": '["README.md"]',
            "ignore_patterns": '["*.pyc"]',
            "labels": '{"env": "ci"}',
        },
        context=ToolExecutionContext(
            session_id="s1",
            channel="console",
            target="tests",
            metadata={"workspace_root": str(tmp_path)},
        ),
    )
    assert result.ok is True
    assert result.data == {
        "paths": ["README.md"],
        "ignore_patterns": ["*.pyc"],
        "labels": {"env": "ci"},
    }


def test_str_or_container_union_preserves_json_shaped_string_literal(
    tmp_path, monkeypatch
) -> None:
    from openminion.modules.tool.base import ToolExecutionContext
    from openminion.modules.tool.framework import derive_tool_specs
    from openminion.modules.tool.runtime.registry_toolspec import execute_tool_spec_call

    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    monkeypatch.setenv("OPENMINION_DATA_ROOT", str(tmp_path / ".openminion"))

    @tool(min_scope="READ_ONLY", idempotent=True)
    def accept_text_or_list(
        value: str | list[str],
        optional_value: str | dict[str, str] | None = None,
    ) -> dict[str, object]:
        return {
            "ok": True,
            "data": {
                "value": value,
                "value_type": type(value).__name__,
                "optional_value": optional_value,
                "optional_type": type(optional_value).__name__,
            },
        }

    args_model = accept_text_or_list.tool_decl.args_model
    assert validate_model_tool_args(
        {"value": '["literal"]', "optional_value": '{"k": "v"}'},
        args_model,
        "accept_text_or_list",
    ) == {"value": '["literal"]', "optional_value": '{"k": "v"}'}

    spec = derive_tool_specs(accept_text_or_list.tool_family_spec())[0]
    ctx = ToolExecutionContext(
        session_id="s-union",
        channel="console",
        target="tests",
        metadata={"workspace_root": str(tmp_path)},
    )

    literal_res = execute_tool_spec_call(
        tool=spec,
        arguments={"value": '["literal"]', "optional_value": '{"k": "v"}'},
        context=ctx,
    )
    assert literal_res.ok is True
    assert literal_res.data == {
        "value": '["literal"]',
        "value_type": "str",
        "optional_value": '{"k": "v"}',
        "optional_type": "str",
    }

    plain_res = execute_tool_spec_call(
        tool=spec,
        arguments={"value": "ordinary text"},
        context=ctx,
    )
    assert plain_res.ok is True
    assert plain_res.data == {
        "value": "ordinary text",
        "value_type": "str",
        "optional_value": None,
        "optional_type": "NoneType",
    }

    list_res = execute_tool_spec_call(
        tool=spec,
        arguments={"value": ["actual", "list"]},
        context=ctx,
    )
    assert list_res.ok is True
    assert list_res.data == {
        "value": ["actual", "list"],
        "value_type": "list",
        "optional_value": None,
        "optional_type": "NoneType",
    }
