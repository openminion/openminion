from __future__ import annotations

from openminion.cli.presentation.tool.schema_hint import format_schema_hint


def test_validation_failure_formats_the_schema_command() -> None:
    assert (
        format_schema_hint("tool_arg_validation_failed", "file.read")
        == "openminion tools schema file.read"
    )


def test_other_reason_codes_return_no_hint() -> None:
    for reason_code in ("policy_denied", "timeout", "auth_failed", "", None):
        assert format_schema_hint(reason_code, "file.read") is None


def test_blank_name_returns_no_hint() -> None:
    assert format_schema_hint("tool_arg_validation_failed", "") is None
    assert format_schema_hint("tool_arg_validation_failed", None) is None


def test_name_is_single_line_sanitized_and_bounded() -> None:
    hint = format_schema_hint(
        "tool_arg_validation_failed",
        "file.read\n\t\x00" + "x" * 80,
    )

    assert hint is not None
    assert "\n" not in hint
    assert "\t" not in hint
    assert hint.startswith("openminion tools schema file.readx")
    assert len(hint.removeprefix("openminion tools schema ")) == 64
