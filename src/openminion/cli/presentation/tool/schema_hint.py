"""Human schema hint for tool argument-validation failures.

The hint is presentation-only. It never enters a model-facing error and is
returned only for ``tool_arg_validation_failed``; the tool name is sanitized
and truncated so the caller can print one safe line.
"""

from __future__ import annotations

from typing import Final

_TOOL_ARG_VALIDATION_FAILED: Final = "tool_arg_validation_failed"
_MAX_TOOL_NAME_LENGTH: Final = 64


def format_schema_hint(reason_code: object, tool_name: object) -> str | None:
    """Return the schema command for a tool argument-validation failure.

    Returns ``None`` for every other reason code, for a blank name, and for a
    name that contains no printable characters. The name is truncated to
    ``_MAX_TOOL_NAME_LENGTH``; newlines, tabs and control characters are
    removed so the result stays on one line.
    """
    if str(reason_code or "").strip() != _TOOL_ARG_VALIDATION_FAILED:
        return None
    name = "".join(
        character for character in str(tool_name or "") if character.isprintable()
    ).strip()
    if not name:
        return None
    return f"openminion tools schema {name[:_MAX_TOOL_NAME_LENGTH].strip()}"
