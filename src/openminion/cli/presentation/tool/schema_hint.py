"""Human-only schema hint for tool argument-validation failures.

The hint never enters a model-facing error and is returned only for
``tool_arg_validation_failed``.
"""

from __future__ import annotations

import shlex
from typing import Final

_TOOL_ARG_VALIDATION_FAILED: Final = "tool_arg_validation_failed"


def format_schema_hint(reason_code: object, tool_name: object) -> str | None:
    """Return the schema command for an argument-validation failure, or None.

    The identifier is preserved exactly and shell-quoted. A blank name, a name
    with surrounding whitespace, or a name with non-printable characters yields
    no hint, because the one-line command would name a different tool.
    """
    if str(reason_code or "").strip() != _TOOL_ARG_VALIDATION_FAILED:
        return None
    name = str(tool_name or "")
    if not name or name != name.strip():
        return None
    if any(not character.isprintable() for character in name):
        return None
    return f"openminion tools schema {shlex.quote(name)}"
