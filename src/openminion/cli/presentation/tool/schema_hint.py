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

    The tool identifier is preserved exactly and shell-quoted; non-printable
    characters are removed so the hint stays on one line. A blank name yields
    no hint.
    """
    if str(reason_code or "").strip() != _TOOL_ARG_VALIDATION_FAILED:
        return None
    name = "".join(
        character for character in str(tool_name or "") if character.isprintable()
    ).strip()
    if not name:
        return None
    return f"openminion tools schema {shlex.quote(name)}"
