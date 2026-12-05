"""Memory-scope values derived from application session ids.

A memory scope is ``<kind>:<value>`` and the value may only contain
``A-Za-z0-9._:-``. Applications, however, name sessions freely: ``owner/repo``
and ``app:owner/repo`` are natural choices, and a scope value rejects ``/``,
whitespace, ``@`` and non-ASCII text. Building ``session:<session_id>`` by hand
therefore loses memory for those sessions: the scope fails to parse and the
turn continues without a memory capsule.

This module owns the one mapping from a session id to a scope value, so every
reader and writer derives the same scope for the same session. An id the
grammar already accepts is returned unchanged, so scopes stored by earlier
versions keep their exact value and need no migration.
"""

from __future__ import annotations

import hashlib
import re

SCOPE_VALUE_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:-_"
)
_SCOPE_VALUE_PATTERN = re.compile(r"[A-Za-z0-9._:-]+")
# Characters kept in the readable prefix of a mapped value. A dot separates that
# prefix from the digest, so it is replaced inside the prefix itself.
_SLUG_CHARS = SCOPE_VALUE_CHARS - frozenset(".")


def is_scope_value(text: str) -> bool:
    """Return True when ``text`` can be used as a scope value unchanged."""

    return bool(text) and _SCOPE_VALUE_PATTERN.fullmatch(text) is not None


def scope_value(value: str) -> str:
    """Return ``value`` in the character set a memory scope accepts.

    A value the grammar accepts is returned as-is. Any other value keeps a
    readable prefix and gains a digest of the original value, e.g.
    ``owner/repo`` -> ``owner_repo.65e817eec8cd71ed``. The digest keeps the
    mapping deterministic and unique between different values, and prevents a
    mapped value from colliding with a plain value that happens to look like
    its prefix.

    The function is idempotent: its own output already fits the grammar.
    """

    text = str(value or "")
    if is_scope_value(text):
        return text
    if not text:
        # An empty session id cannot form a scope; keep the previous failure.
        return text
    slug = "".join(char if char in _SLUG_CHARS else "_" for char in text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{slug}.{digest}"


def session_scope(session_id: str) -> str:
    """Return the canonical ``session:<session_id>`` memory scope.

    Use this instead of formatting the scope by hand: a raw session id may
    contain characters the scope grammar rejects, and every reader and writer
    must derive the same scope for the same session.
    """

    return f"session:{scope_value(session_id)}"


__all__ = [
    "SCOPE_VALUE_CHARS",
    "is_scope_value",
    "scope_value",
    "session_scope",
]
