"""Normalization for the cross-surface parity harness.

Session ids become ``s1``/``s2`` by first-seen order, roles become
``user``/``assistant``, volatile values are stripped before content hashing,
and transport error codes are compared by semantic family instead of number.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

_ROLE_MAP = {
    "inbound": "user",
    "outbound": "assistant",
    "user": "user",
    "assistant": "assistant",
}

_ERROR_FAMILIES = {
    "not_found": {
        "not_found",
        "session_not_found",
        "run_not_found",
        "tool_not_found",
        "unknown_path",
    },
    "conflict": {
        "conflict",
        "busy",
        "turn_busy",
        "already_exists",
        "idempotency_conflict",
        "turn_conflict",
    },
    "invalid": {
        "invalid",
        "invalid_request",
        "invalid_argument",
        "validation_error",
        "bad_request",
    },
}

_RUNNING_STATES = {"running", "pending", "queued"}

_VOLATILE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?"
        ),
        "<timestamp>",
    ),
    (
        re.compile(
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I
        ),
        "<id>",
    ),
    (re.compile(r"\b[0-9a-f]{32}\b", re.I), "<id>"),
    (re.compile(r"(?<![\w])(?:[A-Za-z]:\\|/)[\w.@+-]+(?:[\\/][\w.@+-]+)*"), "<path>"),
    (re.compile(r":\d{2,5}\b"), ":<port>"),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|sec|secs|seconds|minutes)\b", re.I),
        "<duration>",
    ),
)


def strip_volatile(text: str) -> str:
    """Return the text with timestamps, ids, paths, ports and durations removed."""
    cleaned = str(text)
    for pattern, replacement in _VOLATILE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned.strip()


def content_hash(text: str) -> str:
    """Return the hash of the volatile-free content, never the raw text."""
    return hashlib.sha256(strip_volatile(text).encode("utf-8")).hexdigest()


def normalize_role(raw: object) -> str:
    """Map a surface role to ``user`` or ``assistant``; unknown roles fail."""
    role = str(raw or "").strip().lower()
    normalized = _ROLE_MAP.get(role)
    if normalized is None:
        raise ValueError(f"unexpected message role {raw!r}")
    return normalized


def normalize_run_state(raw: object) -> str:
    """Map running states to ``running`` and keep completed states exact."""
    state = str(raw or "").strip().lower()
    return "running" if state in _RUNNING_STATES else state


def normalize_session_ids(values: Iterable[object]) -> dict[str, str]:
    """Map the first-seen session ids to ``s1``, ``s2`` and so on."""
    mapping: dict[str, str] = {}
    for raw in values:
        value = str(raw or "").strip()
        if value and value not in mapping:
            mapping[value] = f"s{len(mapping) + 1}"
    return mapping


def classify_error_code(raw: object) -> str:
    """Return the semantic error family (``not_found``, ``conflict``, ``invalid``)."""
    code = str(raw or "").strip().lower()
    for family, codes in _ERROR_FAMILIES.items():
        if code in codes:
            return family
    raise ValueError(f"unknown error code {raw!r}")
