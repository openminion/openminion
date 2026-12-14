"""Explicit channel delivery outcome contract shared by adapters and workers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeliveryOutcome:
    """Known success, known rejection, retryable failure or ambiguous completion."""

    ok: bool
    unknown: bool = False
    retryable: bool = False
    error_code: str = ""
    completed_chunks: int = 0
