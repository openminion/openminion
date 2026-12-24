from __future__ import annotations

import pytest

from openminion.modules.telemetry.usage.formatting import _format_duration_ms


@pytest.mark.parametrize(
    ("duration_ms", "expected"),
    [
        (0, "0.0s"),
        (1500, "1.5s"),
        (59940, "59.9s"),
        (59960, "1m 0.0s"),
        (60000, "1m 0.0s"),
        (90500, "1m 30.5s"),
        (119960, "2m 0.0s"),
        (600000, "10m 0.0s"),
    ],
)
def test_format_duration_ms_carries_rounded_seconds(
    duration_ms: int, expected: str
) -> None:
    assert _format_duration_ms(duration_ms) == expected
