"""Cross-surface parity: the session slice.

One shared scenario runs through the CLI, SDK and HTTP drivers and the
normalized state must match. The negative control proves the comparator
detects a changed snapshot, so the suite cannot pass by comparing nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.parity.drivers import CliDriver, HttpDriver, ParityDriver, SdkDriver
from tests.parity.normalize import (
    classify_error_code,
    content_hash,
    normalize_role,
    normalize_session_ids,
    strip_volatile,
)
from tests.parity.scenarios import (
    SESSION_ID,
    NormalizedMessage,
    NormalizedSnapshot,
    NormalizedTurn,
    RawSessionSnapshot,
    collect_session_snapshot,
    compare_normalized_snapshots,
    mutate_snapshot,
    normalize_session_snapshot,
    unavailable_facts,
)

pytestmark = [pytest.mark.surface_parity, pytest.mark.timeout(240)]

_DRIVERS: dict[str, Callable[[Path], ParityDriver]] = {
    "cli": CliDriver,
    "sdk": SdkDriver,
    "http": HttpDriver,
}


def _collect(
    root: Path,
) -> tuple[dict[str, RawSessionSnapshot], dict[str, NormalizedSnapshot]]:
    raw: dict[str, RawSessionSnapshot] = {}
    for name, factory in _DRIVERS.items():
        raw[name] = collect_session_snapshot(factory(root / name))
    normalized = {
        name: normalize_session_snapshot(snapshot) for name, snapshot in raw.items()
    }
    return raw, normalized


def test_session_state_matches_across_surfaces(tmp_path: Path) -> None:
    raw, normalized = _collect(tmp_path)

    assert compare_normalized_snapshots(normalized) == []

    for name, snapshot in normalized.items():
        assert [turn.ok for turn in snapshot.turns] == [True, True], name
        assert {turn.agent for turn in snapshot.turns} == {"openminion"}, name
        assert {turn.run_state for turn in snapshot.turns} == {"completed"}, name
        assert {turn.session_id for turn in snapshot.turns} == {"s1"}, name
        assert [message.role for message in snapshot.messages] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ], name
        expected_hashes = [
            content_hash("hello"),
            content_hash("openminion: hello"),
        ] * 2
        assert [message.content_hash for message in snapshot.messages] == (
            expected_hashes
        ), name
        assert {message.session_id for message in snapshot.messages} == {"s1"}, name
        assert all(turn.session_id == SESSION_ID for turn in raw[name].turns), name
        assert all(
            message.session_id == SESSION_ID for message in raw[name].messages
        ), name

    # The list/summary steps are exposed only by the CLI today; the gap is
    # reported below instead of being compared as if every surface had it.
    # The empty store is the fresh temp root by construction, with no run
    # before the scenario starts.
    assert raw["cli"].session_count == 1
    cli_summary = raw["cli"].session_summary
    assert cli_summary is not None
    assert cli_summary.session_id == SESSION_ID
    assert cli_summary.status == "active"
    assert cli_summary.agent == "openminion"
    assert cli_summary.message_count == 4
    assert unavailable_facts(normalized) == {
        "http": ("session_count", "session_summary"),
        "sdk": ("session_count", "session_summary"),
    }

    # The negative control also mutates the real collected snapshot, proving
    # the scenario pipeline itself cannot pass by comparing nothing.
    mutated = dict(normalized)
    mutated["http"] = mutate_snapshot(
        normalized["http"], content_hash_override="0" * 64
    )
    differences = compare_normalized_snapshots(mutated)
    assert any(
        difference.driver == "http" and difference.path == "messages[0].content_hash"
        for difference in differences
    )


def test_drivers_receive_the_same_config_content(tmp_path: Path) -> None:
    payloads = {}
    for name, factory in _DRIVERS.items():
        payload = factory(tmp_path / name).config_payload()
        payload["storage"]["path"] = "<per-driver-storage>"
        payloads[name] = payload
    assert payloads["cli"] == payloads["sdk"] == payloads["http"]


def test_comparator_detects_a_mutated_snapshot() -> None:
    reference = NormalizedSnapshot(
        turns=(
            NormalizedTurn(
                ok=True,
                session_id="s1",
                agent="openminion",
                run_state="completed",
                text_hash=content_hash("openminion: hello"),
            ),
        ),
        messages=(
            NormalizedMessage(
                session_id="s1",
                role="user",
                content_hash=content_hash("hello"),
            ),
        ),
        session_count=None,
        session_summary=None,
    )
    mutated = mutate_snapshot(reference, content_hash_override="0" * 64)

    differences = compare_normalized_snapshots({"cli": reference, "http": mutated})

    assert differences
    assert {difference.driver for difference in differences} == {"http"}
    assert any(
        difference.path == "messages[0].content_hash" for difference in differences
    )


def test_session_ids_use_first_seen_order() -> None:
    assert normalize_session_ids(["second", "first", "second"]) == {
        "second": "s1",
        "first": "s2",
    }


def test_roles_and_error_codes_normalize_semantically() -> None:
    assert normalize_role("inbound") == "user"
    assert normalize_role("outbound") == "assistant"
    assert normalize_role("user") == "user"
    assert classify_error_code("session_not_found") == "not_found"
    assert classify_error_code("turn_busy") == "conflict"
    assert classify_error_code("invalid_request") == "invalid"
    with pytest.raises(ValueError):
        normalize_role("system")


def test_content_hash_ignores_volatile_values() -> None:
    volatile = (
        "failed at /tmp/run/db.sqlite on 127.0.0.1:8123 at "
        "2026-12-06T16:50:09Z after 120ms id "
        "0123456789abcdef0123456789abcdef"
    )
    stable = strip_volatile(volatile)
    assert "<path>" in stable
    assert "8123" not in stable
    assert "2026-12-06" not in stable
    assert "120ms" not in stable
    assert "0123456789abcdef0123456789abcdef" not in stable
    assert content_hash(volatile) == content_hash(
        "failed at <path> on 127.0.0.1:<port> at <timestamp> after <duration> id <id>"
    )
    assert content_hash("hello") != content_hash("goodbye")
