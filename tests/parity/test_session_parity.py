"""Cross-surface session parity.

The same two-turn session runs through the CLI, SDK and HTTP drivers. Content is
compared exactly; only session ids and surface message roles are mapped to the
shared vocabulary because those are transport fields with a documented meaning.
The CLI message state is the timeline presentation projection (whitespace
collapsed, long text truncated), not the raw persisted body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.parity.drivers import CliDriver, HttpDriver, SdkDriver

SESSION_ID = "parity-session"
PROMPTS = ("hello", "hello again")
_ROLES = {
    "inbound": "user",
    "outbound": "assistant",
    "user": "user",
    "assistant": "assistant",
}
_DRIVERS: dict[str, type[Any]] = {
    "cli": CliDriver,
    "sdk": SdkDriver,
    "http": HttpDriver,
}


def _session_labels(values: list[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for value in values:
        if value and value not in labels:
            labels[value] = f"s{len(labels) + 1}"
    return labels


def _normalized(raw: dict[str, Any]) -> dict[str, Any]:
    turns = raw["turns"]
    messages = raw["messages"]
    labels = _session_labels(
        [str(turn["session_id"]) for turn in turns]
        + [str(message["session_id"]) for message in messages]
    )
    return {
        "turns": [
            {
                "ok": bool(turn["ok"]),
                "session_id": labels[str(turn["session_id"])],
                "agent": str(turn["agent"]),
                "run_state": str(turn["run_state"]),
                "final_text": str(turn["final_text"]),
            }
            for turn in turns
        ],
        "messages": [
            {
                "session_id": labels[str(message["session_id"])],
                "role": _ROLES[str(message["role"])],
                "content": str(message["content"]),
            }
            for message in messages
        ],
    }


def _collect(factory: type[Any], root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    driver = factory(root)
    extras: dict[str, Any] = {}
    with driver:
        turns = [driver.run_turn(prompt, session_id=SESSION_ID) for prompt in PROMPTS]
        messages = driver.messages(SESSION_ID)
        if isinstance(driver, CliDriver):
            extras = {
                "session_ids": driver.session_ids(),
                "summary": driver.session_summary(SESSION_ID),
            }
    return {"turns": turns, "messages": messages}, extras


def _differences(reference: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    differences: list[str] = []
    for section, fields in (
        ("turns", ("ok", "session_id", "agent", "run_state", "final_text")),
        ("messages", ("session_id", "role", "content")),
    ):
        expected_items = reference[section]
        actual_items = candidate[section]
        if len(expected_items) != len(actual_items):
            differences.append(
                f"{section}.length: {len(expected_items)} != {len(actual_items)}"
            )
            continue
        for index, (expected, actual) in enumerate(zip(expected_items, actual_items)):
            for field in fields:
                if expected[field] != actual[field]:
                    differences.append(
                        f"{section}[{index}].{field}: "
                        f"{expected[field]!r} != {actual[field]!r}"
                    )
    return differences


def test_session_state_matches_across_surfaces(tmp_path: Path) -> None:
    raw: dict[str, Any] = {}
    normalized: dict[str, Any] = {}
    extras: dict[str, Any] = {}
    for name, factory in _DRIVERS.items():
        raw[name], extras[name] = _collect(factory, tmp_path / name)
        normalized[name] = _normalized(raw[name])

    reference = normalized["cli"]
    for name in ("sdk", "http"):
        differences = _differences(reference, normalized[name])
        assert not differences, f"{name} differs from cli: {differences}"

    assert reference == {
        "turns": [
            {
                "ok": True,
                "session_id": "s1",
                "agent": "openminion",
                "run_state": "completed",
                "final_text": "openminion: hello",
            },
            {
                "ok": True,
                "session_id": "s1",
                "agent": "openminion",
                "run_state": "completed",
                "final_text": "openminion: hello again",
            },
        ],
        "messages": [
            {"session_id": "s1", "role": "user", "content": "hello"},
            {
                "session_id": "s1",
                "role": "assistant",
                "content": "openminion: hello",
            },
            {"session_id": "s1", "role": "user", "content": "hello again"},
            {
                "session_id": "s1",
                "role": "assistant",
                "content": "openminion: hello again",
            },
        ],
    }
    for name, state in raw.items():
        assert [turn["session_id"] for turn in state["turns"]] == [
            SESSION_ID,
            SESSION_ID,
        ], name
        assert {message["session_id"] for message in state["messages"]} == {
            SESSION_ID
        }, name

    # List and summary are CLI-only surfaces today; issue #1016 records the gap
    # and no other driver is asked to invent them.
    assert extras["cli"]["session_ids"] == [SESSION_ID]
    assert extras["cli"]["summary"] == {
        "status": "active",
        "agent": "openminion",
        "message_count": 4,
    }


def test_drivers_receive_the_same_config_content(tmp_path: Path) -> None:
    payloads: dict[str, Any] = {}
    for name, factory in _DRIVERS.items():
        payload = factory(tmp_path / name).config_payload()
        payload["storage"]["path"] = "<per-driver-storage>"
        payloads[name] = payload
    assert payloads["cli"] == payloads["sdk"] == payloads["http"]


def test_content_corruption_is_detected() -> None:
    original = "Report: /safe/report.txt in 1 seconds at 2026-12-06\n    indented line"
    base = _normalized(
        {
            "turns": [
                {
                    "ok": True,
                    "session_id": SESSION_ID,
                    "agent": "openminion",
                    "run_state": "completed",
                    "final_text": "openminion: hello",
                }
            ],
            "messages": [
                {"session_id": SESSION_ID, "role": "user", "content": original}
            ],
        }
    )
    assert base["messages"][0]["content"] == original

    corruptions = (
        original.replace("/safe/report.txt", "/wrong/report.txt"),
        original.replace("1 seconds", "999 seconds"),
        original.replace("2026-12-06", "2027-12-06"),
        original.replace("\n    indented line", "\nindented line"),
    )
    for corrupted in corruptions:
        changed = _normalized(
            {
                "turns": [
                    {
                        "ok": True,
                        "session_id": SESSION_ID,
                        "agent": "openminion",
                        "run_state": "completed",
                        "final_text": "openminion: hello",
                    }
                ],
                "messages": [
                    {"session_id": SESSION_ID, "role": "user", "content": corrupted}
                ],
            }
        )
        differences = _differences(base, changed)
        assert differences, corrupted
        assert any("messages[0].content" in item for item in differences), corrupted


def test_session_labels_use_first_seen_order() -> None:
    assert _session_labels(["second", "first", "second"]) == {
        "second": "s1",
        "first": "s2",
    }
