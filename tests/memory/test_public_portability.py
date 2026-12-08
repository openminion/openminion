from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from openminion.modules.memory.errors import InvalidArgumentError
from openminion.modules.memory.portability import (
    MEMORY_BUNDLE_VERSION,
    MemoryBundle,
    export_bundle,
    import_bundle,
    load_bundle,
    save_bundle,
)


def _sample_items() -> list[dict]:
    return [
        {"id": "m1", "kind": "fact", "text": "user prefers concise replies"},
        {"id": "m2", "kind": "fact", "text": "user is on Python 3.11"},
    ]


def test_export_bundle_round_trip_through_json() -> None:
    bundle = export_bundle(_sample_items(), metadata={"source": "test"})
    text = bundle.to_json()
    restored = MemoryBundle.from_json(text)
    assert restored.items == bundle.items
    assert restored.metadata == bundle.metadata


def test_save_and_load_bundle_round_trip(tmp_path: Path) -> None:
    bundle = export_bundle(_sample_items())
    path = tmp_path / "bundle.json"
    save_bundle(bundle, path)
    loaded = load_bundle(path)
    assert loaded.items == bundle.items


def test_import_bundle_returns_planning_summary() -> None:
    bundle = export_bundle(_sample_items(), metadata={"agent": "primary"})
    summary = import_bundle(bundle, trust_mode="direct")
    assert summary == {
        "trust_mode": "direct",
        "bundle_version": bundle.version,
        "item_count": 2,
        "metadata": {"agent": "primary"},
    }


def test_import_bundle_candidate_mode_supported() -> None:
    bundle = export_bundle(_sample_items())
    summary = import_bundle(bundle, trust_mode="candidate")
    assert summary["trust_mode"] == "candidate"


def test_import_bundle_rejects_unknown_trust_mode() -> None:
    bundle = export_bundle(_sample_items())
    with pytest.raises(InvalidArgumentError, match="trust_mode"):
        import_bundle(bundle, trust_mode="unsafe")


def test_memory_bundle_default_version_is_internal_codec_version() -> None:
    from openminion.modules.memory.portability import MEMORY_BUNDLE_VERSION

    bundle = MemoryBundle()
    assert bundle.version == MEMORY_BUNDLE_VERSION


def test_memory_bundle_from_json_tolerates_missing_optional_fields() -> None:
    bundle = MemoryBundle.from_json('{"items": [{"id": "x"}]}')
    assert bundle.items == [{"id": "x"}]
    assert bundle.metadata == {}


@pytest.mark.parametrize(
    ("raw_json", "expected_version", "expected_items", "expected_metadata"),
    [
        ("{}", MEMORY_BUNDLE_VERSION, [], {}),
        (
            '{"version": null, "items": null, "metadata": null}',
            MEMORY_BUNDLE_VERSION,
            [],
            {},
        ),
        (
            '{"version": "", "items": [{"id": "x"}], "metadata": {}}',
            MEMORY_BUNDLE_VERSION,
            [{"id": "x"}],
            {},
        ),
        (
            '{"version": "memory_bundle.v2", "items": []}',
            "memory_bundle.v2",
            [],
            {},
        ),
    ],
)
def test_memory_bundle_from_json_supports_null_missing_and_empty_version_neighbors(
    raw_json: str,
    expected_version: str,
    expected_items: list[dict[str, Any]],
    expected_metadata: dict[str, Any],
) -> None:
    bundle = MemoryBundle.from_json(raw_json)
    assert bundle.version == expected_version
    assert bundle.items == expected_items
    assert bundle.metadata == expected_metadata


@pytest.mark.parametrize(
    ("raw_json", "match"),
    [
        ("{not-json", "Invalid MemoryBundle JSON"),
        ("[]", "root must be an object"),
        ('"scalar"', "root must be an object"),
        ('{"items": "abc"}', "'items' must be a list of JSON objects"),
        ('{"items": {"id": "m1"}}', "'items' must be a list of JSON objects"),
        ('{"items": [1, "bad"]}', "'items' must be a list of JSON objects"),
        ('{"items": [], "metadata": [["k", "v"]]}', "'metadata' must be a JSON object"),
        ('{"items": [], "version": 123}', "'version' must be a string"),
    ],
)
def test_memory_bundle_from_json_rejects_malformed_payloads(
    raw_json: str, match: str
) -> None:
    with pytest.raises(InvalidArgumentError, match=match):
        MemoryBundle.from_json(raw_json)


def test_memory_bundle_from_json_rejects_non_string_input() -> None:
    invalid_input: Any = 123
    with pytest.raises(InvalidArgumentError, match="must be a string"):
        MemoryBundle.from_json(invalid_input)


@pytest.mark.parametrize(
    ("raw_json", "match"),
    [
        ("{not-json", "Invalid MemoryBundle JSON"),
        ('{"items": "abc"}', "'items' must be a list of JSON objects"),
    ],
)
def test_load_bundle_rejects_malformed_file_without_modifying_disk(
    tmp_path: Path, raw_json: str, match: str
) -> None:
    path = tmp_path / "malformed.json"
    path.write_text(raw_json, encoding="utf-8")
    before_bytes = path.read_bytes()

    with pytest.raises(InvalidArgumentError, match=match):
        load_bundle(path)

    assert path.read_bytes() == before_bytes
    assert [entry.name for entry in tmp_path.iterdir()] == ["malformed.json"]


def test_export_bundle_copies_outer_list_and_preserves_record_identity() -> None:
    record = {"id": "m1", "kind": "fact", "text": "initial"}
    caller_items = [record]

    bundle = export_bundle(caller_items)

    assert bundle.items is not caller_items
    assert bundle.items[0] is record
    caller_items.append({"id": "m2", "kind": "fact", "text": "appended"})
    assert len(bundle.items) == 1
    record["text"] = "updated"
    assert bundle.items[0]["text"] == "updated"


def test_export_bundle_accepts_tuple_and_preserves_record_identity() -> None:
    record = {"id": "m1", "kind": "fact", "text": "tuple item"}

    bundle = export_bundle((record,))

    assert bundle.items == [record]
    assert bundle.items[0] is record


def test_export_bundle_rejects_invalid_items_and_metadata() -> None:
    invalid_string_items: Any = "abc"
    with pytest.raises(InvalidArgumentError, match="list or tuple of dict records"):
        export_bundle(invalid_string_items)

    invalid_dict_items: Any = {"id": "m1"}
    with pytest.raises(InvalidArgumentError, match="list or tuple of dict records"):
        export_bundle(invalid_dict_items)

    invalid_element_items: Any = ["not-a-dict"]
    with pytest.raises(InvalidArgumentError, match="list or tuple of dict records"):
        export_bundle(invalid_element_items)

    invalid_generator_items: Any = (record for record in _sample_items())
    with pytest.raises(InvalidArgumentError, match="list or tuple of dict records"):
        export_bundle(invalid_generator_items)

    invalid_metadata: Any = ["not-a-dict"]
    with pytest.raises(InvalidArgumentError, match="'metadata' must be a dict or None"):
        export_bundle(_sample_items(), metadata=invalid_metadata)
