"""Small JSON memory-bundle helpers for public callers."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from openminion.modules.memory.errors import InvalidArgumentError

from .codec import MEMORY_BUNDLE_VERSION


@dataclass
class MemoryBundle:
    """Portable memory items and caller metadata."""

    version: str = MEMORY_BUNDLE_VERSION
    items: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            asdict(self),
            ensure_ascii=True,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> "MemoryBundle":
        if not isinstance(text, str):
            raise InvalidArgumentError("MemoryBundle JSON input must be a string")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidArgumentError(f"Invalid MemoryBundle JSON: {exc.msg}") from exc
        if not isinstance(payload, dict):
            raise InvalidArgumentError(
                f"MemoryBundle JSON root must be an object, got {type(payload).__name__}"
            )
        raw_version = payload.get("version")
        if raw_version is None or raw_version == "":
            version = MEMORY_BUNDLE_VERSION
        elif isinstance(raw_version, str):
            version = raw_version
        else:
            raise InvalidArgumentError(
                f"MemoryBundle 'version' must be a string, got {type(raw_version).__name__}"
            )
        raw_items = payload.get("items")
        if raw_items is None:
            items: list[dict[str, Any]] = []
        elif isinstance(raw_items, list) and all(
            isinstance(item, dict) for item in raw_items
        ):
            items = list(raw_items)
        else:
            raise InvalidArgumentError(
                "MemoryBundle 'items' must be a list of JSON objects"
            )
        raw_metadata = payload.get("metadata")
        if raw_metadata is None:
            metadata: dict[str, Any] = {}
        elif isinstance(raw_metadata, dict):
            metadata = dict(raw_metadata)
        else:
            raise InvalidArgumentError(
                f"MemoryBundle 'metadata' must be a JSON object, got {type(raw_metadata).__name__}"
            )
        return cls(version=version, items=items, metadata=metadata)


def save_bundle(bundle: MemoryBundle, path: str | Path) -> None:
    Path(path).write_text(bundle.to_json(), encoding="utf-8")


def load_bundle(path: str | Path) -> MemoryBundle:
    return MemoryBundle.from_json(Path(path).read_text(encoding="utf-8"))


def export_bundle(
    items: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    metadata: dict[str, Any] | None = None,
) -> MemoryBundle:
    if not isinstance(items, (list, tuple)) or not all(
        isinstance(record, dict) for record in items
    ):
        raise InvalidArgumentError(
            "export_bundle 'items' must be a list or tuple of dict records"
        )
    if metadata is not None and not isinstance(metadata, dict):
        raise InvalidArgumentError(
            f"export_bundle 'metadata' must be a dict or None, got {type(metadata).__name__}"
        )
    return MemoryBundle(items=list(items), metadata=dict(metadata or {}))


def import_bundle(
    bundle: MemoryBundle,
    *,
    trust_mode: str = "direct",
) -> dict[str, Any]:
    normalised = trust_mode.lower().strip()
    if normalised not in {"direct", "candidate"}:
        raise InvalidArgumentError(
            f"trust_mode must be 'direct' or 'candidate', got {trust_mode!r}"
        )
    return {
        "trust_mode": normalised,
        "bundle_version": bundle.version,
        "item_count": len(bundle.items),
        "metadata": dict(bundle.metadata),
    }


__all__ = [
    "MemoryBundle",
    "export_bundle",
    "import_bundle",
    "load_bundle",
    "save_bundle",
]
