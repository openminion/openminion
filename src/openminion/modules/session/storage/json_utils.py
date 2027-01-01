import json
from datetime import date
from typing import Any


def _iso_8601(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def to_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_iso_8601)


def parse_json(raw: str | None, fallback: Any) -> Any:
    if raw in {None, ""}:
        return fallback
    try:
        parsed = json.loads(str(raw))
    except json.JSONDecodeError:
        return fallback
    return parsed


def deep_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=True))
