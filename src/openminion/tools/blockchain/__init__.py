from __future__ import annotations

from typing import Any

__all__ = ["REGISTRAR"]


def __getattr__(name: str) -> Any:
    if name == "REGISTRAR":
        from .registrar import REGISTRAR

        globals()["REGISTRAR"] = REGISTRAR
        return REGISTRAR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *__all__])
