"""Parsing for the single /openminion command group and local command replies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpenMinionCommand:
    name: str
    argument: str = ""


def parse_command(text: str) -> OpenMinionCommand | None:
    parts = str(text or "").strip().split(maxsplit=2)
    if not parts:
        return None
    if parts[0].lower() == "/openminion":
        if len(parts) == 1:
            return OpenMinionCommand("help")
        return OpenMinionCommand(parts[1].lower(), parts[2] if len(parts) > 2 else "")
    return None


def command_help_text() -> str:
    return (
        "OpenMinion commands:\n"
        "/openminion pair <code>\n"
        "/openminion status\n"
        "/openminion new\n"
        "/openminion stop\n"
        "/openminion help"
    )


def command_definitions() -> list[dict[str, object]]:
    return [
        {
            "name": "openminion",
            "description": "OpenMinion session control",
            "options": [
                {"name": "pair", "description": "Pair this Discord account", "type": 1},
                {"name": "status", "description": "Show connection status", "type": 1},
                {"name": "new", "description": "Start a new session", "type": 1},
                {"name": "stop", "description": "Stop the active turn", "type": 1},
                {"name": "help", "description": "Show commands", "type": 1},
            ],
        }
    ]
