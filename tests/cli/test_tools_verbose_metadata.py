from __future__ import annotations

from openminion.cli.commands.tools import _print_tools_verbose


def test_tools_verbose_prints_risk_metadata(capsys) -> None:
    _print_tools_verbose(
        [
            {
                "name": "tool.x",
                "description": "Example",
                "source": "core",
                "enabled": True,
                "risk": "high",
                "dangerous": True,
                "idempotent": False,
                "sandbox_kind": "process",
            }
        ]
    )

    output = capsys.readouterr().out
    assert "risk=high" in output
    assert "idempotent=False" in output
    assert "dangerous=True" in output
    assert "sandbox_kind=process" in output
