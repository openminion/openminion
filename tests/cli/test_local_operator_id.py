from __future__ import annotations

import os

import pytest

from openminion.cli.identity import operator


@pytest.mark.parametrize(
    "error",
    [
        KeyError("getpwuid(): uid not found: 1000"),
        OSError("No username set in the environment"),
    ],
)
def test_local_operator_id_without_a_passwd_entry(monkeypatch, error) -> None:
    def no_entry() -> str:
        raise error

    monkeypatch.setattr(operator.getpass, "getuser", no_entry)
    monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)

    assert operator.local_operator_id() == "local:uid-1000"


def test_local_operator_id_keeps_the_account_name(monkeypatch) -> None:
    monkeypatch.setattr(operator.getpass, "getuser", lambda: "ci")

    assert operator.local_operator_id() == "local:ci"


def test_local_operator_id_without_getuid_keeps_the_lookup_error(monkeypatch) -> None:
    error = OSError("No username set in the environment")

    def no_name() -> str:
        raise error

    monkeypatch.setattr(operator.getpass, "getuser", no_name)
    monkeypatch.delattr(os, "getuid", raising=False)

    with pytest.raises(OSError) as raised:
        operator.local_operator_id()
    assert raised.value is error
