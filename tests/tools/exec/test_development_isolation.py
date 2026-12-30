import pytest

from tests.task import development


def test_missing_sandbox_never_starts_development(tmp_path, monkeypatch):
    monkeypatch.setattr(development, "_SANDBOX", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        development.run_isolated_development(tmp_path, "open('started', 'w').close()")
    assert not (tmp_path / "started").exists()
