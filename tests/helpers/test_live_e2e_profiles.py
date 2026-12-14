from pathlib import Path

import pytest

from tests.helpers.live_e2e_profiles import resolve_live_framework_root


@pytest.fixture
def isolated_framework_ancestors(monkeypatch, tmp_path: Path) -> None:
    outside_markers = {parent / "test-configs" for parent in tmp_path.resolve().parents}
    original_is_dir = Path.is_dir

    def isolated_is_dir(path: Path) -> bool:
        if path in outside_markers:
            return False
        return original_is_dir(path)

    monkeypatch.setattr(Path, "is_dir", isolated_is_dir)


@pytest.mark.usefixtures("isolated_framework_ancestors")
def test_live_framework_root_defaults_to_package_parent(
    monkeypatch, tmp_path: Path
) -> None:
    package_root = tmp_path / "openminion"
    monkeypatch.delenv("OPENMINION_LIVE_E2E_FRAMEWORK_ROOT", raising=False)

    assert resolve_live_framework_root(package_root) == tmp_path


def test_live_framework_root_honors_explicit_workspace(
    monkeypatch, tmp_path: Path
) -> None:
    package_root = tmp_path / "worktrees" / "openminion"
    workspace_root = tmp_path / "workspace"
    monkeypatch.setenv("OPENMINION_LIVE_E2E_FRAMEWORK_ROOT", str(workspace_root))

    assert resolve_live_framework_root(package_root) == workspace_root


@pytest.mark.usefixtures("isolated_framework_ancestors")
def test_live_framework_root_finds_workspace_around_nested_worktree(
    monkeypatch, tmp_path: Path
) -> None:
    workspace_root = tmp_path / "workspace"
    package_root = workspace_root / "workspace-tmp" / "run" / "openminion"
    package_root.mkdir(parents=True)
    (workspace_root / "test-configs").mkdir()
    (workspace_root / "workspace-tmp" / "test-configs").mkdir()
    monkeypatch.delenv("OPENMINION_LIVE_E2E_FRAMEWORK_ROOT", raising=False)

    assert resolve_live_framework_root(package_root) == workspace_root
