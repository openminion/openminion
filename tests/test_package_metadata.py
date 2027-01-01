from __future__ import annotations

import subprocess
import tomllib
import re
import sys
import tarfile
from pathlib import Path
import zipfile

import pytest

from openminion import __version__ as package_version
from openminion.base.version import OPENMINION_VERSION
from openminion.modules.llm.reasoning import ThinkingCtl
from openminion.modules.llm.reasoning import __version__ as reasoning_version

VERSION_LITERAL_ALLOWLIST = {
    Path("API_COMPATIBILITY.md"),
    Path("docs/memory-namespace-queries.md"),
    Path("pyproject.toml"),
    Path("src/openminion/base/version.py"),
    Path("uv.lock"),
}

VERSION_LITERAL_OWNERS = {
    OPENMINION_VERSION: "OPENMINION_VERSION",
}

# Published feeds and immutable records describe releases, not live version owners.
RUNTIME_METADATA_PATH = re.compile(
    r"releases/runtime/v1/(?:pypi|binary)/"
    r"(?:channels/stable\.json|releases/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.json)"
)

_GRAPHFAKOS_MIN_VERSION = ".".join(("0", "0", "8"))
_PRAGMAGRAPH_MIN_VERSION = ".".join(("0", "0", "8"))

SHARED_VERSION_OWNER_FILES = (
    Path("src/openminion/modules/controlplane/channels/telegram/__init__.py"),
    Path("src/openminion/services/cron/__init__.py"),
    Path("src/openminion/modules/session/__init__.py"),
    Path("src/openminion/modules/memory/__init__.py"),
    Path("src/openminion/services/runtime/__init__.py"),
    Path("src/openminion/modules/task/__init__.py"),
    Path("src/openminion/modules/tool/__init__.py"),
    Path("src/openminion/modules/identity/__init__.py"),
    Path("src/openminion/tools/gws/__init__.py"),
    Path("src/openminion/cli/commands/debug/providers/core.py"),
    Path("src/openminion/modules/identity/controlplane/main.py"),
    Path("src/openminion/modules/storage/templates/alembic/env.py"),
    Path("src/openminion/tools/mcp/constants.py"),
    Path("src/openminion/tools/weather/providers/openmeteo/constants.py"),
)


def test_package_release_artifacts_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "LICENSE").is_file()
    assert (root / "RELEASING.md").is_file()
    assert (root / "pyproject.toml").is_file()


def test_package_readme_mentions_release_runbook() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "RELEASING.md" in readme
    assert "Apache-2.0" in readme


def test_package_policy_and_validation_docs_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "API_COMPATIBILITY.md").is_file()
    assert (root / "docs" / "README.md").is_file()
    assert (root / "docs" / "certification-readiness-matrix.md").is_file()
    assert (root / "docs" / "runtime-surfaces.md").is_file()
    assert (root / "docs" / "source-tree-owner-map.md").is_file()
    assert (root / "docs" / "standalone-claim-alignment.md").is_file()
    assert (root / "docs" / "testing-and-validation.md").is_file()
    assert (root / "examples").is_dir()


def test_package_readme_mentions_package_docs_and_validation() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "docs/README.md" in readme
    assert "docs/runtime-surfaces.md" in readme
    assert "API_COMPATIBILITY.md" in readme
    assert "RELEASING.md" in readme
    assert "docs/source-tree-owner-map.md" in readme
    assert "docs/testing-and-validation.md" in readme


def test_package_metadata_declares_canonical_public_urls() -> None:
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )

    assert pyproject["project"]["urls"] == {
        "Homepage": "https://www.openminion.com",
        "Repository": "https://github.com/OpenMinion/openminion",
        "Documentation": "https://www.openminion.com/docs",
        "Changelog": "https://github.com/OpenMinion/openminion/blob/main/CHANGELOG.md",
    }


def test_package_typing_classifier_matches_pep561_marker() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    classifiers = pyproject["project"]["classifiers"]

    assert ("Typing :: Typed" in classifiers) == (
        root / "src" / "openminion" / "py.typed"
    ).is_file()


def test_dev_extra_keeps_browser_viewer_smoke_dependencies() -> None:
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    dev_extra = pyproject["project"]["optional-dependencies"]["dev"]

    assert f"graphfakos>={_GRAPHFAKOS_MIN_VERSION}" in dev_extra
    assert f"pragmagraph>={_PRAGMAGRAPH_MIN_VERSION}" in dev_extra
    assert "playwright>=1.45,<2" in dev_extra


def test_remote_transport_dependencies_are_protocol_scoped() -> None:
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    extras = pyproject["project"]["optional-dependencies"]

    assert extras["remote"] == ["asyncssh>=2.14,<3"]
    assert extras["remote-winrm"] == ["pywinrm>=0.5,<0.6"]
    assert extras["remote-kubernetes"] == ["kubernetes>=36,<37"]
    assert extras["remote-aws"] == ["boto3>=1.43,<2"]
    assert not any(
        dependency.startswith(("pywinrm", "kubernetes", "boto3"))
        for dependency in pyproject["project"]["dependencies"]
    )


def test_renderer_and_animation_dependencies_are_scoped() -> None:
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    dependencies = pyproject["project"]["dependencies"]
    extras = pyproject["project"]["optional-dependencies"]

    assert any(dep.startswith("prompt-toolkit") for dep in dependencies)
    assert any(dep.startswith("rich") for dep in dependencies)
    assert not any(dep.startswith("pyfiglet") for dep in dependencies)
    assert "textual" not in extras
    assert "pyfiglet>=1.0,<2" in extras["animations"]
    assert "pyfiglet>=1.0,<2" in extras["dev"]


def test_runtime_dependencies_include_timezone_database() -> None:
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )

    assert "tzdata" in pyproject["project"]["dependencies"]


def test_public_import_does_not_require_blockchain_extra(tmp_path: Path) -> None:
    script = """
import builtins

original_import = builtins.__import__

def import_without_blockchain_dependencies(name, *args, **kwargs):
    if name == "eth_abi" or name.startswith("eth_abi."):
        raise ModuleNotFoundError(name)
    if name == "web3" or name.startswith("web3."):
        raise ModuleNotFoundError(name)
    return original_import(name, *args, **kwargs)

builtins.__import__ = import_without_blockchain_dependencies

import openminion
from openminion import APIRuntime, Agent, OpenMinionConfig, ProviderError, tool
from openminion.api import dispatch_request

assert openminion.__version__
assert APIRuntime and Agent and OpenMinionConfig and ProviderError
assert callable(tool) and callable(dispatch_request)
"""

    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


def test_built_archives_exclude_test_tree(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    migration_configs = {
        str(path.relative_to(root / "src")): path.read_bytes()
        for path in (root / "src/openminion").rglob("alembic.ini")
    }
    assert migration_configs
    dist = tmp_path / "dist"
    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(dist)],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    )
    source_archive = next(dist.glob("openminion-*.tar.gz"))
    wheel = next(dist.glob("openminion-*.whl"))

    with tarfile.open(source_archive, "r:gz") as archive:
        source_names = archive.getnames()
        prefix = source_names[0].split("/")[0]
        for path, content in migration_configs.items():
            assert archive.extractfile(f"{prefix}/src/{path}").read() == content
        assert any(name.endswith("/src/openminion/py.typed") for name in source_names)
        assert not any("/tests/" in name for name in source_names)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for path, content in migration_configs.items():
            assert archive.read(path) == content
        assert "openminion/py.typed" in names
        assert not any(name.startswith("tests/") for name in names)
        assert not any(name.endswith(".tcss") for name in names)
        assert not any("openminion/cli/interactive/widgets/" in name for name in names)
        assert "openminion/cli/interactive/app.py" not in names
        metadata_name = next(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        metadata = archive.read(metadata_name).decode("utf-8")
        assert "Provides-Extra: textual" not in metadata
        assert "Requires-Dist: textual" not in metadata


def test_package_version_owner_matches_public_metadata() -> None:
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    assert pyproject["project"]["dynamic"] == ["version"]
    assert "version" not in pyproject["project"]
    assert pyproject["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "openminion.base.version.OPENMINION_VERSION"
    }
    assert package_version == OPENMINION_VERSION


def test_current_package_version_is_centralized_across_runtime_surfaces() -> None:
    root = Path(__file__).resolve().parents[1]
    init_text = (root / "src" / "openminion" / "__init__.py").read_text()
    assert "__version__ = OPENMINION_VERSION" in init_text
    assert f'__version__ = "{OPENMINION_VERSION}"' not in init_text

    quoted_version = f'"{OPENMINION_VERSION}"'
    for relative_path in SHARED_VERSION_OWNER_FILES:
        text = (root / relative_path).read_text()
        assert "OPENMINION_VERSION" in text
        assert quoted_version not in text


@pytest.mark.parametrize("distribution", ["pypi", "binary"])
@pytest.mark.parametrize(
    "suffix", ["channels/stable.json", "releases/{version}/source.123.1.json"]
)
def test_runtime_metadata_version_literals_are_release_facts(
    distribution: str, suffix: str
) -> None:
    path = f"releases/runtime/v1/{distribution}/{suffix.format(version=OPENMINION_VERSION)}"
    assert RUNTIME_METADATA_PATH.fullmatch(path)


@pytest.mark.parametrize(
    "path",
    [
        "src/openminion/example.json",
        "scripts/ci/example.py",
        "releases/README.md",
        "releases/runtime/v1/pypi/channels/stable.py",
        "releases/runtime/v1/pypi/channels/dev.json",
        "releases/runtime/v1/pypi/releases/{version}/source.py",
        "releases/runtime/v1/pypi/releases/{version}/nested/source.json",
        "releases/runtime/v1/unknown/channels/stable.json",
        "releases/runtime/v2/pypi/channels/stable.json",
    ],
)
def test_runtime_metadata_exception_does_not_cover_other_files(path: str) -> None:
    assert (
        RUNTIME_METADATA_PATH.fullmatch(path.format(version=OPENMINION_VERSION)) is None
    )


def test_current_package_version_literal_stays_in_version_owner() -> None:
    root = Path(__file__).resolve().parents[1]
    findings: list[str] = []
    tracked_files = subprocess.check_output(
        ["git", "ls-files"],
        cwd=root,
        text=True,
    ).splitlines()
    for raw_path in tracked_files:
        path = root / raw_path
        if not path.is_file():
            continue
        relative_path = Path(raw_path)
        if (
            relative_path in VERSION_LITERAL_ALLOWLIST
            or RUNTIME_METADATA_PATH.fullmatch(relative_path.as_posix())
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for version_literal, owner_name in VERSION_LITERAL_OWNERS.items():
            version_pattern = re.compile(
                rf"(?<![0-9.]){re.escape(version_literal)}(?![0-9A-Za-z.])"
            )
            if version_pattern.search(text):
                findings.append(f"{relative_path}: {owner_name}")

    assert findings == []


def test_openminion_version_has_single_named_owner() -> None:
    root = Path(__file__).resolve().parents[1]
    findings: list[str] = []
    token_pattern = re.compile(r"\bOPENMINION_[A-Z_]*VERSION\b")
    tracked_files = subprocess.check_output(
        ["git", "ls-files"],
        cwd=root,
        text=True,
    ).splitlines()
    for raw_path in tracked_files:
        path = root / raw_path
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for token in set(token_pattern.findall(text)):
            if token != "OPENMINION_VERSION":
                findings.append(f"{raw_path}: {token}")

    assert findings == []


def test_reasoning_package_version_uses_canonical_owner() -> None:
    assert reasoning_version == OPENMINION_VERSION
    assert ThinkingCtl().get_version() == OPENMINION_VERSION


def test_scaffold_version_uses_canonical_owner() -> None:
    root = Path(__file__).resolve().parents[1]
    scaffold_text = (
        root / "src" / "openminion" / "cli" / "commands" / "scaffold.py"
    ).read_text()
    assert "OPENMINION_VERSION" in scaffold_text
    assert f'"{OPENMINION_VERSION}"' not in scaffold_text


def test_public_surface_since_map_uses_canonical_owner() -> None:
    root = Path(__file__).resolve().parents[1]
    init_text = (root / "src" / "openminion" / "__init__.py").read_text()
    assert "OPENMINION_VERSION" in init_text
    assert f'"{OPENMINION_VERSION}"' not in init_text
