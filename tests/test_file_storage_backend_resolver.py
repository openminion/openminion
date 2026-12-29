from __future__ import annotations

from pathlib import Path

import pytest

from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.runtime.policy import Policy
from openminion.modules.tool.runtime import RuntimeContext
from openminion.modules.tool import (
    resolve_path,
    resolve_workspace_root,
)
from openminion.tools.file.backends import InMemoryStorageBackend, LocalStorageBackend
from openminion.tools.file.plugin import (
    _get_backend,
    _h_copy,
    _h_edit_file,
    _h_find_files,
    _h_list_dir,
    _h_mkdir,
    _h_read_file,
    _h_read_range,
    _h_search_files,
    _h_trash,
    _h_write_file,
    _reset_backend_cache_for_tests,
)


@pytest.fixture(autouse=True)
def _clear_backend_cache():
    _reset_backend_cache_for_tests()
    try:
        yield
    finally:
        _reset_backend_cache_for_tests()


def _ctx(
    tmp_path: Path,
    *,
    backend_type: str | None = None,
    run_root_name: str = "run",
) -> RuntimeContext:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    run_root = tmp_path / run_root_name
    run_root.mkdir(parents=True, exist_ok=True)
    raw = {
        "workspace_root": str(workspace),
        "paths": {
            "read_allow": [str(workspace)],
            "write_allow": [str(workspace)],
            "deny": [],
        },
    }
    if backend_type is not None:
        raw["file_backend"] = backend_type
    policy = Policy(raw=raw)
    return RuntimeContext(
        policy=policy,
        workspace=workspace,
        run_root=run_root,
        scope="WRITE_SAFE",
        confirm=False,
    )


def test_get_backend_defaults_to_local_and_caches_same_context(tmp_path: Path):
    ctx = _ctx(tmp_path)

    first = _get_backend(ctx)
    second = _get_backend(ctx)

    assert isinstance(first, LocalStorageBackend)
    assert first is second


def test_get_backend_isolated_by_run_root(tmp_path: Path):
    first_ctx = _ctx(tmp_path, backend_type="memory", run_root_name="run-one")
    second_ctx = _ctx(tmp_path, backend_type="memory", run_root_name="run-two")

    first = _get_backend(first_ctx)
    second = _get_backend(second_ctx)

    assert isinstance(first, InMemoryStorageBackend)
    assert isinstance(second, InMemoryStorageBackend)
    assert first is not second


def test_get_backend_isolated_by_workspace_root_for_shared_run_root(tmp_path: Path):
    first_ctx = _ctx(tmp_path, backend_type="memory", run_root_name="shared-run")
    second_ctx = _ctx(tmp_path, backend_type="memory", run_root_name="shared-run")
    second_workspace = tmp_path / "second-workspace"
    second_workspace.mkdir()
    second_ctx.workspace = second_workspace
    second_ctx.policy.raw["workspace_root"] = str(second_workspace)
    second_ctx.policy.raw["paths"] = {
        "read_allow": [str(second_workspace)],
        "write_allow": [str(second_workspace)],
        "deny": [],
    }

    first = _get_backend(first_ctx)
    second = _get_backend(second_ctx)

    assert isinstance(first, InMemoryStorageBackend)
    assert isinstance(second, InMemoryStorageBackend)
    assert first is not second


def test_get_backend_memory_retains_state_within_session(tmp_path: Path):
    ctx = _ctx(tmp_path, backend_type="memory")

    first = _get_backend(ctx)
    first.write(str(ctx.workspace / "alpha.txt"), "alpha")
    second = _get_backend(ctx)

    assert first is second
    result = second.read(str(ctx.workspace / "alpha.txt"))
    assert result.content == "alpha"


def test_memory_backend_services_file_search_without_local_fs_leak(tmp_path: Path):
    ctx = _ctx(tmp_path, backend_type="memory")
    backend = _get_backend(ctx)
    host_only = ctx.workspace / "notes" / "host-only.txt"
    host_only.parent.mkdir(parents=True, exist_ok=True)
    host_only.write_text("host filesystem only", encoding="utf-8")
    backend.write(str(ctx.workspace / "notes" / "alpha.txt"), "urgent memory note")

    result = _h_search_files({"path": "notes", "query": "urgent"}, ctx)

    assert result["ok"] is True
    assert result["count"] == 1
    assert result["matches"][0]["path"] == str(ctx.workspace / "notes" / "alpha.txt")
    assert not (ctx.workspace / "notes" / "alpha.txt").exists()

    host_result = _h_search_files({"path": "notes", "query": "filesystem"}, ctx)

    assert host_result["ok"] is True
    assert host_result["count"] == 0


def test_memory_backend_services_file_edit_without_local_fs_leak(tmp_path: Path):
    ctx = _ctx(tmp_path, backend_type="memory")
    backend = _get_backend(ctx)
    target = ctx.workspace / "notes" / "alpha.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("host file should remain unchanged", encoding="utf-8")
    backend.write(str(target), "alpha\nbeta\n")

    result = _h_edit_file(
        {
            "path": "notes/alpha.txt",
            "operations": [{"op": "replace", "old_text": "beta", "new_text": "gamma"}],
        },
        ctx,
    )

    assert result == {
        "ok": True,
        "path": str(target),
        "operations_applied": 1,
        "source": "file_module",
    }
    assert backend.read(str(target)).content == "alpha\ngamma\n"
    assert target.read_text(encoding="utf-8") == "host file should remain unchanged"


def test_get_backend_rejects_unknown_backend(tmp_path: Path):
    ctx = _ctx(tmp_path, backend_type="bogus")

    with pytest.raises(ToolRuntimeError) as excinfo:
        _get_backend(ctx)

    assert excinfo.value.code == "INVALID_ARGUMENT"
    assert excinfo.value.message == "unknown file backend: bogus"


def test_resolve_path_passes_operation_to_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ctx = _ctx(tmp_path)
    calls: list[tuple[str, Path, str]] = []

    def _record(raw_path: str, workspace: Path, operation: str) -> Path:
        calls.append((raw_path, workspace, operation))
        return Path(raw_path)

    monkeypatch.setattr(ctx.policy, "ensure_path_allowed", _record)

    resolved = resolve_path(ctx, "nested/alpha.txt", operation="write")

    assert resolved == str(ctx.workspace / "nested" / "alpha.txt")
    assert calls == [
        (
            str(ctx.workspace / "nested" / "alpha.txt"),
            ctx.workspace,
            "write",
        )
    ]


def test_resolve_path_rejects_workspace_escape(tmp_path: Path):
    ctx = _ctx(tmp_path)

    with pytest.raises(ToolRuntimeError) as excinfo:
        resolve_path(ctx, "../outside.txt", operation="read")

    assert excinfo.value.code == "POLICY_DENIED"
    assert "path escapes workspace root: ../outside.txt" in excinfo.value.message
    assert "Use a relative path under the workspace root" in excinfo.value.message
    assert excinfo.value.details["retry_path"] == "tmp/outside.txt"


def test_resolve_path_suggests_workspace_local_tmp_for_absolute_tmp(
    tmp_path: Path,
):
    ctx = _ctx(tmp_path)

    with pytest.raises(ToolRuntimeError) as excinfo:
        resolve_path(ctx, "/tmp/http_server.asm", operation="write")

    assert excinfo.value.code == "POLICY_DENIED"
    assert excinfo.value.details["retry_path"] == "tmp/http_server.asm"
    assert "tmp/http_server.asm" in excinfo.value.message


def test_resolve_path_uses_context_metadata_cwd_for_relative_paths(
    tmp_path: Path,
):
    ctx = _ctx(tmp_path)
    nested = ctx.workspace / "openminion"
    nested.mkdir()
    ctx.policy.raw["context_metadata"] = {"cwd": str(nested)}

    resolved = resolve_path(ctx, "target.cpp", operation="write")

    assert resolved == str(nested / "target.cpp")


def test_resolve_path_preserves_workspace_basename_prefix(
    tmp_path: Path,
):
    ctx = _ctx(tmp_path)

    resolved = resolve_path(
        ctx,
        "workspace/pyproject.toml",
        operation="read",
    )

    assert resolved == str(ctx.workspace / "workspace" / "pyproject.toml")
    for path in ("pyproject.toml", str(ctx.workspace / "pyproject.toml")):
        assert resolve_path(ctx, path, "read") == str(ctx.workspace / "pyproject.toml")


def test_resolve_path_honors_workspace_root_env_when_policy_has_no_root(
    tmp_path: Path,
):
    ctx = _ctx(tmp_path)
    scratch = ctx.workspace / "scratch-project"
    scratch.mkdir()
    ctx.policy.raw.pop("workspace_root")
    ctx.env = {"OPENMINION_WORKSPACE_ROOT": str(scratch)}

    resolved = resolve_path(
        ctx,
        "pyproject.toml",
        operation="read",
    )

    assert resolved == str(scratch / "pyproject.toml")


def test_resolve_workspace_root_prefers_policy_root_over_tool_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ctx = _ctx(tmp_path)
    broad_workspace = tmp_path / "parent-workspace"
    broad_workspace.mkdir()

    monkeypatch.setattr(
        "openminion.modules.tool.runtime.policy_paths.resolve_tool_workspace_root",
        lambda *, env, fallback: broad_workspace,
    )

    assert resolve_workspace_root(ctx) == ctx.workspace


def test_resolve_path_workspace_root_env_overrides_context_workspace(
    tmp_path: Path,
):
    ctx = _ctx(tmp_path)
    scratch = ctx.workspace / "scratch-project"
    scratch.mkdir()
    ctx.env = {"OPENMINION_WORKSPACE_ROOT": str(scratch)}

    resolved = resolve_path(
        ctx,
        "pyproject.toml",
        operation="read",
    )

    assert resolved == str(scratch / "pyproject.toml")


@pytest.mark.parametrize("cwd", [".", "nested"])
def test_file_read_preserves_workspace_named_child(tmp_path: Path, cwd: str):
    ctx = _ctx(tmp_path)
    base = ctx.workspace / cwd
    child = base / ctx.workspace.name
    child.mkdir(parents=True)
    ctx.policy.raw["context_metadata"] = {"cwd": str(base)}
    neighbor = base / "note.txt"
    target = child / "note.txt"
    neighbor.write_text("root\n", encoding="utf-8")
    target.write_text("nested\n", encoding="utf-8")
    (child / "only.txt").write_text("only child\n", encoding="utf-8")
    path = "workspace/note.txt"

    result = _h_read_file({"path": path}, ctx)
    assert result["ok"] and result["content"] == "nested\n"
    assert result["path"] == str(target)
    assert (
        _h_read_file({"path": "workspace/only.txt"}, ctx)["content"] == "only child\n"
    )
    assert _h_read_file({"path": "note.txt"}, ctx)["content"] == "root\n"


@pytest.mark.parametrize("cwd", [".", "nested"])
@pytest.mark.parametrize(
    "handler,args",
    [
        (_h_write_file, {"path": "workspace/note.txt", "content": "edited\n"}),
        (
            _h_edit_file,
            {
                "path": "workspace/note.txt",
                "operations": [
                    {"op": "replace", "old_text": "nested", "new_text": "edited"}
                ],
            },
        ),
    ],
)
def test_file_mutation_preserves_workspace_named_child(
    tmp_path: Path, cwd: str, handler, args
):
    ctx = _ctx(tmp_path)
    base = ctx.workspace / cwd
    child = base / ctx.workspace.name
    child.mkdir(parents=True)
    ctx.policy.raw["context_metadata"] = {"cwd": str(base)}
    neighbor = base / "note.txt"
    target = child / "note.txt"
    neighbor.write_text("root\n", encoding="utf-8")
    target.write_text("nested\n", encoding="utf-8")

    result = handler(args, ctx)

    assert result["ok"] and result["path"] == str(target)
    assert target.read_text(encoding="utf-8") == "edited\n"
    assert neighbor.read_text(encoding="utf-8") == "root\n"


def test_file_copy_mkdir_trash_preserve_workspace_named_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ctx = _ctx(tmp_path)
    child = ctx.workspace / ctx.workspace.name
    child.mkdir()
    for base, content in ((ctx.workspace, "root"), (child, "nested")):
        (base / "source.txt").write_text(content, encoding="utf-8")
        (base / "copy.txt").write_text("old " + content, encoding="utf-8")

    result = _h_copy(
        {
            "source": "workspace/source.txt",
            "destination": "workspace/copy.txt",
            "overwrite": True,
        },
        ctx,
    )
    assert result["ok"]
    assert result["source"] == str(child / "source.txt")
    assert result["destination"] == str(child / "copy.txt")
    assert (child / "copy.txt").read_text(encoding="utf-8") == "nested"
    assert (ctx.workspace / "copy.txt").read_text(encoding="utf-8") == "old root"
    result = _h_mkdir({"path": "workspace/new"}, ctx)
    assert result["ok"] and result["path"] == str(child / "new")
    assert (child / "new").is_dir() and not (ctx.workspace / "new").exists()
    recovered = tmp_path / "recovered.txt"
    monkeypatch.setattr(
        "send2trash.send2trash", lambda path: Path(path).rename(recovered)
    )
    result = _h_trash({"path": "workspace/source.txt"}, ctx)
    assert result["ok"] and result["path"] == str(child / "source.txt")
    assert not (child / "source.txt").exists()
    assert recovered.read_text(encoding="utf-8") == "nested"
    assert (ctx.workspace / "source.txt").read_text(encoding="utf-8") == "root"


def test_file_listing_and_search_preserve_workspace_named_child(tmp_path: Path):
    ctx = _ctx(tmp_path)
    child = ctx.workspace / ctx.workspace.name
    child.mkdir()
    (ctx.workspace / "note.txt").write_text("root\n", encoding="utf-8")
    (child / "note.txt").write_text("nested\n", encoding="utf-8")

    for handler, args in (
        (_h_list_dir, {"path": "workspace"}),
        (_h_find_files, {"path": "workspace", "pattern": "*.txt"}),
        (_h_search_files, {"path": "workspace", "query": "nested"}),
    ):
        result = handler(args, ctx)
        assert result["ok"] and result["path"] == str(child)
        assert result["count"] == 1
    result = _h_read_range(
        {"path": "workspace/note.txt", "start_line": 1, "end_line": 1}, ctx
    )
    assert result["ok"] and result["path"] == str(child / "note.txt")
    assert result["content"] == "1: nested"


@pytest.mark.parametrize("operation", ["read", "write"])
def test_resolve_path_preserves_external_allow_and_deny_roots(
    tmp_path: Path, operation: str
):
    ctx = _ctx(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    target = external / "note.txt"
    with pytest.raises(ToolRuntimeError) as excinfo:
        resolve_path(ctx, str(target), operation)
    assert excinfo.value.code == "POLICY_DENIED"

    ctx.policy.raw["paths"][f"{operation}_allow"].append(str(external))
    assert resolve_path(ctx, str(target), operation) == str(target)
    with pytest.raises(ToolRuntimeError) as excinfo:
        resolve_path(ctx, "../external/note.txt", operation)
    assert excinfo.value.code == "POLICY_DENIED"
    ctx.policy.raw["paths"]["deny"] = [str(target)]
    with pytest.raises(ToolRuntimeError) as excinfo:
        resolve_path(ctx, str(target), operation)
    assert excinfo.value.code == "POLICY_DENIED"
    assert excinfo.value.details["rule"] == "paths.deny"


def test_file_write_refuses_relative_symlink_escape_to_allowed_root(tmp_path: Path):
    ctx = _ctx(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    target = external / "note.txt"
    target.write_text("untouched", encoding="utf-8")
    ctx.policy.raw["paths"]["write_allow"].append(str(external))
    (ctx.workspace / ctx.workspace.name).symlink_to(external, target_is_directory=True)

    result = _h_write_file({"path": "workspace/note.txt", "content": "changed"}, ctx)

    assert not result["ok"] and result["error"]["code"] == "POLICY_DENIED"
    assert target.read_text(encoding="utf-8") == "untouched"
    assert not (ctx.workspace / "note.txt").exists()
