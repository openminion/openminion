from typing import Any
from dataclasses import replace
from urllib.parse import urlsplit
import uuid
from pathlib import Path

from openminion.base.runtime.interfaces import RUNTIME_INTERFACE_VERSION
from openminion.base.runtime.runners import (
    _check_cmd,
    _check_cwd,
)
from openminion.base.runtime.sandbox import (
    ExecResult,
    ExecPreparation,
    ExecSpec,
    ExecutionSandboxSpec,
    FsDeleteSpec,
    FsResult,
    FsWriteSpec,
    NetFetchSpec,
    NetResult,
)
from openminion.modules.runtime.constants import (
    SANDBOX_RESOURCE_LIMIT,
    SANDBOX_UNAVAILABLE,
)
from .client import DaytonaClient, DaytonaClientError
from .session import DaytonaSessionManager


def _workspace_name() -> str:
    return f"openminion-{uuid.uuid4().hex[:12]}"


def _filter_exec_env(
    env: dict[str, str],
    *,
    allowlist: list[str],
) -> dict[str, str]:
    if not allowlist:
        return {}
    allowed = {name.strip() for name in allowlist if name.strip()}
    return {key: value for key, value in env.items() if key in allowed}


class DaytonaRunner:
    """Concrete sandbox runner backed by the Daytona client."""

    name = "daytona"
    contract_version = RUNTIME_INTERFACE_VERSION

    def __init__(
        self,
        *,
        client: DaytonaClient,
    ) -> None:
        self._client = client
        self._sessions = DaytonaSessionManager(client=client)

    def run_exec(self, spec: ExecSpec, sandbox: ExecutionSandboxSpec) -> ExecResult:
        _check_cmd(spec.cmd, sandbox.cmd_allowlist)
        cwd = spec.cwd or sandbox.workspace_root
        real_cwd = _check_cwd(cwd, sandbox.workspace_root)
        filtered_env = _filter_exec_env(spec.env, allowlist=sandbox.env_allowlist)
        if not self._client.connected:
            self._client.open()
        workspace = self._create_workspace_for_exec(sandbox=sandbox)
        command = list(spec.cmd)
        if Path(command[0]).name.startswith("python"):
            command[0] = "python3"
        remote_root = str(workspace.metadata.get("root_dir") or "")
        remote_cwd = remote_root if remote_root else real_cwd
        execution_error: DaytonaClientError | None = None
        resource_limit_result: ExecResult | None = None
        try:
            result = self._client.execute_command(
                workspace_id=workspace.workspace_id,
                command=command,
                cwd=remote_cwd,
                env=filtered_env,
                env_allowlist=sandbox.env_allowlist,
                timeout_s=sandbox.timeout_s,
                max_output_bytes=sandbox.max_output_bytes,
            )
            return ExecResult(
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                timed_out=result.timed_out,
            )
        except DaytonaClientError as exc:
            if exc.code == SANDBOX_RESOURCE_LIMIT:
                resource_limit_result = ExecResult(
                    returncode=-1,
                    stdout="",
                    stderr=exc.message,
                    timed_out=True,
                )
                return resource_limit_result
            execution_error = exc
            raise
        finally:
            try:
                self._client.destroy_workspace(workspace.workspace_id)
            except DaytonaClientError as cleanup_error:
                if execution_error is None:
                    if resource_limit_result is not None:
                        resource_limit_result.stderr += (
                            f"; workspace cleanup failed: {cleanup_error}"
                        )
                    else:
                        raise
                else:
                    execution_error.message += (
                        f"; workspace cleanup failed: {cleanup_error}"
                    )

    def prepare_exec(
        self, spec: ExecSpec, sandbox: ExecutionSandboxSpec
    ) -> ExecPreparation:
        config = self._client.config
        return ExecPreparation(
            replace(
                spec,
                cmd=list(spec.cmd),
                env=_filter_exec_env(spec.env, allowlist=sandbox.env_allowlist),
            ),
            workspace="provider-assigned",
            settings={
                "endpoint_host": str(urlsplit(config.endpoint).hostname or ""),
                "image": config.default_workspace_image,
            },
            configuration=(self._client, config, config.resolve_api_key()),
        )

    def fs_write(self, spec: FsWriteSpec, sandbox: ExecutionSandboxSpec) -> FsResult:
        raise DaytonaClientError(
            code=SANDBOX_UNAVAILABLE,
            message="Daytona filesystem writes are not supported",
        )

    def fs_delete(self, spec: FsDeleteSpec, sandbox: ExecutionSandboxSpec) -> FsResult:
        raise DaytonaClientError(
            code=SANDBOX_UNAVAILABLE,
            message="Daytona filesystem deletes are not supported",
        )

    def net_fetch(self, spec: NetFetchSpec, sandbox: ExecutionSandboxSpec) -> NetResult:
        raise DaytonaClientError(
            code=SANDBOX_UNAVAILABLE,
            message="Daytona network fetches are not supported",
        )

    def close(self) -> None:
        self._sessions.close()
        if not self._client.connected:
            return
        self._client.close()

    @property
    def session_manager(self) -> DaytonaSessionManager:
        return self._sessions

    def _create_workspace_for_exec(
        self,
        *,
        sandbox: ExecutionSandboxSpec,
    ) -> Any:
        metadata = {
            "workspace_root": sandbox.workspace_root,
            "read_allow": list(sandbox.read_allow),
            "write_allow": list(sandbox.write_allow),
            "delete_allow": list(sandbox.delete_allow),
            "cmd_allowlist": list(sandbox.cmd_allowlist),
            "env_allowlist": list(sandbox.env_allowlist),
            "timeout_s": sandbox.timeout_s,
            "max_output_bytes": sandbox.max_output_bytes,
            "address_space_bytes": sandbox.address_space_bytes,
            "cpu_seconds": sandbox.cpu_seconds,
            "session_mode": sandbox.session_mode,
            "net_mode": sandbox.net_mode,
            "allowed_domains": list(sandbox.allowed_domains),
            "idempotency_key": sandbox.idempotency_key,
        }
        return self._client.create_workspace(
            name=_workspace_name(),
            metadata=metadata,
        )


__all__ = ["DaytonaRunner"]
