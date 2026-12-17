import asyncio
import os
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest import mock

import pytest

from openminion.api.runtime import APIRuntime
from openminion.api.server import dispatch_request
from openminion.api.turns import TurnTimeoutError, run_turn
from openminion.base.config import (
    OpenMinionConfig,
    RunProfileOverrides,
    resolve_agent_config,
    save_config,
)
from openminion.services.lifecycle.request_orchestrator import _resolve_timeout_seconds
from openminion.services.runtime.ingress import (
    execute_runtime_turn,
    runtime_turn_request_from_payload,
    submit_turn_payload,
)
from openminion.services.runtime.ingress.requests import (
    build_manager_turn_request,
    runtime_turn_request_from_manager_request,
)
from tests._csc_fixtures import _csc_install_default_agent


class _GatewayStub:
    async def run_once(self, **kwargs):
        del kwargs
        return SimpleNamespace(
            id="turn-1",
            channel="console",
            target="api-user",
            body="ok",
            metadata={"session_id": "s1"},
            stats=None,
        )


class _ManagerStub:
    def __init__(self) -> None:
        self.requests = []

    def submit_turn(self, request):
        self.requests.append(request)
        return SimpleNamespace(
            trace_id=request.trace_id or "trace-1",
            result=lambda timeout_s=None: None,
            stream=lambda timeout_s=None: iter(()),
            cancel=lambda: True,
            resolve_approval=lambda *, approval_id, decision: True,
        )


class _IngressRuntimeStub:
    def __init__(
        self,
        *,
        provider: str = "echo",
        chat_turn_timeout_seconds: float = 90.0,
        gateway_turn_timeout_seconds: int = 45,
        provider_timeout_seconds: int | None = None,
    ) -> None:
        self.config = OpenMinionConfig()
        self.config.runtime.log_level = "ERROR"
        self.config.runtime.chat_turn_timeout_seconds = chat_turn_timeout_seconds
        self.config.gateway.api_turn_timeout_seconds = gateway_turn_timeout_seconds
        _csc_install_default_agent(self.config, name="main", provider=provider)
        if provider_timeout_seconds is not None:
            provider_cfg = getattr(self.config.providers, provider, None)
            assert provider_cfg is not None
            provider_cfg.timeout_seconds = provider_timeout_seconds
        self.run_profile_overrides = RunProfileOverrides()
        self.tool_workspace_root = None
        self.gateway: object = _GatewayStub()
        self.runtime_manager = _ManagerStub()
        self.sessions = SimpleNamespace(
            get_session=lambda session_id: None,
            list_participants=lambda session_id: [],
        )

    def resolve_agent_profile(self, agent_id=None):
        return resolve_agent_config(self.config, agent_id)

    def resolve_gateway(self, agent_id=None, overrides=None):
        del agent_id, overrides
        return self.gateway


def _cortensor_timeout_config() -> OpenMinionConfig:
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="cortensor")
    config.gateway.api_turn_timeout_seconds = 45
    config.providers.cortensor.timeout_seconds = 60
    config.providers.cortensor.precommit_timeout_seconds = 120
    config.providers.cortensor.transport_timeout_buffer_seconds = 10
    return config


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"message": "hello"}, 135.0),
        ({"message": "hello", "timeout_seconds": 30}, 30.0),
    ],
)
def test_resolve_timeout_seconds(payload: dict[str, object], expected: float) -> None:
    config = _cortensor_timeout_config()

    resolved = _resolve_timeout_seconds(
        payload=payload,
        default_seconds=config.gateway.api_turn_timeout_seconds,
        config=config,
    )

    assert resolved == expected


def test_ingress_builders_use_runtime_chat_turn_timeout_owner() -> None:
    runtime = _IngressRuntimeStub(
        provider="echo",
        chat_turn_timeout_seconds=90.0,
        gateway_turn_timeout_seconds=45,
    )

    direct = runtime_turn_request_from_payload(
        runtime=runtime,
        payload={"message": "hello"},
    )
    submitted = submit_turn_payload(
        runtime=runtime,
        payload={"message": "hello", "session_id": "s1"},
    )
    managed = runtime_turn_request_from_manager_request(
        runtime=runtime,
        request=build_manager_turn_request(
            {"message": "hello", "session_id": "s1"},
            default_agent_id="main",
        ),
    )

    assert direct.timeout_seconds == 90.0
    assert submitted.timeout_s == 90.0
    assert managed.timeout_seconds == 90.0


@pytest.mark.parametrize(
    ("provider", "provider_timeout", "chat_default", "payload", "expected"),
    [
        ("ollama", 180, 90.0, {"message": "hello"}, 180.0),
        ("openai", 480, 90.0, {"message": "hello"}, 480.0),
        ("groq", None, 90.0, {"message": "hello"}, 120.0),
        ("ollama", 180, 10.0, {"message": "hello"}, 10.0),
        ("ollama", 180, 90.0, {"message": "hello", "timeout_seconds": 10}, 10.0),
        ("openai", 60, 300.0, {"message": "hello"}, 300.0),
        ("echo", None, 90.0, {"message": "hello"}, 90.0),
    ],
)
def test_ingress_honors_non_cortensor_floor_only_from_default_budget(
    provider: str,
    provider_timeout: int | None,
    chat_default: float,
    payload: dict[str, object],
    expected: float,
) -> None:
    runtime = _IngressRuntimeStub(
        provider=provider,
        chat_turn_timeout_seconds=chat_default,
        gateway_turn_timeout_seconds=45,
        provider_timeout_seconds=provider_timeout,
    )

    direct = runtime_turn_request_from_payload(runtime=runtime, payload=dict(payload))
    submitted = submit_turn_payload(
        runtime=runtime,
        payload={**payload, "session_id": "s1"},
    )

    assert direct.timeout_seconds == expected
    assert submitted.timeout_s == expected


def test_cortensor_floor_remains_active_with_short_chat_turn_timeout() -> None:
    config = _cortensor_timeout_config()
    config.runtime.chat_turn_timeout_seconds = 10.0
    runtime = _IngressRuntimeStub(
        provider="cortensor",
        chat_turn_timeout_seconds=10.0,
        gateway_turn_timeout_seconds=45,
    )
    runtime.config.providers.cortensor = config.providers.cortensor

    direct = runtime_turn_request_from_payload(
        runtime=runtime,
        payload={"message": "hello"},
    )

    assert direct.timeout_seconds == 135.0


@pytest.mark.parametrize(
    ("override_provider", "expected"),
    [
        ("ollama", 180.0),
        ("echo", 90.0),
        ("cortensor", 455.0),
    ],
)
def test_ingress_timeout_follows_run_profile_override_provider(
    override_provider: str,
    expected: float,
) -> None:
    runtime = _IngressRuntimeStub(
        provider="echo",
        chat_turn_timeout_seconds=90.0,
        gateway_turn_timeout_seconds=45,
    )
    runtime.config.providers.ollama.timeout_seconds = 180

    direct = runtime_turn_request_from_payload(
        runtime=runtime,
        payload={"message": "hello", "override_provider": override_provider},
    )
    submitted = submit_turn_payload(
        runtime=runtime,
        payload={
            "message": "hello",
            "session_id": "s1",
            "override_provider": override_provider,
        },
    )

    assert direct.timeout_seconds == expected
    assert submitted.timeout_s == expected


def test_execute_runtime_turn_cancellation_interrupts_before_provider_deadline() -> (
    None
):
    runtime = _IngressRuntimeStub(
        provider="ollama",
        chat_turn_timeout_seconds=90.0,
        provider_timeout_seconds=180,
    )
    started = Event()
    stopped = Event()

    class _SlowGateway:
        async def run_once(self, **kwargs):
            del kwargs
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    runtime.gateway = _SlowGateway()
    request = runtime_turn_request_from_payload(
        runtime=runtime,
        payload={"message": "wait", "session_id": "s-cancel"},
    )
    assert request.timeout_seconds == 180.0

    cancel_event = Event()

    def _cancel() -> None:
        assert started.wait(1.0)
        cancel_event.set()

    Thread(target=_cancel, daemon=True).start()

    with pytest.raises(RuntimeError, match="Turn cancelled"):
        execute_runtime_turn(
            runtime=runtime,
            request=request,
            cancel_event=cancel_event,
        )
    assert stopped.wait(1.0)


def test_run_turn_timeout_raises(tmp_path) -> None:
    config_path = _write_echo_config(tmp_path)
    runtime = APIRuntime.from_config_path(str(config_path))
    try:

        async def _slow_run_once(
            *, channel, target, message, session_id=None, idempotency_key=None
        ):
            del channel, target, message, session_id, idempotency_key
            await asyncio.sleep(0.05)
            raise RuntimeError("should timeout before this")

        runtime.gateway.run_once = _slow_run_once  # type: ignore[assignment]
        with pytest.raises(TurnTimeoutError):
            run_turn(
                str(config_path),
                {
                    "message": "hello",
                    "timeout_seconds": 0.01,
                },
                runtime=runtime,
            )
    finally:
        runtime.close()


def test_dispatch_turn_timeout_maps_504(tmp_path) -> None:
    config_path = _write_echo_config(tmp_path)
    with mock.patch(
        "openminion.api.server.run_turn",
        side_effect=TurnTimeoutError("timed out"),
    ):
        status, payload = dispatch_request(
            "POST",
            "/turns",
            str(config_path),
            body={"message": "hello"},
            request_id="timeout-map-1",
        )

    assert int(status) == 504
    assert payload["ok"] is False
    assert payload["error"]["code"] == "turn_timeout"
    assert payload["error"]["retryable"] is True
    assert payload["error"]["retry_after_ms"] == 1000
    assert payload["meta"]["request_id"] == "timeout-map-1"


def test_dispatch_invalid_timeout_returns_bad_request(tmp_path) -> None:
    config_path = _write_echo_config(tmp_path)
    status, payload = dispatch_request(
        "POST",
        "/turns",
        str(config_path),
        body={"message": "hello", "timeout_seconds": 0},
    )

    assert int(status) == 400
    assert payload["ok"] is False
    assert payload["error"]["code"] == "invalid_request"


def _write_echo_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.json"
    config = OpenMinionConfig()
    _csc_install_default_agent(config)  # type: ignore[attr-defined]
    os.environ["OPENMINION_DATA_ROOT"] = str(tmp_path / ".openminion")
    config.runtime.log_level = "ERROR"
    _csc_install_default_agent(config, provider="echo")
    config.storage.path = str(tmp_path / "state" / "api.db")
    save_config(config, str(config_path))
    return config_path
