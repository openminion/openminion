from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from web3 import Web3

import openminion.tools.blockchain.resolution as resolution_module
from openminion.base.config.env import EnvironmentConfig
from openminion.tools.blockchain.public_https import (
    PublicHttpsError,
    PublicHttpsResponse,
)
from openminion.tools.blockchain.preparations import (
    SessionRecordError,
    load_resolution_record,
)
from openminion.tools.blockchain.resolution import (
    ResolutionFailure,
    ResolveContractArgs,
    function_by_signature,
    load_resolution,
    revalidate_resolution,
    resolution_digest,
    resolve_contract,
    rpc_call,
    validate_resolution_record,
)

_TARGET = Web3.to_checksum_address("0x" + "12" * 20)
_IMPLEMENTATION = Web3.to_checksum_address("0x" + "34" * 20)
_GENESIS_HASH = "0x" + "11" * 32
_LATEST_HASH = "0x" + "22" * 32
_TARGET_CODE = "0x6000"
_IMPLEMENTATION_CODE = "0x6001"


def _env(tmp_path) -> EnvironmentConfig:
    return EnvironmentConfig(
        values={
            "OPENMINION_HOME": str(tmp_path),
            "OPENMINION_DATA_ROOT": str(tmp_path / ".openminion"),
        }
    )


def _metadata(
    address: str,
    code: str,
    *,
    chain_id: Any = "1",
    duplicate: bool = False,
) -> dict[str, Any]:
    function = {
        "type": "function",
        "name": "balanceOf",
        "inputs": [{"name": "owner", "type": "address", "internalType": "address"}],
        "outputs": [{"name": "balance", "type": "uint256", "internalType": "uint256"}],
        "stateMutability": "view",
        "ignored": "provider-field",
    }
    return {
        "chainId": chain_id,
        "address": address,
        "match": "exact_match",
        "abi": [function, dict(function)] if duplicate else [function],
        "runtimeBytecode": {"onchainBytecode": code},
    }


class FakeHttps:
    def __init__(
        self,
        *,
        implementation: bool = False,
        duplicate_abi: bool = False,
        stale_recheck: bool = False,
        sourcify_status: int = 200,
        metadata_chain_id: Any = "1",
        metadata_address: str | None = None,
        genesis_parent_hash: str = "0x" + "00" * 32,
        target_code: str = _TARGET_CODE,
    ) -> None:
        self.implementation = implementation
        self.duplicate_abi = duplicate_abi
        self.stale_recheck = stale_recheck
        self.sourcify_status = sourcify_status
        self.metadata_chain_id = metadata_chain_id
        self.metadata_address = metadata_address
        self.genesis_parent_hash = genesis_parent_hash
        self.target_code = target_code
        self.calls: list[dict[str, Any]] = []
        self.block_calls = 0

    def __call__(self, url: str, **kwargs: Any) -> PublicHttpsResponse:
        self.calls.append({"url": url, **kwargs})
        if url.startswith("https://sourcify.dev/"):
            address = _IMPLEMENTATION if _IMPLEMENTATION in url else _TARGET
            code = _IMPLEMENTATION_CODE if address == _IMPLEMENTATION else _TARGET_CODE
            return PublicHttpsResponse(
                status=self.sourcify_status,
                headers={},
                body=json.dumps(
                    _metadata(
                        self.metadata_address or address,
                        code,
                        chain_id=self.metadata_chain_id,
                        duplicate=self.duplicate_abi,
                    )
                ).encode(),
            )

        request = json.loads(kwargs["body"])
        method = request["method"]
        params = request["params"]
        if method == "eth_chainId":
            result: Any = "0x1"
        elif method == "eth_getBlockByNumber" and params[0] == "0x0":
            result = {
                "number": "0x0",
                "hash": _GENESIS_HASH,
                "parentHash": self.genesis_parent_hash,
            }
        elif method == "eth_getBlockByNumber":
            self.block_calls += 1
            block_hash = (
                "0x" + "33" * 32
                if self.stale_recheck and self.block_calls == 3
                else _LATEST_HASH
            )
            result = {"number": "0x10", "hash": block_hash}
        elif method == "eth_getCode":
            result = (
                _IMPLEMENTATION_CODE
                if params[0] == _IMPLEMENTATION
                else self.target_code
            )
        elif method == "eth_getStorageAt":
            result = (
                "0x" + "00" * 12 + _IMPLEMENTATION[2:].lower()
                if self.implementation
                else "0x" + "00" * 32
            )
        else:
            raise AssertionError((method, params))
        return PublicHttpsResponse(
            status=200,
            headers={},
            body=json.dumps(
                {"jsonrpc": "2.0", "id": request["id"], "result": result}
            ).encode(),
        )


def _args(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "rpc_url": "https://rpc.example",
        "expected_chain_id": 1,
        "expected_genesis_hash": _GENESIS_HASH,
        "contract_address": _TARGET,
        "explorer_contract_url": "https://explorer.example/address?view=contract",
        "research_source_urls": ["https://research.example/contracts?id=12"],
    }
    values.update(overrides)
    return values


def test_resolver_schema_is_closed_and_rpc_url_has_no_query() -> None:
    with pytest.raises(ValidationError):
        ResolveContractArgs.model_validate(_args(extra=True))
    with pytest.raises(ValidationError):
        ResolveContractArgs.model_validate(
            _args(rpc_url="https://rpc.example?network=mainnet")
        )
    with pytest.raises(ValidationError):
        ResolveContractArgs.model_validate(
            _args(
                research_source_urls=[
                    f"https://source.example/{index}" for index in range(6)
                ]
            )
        )
    resolved = ResolveContractArgs.model_validate(
        _args(
            explorer_contract_url="https://explorer.example/address#code",
            research_source_urls=["https://source.example/contracts?q=staking#main"],
        )
    )
    assert resolved.explorer_contract_url.endswith("#code")


@pytest.mark.parametrize(
    ("rpc_origin", "path"),
    [("https://rpc.example", ""), ("https://rpc.example:8443", "/private-path")],
)
def test_resolve_contract_verifies_and_persists_canonical_facts(
    tmp_path, rpc_origin: str, path: str
) -> None:
    transport = FakeHttps()
    context = SimpleNamespace(session_id="session-a", env=_env(tmp_path))

    result = resolve_contract(
        _args(rpc_url=rpc_origin + path), context, https_request=transport
    )

    assert result["ok"] is True
    assert "private-path" not in json.dumps(result)
    record = result["data"]
    assert record["proxy_kind"] == "direct"
    assert record["rpc_origin"] == rpc_origin
    assert record["sourcify_origin"] == "https://sourcify.dev"
    assert record["available_function_signatures"] == ["balanceOf(address)"]
    assert "rpc_url" not in record
    assert "sourcify_target_url" not in record
    assert record["abi_address"] == _TARGET
    assert record["verification_statement"] == (
        "Chain identity, pinned-block code, and Sourcify metadata were internally "
        "consistent for this contract candidate. This does not establish that the "
        "deployment or network is official."
    )
    assert record["function_abi"] == [
        {
            "type": "function",
            "name": "balanceOf",
            "inputs": [{"name": "owner", "type": "address", "components": None}],
            "outputs": [{"name": "balance", "type": "uint256", "components": None}],
            "stateMutability": "view",
        }
    ]
    for call in transport.calls:
        assert call["timeout"] == 15.0
        assert call["max_body_bytes"] == 2 * 1024 * 1024
    assert [json.loads(call["body"])["method"] for call in transport.calls[:7]] == [
        "eth_chainId",
        "eth_getBlockByNumber",
        "eth_getBlockByNumber",
        "eth_getBlockByNumber",
        "eth_getCode",
        "eth_getStorageAt",
        "eth_getBlockByNumber",
    ]
    assert transport.calls[-1]["url"].startswith(
        "https://sourcify.dev/server/v2/contract/1/"
    )
    assert transport.calls[-1]["headers"] == {
        "Accept": "application/json",
        "User-Agent": transport.calls[-1]["headers"]["User-Agent"],
    }

    stored = load_resolution_record(
        record["resolution_digest"],
        session_id="session-a",
        env=_env(tmp_path),
        validator=validate_resolution_record,
        digester=resolution_digest,
    )
    assert stored["rpc_url"] == transport.calls[0]["url"] == rpc_origin + (path or "/")
    assert stored["sourcify_target_url"] == transport.calls[-1]["url"]
    assert stored["resolution_digest"] == record["resolution_digest"]


@pytest.mark.parametrize(
    ("method", "reason", "expected_error"),
    [
        ("POST", "FORBIDDEN_DESTINATION", "ENDPOINT_FORBIDDEN"),
        ("POST", "PEER_MISMATCH", "ENDPOINT_FORBIDDEN"),
        ("POST", "INVALID_URL", "ENDPOINT_FORBIDDEN"),
        ("POST", "TIMEOUT", "RPC_UNAVAILABLE"),
        ("GET", "TIMEOUT", "METADATA_UNAVAILABLE"),
    ],
)
def test_resolve_contract_maps_transport_errors_without_exposing_rpc_path(
    tmp_path, method: str, reason: str, expected_error: str
) -> None:
    transport = FakeHttps()

    def request(url: str, **kwargs: Any) -> PublicHttpsResponse:
        if kwargs["method"] == method:
            raise PublicHttpsError(reason)
        return transport(url, **kwargs)

    result = resolve_contract(
        _args(rpc_url="https://rpc.example:8443/private-path"),
        SimpleNamespace(session_id="session-a", env=_env(tmp_path)),
        https_request=request,
    )

    assert result["ok"] is False
    assert result["error"]["code"] == expected_error
    assert result["error"]["details"]["reason"] == reason
    assert result["error"]["retryable"] is False
    assert "private-path" not in json.dumps(result)


def test_resolution_digest_excludes_display_only_sources(tmp_path) -> None:
    result = resolve_contract(
        _args(),
        SimpleNamespace(session_id="session-a", env=_env(tmp_path)),
        https_request=FakeHttps(),
    )
    record = load_resolution_record(
        result["data"]["resolution_digest"],
        session_id="session-a",
        env=_env(tmp_path),
        validator=validate_resolution_record,
        digester=resolution_digest,
    )
    changed = dict(record)
    changed["explorer_contract_url"] = "https://another.example/address"
    changed["research_source_urls"] = ["https://another.example/research"]
    changed["verification_statement"] = "Display text"

    assert resolution_digest(changed) == record["resolution_digest"]
    changed["sourcify_target_match"] = "match"
    assert resolution_digest(changed) != record["resolution_digest"]


def test_resolver_uses_typed_persistence_failure_reason(tmp_path, monkeypatch) -> None:
    def fail_save(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise SessionRecordError("changed wording", reason="size_limit")

    monkeypatch.setattr(resolution_module, "save_resolution_record", fail_save)

    result = resolve_contract(
        _args(),
        SimpleNamespace(session_id="session-a", env=_env(tmp_path)),
        https_request=FakeHttps(),
    )

    assert result["error"]["code"] == "RESULT_TOO_LARGE"


def test_runtime_helpers_load_call_select_and_revalidate(tmp_path) -> None:
    context = SimpleNamespace(session_id="session-a", env=_env(tmp_path))
    result = resolve_contract(_args(), context, https_request=FakeHttps())
    record = load_resolution(result["data"]["resolution_digest"], context)

    assert function_by_signature(record, "balanceOf(address)").name == "balanceOf"
    with pytest.raises(ResolutionFailure) as unavailable_function:
        function_by_signature(record, "allowance(address,address)")
    assert unavailable_function.value.code == "FUNCTION_UNAVAILABLE"
    assert rpc_call(record, "eth_chainId", [], https_request=FakeHttps()) == "0x1"
    assert revalidate_resolution(record, https_request=FakeHttps()) == {
        "block_number": "16",
        "block_hash": _LATEST_HASH,
    }

    with pytest.raises(ResolutionFailure) as lineage_error:
        revalidate_resolution(
            record,
            https_request=FakeHttps(target_code="0x6002"),
        )
    assert lineage_error.value.code == "STALE_RESOLUTION"

    with pytest.raises(ResolutionFailure) as block_error:
        revalidate_resolution(
            record,
            https_request=FakeHttps(stale_recheck=True),
        )
    assert block_error.value.code == "STALE_BLOCK"


def test_rpc_simulation_error_is_typed(tmp_path) -> None:
    context = SimpleNamespace(session_id="session-a", env=_env(tmp_path))
    result = resolve_contract(_args(), context, https_request=FakeHttps())
    record = load_resolution(result["data"]["resolution_digest"], context)

    class SimulationErrorHttps(FakeHttps):
        def __call__(self, url: str, **kwargs: Any) -> PublicHttpsResponse:
            if kwargs.get("body"):
                request = json.loads(kwargs["body"])
                if request["method"] == "eth_call":
                    return PublicHttpsResponse(
                        status=200,
                        headers={},
                        body=json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": request["id"],
                                "error": {"code": 3, "message": "execution reverted"},
                            }
                        ).encode(),
                    )
            return super().__call__(url, **kwargs)

    with pytest.raises(ResolutionFailure) as reverted:
        rpc_call(record, "eth_call", [], https_request=SimulationErrorHttps())
    assert reverted.value.code == "SIMULATION_REVERTED"


def test_resolve_contract_records_eip1967_implementation(tmp_path) -> None:
    result = resolve_contract(
        _args(),
        SimpleNamespace(session_id="session-a", env=_env(tmp_path)),
        https_request=FakeHttps(implementation=True),
    )

    assert result["ok"] is True
    assert result["data"]["proxy_kind"] == "eip1967"
    assert result["data"]["implementation_address"] == _IMPLEMENTATION
    assert result["data"]["abi_address"] == _IMPLEMENTATION


@pytest.mark.parametrize(
    ("transport", "expected_error"),
    [
        (FakeHttps(duplicate_abi=True), "ABI_INVALID"),
        (FakeHttps(stale_recheck=True), "STALE_BLOCK"),
        (FakeHttps(sourcify_status=404), "CONTRACT_NOT_VERIFIED"),
        (FakeHttps(metadata_chain_id=1), "METADATA_UNAVAILABLE"),
        (FakeHttps(metadata_chain_id="01"), "METADATA_UNAVAILABLE"),
        (
            FakeHttps(metadata_address="0x" + "ab" * 20),
            "METADATA_UNAVAILABLE",
        ),
        (FakeHttps(genesis_parent_hash="0x00"), "RPC_UNAVAILABLE"),
        (
            FakeHttps(genesis_parent_hash="0x" + "11" * 32),
            "CHAIN_IDENTITY_MISMATCH",
        ),
    ],
)
def test_resolve_contract_rejects_invalid_verification(
    tmp_path, transport: FakeHttps, expected_error: str
) -> None:
    result = resolve_contract(
        _args(),
        SimpleNamespace(session_id="session-a", env=_env(tmp_path)),
        https_request=transport,
    )

    assert result["ok"] is False
    assert result["state"] == "failed"
    assert result["error"]["code"] == expected_error
    assert result["error"]["retryable"] is False
