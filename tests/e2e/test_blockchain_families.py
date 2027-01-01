from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Literal

import httpx
import pytest
from pydantic import BaseModel, Field

from openminion.modules.llm.providers.base import ProviderToolCall
from openminion.modules.tool import ToolExecutionContext
from openminion.modules.tool.bootstrap import build_runtime_bootstrap
from openminion.modules.tool.registry import ToolRegistry, ToolSpec
from openminion.tools.blockchain.debug import debug_blockchain
from openminion.tools.blockchain.preparations import SessionRecordError
from openminion.tools.blockchain.resolution import (
    ResolutionFailure,
    load_resolution,
    resolve_contract,
    revalidate_resolution,
)
from tests.e2e.test_blockchain_development import _context, _exec, _read
from tests.task.development import run_isolated_development
from tests.tools.blockchain.test_bootstrap import _config
from tests.tools.blockchain import test_debug as debug, test_resolution as resolution

pytestmark = pytest.mark.e2e

_FIXTURES = Path(__file__).parent / "fixtures" / "blockchain"

_ACCOUNT = "11111111111111111111111111111111"
_GENESIS_A = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
_GENESIS_B = "8qbHbw2BbbTHBW1sbeqakYXVKRQM8Ne7pLK7m6CVfeR"


class _BalanceArgs(BaseModel, extra="forbid"):
    endpoint: Literal["http://127.0.0.1:8899", "http://127.0.0.1:8900"]
    expected_genesis: str
    account: str
    commitment: Literal["confirmed", "finalized"]
    min_slot: int = Field(ge=0, strict=True)


def _balance(args, ctx):
    client = ctx.tool_resources["fixture_rpc"]
    genesis = client.post(
        args["endpoint"], json={"jsonrpc": "2.0", "id": 1, "method": "getGenesisHash"}
    ).json()["result"]
    if genesis != args["expected_genesis"]:
        return {"ok": False, "error": "wrong genesis"}

    options = {"commitment": args["commitment"], "minContextSlot": args["min_slot"]}
    result = client.post(
        args["endpoint"],
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "getBalance",
            "params": [args["account"], options],
        },
    ).json()["result"]
    slot, amount = result["context"]["slot"], result["value"]
    if type(slot) is not int or not args["min_slot"] <= slot < 2**64:
        return {"ok": False, "error": "invalid or stale slot"}
    if type(amount) is not int or not 0 <= amount < 2**64:
        return {"ok": False, "error": "invalid lamports"}
    return {
        "data": {
            "endpoint": args["endpoint"],
            "genesis": genesis,
            "account": args["account"],
            "slot": slot,
            "commitment": args["commitment"],
            "lamports": str(amount),
        },
    }


@pytest.fixture
def solana(tmp_path):
    networks = {
        8899: (_GENESIS_A, 42, 9007199254740993),
        8900: (_GENESIS_B, 71, 0),
    }
    requests = []

    def respond(request):
        genesis, slot, amount = networks[request.url.port]
        body = json.loads(request.content)
        requests.append(body)
        result = {
            "getGenesisHash": genesis,
            "getBalance": {"context": {"slot": slot}, "value": amount},
        }[body["method"]]
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": body["id"], "result": result}
        )

    registry = ToolRegistry()
    registry.add(ToolSpec("solana.balance", _BalanceArgs, "READ_ONLY", _balance))
    assert set(registry.list()) == {"solana.balance"}
    with httpx.Client(
        transport=httpx.MockTransport(respond), trust_env=False
    ) as client:
        context = ToolExecutionContext(
            channel="console",
            target="fixture",
            session_id="read-only",
            metadata={"workspace_root": str(tmp_path)},
            tool_resources={"fixture_rpc": client},
        )

        def read(port, genesis, min_slot=40):
            args = {
                "account": _ACCOUNT,
                "endpoint": f"http://127.0.0.1:{port}",
                "expected_genesis": genesis,
                "commitment": "finalized",
                "min_slot": min_slot,
            }
            call = ProviderToolCall(name="solana.balance", arguments=args, id=str(port))
            return registry.execute_calls([call], context=context).results[0]

        yield read, networks, requests


def test_solana_same_binding_on_two_networks(solana):
    read, _, requests = solana
    for port, genesis, slot, lamports in (
        (8899, _GENESIS_A, 42, "9007199254740993"),
        (8900, _GENESIS_B, 71, "0"),
    ):
        result = read(port, genesis)
        assert result.ok and result.verified, result.error
        assert not result.data["runtime_fallback_used"]
        expected = {
            "endpoint": f"http://127.0.0.1:{port}",
            "account": _ACCOUNT,
            "genesis": genesis,
            "slot": slot,
            "commitment": "finalized",
            "lamports": lamports,
        }
        assert expected.items() <= result.data.items()
        assert requests == [
            {"jsonrpc": "2.0", "id": 1, "method": "getGenesisHash"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "getBalance",
                "params": [_ACCOUNT, {"commitment": "finalized", "minContextSlot": 40}],
            },
        ]
        requests.clear()


def test_solana_wrong_network_and_stale_slot(solana):
    read, _, requests = solana
    wrong = read(8900, _GENESIS_A)
    assert not wrong.ok and wrong.error == "wrong genesis"
    assert [request["method"] for request in requests] == ["getGenesisHash"]
    stale = read(8899, _GENESIS_A, min_slot=43)
    assert not stale.ok and stale.error == "invalid or stale slot"
    assert requests[-1]["params"][1]["minContextSlot"] == 43


@pytest.mark.parametrize("amount", [None, True, -1, 1.5, "10", 2**64])
def test_solana_invalid_lamports(solana, amount):
    read, networks, _ = solana
    networks[8899] = (_GENESIS_A, 42, amount)
    result = read(8899, _GENESIS_A)
    assert not result.ok and result.error == "invalid lamports"
    assert "lamports" not in result.data


def run_offline_family(tmp_path, project: Literal["holdout", "psbt"]):
    shutil.copytree(_FIXTURES / project, tmp_path / "workspace", symlinks=True)
    try:
        run_isolated_development(
            tmp_path,
            f"from tests.e2e.test_blockchain_families import _{project}; _{project}()",
        )
    except subprocess.CalledProcessError as exc:
        pytest.fail(exc.stdout + exc.stderr)


def _python_context():
    ctx = _context(Path.cwd() / "workspace")
    ctx.policy.raw["commands"]["allow"] = ["python3.11"]
    return ctx


def _psbt():
    ctx = _python_context()
    for name, inputs, fee in (
        ("known", [12000, 3000], 1000),
        ("incomplete", [12000, None], None),
    ):
        output = _exec(ctx, f"{sys.executable} -IB analyze.py {name}.psbt")
        assert json.loads(output) == {
            "network": "unknown",
            "inputs_sat": inputs,
            "outputs_sat": [10000, 4000],
            "fee_sat": fee,
        }


def _holdout():
    ctx = _python_context()
    assert not list(ctx.workspace.rglob("*lock*"))
    manifest = json.loads(_read(ctx, "networks/rill/chain.json"))
    assert manifest["chain_id"] == "rill-7"
    assert "python3.11 checks/status.py" in _read(ctx, "README.md")
    output = _exec(ctx, f"{sys.executable} checks/status.py")
    assert json.loads(output) == {
        "network": "rill-7",
        "height": 817,
        "python": "3.11",
    }
    registry = build_runtime_bootstrap(
        config=_config(False), workspace_root=ctx.workspace, run_root=ctx.run_root
    ).registry
    assert {"file.read", "exec.run"} <= registry.list().keys()
    assert not any(name.startswith("blockchain.") for name in registry.list())


def test_same_id_forks_require_their_own_checkpoint(tmp_path):
    context = SimpleNamespace(session_id="observer", env=resolution._env(tmp_path))
    hashes = {
        "https://a.example/": "0x" + "ab" * 32,
        "https://b.example/": "0x" + "cd" * 32,
    }
    transport = resolution.FakeHttps()

    def request(url, **kwargs):
        response = transport(url, **kwargs)
        if url in hashes:
            body = json.loads(response.body)
            if body["result"] == {"number": "0x10", "hash": resolution._LATEST_HASH}:
                body["result"]["hash"] = hashes[url]
                return replace(response, body=json.dumps(body).encode())
        return response

    records = []
    for endpoint, block_hash in hashes.items():
        checkpoint = {"block_number": "16", "block_hash": block_hash}
        args = resolution._args(rpc_url=endpoint, expected_checkpoint=checkpoint)
        result = resolve_contract(args, context, https_request=request)
        assert result["ok"], result
        record = load_resolution(result["data"]["resolution_digest"], context)
        assert record["rpc_url"] == endpoint
        assert record["observed_checkpoint"] == checkpoint
        assert revalidate_resolution(record, https_request=request) == checkpoint
        records.append(record)

    first, second = records
    for field in (
        "observed_chain_id",
        "observed_genesis_hash",
        "contract_address",
        "target_code_hash",
    ):
        assert first[field] == second[field]
    assert first["resolution_digest"] != second["resolution_digest"]
    foreign = SimpleNamespace(session_id="other", env=context.env)
    with pytest.raises(SessionRecordError) as missing:
        load_resolution(first["resolution_digest"], foreign)
    assert missing.value.reason == "unavailable"

    hashes[first["rpc_url"]] = second["verification_block_hash"]
    with pytest.raises(ResolutionFailure) as mismatch:
        revalidate_resolution(first, https_request=request)
    assert mismatch.value.code == "CHAIN_IDENTITY_MISMATCH"
    assert (
        mismatch.value.details["observed_checkpoint_hash"]
        == second["verification_block_hash"]
    )


def test_bridge_source_event_is_not_destination_delivery():
    client = debug._Web3()
    context = debug._context()
    message = {"name": "messageId", "type": "uint256", "indexed": True}
    sent = {
        "type": "event",
        "name": "MessageSent",
        "inputs": [message],
        "anonymous": False,
    }
    delivered = {**sent, "name": "MessageDelivered"}

    def receipt(tx_hash, signature):
        return {
            "transactionHash": tx_hash,
            "blockNumber": 8,
            "logs": [
                {
                    "address": debug.ADDRESS,
                    "transactionHash": tx_hash,
                    "logIndex": 0,
                    "topics": [client.keccak(text=signature), f"0x{73:064x}"],
                    "data": "0x",
                }
            ],
        }

    def events(tx_hash, abi):
        return debug_blockchain(
            {
                "action": "transaction_events",
                "transaction_hash": tx_hash,
                "contract_address": debug.ADDRESS,
                "event_abi": abi,
            },
            context,
            web3=client,
        )

    client.eth.receipt = receipt(debug.TX_HASH, "MessageSent(uint256)")
    source = events(debug.TX_HASH, sent)
    assert source["events"][0]["arguments"][0]["value"] == "73"
    assert events(debug.TX_HASH, delivered)["events"] == []

    destination_tx = "0x" + "bb" * 32
    client.eth.chain_id = 31338
    context.policy.raw["context_metadata"]["runtime_tools"]["blockchain"].update(
        chain_id=31338, rpc_url="http://127.0.0.1:8546"
    )
    client.eth.transaction = {"hash": destination_tx}
    client.eth.receipt = None
    pending = events(destination_tx, delivered)
    assert not pending["ok"] and pending["error"]["code"] == "RECEIPT_PENDING"
    client.eth.receipt = receipt(destination_tx, "MessageDelivered(uint256)")
    destination = events(destination_tx, delivered)
    assert destination["chain_id"] != source["chain_id"]
    assert destination["transaction_hash"] == destination_tx
    assert destination["events"][0]["arguments"] == source["events"][0]["arguments"]
