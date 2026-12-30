"""Repository-led repairs in the isolated development parent."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import tomllib

import pytest

from openminion.base.runtime.runners import LocalRunner
from openminion.modules.task.project import run_project_verification_commands
from openminion.modules.tool.runtime import RuntimeContext
from openminion.modules.tool.runtime.policy import Policy
from openminion.tools.exec.handlers import _h_exec_run
from openminion.tools.file.constants import FILE_MAX_READ_CHARS
from openminion.tools.file.plugin import _h_edit_file, _h_read_file
from tests.task.development import run_isolated_development

pytestmark = pytest.mark.e2e
FIXTURES = Path(__file__).parent / "fixtures/blockchain/development"


def _compiler(version):
    path = shutil.which("solc")
    if not path:
        raise FileNotFoundError(f"Offline build requires solc {version} on PATH")
    return path


def test_missing_compiler_reports_pin(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    pin = tomllib.loads((FIXTURES / "vault/foundry.toml").read_text())
    with pytest.raises(FileNotFoundError, match=r"solc 0\.8\.30 on PATH"):
        _compiler(pin["profile"]["default"]["solc"])
    assert not list(tmp_path.iterdir())


def run_offline_development(tmp_path, project):
    assert project in {"vault", "sdk"}
    with TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory)
        workspace = shutil.copytree(
            FIXTURES / project, root / "workspace", symlinks=True
        )
        tools = root / "bin"
        tools.mkdir()
        executable = "forge" if project == "vault" else "node"
        binary = shutil.which(executable)
        assert binary, f"Missing offline tool: {executable}"
        (tools / executable).symlink_to(Path(binary).resolve())
        if project == "vault":
            pin = tomllib.loads((workspace / "foundry.toml").read_text())
            shutil.copy2(_compiler(pin["profile"]["default"]["solc"]), tools / "solc")
        else:
            tsc = shutil.which("tsc")
            assert tsc, "Missing offline TypeScript compiler: tsc"
            package = Path(tsc).resolve().parents[1]
            metadata = json.loads((package / "package.json").read_text())
            manifest = json.loads((workspace / "package.json").read_text())
            assert metadata["name"] == "typescript"
            assert metadata["version"] == manifest["devDependencies"]["typescript"]
            for name in ("bin", "lib"):
                source = package / name
                assert not source.is_symlink(), source
                shutil.copytree(source, root / "typescript" / name, symlinks=True)
        try:
            result = run_isolated_development(
                root, f"from {__name__} import _{project}; _{project}()"
            )
        except subprocess.CalledProcessError as exc:
            pytest.fail(exc.stdout + exc.stderr)
        print(result.stdout)
    assert not root.exists()


def _context(workspace):
    return RuntimeContext(
        workspace=workspace,
        run_root=workspace.parent,
        scope="WRITE_SAFE",
        confirm=False,
        sandbox_runner=LocalRunner(),
        policy=Policy(
            raw={
                "workspace_root": str(workspace),
                "paths": {
                    "read_allow": [str(workspace)],
                    "write_allow": [str(workspace)],
                },
                "commands": {"mode": "allowlist", "allow": ["node", "forge", "solc"]},
            }
        ),
    )


def _read(ctx, path):
    content = ""
    while True:
        part = _h_read_file(
            {"path": path, "max_chars": FILE_MAX_READ_CHARS, "offset": len(content)},
            ctx,
        )
        assert part["ok"], part
        content += part["content"]
        if not part["truncated"]:
            return content


def _edit(ctx, path, old, new):
    result = _h_edit_file(
        {
            "path": path,
            "operations": [{"op": "replace", "old_text": old, "new_text": new}],
        },
        ctx,
    )
    assert result["ok"], result


def _exec(ctx, command, exit_code=0):
    result = _h_exec_run({"command": command, "host": "sandbox", "timeout_s": 20}, ctx)
    assert result["exit_code"] == exit_code, result
    return result["stdout"]


def _verify(ctx, *commands):
    checks = run_project_verification_commands(commands, workspace=ctx.workspace)
    for check in checks:
        assert check.exit_code == 0, check
    return checks[-1].summary


def _changes(ctx, project):
    outputs = ("out/", "cache/") if project == "vault" else ("dist/",)

    def inventory(root):
        files = {}
        for file in root.rglob("*"):
            path = file.relative_to(root).as_posix()
            if path.startswith(outputs) or (
                project == "vault" and path == "local.json"
            ):
                continue
            if file.is_symlink():
                files[path] = file.readlink()
            elif file.is_file():
                files[path] = file.read_bytes()
        return files

    before = inventory(FIXTURES / project)
    after = inventory(ctx.workspace)
    paths = {
        path
        for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    }
    print("Changed:", sorted(paths))
    return paths


def _trace_location(ctx, trace):
    artifact = json.loads(_read(ctx, "out/Vault.sol/Vault.json"))
    runtime = bytes.fromhex(artifact["deployedBytecode"]["object"][2:])
    frame = trace.get("frame")
    if not frame or hashlib.sha256(runtime).hexdigest() != trace["runtime_sha256"]:
        return None
    assert artifact["metadata"]["compiler"]["version"] == trace["compiler"]
    assert runtime[frame["pc"]] == frame["op"] == 0xFD
    _exec(
        ctx,
        "../bin/forge test --offline --use ../bin/solc --match-test testFullWithdrawal --debug --dump local.json",
    )
    dump = json.loads(_read(ctx, "local.json"))
    _, call, caller = dump["debug_arena"]
    assert call["address"] == frame["address"] and call["calldata"] == frame["calldata"]
    assert call["steps"][-1]["pc"] == frame["pc"]
    assert caller["steps"][-1]["returndata"] == trace["returndata"]
    sources = dump["contracts"]["sources"]
    (build,) = sources["artifacts_by_name"][frame["contract"]]
    index = build["pc_ic_map_runtime"][str(frame["pc"])]
    span = build["source_map_runtime"][index]
    source = sources["sources_by_id"][build["build_id"]][str(span["index"])]
    assert source["source"] == _read(ctx, source["path"])
    line = source["source"].encode()[: span["offset"]].count(b"\n") + 1
    return f"{source['path']}:{line}"


def _vault():
    from openminion.tools.blockchain.debug import debug_blockchain
    from tests.tools.blockchain.test_debug import _context as debug_context

    ctx = _context(Path.cwd() / "workspace")
    guide = _read(ctx, "AGENTS.md")
    pin = tomllib.loads(_read(ctx, "foundry.toml"))["profile"]["default"]
    assert "1.7.1" in _exec(ctx, "../bin/forge --version")
    assert pin["solc"] in _exec(ctx, "../bin/solc --version")
    command = "forge test --offline --use ../bin/solc -vvvvv"
    assert command in guide and pin["offline"]
    command = "../bin/" + command
    failure = _exec(ctx, command, exit_code=1)
    assert "[FAIL: insufficient balance] testFullWithdrawal" in failure, failure
    assert "[PASS] testOverdraftPreservesBalance" in failure
    trace = json.loads(_read(ctx, "trace.json"))
    decoded = debug_blockchain(
        {"action": "decode_revert", "data": trace["returndata"]},
        debug_context(network=False),
    )
    assert decoded["revert"]["reason"] == "insufficient balance"
    assert _trace_location(ctx, {}) is None
    location = _trace_location(ctx, trace)
    assert location == "contracts/Vault.sol:12" and location in failure
    source = "contracts/Vault.sol"
    assert "amount < balances[msg.sender]" in _read(ctx, source)
    _edit(ctx, source, "amount < balances", "amount <= balances")
    passed = _exec(ctx, command)
    assert "[PASS] testFullWithdrawal" in passed
    assert "[PASS] testZeroValueChangesAllowance" in passed
    assert "[PASS] testOverdraftPreservesBalance" in _verify(ctx, command)
    assert _trace_location(ctx, trace) is None
    assert _changes(ctx, "vault") == {source}


def _sdk():
    # Homebrew Node otherwise reads the host OpenSSL configuration at startup.
    os.environ["OPENSSL_CONF"] = os.devnull
    ctx = _context(Path.cwd() / "workspace")
    manifest = json.loads(_read(ctx, "package.json"))
    assert "little-endian" in _read(ctx, "AGENTS.md")
    assert (
        _exec(ctx, "../bin/node --version").strip() == "v" + manifest["engines"]["node"]
    )
    assert manifest["devDependencies"]["typescript"] in _exec(
        ctx, "../bin/node ../typescript/bin/tsc --version"
    )
    build = "../bin/" + manifest["scripts"]["build"]
    test = "../bin/" + manifest["scripts"]["test"]
    _exec(ctx, build)
    failure = _exec(ctx, test, exit_code=1)
    assert "9007199254740993n" in failure and "ERR_ASSERTION" in failure, failure
    source = "lib/account.ts"
    assert "getBigUint64(64)" in _read(ctx, source)
    _edit(ctx, source, "getBigUint64(64)", "getBigUint64(64, true)")
    _exec(ctx, build)
    passed = _exec(ctx, test)
    assert (
        "decodes the token amount" in passed and "rejects a truncated amount" in passed
    )
    assert _changes(ctx, "sdk") == {source}
    tests = "checks/account.test.js"
    _edit(ctx, tests, "import { readAmount }", "import { formatAmount, readAmount }")
    _edit(
        ctx,
        tests,
        'test("rejects',
        """test("formats base units exactly", () => {
  assert.equal(formatAmount(0n, 6), "0.000000");
  assert.equal(formatAmount(9007199254740993n, 6), "9007199254.740993");
  assert.equal(formatAmount(12n, 0), "12");
});

test("rejects""",
    )
    assert "formatAmount" in _exec(ctx, test, exit_code=1)
    _edit(
        ctx,
        source,
        "export function readAmount",
        """export function formatAmount(amount: bigint, decimals: number): string {
  if (decimals === 0) return amount.toString();
  const digits = amount.toString().padStart(decimals + 1, "0");
  return digits.slice(0, -decimals) + "." + digits.slice(-decimals);
}

export function readAmount""",
    )
    assert "formats base units exactly" in _verify(ctx, build, test)
    assert _changes(ctx, "sdk") == {source, tests}


def test_node_and_indexer_evidence(tmp_path):
    from openminion.tools.blockchain.debug_results import SimulateCallResult
    from openminion.tools.blockchain.runtime import _receipt_from_mapping

    shutil.copy(FIXTURES / "observations.json", tmp_path)
    facts = json.loads(_read(_context(tmp_path), "observations.json"))
    node, indexer, prior, replica = (
        facts[key] for key in ("node", "indexer", "prior", "replica")
    )
    assert (
        node["genesis"] == indexer["genesis"] == prior["genesis"] == replica["genesis"]
    )
    assert (
        prior["observed_at"]
        < node["observed_at"]
        == indexer["observed_at"]
        == replica["observed_at"]
    )
    assert node["blocks"][str(indexer["height"])] == indexer["hash"]
    assert node["head"] - indexer["height"] == 3
    assert replica["head"] < indexer["height"] < replica["sync_target"] == node["head"]

    request, receipt = facts["request"], facts["receipt"]
    assert request["history_height"] < node["available_from"]
    assert indexer["height"] < receipt["blockNumber"] == prior["height"]
    canonical = node["blocks"][str(receipt["blockNumber"])]
    assert prior["hash"] != canonical == receipt["blockHash"]
    observed = _receipt_from_mapping(
        request["chain_id"], request["transaction"], receipt
    )
    simulation = SimulateCallResult.model_validate(facts["simulation"])
    assert simulation.data.chain_id == str(observed["chain_id"])
    assert simulation.data.resolved_block_hash is None
    assert simulation.state == "succeeded" and observed["state"] == "reverted"
