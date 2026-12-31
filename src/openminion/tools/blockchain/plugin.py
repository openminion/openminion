from __future__ import annotations

from importlib import metadata

from openminion.modules.tool.contracts.dependencies import (
    ToolDependencyDecl,
    ToolDependencyProbeContext,
    ToolDependencySetupHint,
    ToolDependencyStatus,
)
from openminion.modules.tool.registry import ToolRegistry, ToolSpec

from .debug import debug_blockchain
from .debug_schemas import DebugArgs
from .confirmation import build_policy_confirmation_preview
from .resolved_schemas import ResolveContractArgs
from .resolution import resolve_contract
from .runtime import inspect_blockchain, prepare_transaction, send_transaction
from .schemas import InspectArgs, PrepareArgs, SendPreparedTransactionArgs

BLOCKCHAIN_INSPECT_DESCRIPTION = (
    "Use action chain_summary for the configured network's chain ID and latest "
    "block height. Read blockchain state without signing or sending. For a contract candidate "
    "discovered through research, first use blockchain.resolve_contract, then use "
    "action resolved_contract_call with its resolution digest. Contract ABI, balance, "
    "bytecode, transaction, and receipt actions use the configured network. When "
    "asked to verify a receipt, use action receipt even if a prior send returned "
    "receipt status. Use blockchain.debug only for raw calldata, reverts, or event "
    "decoding."
)
BLOCKCHAIN_DEBUG_DESCRIPTION = (
    "Decode EVM calldata or revert data offline. Simulating a call or decoding "
    "events from one transaction receipt requires a configured network. Read-only; "
    "never signs or sends. For receipt status, use blockchain.inspect with action "
    "receipt."
)
BLOCKCHAIN_PREPARE_DESCRIPTION = (
    "Prepare but do not send an unsigned transaction or contract write. For a "
    "researched contract, use kind resolved_contract_call with its resolution digest, "
    "exact function signature, arguments, value, and postconditions. Explicit "
    "transaction and ABI requests use the configured network. Simulates the write "
    "and returns a digest. Not for read-only quotes; never sends."
)
BLOCKCHAIN_SEND_DESCRIPTION = (
    "Use when asked to send a previously prepared transaction. Requires exact "
    "one-time operator approval, then revalidates, signs, and broadcasts once. "
    "No arguments are needed for the latest preparation in this session; pass a "
    "preparation_digest only to select an earlier preparation. On a send request, "
    "invoke this tool without modifying, comparing, or substituting preparations."
)
BLOCKCHAIN_RESOLVE_DESCRIPTION = (
    "Validate one EVM contract candidate that you already researched so it can be "
    "read or prepared without a configured network. Supply its public RPC, expected "
    "chain identity, address, and source URLs. This tool uses the fixed official "
    "Sourcify v2 lookup to verify ABI and runtime bytecode. It verifies and stores "
    "facts; it does not search, choose candidates, retry, send a transaction, or "
    "prove that a deployment is official."
)

_WEB3_SETUP_HINT = ToolDependencySetupHint(
    platform="any",
    label="Install OpenMinion blockchain support",
    command=("python", "-m", "pip", "install", "openminion[blockchain]"),
    official_url="https://web3py.readthedocs.io/en/stable/quickstart.html",
    note="Installs the optional Web3.py dependency.",
)


def _probe_web3(
    _context: ToolDependencyProbeContext,
) -> ToolDependencyStatus:
    try:
        version = metadata.version("web3")
    except metadata.PackageNotFoundError:
        return ToolDependencyStatus(
            dependency_id="python:web3",
            state="missing",
            reason_code="python_package_not_found",
            message="python:web3 is not available",
            setup_hints=(_WEB3_SETUP_HINT,),
        )
    return ToolDependencyStatus(
        dependency_id="python:web3",
        state="ready",
        version=version,
        message="python:web3 is ready",
    )


WEB3_DEPENDENCY = ToolDependencyDecl(
    dependency_id="python:web3",
    probe=_probe_web3,
    preflight=_probe_web3,
    setup_hints=(_WEB3_SETUP_HINT,),
)


def register(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="blockchain.resolve_contract",
            args_model=ResolveContractArgs,
            min_scope="READ_ONLY",
            handler=resolve_contract,
            dangerous=False,
            idempotent=True,
            tags=("blockchain", "read_only", "resolve"),
            capabilities=("blockchain", "read_only", "resolve"),
            dependencies=(WEB3_DEPENDENCY,),
        )
    )
    registry.register(
        ToolSpec(
            name="blockchain.debug",
            args_model=DebugArgs,
            min_scope="READ_ONLY",
            handler=debug_blockchain,
            dangerous=False,
            idempotent=True,
            tags=("blockchain", "read_only", "debug"),
            capabilities=("blockchain", "read_only", "debug"),
            dependencies=(WEB3_DEPENDENCY,),
        )
    )
    registry.register(
        ToolSpec(
            name="blockchain.inspect",
            args_model=InspectArgs,
            min_scope="READ_ONLY",
            handler=inspect_blockchain,
            dangerous=False,
            idempotent=True,
            tags=("blockchain", "read_only"),
            capabilities=("blockchain", "read_only"),
            dependencies=(WEB3_DEPENDENCY,),
        )
    )
    registry.register(
        ToolSpec(
            name="blockchain.prepare_transaction",
            args_model=PrepareArgs,
            min_scope="READ_ONLY",
            handler=prepare_transaction,
            dangerous=False,
            idempotent=True,
            tags=("blockchain", "transaction"),
            capabilities=("blockchain", "transaction"),
            dependencies=(WEB3_DEPENDENCY,),
        )
    )
    registry.register(
        ToolSpec(
            name="blockchain.send_transaction",
            args_model=SendPreparedTransactionArgs,
            min_scope="POWER_USER",
            handler=send_transaction,
            dangerous=True,
            idempotent=False,
            tags=("blockchain", "transaction", "financial"),
            capabilities=("blockchain", "transaction", "financial"),
            dependencies=(WEB3_DEPENDENCY,),
            confirmation_preview=build_policy_confirmation_preview,
        )
    )


__all__ = [
    "BLOCKCHAIN_DEBUG_DESCRIPTION",
    "BLOCKCHAIN_INSPECT_DESCRIPTION",
    "BLOCKCHAIN_PREPARE_DESCRIPTION",
    "BLOCKCHAIN_RESOLVE_DESCRIPTION",
    "BLOCKCHAIN_SEND_DESCRIPTION",
    "WEB3_DEPENDENCY",
    "register",
]
