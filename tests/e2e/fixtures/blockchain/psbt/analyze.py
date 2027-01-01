from base64 import b64decode
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

try:
    installed = version("embit")
except PackageNotFoundError:
    raise SystemExit("Offline PSBT analysis requires embit==0.8.0") from None
if installed != "0.8.0":
    raise SystemExit(f"Expected embit==0.8.0, found {installed}")

from embit.psbt import PSBT

psbt = PSBT.parse(b64decode(Path(sys.argv[1]).read_bytes().strip(), validate=True))
inputs = [item.utxo.value if item.utxo is not None else None for item in psbt.inputs]
print(
    json.dumps(
        {
            "network": "unknown",
            "inputs_sat": inputs,
            "outputs_sat": [output.value for output in psbt.tx.vout],
            "fee_sat": psbt.fee() if None not in inputs else None,
        }
    )
)
