import json
from pathlib import Path
import sys

chain = json.loads(Path("networks/rill/chain.json").read_text())
status = json.loads(Path("status.json").read_text())["result"]
network = status["node_info"]["network"]
if network != chain["chain_id"]:
    raise SystemExit("snapshot is from another network")
height = int(status["sync_info"]["latest_block_height"])
version = f"{sys.version_info.major}.{sys.version_info.minor}"
print(json.dumps({"network": network, "height": height, "python": version}))
