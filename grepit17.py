import subprocess
# The authoritative per-turn boundary: build_runtime_tool_specs filters via
# is_tool_allowed (permission allowlist) AND schema availability. Need to know
# how to distinguish "unknown name" (no schema, not in catalog) from "denied by
# permission" (is_tool_allowed False). Check collect_runtime_tool_schemas.
out = subprocess.run(['grep','-n','-e','def collect_runtime_tool_schemas','-e','def collect_runtime_tool_names',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\loop\tools\runtime.py'],
                     capture_output=True, text=True)
print(out.stdout)
