import subprocess
out = subprocess.run(['grep','-n','-e','collect_runtime_tool_schemas','-e','collect_runtime_tool_names',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\loop\tools\runtime.py'],
                     capture_output=True, text=True)
print(out.stdout[:800])
