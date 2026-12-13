import subprocess
# delegate is invoked as self._resolve_forced_tool_name via getattr on runner.
# Find state-machine states referencing it via string
out = subprocess.run(['grep','-rn','-e','_resolve_forced_tool_name','-e','resolve_forced_tool_command',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\states'],
                     capture_output=True, text=True)
print("states:", out.stdout[:500])
out2 = subprocess.run(['grep','-rln','-e','_resolve_forced_tool_name',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion'],
                     capture_output=True, text=True)
print(out2.stdout)
