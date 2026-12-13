import subprocess
out = subprocess.run(['grep','-rln','-e','resolve_forced_tool','-e','forced_tool_missing_args',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion'],
                     capture_output=True, text=True)
print(out.stdout)
