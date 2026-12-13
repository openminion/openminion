import subprocess
out = subprocess.run(['grep','-rn','-e','resolve_forced_tool_command','-e','forced_tool_unavailable',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\runner',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\loop'],
                     capture_output=True, text=True)
print(out.stdout)
