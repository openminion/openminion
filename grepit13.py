import subprocess
out = subprocess.run(['grep','-rn','-e','_resolve_forced_tool_command','-e','resolve_forced_tool_command',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\loop\entry.py',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\loop\orchestration.py',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\runner\tick\orchestrator.py'],
                     capture_output=True, text=True)
print(out.stdout)
