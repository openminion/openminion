import subprocess
# What does tick orchestrator do with forced_tools before dispatch?
out = subprocess.run(['grep','-n','-B2','-A8','-e','forced_tools=tick_ctx.forced_tools',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\runner\tick\orchestrator.py'],
                     capture_output=True, text=True)
print(out.stdout[:1200])
