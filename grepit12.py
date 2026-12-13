import subprocess
# delegates map names onto BrainRunner; the runner resolves via __getattr__?
# Search how _resolve_forced_tool_name is invoked dynamically (grep for "resolve_forced" as string in yaml/py)
out = subprocess.run(['grep','-rn','-e','resolve_forced_tool_name','-e','_resolve_forced_tool',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\runner\coordinator.py'],
                     capture_output=True, text=True)
print("coordinator:", out.stdout[:800])
# check runner __getattr__
out2 = subprocess.run(['grep','-n','-e','__getattr__','-e','RUNNER_DELEGATES\[name\]',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain\runner\coordinator.py'],
                     capture_output=True, text=True)
print(out2.stdout)
