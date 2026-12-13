import subprocess
out = subprocess.run(['grep','-rn','-e','def is_tool_allowed',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion'],
                     capture_output=True, text=True)
print(out.stdout)
