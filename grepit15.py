import subprocess
# execution entry request -> where? find build_execution_entry_request consumer
out = subprocess.run(['grep','-rln','-e','build_execution_entry_request',
                      r'C:\Users\Asus\AppData\Local\Temp\openminion\src\openminion\modules\brain'],
                     capture_output=True, text=True)
print(out.stdout)
