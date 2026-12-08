from pathlib import Path
import ctypes,subprocess,sys,json,hashlib,shutil
ctypes.CDLL(None).prctl(15,b'NecToF4Tools',0,0,0)
r=Path('/cluster/data/hushantong/ProteinPotts/tmol_fig4_20261208')
target=r/'cache/tools/ninja_pkg';target.parent.mkdir(parents=True,exist_ok=True)
binary=target/'ninja/data/bin/ninja'
if not binary.exists():
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(target),
                    '--report',str(r/'receipts/ninja_pip_report.json'),'ninja==1.13.0'],check=True)
version=subprocess.check_output([str(binary),'--version'],text=True).strip()
record={'version':version,'binary':str(binary),'sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
        'frozen_environment_modified':False,'job_step':True}
(r/'receipts/ninja_dependency.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
