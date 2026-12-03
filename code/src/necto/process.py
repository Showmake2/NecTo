"""Linux CLI identity before model import, preserving the active Python environment."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys

def establish_cli_identity(label="NecToInfer"):
    if not sys.platform.startswith("linux"):return
    if not label.startswith("NecTo") or len(label.encode())>15:raise ValueError("Invalid NecTo process label")
    actual=Path("/proc/self/cmdline").read_bytes().split(b"\0")[0].decode()
    if not Path(actual).name.startswith("NecTo"):
        runtime=Path(os.environ.get("NECTO_RUNTIME_DIR",str(Path.cwd()/".NecTo-runtime"))).resolve()
        binary=runtime/"bin"/label;binary.parent.mkdir(parents=True,exist_ok=True)
        source=Path(sys.executable).resolve()
        digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        if not binary.exists() or digest(binary)!=digest(source):
            temporary=binary.with_name(binary.name+f".{os.getpid()}.pending")
            shutil.copyfile(source,temporary);temporary.chmod(0o755);os.replace(temporary,binary)
        env=dict(os.environ)
        # Custom argv0/copy changes venv discovery. Carry the already resolved
        # site-package paths, including processed .pth entries, across exec.
        env["PYTHONPATH"]=os.pathsep.join(str(Path(v or os.getcwd()).resolve()) for v in sys.path)
        env["PYTHONHOME"]=sys.base_prefix
        env["NECTO_RUNTIME_DIR"]=str(runtime)
        code="import runpy;runpy.run_module('necto',run_name='__main__')"
        os.execve(binary,[str(binary),"-c",code,*sys.argv[1:]],env)
    ctypes.CDLL(None).prctl(15,label.encode(),0,0,0)
    proc=Path("/proc/self");receipt=dict(host=socket.gethostname(),pid=os.getpid(),
        start_ticks=(proc/"stat").read_text().rsplit(")",1)[1].split()[19],
        comm=(proc/"comm").read_text().strip(),argv=[v.decode() for v in (proc/"cmdline").read_bytes().split(b"\0") if v])
    runtime=Path(os.environ.get("NECTO_RUNTIME_DIR",str(Path.cwd()/".NecTo-runtime"))).resolve()
    dest=runtime/"startups";dest.mkdir(parents=True,exist_ok=True)
    (dest/(str(os.getpid())+".json")).write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt

def verify_gpu_process_name():
    """Run after weights reach CUDA and before a model forward pass."""
    if not sys.platform.startswith("linux"):return None
    import csv
    import subprocess
    text=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader,nounits"],text=True,timeout=20)
    rows=[row for row in csv.reader(text.splitlines(),skipinitialspace=True) if row and row[0].strip()==str(os.getpid())]
    if not rows or not all(Path(row[1].strip()).name.startswith("NecTo") for row in rows):
        raise RuntimeError("GPU process name must start with NecTo. Use the NecTo CLI or a named NecTo Python executable.")
    return rows
