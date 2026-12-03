"""Shared process identity. Call before importing a scientific model."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def establish_identity(label='NecToBaseline', script_path=None):
    """Re-exec the same script under a real named executable on Linux."""
    if not label.startswith('NecTo') or len(label.encode()) > 15:
        raise ValueError('Linux process labels must start with NecTo and fit 15 bytes')
    if not sys.platform.startswith('linux'):
        return {'host': socket.gethostname(), 'pid': os.getpid(), 'argv': sys.argv}
    runtime = Path(os.environ.get('NECTO_RUNTIME_DIR', str(Path.cwd()/'.NecTo-runtime'))).resolve()
    actual = Path('/proc/self/cmdline').read_bytes().split(b'\0')[0].decode()
    if not Path(actual).name.startswith('NecTo'):
        binary = runtime/'bin'/label
        binary.parent.mkdir(parents=True, exist_ok=True)
        source = Path(sys.executable).resolve()
        if not binary.is_file() or digest(binary) != digest(source):
            pending = binary.with_name(binary.name + f'.{os.getpid()}.pending')
            shutil.copyfile(source, pending)
            pending.chmod(0o755)
            os.replace(pending, binary)
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(str(Path(v or os.getcwd()).resolve()) for v in sys.path)
        env['PYTHONHOME'] = sys.base_prefix
        env['NECTO_RUNTIME_DIR'] = str(runtime)
        script = str(Path(script_path or sys.argv[0]).resolve())
        os.execve(binary, [str(binary), script, *sys.argv[1:]], env)
    ctypes.CDLL(None).prctl(15, label.encode(), 0, 0, 0)
    proc = Path('/proc/self')
    receipt = dict(host=socket.gethostname(), pid=os.getpid(),
        start_ticks=(proc/'stat').read_text().rsplit(')', 1)[1].split()[19],
        comm=(proc/'comm').read_text().strip(),
        argv=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v])
    dest = runtime/'startups'
    dest.mkdir(parents=True, exist_ok=True)
    (dest/f'{os.getpid()}.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def verify_gpu_identity():
    """After CUDA allocation, before forward: verify actual GPU executable name."""
    if not sys.platform.startswith('linux'):
        return None
    import csv
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
        '--format=csv,noheader,nounits'], text=True, timeout=20)
    rows = [r for r in csv.reader(raw.splitlines(), skipinitialspace=True)
            if r and r[0].strip() == str(os.getpid())]
    if not rows or not all(Path(r[1].strip()).name.startswith('NecTo') for r in rows):
        raise RuntimeError('Actual GPU process name must start with NecTo')
    return rows
