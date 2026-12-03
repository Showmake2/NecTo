"""Label/verify this process before imports and run a Python entry or module."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def identity(label):
    if not label.startswith('NecTo') or len(label) > 15:
        raise ValueError('NecTo label must fit Linux comm')
    proc = Path('/proc/self')
    before = (proc / 'cmdline').read_bytes()
    first, rest = before.split(b'\0', 1)
    if len(first) < len(label):
        raise ValueError('invoke by the full environment interpreter path')
    stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    with (proc / 'mem').open('r+b', buffering=0) as stream:
        stream.seek(int(stat[45]))
        assert stream.read(len(first) + 1) == first + b'\0'
        stream.seek(int(stat[45]))
        stream.write(label.encode().ljust(len(first), b' '))
    assert ctypes.CDLL(None).prctl(15, ctypes.c_char_p(label.encode()), 0, 0, 0) == 0
    after = (proc / 'cmdline').read_bytes()
    assert after.split(b'\0', 1)[1] == rest
    assert after.split(b'\0', 1)[0].strip() == label.encode()
    assert (proc / 'comm').read_text().strip() == label
    return dict(host=os.uname().nodename, pid=os.getpid(), start_ticks=stat[19],
                comm=label, argv=[s.decode() for s in after.split(b'\0') if s],
                executable=sys.executable, session=os.environ.get('NECTO_TMUX_SESSION'),
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--label', required=True)
    p.add_argument('--receipt', required=True)
    p.add_argument('--gpu-check', action='store_true')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--script')
    g.add_argument('--module')
    a, rest = p.parse_known_args()
    r = identity(a.label)
    if a.gpu_check:
        import torch
        torch.cuda.init()
        x = torch.empty(1, device='cuda')
        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                       '--format=csv,noheader,nounits'], text=True, timeout=20)
        rows = [line.split(',', 1) for line in raw.splitlines()]
        own = [name.strip() for pid, name in rows if pid.strip() == str(os.getpid())]
        assert own and all(Path(x).name.startswith('NecTo') for x in own), own
        r['nvidia_smi_actual_names'] = own
        r['gpu'] = os.environ.get('CUDA_VISIBLE_DEVICES')
        del x
    q = Path(a.receipt); q.parent.mkdir(exist_ok=True, parents=True)
    q.write_text(json.dumps(r, indent=2) + '\n')
    if a.script:
        sys.path.insert(0, str(Path(a.script).resolve().parent))
        sys.argv = [a.script, *rest]
        runpy.run_path(a.script, run_name='__main__')
    else:
        sys.argv = [a.module, *rest]
        runpy.run_module(a.module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
