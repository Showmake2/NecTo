#!/usr/bin/env python3
"""Run H30 backbone atom replicas on distinct GPUs of a single host."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time


ROOT = Path('/cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3')
PYTHON = ROOT.parent / 'PMI_ENV/bin/NecTo_integrate'
ENTRY = ROOT / 'releases/R1_v3_20261108_rc3/code/NecTo_entry.py'
import h30_atom_bb_factory as f


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    pending = path.with_suffix('.pending')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def process_identity(pid):
    proc = Path('/proc') / str(pid)
    try:
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, start_ticks=fields[19], comm=(proc / 'comm').read_text().strip(),
                    argv=[part.decode() for part in (proc / 'cmdline').read_bytes().split(b'\0') if part])
    except FileNotFoundError:
        return dict(pid=pid, exited_before_snapshot=True)


def gpu_uuid(index):
    output = subprocess.check_output([
        'nvidia-smi', f'--id={index}', '--query-gpu=uuid', '--format=csv,noheader,nounits',
    ], text=True, timeout=20).strip()
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', output):
        raise ValueError(f'Expected one GPU UUID for physical GPU {index}: {output!r}')
    return output


def local_rendezvous():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return f'tcp://127.0.0.1:{listener.getsockname()[1]}'


def finish_failed_attempt(children):
    """Stop only live children held by this launch."""
    for child in children:
        if child.poll() is None:
            child.terminate()
    deadline = time.monotonic() + 30
    for child in children:
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
    for child in children:
        child.wait()


def run(args):
    directory = Path(__file__).resolve().parent
    worker = directory / 'NecTo_H30_atom_bb_rank.py'
    config = args.config.resolve(strict=True)
    cfg, _ = f.load_config(config, args.config_sha256)
    if socket.gethostname() != cfg['expected_host'] or Path(cfg['project_root']) != ROOT:
        raise ValueError('Wrong training host or project root')
    run_dir = Path(cfg['run_dir'])
    if args.benchmark_steps is not None and (args.resume or not 1 <= args.benchmark_steps <= f.END):
        raise ValueError('Benchmark requires a fresh scratch model and a positive step count')
    if args.benchmark_steps is None and run_dir.exists() != args.resume:
        raise ValueError('Fresh run requires a new path; resume requires the committed run')
    gpus = args.gpus.split(',')
    if (len(gpus) not in f.WORLD_SIZES or len(set(gpus)) != len(gpus)
            or any(not re.fullmatch(r'0|[1-9][0-9]*', gpu) for gpu in gpus)):
        raise ValueError('Select 2, 4 or 8 distinct physical GPU indices')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', args.run_label):
        raise ValueError('Run label must be a single file name beginning with a letter or digit')
    if not all(path.is_file() for path in (PYTHON, ENTRY, worker)):
        raise FileNotFoundError('NecTo interpreter, entry and rank runner must all exist')
    uuids = [gpu_uuid(index) for index in gpus]
    if len(set(uuids)) != len(uuids):
        raise ValueError('Physical GPU indices resolved to the same GPU')

    out = directory.parents[1] / 'attempts' / args.run_label
    out.mkdir(parents=True, exist_ok=False)
    environment = dict(TMPDIR=str(ROOT / 'tmp'), CUBLAS_WORKSPACE_CONFIG=':4096:8',
                       OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                       PYTHONDONTWRITEBYTECODE='1')
    rendezvous = local_rendezvous()
    commands = []
    for rank, (index, uuid) in enumerate(zip(gpus, uuids)):
        receipt = out / f'rank{rank}_startup.json'
        command = [str(PYTHON), '-B', str(ENTRY), '--label', f'NecToH30BB{rank}',
                   '--receipt', str(receipt), '--gpu-check', '--script', str(worker),
                   '--rank', str(rank), '--world', str(len(gpus)), '--rendezvous', rendezvous,
                   '--config', str(config), '--config-sha256', args.config_sha256,
                   '--output-dir', str(out), '--identity-receipt', str(receipt)]
        if args.resume:
            command.append('--resume')
        if args.benchmark_steps is not None:
            command.extend(('--benchmark-steps', str(args.benchmark_steps)))
        commands.append(dict(rank=rank, gpu_index=int(index), gpu_uuid=uuid, command=command,
                             startup_receipt=str(receipt), log=str(out / f'rank{rank}.log')))
    write_json(out / 'launch.json', dict(
        schema='NecTo_H30_atom_bb_parallel_launch_v1', host=socket.gethostname(),
        supervisor=process_identity(os.getpid()), session=os.environ.get('NECTO_TMUX_SESSION'),
        started_unix=time.time(), resume=args.resume, run_label=args.run_label,
        benchmark_steps=args.benchmark_steps, world_size=len(gpus),
        run_dir=str(run_dir) if args.benchmark_steps is None else None,
        config=dict(path=str(config), sha256=args.config_sha256),
        rendezvous=rendezvous, environment=environment, ranks=commands,
        sources={str(path): sha(path) for path in (Path(__file__).resolve(), ENTRY, worker)},
    ))

    children = []
    processes = []
    stop_requested = False
    stop_forwarded = False
    failed_rank = None

    def on_term(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous_handler = signal.signal(signal.SIGTERM, on_term)
    try:
        if not stop_requested:
            for spec in commands:
                child_environment = dict(os.environ, **environment, CUDA_VISIBLE_DEVICES=spec['gpu_uuid'])
                with open(spec['log'], 'xb', buffering=0) as log:
                    child = subprocess.Popen(spec['command'], cwd=ROOT / 'future', env=child_environment,
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                children.append(child)
                processes.append(dict(rank=spec['rank'], gpu_uuid=spec['gpu_uuid'],
                                      spawn=process_identity(child.pid), startup_receipt=spec['startup_receipt']))
                write_json(out / 'processes.json', processes)
        while children:
            codes = [child.poll() for child in children]
            failed_rank = next((rank for rank, code in enumerate(codes) if code not in (None, 0)), None)
            if failed_rank is not None:
                finish_failed_attempt(children)
                break
            if all(code is not None for code in codes):
                break
            if stop_requested and not stop_forwarded and codes[0] is None:
                children[0].terminate()
                stop_forwarded = True
            time.sleep(0.2)
    except Exception as error:
        finish_failed_attempt(children)
        write_json(out / 'result.json', dict(state='launcher_failed', error=repr(error), finished_unix=time.time(),
                                              ranks=[dict(pid=child.pid, returncode=child.returncode) for child in children]))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    state = 'rank_failed' if failed_rank is not None else 'stopped' if stop_requested else 'completed'
    result = dict(state=state, failed_rank=failed_rank, stop_forwarded_to_rank0=stop_forwarded,
                  finished_unix=time.time(), ranks=[dict(rank=rank, pid=child.pid, returncode=child.returncode)
                                                    for rank, child in enumerate(children)])
    write_json(out / 'result.json', result)
    print(json.dumps(dict(output_dir=str(out), **result)), flush=True)
    return 1 if failed_rank is not None else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--run-label', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--benchmark-steps', type=int)
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
