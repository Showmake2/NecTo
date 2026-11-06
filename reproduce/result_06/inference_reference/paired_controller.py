"""Frozen pair scheduling. Reference access occurs only after inference exit."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(os.environ['NECTO_BENCHMARK_RUN_DIR']) if 'NECTO_BENCHMARK_RUN_DIR' in os.environ else Path(__file__).parent/'external_run_configuration'
REF = ROOT / 'references'
lock = threading.RLock()
audits, failures, active = [], [], {}
stop = threading.Event()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, data):
    target = ROOT / name
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(target)


def identity(pid):
    proc = Path('/proc') / str(pid)
    return dict(pid=pid, start_ticks=proc.joinpath('stat').read_text().split(') ', 1)[1].split()[19],
                cmdline=proc.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode())


def progress(total, status='running'):
    write('progress.json', dict(status=status, completed=len(audits), total=total,
                               failures=failures, active=active, updated=time.time()))


def check_seal():
    for relative, digest in json.loads((ROOT / 'source_seal.json').read_text()).items():
        assert sha(ROOT / relative) == digest, 'Source/protocol seal changed: ' + relative


def execute_pair(pair, gpu, protocol):
    completed_pair=[]
    gpu_uuid = subprocess.check_output(['nvidia-smi', '--id='+str(gpu), '--query-gpu=uuid',
                                        '--format=csv,noheader'], text=True).strip()
    for method in pair['methods']:
        # Complete an already-started pair even if another card reports failure.
        check_seal()
        free = int(subprocess.check_output(['nvidia-smi', '--id='+str(gpu), '--query-gpu=memory.free',
                                            '--format=csv,noheader,nounits'], text=True).strip())
        assert free >= protocol['minimum_free_mib'], 'Insufficient memory before request'
        job_id = pair['id'] + '_' + method
        out = ROOT / 'requests' / (job_id + '.json')
        assert not out.exists(), 'Duplicate request forbidden: ' + job_id
        command = [sys.executable, str(Path(__file__).with_name('lazy_request.py')), '--key', pair['key'],
                   '--order', str(pair['order']), '--method', method, '--native-single-proxy', '--dual-proxy',
                   '--seed', str(pair['seed']), '--mask-budget', str(protocol['mask_budget'][str(pair['order'])]),
                   '--out', str(out)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        started = time.time()
        with (ROOT/'logs'/(job_id+'.log')).open('x') as log:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            worker_identity = identity(child.pid)
            with lock:
                active[str(gpu)] = dict(pair=pair, method=method, worker=worker_identity, gpu_uuid=gpu_uuid, started=started)
                progress(len(protocol['pairs'])*2)
            exit_code = child.wait()
        assert exit_code == 0, 'Worker exited ' + str(exit_code)
        r = json.loads(out.read_text())
        check_seal()
        assert r['status'] == 'complete' and r['native_numerical_pass']
        assert r['method'] == method and r['seed'] == pair['seed'] and r['key'] == pair['key'] and r['order'] == pair['order']
        for source, digest in r['source_pins'].items():
            assert sha(Path(source)) == digest
        completed_pair.append((method,r,dict(id=job_id,pair_id=pair['id'],key=pair['key'],order=pair['order'],seed=pair['seed'],method=method,gpu=gpu,gpu_uuid=gpu_uuid,method_order=pair['methods'],worker=worker_identity,wall_started=started,wall_finished=time.time(),request_seconds=r['end_to_end_seconds'],contexts=r['total_contexts'],selected_masks=len(r['selected_masks']),native_score_error=r['native_score_error'],receipt_sha256=sha(out))))
    # Both inference processes have exited before the comparator reads results.
    exact=next(r for m,r,a in completed_pair if m=='Exhaustive')
    assert len(exact['selected_masks'])==math.comb(20,pair['order'])
    reference_path=REF/(pair['id']+'.json')
    assert not reference_path.exists()
    reference=dict(complete=True,key=pair['key'],order=pair['order'],seed=pair['seed'],model_sha256=protocol['model_sha256'],top10=exact['top10'],candidates=math.comb(20,pair['order'])*19**pair['order'],source_receipt_sha256=next(a['receipt_sha256'] for m,r,a in completed_pair if m=='Exhaustive'),role='contemporary same-pair exhaustive; audit only after both inference exits')
    reference_path.write_text(json.dumps(reference,indent=2))
    expected={tuple(x['candidate']):x['score'] for x in exact['top10']}
    for method,r,audit in completed_pair:
        returned = {tuple(x['candidate']): x['score'] for x in r['top10']}
        assert len(returned) == 10
        overlap = returned.keys() & expected.keys()
        audit.update(recall10=len(overlap)/10,missing_candidates=[list(x) for x in sorted(expected.keys()-returned.keys())],historical_score_error=max([abs(returned[c]-expected[c]) for c in overlap],default=None),reference_sha256=sha(reference_path))
        with lock:
            audits.append(audit)
            active.pop(str(gpu), None)
            write('audits.json', sorted(audits, key=lambda x:x['id']))
            progress(len(protocol['pairs'])*2)


def main():
    if os.environ.get('NECTO_ALLOW_BENCHMARK')!='1': raise RuntimeError('Benchmark execution requires explicit NECTO_ALLOW_BENCHMARK=1 and an external run protocol; no automatic jobs are launched.')
    protocol = json.loads((ROOT/'protocol.json').read_text())
    check_seal()
    assert not (ROOT/'controller_identity.json').exists(), 'No automatic restart or resubmission'
    assert not list((ROOT/'requests').glob('*.json'))
    write('controller_identity.json', dict(**identity(os.getpid()), started=time.time()))
    write('jobs.json', protocol['pairs'])
    total = 2*len(protocol['pairs'])
    progress(total, 'initial_numerical_gates')
    gate_ids = protocol['initial_gate_ids']
    gate_pairs = [p for p in protocol['pairs'] if p['id'] in gate_ids]
    assert len(gate_pairs)==len(gate_ids)==2, 'Invalid initial gate key'
    try:
        # Two complete pairs, four requests; only engineering/numerical gates.
        for pair in gate_pairs:
            execute_pair(pair, protocol['gpus'][-1], protocol)
        write('INITIAL_GATES_COMPLETE.json', dict(requests=len(audits),
              quality_gate_deferred_until_full_panel=True, finished=time.time()))
    except BaseException as exc:
        failures.append(dict(stage='initial_gates', error=repr(exc)))
        progress(total, 'engineering_failure')
        raise
    pending = queue.Queue()
    for pair in protocol['pairs']:
        if pair['id'] not in gate_ids:
            pending.put(pair)

    def worker(gpu):
        while not stop.is_set():
            try:
                pair = pending.get_nowait()
            except queue.Empty:
                return
            try:
                execute_pair(pair, gpu, protocol)
            except BaseException as exc:
                with lock:
                    failures.append(dict(pair=pair, gpu=gpu, error=repr(exc)))
                    active.pop(str(gpu), None)
                    progress(total, 'engineering_failure')
                stop.set()
                return
    with ThreadPoolExecutor(max_workers=len(protocol['gpus'])) as pool:
        futures = [pool.submit(worker, gpu) for gpu in protocol['gpus']]
        for future in futures:
            future.result()
    if failures or len(audits) != total:
        progress(total, 'incomplete_engineering_failure')
        raise SystemExit(2)
    pairs = []
    for job in protocol['pairs']:
        a, b = [next(x for x in audits if x['id']==job['id']+'_'+m) for m in ['Exhaustive','LazySA']]
        assert a['gpu_uuid'] == b['gpu_uuid']
        pairs.append(dict(pair_id=job['id'], key=job['key'], order=job['order'], seed=job['seed'],
                          gpu_uuid=a['gpu_uuid'], exhaustive_seconds=a['request_seconds'],
                          lazy_seconds=b['request_seconds'], speedup=a['request_seconds']/b['request_seconds'],
                          recall10=b['recall10']))
    sa = [x for x in audits if x['method']=='LazySA']
    ex = [x for x in audits if x['method']=='Exhaustive']
    write('paired_results.json', pairs)
    write('summary.json', dict(requests=len(audits), pairs=len(pairs),
          lazy_full_recovery=sum(x['recall10']==1 for x in sa), lazy_total=len(sa),
          exhaustive_full_recovery=sum(x['recall10']==1 for x in ex),
          mean_recall=statistics.mean(x['recall10'] for x in sa), minimum_recall=min(x['recall10'] for x in sa),
          median_paired_speedup=statistics.median(x['speedup'] for x in pairs),
          geometric_mean_speedup=math.exp(statistics.mean(math.log(x['speedup']) for x in pairs)),
          misses=[x for x in sa if x['recall10']<1], unaccelerated_pairs=[x for x in pairs if x['speedup']<=1],
          formal20_started=False, formal20_requires_independent_local_audit=True))
    write('COMPLETE.json', dict(status='complete', requests=total, finished=time.time(),
          audit_sha256=sha(ROOT/'audits.json'), source_seal_sha256=sha(ROOT/'source_seal.json')))
    progress(total, 'complete')


if __name__ == '__main__':
    main()
