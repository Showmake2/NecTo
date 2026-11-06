from pathlib import Path
from contextlib import contextmanager
import hashlib,importlib.util,json,math,sys,time

def need(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()

def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    try:
        spec.loader.exec_module(value)
    except BaseException:
        if sys.modules.get(name) is value:
            del sys.modules[name]
        raise
    return value

class WorkflowClock:
    def __init__(self, b, device):
        self.b, self.device, self.stages = b, device, {}
        b.sync(device)
        self.started = time.perf_counter()

    @contextmanager
    def stage(self, name):
        self.b.sync(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            self.b.sync(self.device)
            self.stages[name] = self.stages.get(name, 0.) + time.perf_counter() - start

    def elapsed(self):
        self.b.sync(self.device)
        return time.perf_counter() - self.started

def source_ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}

def materialize_top10(search, records, row, native, k):
    need(len(search['top10']) == 10, 'SA request did not return ten candidates')
    answer, unique = [], set()
    for rank, value in enumerate(search['top10'], 1):
        candidate = tuple(value['candidate'])
        need(len(candidate) == 2 * k and tuple(sorted(candidate[:k])) == candidate[:k] and len(set(candidate[:k])) == k,
             'invalid exact-k search candidate')
        need(candidate not in unique, 'duplicate SA Top10 candidate')
        unique.add(candidate)
        mutations = []
        for local, aa in zip(candidate[:k], candidate[k:]):
            need(0 <= local < 20 and 0 <= aa < 20 and aa != native[local], 'non-mutation in SA Top10')
            index = row['sites20'][local]
            record = records[index]
            mutations.append({'index': index, 'id': record['id'], 'chain': record['chain'], 'number': record['number'],
                              'icode': record['icode'], 'wt': record['aa'], 'mutant': 'ACDEFGHIKLMNPQRSTVWY'[aa],
                              'partner': next(r['partner'] for r in row['residues20'] if r['index'] == index)})
        need(math.isfinite(float(value['score'])), 'nonfinite SA score')
        answer.append({'rank': rank, 'score': float(value['score']), 'candidate': list(candidate), 'mutations': mutations})
    encoded = encode(answer)  # Returning a JSON-ready full identity answer is INSIDE timing.
    return answer, hashlib.sha256(encoded).hexdigest(), len(encoded)
