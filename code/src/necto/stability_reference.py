"""BB150k source-row stability inference; no labels, fitting or metrics.

Run under the existing NecTo_entry. Scientific inputs and factory stay at their
original pinned locations. This file only writes its explicitly new output.
"""
import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
import traceback

AA = 'ACDEFGHIKLMNPQRSTVWY'
CHECKPOINT_SHA = 'a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890'
RESIDUES = dict(zip('ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split(), AA))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def pin(value):
    path = Path(value['path'])
    need(path.is_file() and sha(path) == value['sha256'], 'File pin differs: '+str(path))
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name+'.pending')
    with pending.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def module(path, name, package=False):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, path,
        submodule_search_locations=[str(path.parent)] if package else None)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def changes(row, reference):
    """Preserve declared no-op sites as part of the frozen mask contract."""
    if 'changes' in row:
        pairs = row['changes']
    else:
        pairs = []
        for token in str(row['mutant']).split(':'):
            match = re.fullmatch(r'([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])', token)
            need(match is not None, 'Unsupported mutation: '+token)
            wt, position, mutant = match.groups()
            position = int(position)-1
            need(0 <= position < len(reference) and reference[position] == wt, 'Mutation WT mismatch: '+token)
            pairs.append([position, mutant])
    result = {}
    for position, amino_acid in pairs:
        need(type(position) is int and 0 <= position < len(reference), 'Mutation position outside reference')
        need(amino_acid in AA and len(amino_acid) == 1 and position not in result, 'Invalid or duplicate target')
        result[position] = AA.index(amino_acid)
    return dict(sorted(result.items()))


def job_filename(job_id):
    return 'job_'+hashlib.sha256(str(job_id).encode('utf-8')).hexdigest()+'.json'


def load_pdb(path, reference, chain, atom_names, torch):
    """Literal old megascale.load_pdb rules, with the owning RF14 name map."""
    residues = {}; model_seen = False
    for line in Path(path).read_text().splitlines():
        if line.startswith('MODEL'):
            if model_seen:
                break
            model_seen = True
        if line.startswith('ENDMDL'):
            break
        if line[:6] not in ['ATOM  ', 'HETATM'] or line[21:22] != chain:
            continue
        resname = line[17:20].strip()
        if resname == 'MSE':
            resname = 'MET'
        if resname not in RESIDUES:
            continue
        aa = RESIDUES[resname]; atom = line[12:16].strip()
        if atom == 'SE' and aa == 'M':
            atom = 'SD'
        if atom not in atom_names[aa].split():
            continue
        key = (line[22:26], line[26:27]); alt = line[16:17]
        if alt not in [' ', 'A', '1']:
            continue
        record = residues.setdefault(key, dict(aa=aa, atoms={}))
        need(record['aa'] == aa, 'Conflicting PDB residue identities')
        occupancy = float(line[54:60].strip() or 0)
        if atom not in record['atoms'] or occupancy > record['atoms'][atom][0]:
            record['atoms'][atom] = (occupancy, [float(line[i:i+8]) for i in [30, 38, 46]])
    sequence = ''.join(r['aa'] for r in residues.values())
    need(sequence == reference, 'PDB/reference mismatch')
    x = torch.zeros(len(sequence), 14, 3); observed = torch.zeros(len(sequence), 14, dtype=torch.bool)
    for i, record in enumerate(residues.values()):
        for j, name in enumerate(atom_names[record['aa']].split()):
            if name in record['atoms']:
                x[i, j] = torch.tensor(record['atoms'][name][1]); observed[i, j] = torch.isfinite(x[i, j]).all()
    need(bool(observed[:, :4].all()), 'Incomplete frozen PDB backbone')
    return sequence, x, observed, None


def load_item(source, atoms, torch, pdb_parser=None):
    path = pin(source)
    if source['kind'] == 'pdb':
        if pdb_parser is None:
            sequence, x, observed, payload = load_pdb(path, source['reference'], source.get('chain', 'A'), atoms.ATOM_NAMES, torch)
        else:
            loaded = pdb_parser(path, source['reference'], source.get('chain', 'A'))
            sequence, x, observed, payload = source['reference'], loaded['X14'], loaded['atom_mask'], None
    else:
        need(source['kind'] == 'payload', 'Unknown input kind')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        sequence = payload['seq']
        need(isinstance(sequence, str), 'Payload seq must be a string')
        if source.get('reference'):
            need(sequence == source['reference'], 'Payload/reference mismatch')
        x = torch.as_tensor(payload['xyz']).float()
        observed = torch.as_tensor(payload['mask']).bool()
    native = atoms.encode_sequence(sequence).long()
    need(x.shape == (len(sequence), 14, 3) and observed.shape == (len(sequence), 14), 'RF14 input shape differs')
    chemistry = atoms.element_table()[native] > 0
    observed = observed & chemistry & x.isfinite().all(-1)
    # Literal legacy load_chain validity; unknown identities are not targets.
    valid = observed[:, :4].all(-1) & (native < 20)
    need(bool(valid.any()), 'No valid standard-AA backbone')
    x = torch.where(observed[..., None], x, torch.zeros_like(x))
    n = len(sequence)
    item = dict(X=x[:, :4].clone(), X14=x, S=native, atom_mask=observed, mask=valid,
        partner=torch.zeros(n, dtype=torch.long), residue_idx=torch.arange(n), chain_idx=torch.ones(n, dtype=torch.long))
    # Owning stability collate used sequential residue_idx and a single chain.
    # Preserve explicitly supplied prepared indices; never guess PDB-number gaps.
    if payload is not None:
        for key in ('residue_idx', 'chain_idx'):
            if key in payload:
                value = torch.as_tensor(payload[key]).long()
                need(value.shape == (n,), 'Invalid explicit '+key)
                item[key] = value
    return item, sequence


def read_tables(model, out, states, positions, torch, record_chunk=4096):
    """[V,M] states -> independent sparse c + unique HH FP64 endpoints.

    No 20**M expansion, no effective-field fusion, no single-site addition.
    """
    device = out['self_energy'].device
    pos = torch.tensor(positions, dtype=torch.long, device=device)
    states = states.to(device=device, dtype=torch.long)
    need(states.ndim == 2 and states.shape[1] == len(positions), 'Endpoint states shape differs')
    need(bool(((states >= 0) & (states < 20)).all()), 'Non-native20 endpoint')
    h = out['self_energy'][0, pos].double()
    self_part = h.gather(1, states.T).sum(0)
    atom_part = torch.zeros_like(self_part)
    lookup = torch.full((out['targets'].shape[1],), -1, dtype=torch.long, device=device)
    lookup[pos] = torch.arange(len(pos), device=device)
    atom_position = lookup[out['atom_target']]
    need(not bool((atom_position < 0).any()) and not bool(out['atom_batch'].any()), 'Atom record outside singleton target set')
    c = out['atom_energy']
    for begin in range(0, len(c), record_chunk):
        end = begin+record_chunk
        values = c[begin:end].double().gather(1, states[:, atom_position[begin:end]].T)
        atom_part += values.sum(0)
    b, i, k = out['edge_keep'].nonzero(as_tuple=True)
    j = out['E_idx'][b, i, k]; unique = i < j
    b, i, k, j = b[unique], i[unique], k[unique], j[unique]
    need(not bool(b.any()) and not bool((lookup[i] < 0).any() | (lookup[j] < 0).any()), 'HH outside singleton target set')
    hh = torch.zeros_like(self_part)
    q = model.base.gauge.Q.double()
    for begin in range(0, len(i), record_chunk):
        end = begin+record_chunk
        left = q[states[:, lookup[i[begin:end]]]]
        right = q[states[:, lookup[j[begin:end]]]]
        value = torch.einsum('vpa,pab,vpb->vp', left, out['K_energy'][b[begin:end], i[begin:end], k[begin:end]].double(), right)
        hh += value.sum(-1)
    total = self_part+atom_part+hh
    need(bool(torch.isfinite(total).all()), 'Nonfinite independent endpoint')
    return dict(self=self_part, atom=atom_part, HH=hh, total=total)


def endpoint_check(model, out, target_states, positions, native, independent, index, torch, tolerance):
    full = native.clone()
    full[0, list(positions)] = target_states[index]
    got = model.energy(out, full)
    error = 0.
    for key in ('self', 'atom', 'HH', 'total'):
        expected = float(independent[key][index]); actual = float(got[key].reshape(()))
        need(math.isfinite(actual), 'Nonfinite model energy')
        error = max(error, abs(expected-actual))
    need(error <= tolerance, 'Sparse independent/model.energy endpoint closure failed: '+str(error))
    return error


def score_job(model, item, reference, rows, r1, scoring, elements, torch, device, batch_size, tolerance, progress):
    ids = [row['id'] for row in rows]
    need(len(set(ids)) == len(ids), 'Duplicate source ID within job')
    parsed = [changes(row, reference) for row in rows]
    groups = {}
    for index, change in enumerate(parsed):
        groups.setdefault(tuple(change), []).append(index)
    with torch.inference_mode():
        need(int(model.base.features.top_k) == 48, 'Frozen common graph must use k48')
        _, graph = model.base.features._dist(item['X'][None, :, 1].to(device), item['mask'][None].to(device).float())
        predictions = [None]*len(rows); masks = []; max_error = 0.; calls = 0
        for number, (positions, indices) in enumerate(sorted(groups.items())):
            if not positions:
                for index in indices:
                    predictions[index] = dict(id=ids[index], score=0., prediction=0., S_self=0., S_atom=0., S_HH=0., mutation_order=0)
                continue
            ctx, native, presence = r1.context_from_prepared(item, positions, 'C', graph, elements, device)
            scoring.attach_backbone_mask(ctx, item)
            out = model(ctx); calls += 1
            need(torch.equal(out['E_idx'], graph) and torch.equal(out['targets'], ctx['targets']), 'Model changed common graph/targets')
            need('visible_energy' not in out and out.get('old_visible_residue_J_in_energy') is False, 'Old visible J entered atom energy')
            need(all(out[key].dtype == torch.float32 for key in ('self_energy','atom_energy','K_energy')), 'Network table is not FP32')
            wt = native[0, list(positions)][None]
            wt_parts = read_tables(model, out, wt, positions, torch)
            max_error = max(max_error, endpoint_check(model, out, wt, positions, native, wt_parts, 0, torch, tolerance))
            for begin in range(0, len(indices), batch_size):
                chosen = indices[begin:begin+batch_size]
                states = torch.tensor([[parsed[index][p] for p in positions] for index in chosen], device=device)
                values = read_tables(model, out, states, positions, torch)
                # Predeclared chunk first+last endpoints, including every target mask.
                for sample in sorted({0, len(chosen)-1}):
                    max_error = max(max_error, endpoint_check(model, out, states, positions, native, values, sample, torch, tolerance))
                delta = {key:(wt_parts[key][0]-values[key]).cpu().tolist() for key in ('self','atom','HH','total')}
                for local, index in enumerate(chosen):
                    closure = abs(delta['total'][local]-math.fsum(delta[key][local] for key in ('self','atom','HH')))
                    need(closure <= tolerance, 'Stability score decomposition failed')
                    max_error = max(max_error, closure)
                    predictions[index] = dict(id=ids[index], score=delta['total'][local], prediction=delta['total'][local],
                        S_self=delta['self'][local], S_atom=delta['atom'][local], S_HH=delta['HH'][local],
                        mutation_order=sum(parsed[index][p] != int(item['S'][p]) for p in positions))
            masks.append(dict(target_positions=list(positions), rows=len(indices), atom_records=len(out['atom_energy']),
                HH_unordered_pairs=int((out['edge_keep'] & (torch.arange(graph.shape[1],device=device)[None,:,None] < graph)).sum()),
                target_mask_sha256=r1.tensor_sha(ctx['targets'])))
            progress(dict(mask_groups_completed=number+1, mask_groups_total=len(groups), predictions_completed=sum(p is not None for p in predictions)))
            del out
    need(all(row is not None for row in predictions), 'Missing source prediction')
    return predictions, dict(forward_calls=calls, mask_groups=len(groups), maximum_closure_error=max_error,
        common_g0_sha256=r1.tensor_sha(graph), graph='owning _dist(x0 CA, full WT validity), k48, no refill', masks=masks,
        endpoint_checks='WT and first/last MUT of every bounded readout chunk; all components <=1e-8')


def bind_runtime(runtime):
    need(runtime['checkpoint']['sha256'] == CHECKPOINT_SHA, 'Only designated BB150k is allowed')
    checkpoint = pin(runtime['checkpoint'])
    freeze = read(pin(runtime['freeze_manifest']))
    def contains(value):
        if isinstance(value, dict):
            if value.get('sha256') == CHECKPOINT_SHA:
                return True
            return any(contains(v) for v in value.values())
        return isinstance(value, list) and any(contains(v) for v in value)
    need(freeze.get('checkpoint_sha256') == CHECKPOINT_SHA or contains(freeze), 'Freeze manifest does not bind designated BB150k SHA')
    sys.path.insert(0, runtime['native_code'])
    cfg = read(pin(runtime['formal_training_config']))
    need(cfg['variant'] == 'H30_atom_bb_allKreg' and cfg['seed'] == 42, 'Wrong formal BB arm')
    factory_path = pin(runtime['factory_source'])
    factory = module(factory_path, 'NecToPaperBB150kFactory')
    r1 = module(pin(runtime['r1_scoring_source']), 'NecToPaperBB150kContext')
    package = Path(runtime['scoring_package'])
    need(set(runtime['scoring_source_pins']) == {'__init__.py','readout.py','selection.py','scoring.py'}, 'Incomplete BB scoring source pins')
    for name, digest in runtime['scoring_source_pins'].items():
        pin(dict(path=str(package/name), sha256=digest))
    module(package/'__init__.py', 'NecToPaperBB150kScoring', package=True)
    scoring = module(package/'scoring.py', 'NecToPaperBB150kScoring.scoring')
    return checkpoint, factory, r1, scoring, cfg


def extract_pdb_parser(runtime, atoms, torch):
    if 'legacy_pdb_parser' not in runtime:
        return None
    path = pin(runtime['legacy_pdb_parser'])
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'load_pdb']
    need(len(nodes) == 1, 'Expected one owning load_pdb function')
    namespace = dict(Path=Path, torch=torch, RESIDUES=RESIDUES, ATOM_NAMES=atoms.ATOM_NAMES, encode_sequence=atoms.encode_sequence)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['load_pdb']


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--runtime', help='Pinned runtime JSON; otherwise manifest.runtime')
    parser.add_argument('--output', required=True)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit-jobs', type=int)
    parser.add_argument('--job-id', help='Optional predeclared engineering gate job; never changes full manifest')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--readout-batch', type=int, default=128)
    args = parser.parse_args()
    need(0 <= args.shard < args.shards and args.readout_batch > 0, 'Invalid shard/readout bounds')
    manifest = read(args.manifest)
    runtime = read(args.runtime) if args.runtime else manifest['runtime']
    jobs = manifest['jobs']
    need(len({job['job_id'] for job in jobs}) == len(jobs), 'Duplicate job_id')
    all_ids = [row['id'] for job in jobs for row in job['rows']]
    need(len(all_ids) == len(set(all_ids)), 'Duplicate source ID across jobs')
    need(manifest.get('checkpoint_sha256', CHECKPOINT_SHA) == CHECKPOINT_SHA, 'Manifest checkpoint differs')
    if 'baseline_manifest_sha256' in manifest:
        need(manifest['baseline_manifest_sha256'] == runtime['freeze_manifest']['sha256'], 'Manifest/freeze binding differs')
    # Manifest order is frozen; every shard uses the same modulo partition.
    selected = [job for index, job in enumerate(jobs) if index % args.shards == args.shard]
    if args.job_id is not None:
        selected = [job for job in selected if job['job_id'] == args.job_id]
        need(len(selected) == 1, 'Gate job not in selected shard')
    if args.limit_jobs is not None:
        need(args.limit_jobs > 0, 'limit-jobs must be positive')
        selected = selected[:args.limit_jobs]
    root = Path(args.output)
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    else:
        need(root.is_dir(), 'Resume output does not exist')
    lock = (root/'worker.lock').open('a')
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    binding = dict(schema='NecTo_BB150k_stability_inference_binding_v1', manifest=ref(args.manifest), runtime=runtime,
        worker=ref(__file__), shard=args.shard, shards=args.shards, limit_jobs=args.limit_jobs, job_id=args.job_id, readout_batch=args.readout_batch,
        selected_job_ids=[job['job_id'] for job in selected], score='E(WT|same table)-E(MUT|same table)',
        no_label_reads=True, no_optimizer=True, no_quality_metrics=True)
    if args.resume:
        need(read(root/'binding.json') == binding, 'Resume binding differs')
    else:
        put(root/'binding.json', binding)
    checkpoint, factory, r1, scoring, cfg = bind_runtime(runtime)
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8', ':16:8') or not args.device.startswith('cuda'),
        'Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before entry launch')
    model, payload = factory.load_checkpoint(checkpoint, device=args.device,
        config=dict(formal_training_config=runtime['formal_training_config']))
    # The strict native factory selects/checks the owning proteinpotts package.
    # Importing it earlier caches an unrelated default package/model module.
    from proteinpotts import atoms
    need(payload['step'] == 150000 and payload['variant'] == 'H30_atom_bb_allKreg' and payload['seed'] == 42, 'Not BB150k')
    need(model.base.features.augment_eps == 0, 'Inference must not add coordinate noise')
    scoring.source_pins(model)
    need(sha(runtime['r1_scoring_source']['path']) == scoring.PINNED['r1_scoring_v2'], 'Context implementation differs')
    buffers = {name:value.detach().clone() for name,value in model.named_buffers()}
    pdb_parser = extract_pdb_parser(runtime, atoms, torch)
    started = time.monotonic(); completed = []; failed = []
    identity = dict(host=socket.gethostname(), pid=os.getpid(), argv=sys.argv,
        comm=Path('/proc/self/comm').read_text().strip(), checkpoint=ref(checkpoint), formal_identity=payload['identity'])
    put(root/'runtime.json', identity)
    for number, job in enumerate(selected):
        path = root/'jobs'/job_filename(job['job_id'])
        job_sha = hashlib.sha256(json.dumps(job, sort_keys=True, separators=(',',':')).encode()).hexdigest()
        if args.resume and path.exists():
            result = read(path)
            need(result['status'] == 'complete' and result['job_sha256'] == job_sha and result['binding_sha256'] == sha(root/'binding.json'), 'Completed job binding differs')
            need([row['id'] for row in result['predictions']] == [row['id'] for row in job['rows']], 'Completed job ID order differs')
            completed.append(dict(job_id=job['job_id'], result=ref(path), rows=len(job['rows']), reused=True))
            continue
        begin = time.monotonic()
        def progress(extra):
            put(root/'progress.json', dict(status='scoring', job_id=job['job_id'], job_index=number,
                completed_jobs=len(completed), total_jobs=len(selected), seconds=time.monotonic()-started, **extra))
        try:
            item, reference = load_item(job['input'], atoms, torch, pdb_parser)
            predictions, diagnostics = score_job(model, item, reference, job['rows'], r1, scoring,
                atoms.element_table(), torch, args.device, args.readout_batch, 1e-8, progress)
            torch.cuda.synchronize() if args.device.startswith('cuda') else None
            need(all(parameter.grad is None for parameter in model.parameters()), 'Unexpected inference gradient')
            need(all(torch.equal(buffers[name], value) for name,value in model.named_buffers()), 'Model buffer changed')
            put(path, dict(schema='NecTo_BB150k_stability_source_job_v1', status='complete', job_id=job['job_id'],
                job_sha256=job_sha, binding_sha256=sha(root/'binding.json'), input=job['input'], predictions=predictions,
                rows=len(predictions), diagnostics=diagnostics, seconds=time.monotonic()-begin,
                checkpoint_sha256=CHECKPOINT_SHA, buffers_unchanged=True, gradients_none=True))
            completed.append(dict(job_id=job['job_id'], result=ref(path), rows=len(predictions), reused=False))
        except Exception as error:
            failure = root/'failures'/(path.stem+'_'+str(time.time_ns())+'.json')
            put(failure, dict(status='failed', job_id=job['job_id'], error=repr(error), traceback=traceback.format_exc(),
                job_sha256=job_sha, checkpoint_sha256=CHECKPOINT_SHA, binding_sha256=sha(root/'binding.json')))
            failed.append(dict(job_id=job['job_id'], failure=ref(failure)))
            put(root/'completion.json', dict(status='failed', completed=completed, failed=failed,
                selected_jobs=len(selected), seconds=time.monotonic()-started))
            raise
    put(root/'completion.json', dict(schema='NecTo_BB150k_stability_source_completion_v1', status='complete',
        binding_sha256=sha(root/'binding.json'), completed=completed, failed=failed, selected_jobs=len(selected),
        source_rows=sum(row['rows'] for row in completed), limited_engineering_run=args.limit_jobs is not None or args.job_id is not None,
        checkpoint_sha256=CHECKPOINT_SHA, seconds=time.monotonic()-started, no_quality_metrics=True))


if __name__ == '__main__':
    main()
