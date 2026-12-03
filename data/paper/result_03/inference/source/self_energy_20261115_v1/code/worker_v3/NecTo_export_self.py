#!/usr/bin/env python3
"""Frozen BB150k per-position native20 self energies; no plots or training."""
import argparse
import copy
import csv
import ctypes
import gzip
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from self_exposure import apply_h30_exposure, batched_exposure
from self_metadata import AA, backbone_angles, backbone_class, chain_identity, cluster_components


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ref(path):
    return dict(path=str(Path(path).resolve()), bytes=Path(path).stat().st_size, sha256=sha(path))


def pinned(value):
    path = Path(value['path'])
    need(path.is_absolute() and sha(path) == value['sha256'], 'Pinned input differs: '+str(path))
    return path


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def progress(path, value):
    temporary = Path(path).with_suffix('.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
    os.replace(temporary, path)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runtime(torch):
    need(socket.gethostname() in ('pro6000-1', 'pro6000-2'), 'Server inference only')
    argv = [x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0') if x]
    need(Path(argv[0]).name.startswith('NecTo'), 'Actual interpreter must start with NecTo')
    need(ctypes.CDLL(None).prctl(15, b'NecToBBself', 0, 0, 0) == 0, 'NecTo comm failed')
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Deterministic CUBLAS required')
    token = torch.empty(1, device='cuda:0')
    torch.cuda.synchronize()
    own = []
    for _ in range(20):
        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,gpu_uuid',
                                       '--format=csv,noheader,nounits'], text=True, timeout=20)
        own = [r.split(',', 2) for r in raw.splitlines() if r.split(',', 1)[0].strip() == str(os.getpid())]
        if own:
            break
        time.sleep(.2)
    need(own and all(Path(r[1].strip()).name.startswith('NecTo') for r in own), 'GPU name lacks NecTo')
    del token
    return dict(host=socket.gethostname(), pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19], argv=argv,
        comm=Path('/proc/self/comm').read_text().strip(), session=os.environ.get('NECTO_TMUX_SESSION'),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_process_name=own[0][1].strip(), gpu_uuid=own[0][2].strip())


def assignments(records, shards):
    need(shards > 0, 'Positive shards required')
    costs, result = [0] * shards, {}
    for row in sorted(records, key=lambda r: (-int(r['length']), int(r['input_id']))):
        target = min(range(shards), key=lambda k: (costs[k], k))
        result[str(row['input_id'])] = target
        costs[target] += int(row['length']) ** 2
    return result, costs


def select_queries(positions, count):
    need(positions and count > 0, 'Nonempty query selection required')
    if len(positions) <= count:
        return list(positions)
    if count == 1:
        return [positions[len(positions)//2]]
    return [positions[(j*(len(positions)-1))//(count-1)] for j in range(count)]


def calculate(torch, model, adapter, atoms, raw, contract, positions, classes=False):
    item = adapter.adapt(raw, torch.empty(0, dtype=torch.long), atoms)
    ctx = {key: value.to('cuda:0') for key, value in item['context'].items()}
    need(not bool(ctx['targets'].any()), 'Base context must have no hidden targets')
    need(ctx['backbone'].dtype == torch.float32, 'Owning normalized backbone must be FP32')
    need(bool(torch.isfinite(ctx['backbone']).all()), 'Nonfinite owning backbone')
    h30 = model._forward.__func__.__globals__['h30_self_site']
    canonical = h30.__globals__['accessibility_bmm']
    # torch.no_grad wraps the canonical function in torch._contextlib; use the
    # scientific function's namespace while retaining its actual wrapper call.
    cg = inspect.unwrap(canonical).__globals__
    xyz, radii, visible = h30.__globals__['_environment_atoms'](ctx)
    n = len(raw['seq'])
    owner = torch.cat((torch.arange(n, device='cuda:0').repeat_interleave(4),
                       torch.arange(n, device='cuda:0').repeat_interleave(10)))
    sidechain = torch.cat((torch.zeros(n*4, dtype=torch.bool, device='cuda:0'),
                           torch.ones(n*10, dtype=torch.bool, device='cuda:0')))
    need(xyz.shape == (1, n*14, 3), 'Owning atom environment ordering differs')
    unknown = item['labels'].to('cuda:0') < 0
    need(not bool(ctx['atom_visible'][unknown].any()) and not bool(ctx['elements'][unknown].any()),
         'Unknown chemistry visible in base environment')
    # Factory must configure the owning modules before this first import.
    from proteinpotts.upstream import load_upstream
    site = load_upstream().site_descriptors(ctx['backbone'].float(), ctx['valid'].float()).float()
    need(site.shape == (1, n, 13), 'Owning self input shape differs')
    fractions, counts, blocked, audit = batched_exposure(
        torch, backbone=ctx['backbone'], valid_targets=item['eligible_target_mask'].to('cuda:0'),
        target_positions=positions, environment_xyz=xyz[0], atom_radii=radii[0],
        environment_visible=visible[0], environment_residue=owner, environment_sidechain=sidechain,
        frozen_directions=model._frozen_directions, query_frames=cg['geometry'].query_frames,
        bmm_points=cg['bmm_points'], squared_sum=cg['squared_sum_in_slow_order'],
        canonical_fraction=cg['canonical_fraction_from_count'],
        target_chunk=contract.get('target_chunk', 32), point_chunk=contract.get('point_chunk', 120),
        atom_chunk=contract.get('atom_chunk', 256), return_classes=classes)
    self_site = apply_h30_exposure(torch, site, positions, fractions)
    h = -model.self_net(self_site)
    need(h.shape == (1, n, 20) and bool(torch.isfinite(h[0, positions]).all()), 'Invalid h20')
    return dict(item=item, base=ctx, base_site=site, self_site=self_site, h=h,
        fractions=fractions, counts=counts, classes=blocked, audit=audit, canonical=canonical, h30=h30,
        env_xyz=xyz[0], radii=radii[0], visible=visible[0], owner=owner, sidechain=sidechain)


def gate_structure(torch, model, adapter, atoms, raw, contract, record):
    started = time.monotonic()
    eligible, _ = adapter.eligible_mask(raw)
    positions = select_queries(eligible.nonzero().flatten().tolist(), contract.get('gate_queries_per_structure', 7))
    result = calculate(torch, model, adapter, atoms, raw, contract, positions, classes=True)
    details = []
    full_count = int(contract.get('full_forward_per_structure', 1))
    need(1 <= full_count <= len(positions), 'At least one real full forward is required')
    for ordinal, position in enumerate(positions):
        own = adapter.adapt(raw, [position], atoms)
        ctx = {key: value.to('cuda:0') for key, value in own['context'].items()}
        xyz, radii, visible = result['h30'].__globals__['_environment_atoms'](ctx)
        expected_visible = result['visible'] & ~(result['sidechain'] & (result['owner'] == position))
        need(torch.equal(visible[0], expected_visible), 'Single-target visibility differs')
        need(torch.equal(xyz[0, visible[0]], result['env_xyz'][expected_visible])
             and torch.equal(radii[0, visible[0]], result['radii'][expected_visible]),
             'Single-target allowed coordinates/radii differ')
        fraction, blocked, _ = result['canonical'](ctx['backbone'], ctx['targets'], xyz, radii, visible,
            frozen_directions=model._frozen_directions, return_classifications=True)
        need(torch.equal(fraction[0, position], result['fractions'][ordinal]), 'Canonical fraction differs')
        need(torch.equal(blocked[0, position], result['classes'][ordinal]), 'Canonical960 classifications differ')
        reference_site = result['h30'](result['base_site'], ctx['backbone'], ctx['targets'], ctx,
                                      model._frozen_directions)
        need(torch.equal(reference_site[0, position], result['self_site'][0, position]), 'Canonical input13 differs')
        detail = dict(position=position, blocked_points_equal=960, fraction_exact=True,
            self_input13_exact=True, accessible_count=int(result['counts'][ordinal]))
        if ordinal < full_count:
            prediction = model(ctx)
            need(torch.equal(prediction['self_site_descriptors'][0, position], result['self_site'][0, position]),
                 'Full frozen forward input13 differs')
            error = float((prediction['self_energy'][0, position] - result['h'][0, position]).abs().max())
            need(error <= contract.get('self_h_atol', 2e-6), 'Full frozen forward h20 differs: '+str(error))
            detail.update(full_forward_h20_absmax=error, full_forward_h20_atol=contract.get('self_h_atol', 2e-6),
                          full_forward_self_input13_exact=True)
            del prediction
        if ordinal == 0:
            poison = copy.deepcopy(raw)
            seq = list(poison['seq'])
            seq[position] = AA[(AA.index(seq[position])+7) % 20]
            poison['seq'] = ''.join(seq)
            poison['xyz'][position, 4:] = float('nan')
            poison['mask'][position, 4:] = True
            adapter.equal_context(own['context'], adapter.adapt(poison, [position], atoms)['context'])
            detail['native_identity_sidechain_poison_context_equal'] = True
        details.append(detail)
    return dict(protein_id=str(record['input_id']), source=record['source'], length=record['length'],
        sample_id=record['sample_id'], queries=details, exposure_audit=result['audit'],
        elapsed_seconds=time.monotonic()-started)


FIELDS = (['protein_id', 'cluster_id', 'sample_id', 'source', 'position', 'chain_index', 'chain_id',
    'residue_index', 'insertion_code', 'native_aa', 'exposure_fraction', 'accessible_count',
    'phi_rad', 'psi_rad', 'phi_valid', 'psi_valid', 'backbone_class']
    + ['h_'+a for a in AA] + ['self_input_'+str(i).zfill(2) for i in range(13)])


def export_structure(torch, model, adapter, atoms, raw, contract, record, cluster, output):
    eligible, valid = adapter.eligible_mask(raw)
    positions = eligible.nonzero().flatten().tolist()
    result = calculate(torch, model, adapter, atoms, raw, contract, positions)
    h, inputs = result['h'][0, positions].cpu().tolist(), result['self_site'][0, positions].cpu().tolist()
    exposure, counts = result['fractions'].cpu().tolist(), result['counts'].cpu().tolist()
    phi, psi = backbone_angles(torch, raw, valid)
    data_path = output/'per_structure'/('protein_'+str(record['input_id'])+'.csv.gz')
    with gzip.open(data_path, 'xt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for ordinal, position in enumerate(positions):
            ci, chain, residue, insertion = chain_identity(raw, position)
            row = dict(protein_id=str(record['input_id']), cluster_id=cluster, sample_id=record['sample_id'],
                source=record['source'], position=position, chain_index=ci, chain_id=chain,
                residue_index=residue, insertion_code=insertion, native_aa=raw['seq'][position],
                exposure_fraction=exposure[ordinal], accessible_count=counts[ordinal],
                phi_rad='' if phi[position] is None else phi[position], psi_rad='' if psi[position] is None else psi[position],
                phi_valid=phi[position] is not None, psi_valid=psi[position] is not None,
                backbone_class=backbone_class(phi[position], psi[position]))
            row.update({'h_'+aa: h[ordinal][i] for i, aa in enumerate(AA)})
            row.update({'self_input_'+str(i).zfill(2): inputs[ordinal][i] for i in range(13)})
            writer.writerow(row)
    exclusions = []
    for position in range(len(raw['seq'])):
        if not bool(eligible[position]):
            reason = []
            if raw['seq'][position] not in AA:
                reason.append('unknown_nonstandard_AA')
            if not bool(valid[position]):
                reason.append('invalid_backbone_or_frame')
            exclusions.append(dict(protein_id=str(record['input_id']), position=position,
                native_aa=raw['seq'][position], reason=';'.join(reason)))
    info = dict(protein_id=str(record['input_id']), cluster_id=cluster, sample_id=record['sample_id'],
        source=record['source'], length=len(raw['seq']), eligible_targets=len(positions), excluded_sites=exclusions,
        original_record=record, data=ref(data_path), exposure_audit=result['audit'],
        metadata=dict(chain_id_map=raw['chain_id_map'], insertion_code=raw['insertion_code'],
            residue_idx=raw['residue_idx'].tolist(), chain_idx=raw['chain_idx'].tolist(),
            chain_breaks=raw['chain_breaks'].tolist()))
    write(data_path.with_suffix('.receipt.json'), info)
    return info


def run(args):
    started = time.monotonic()
    need(sha(args.contract) == args.contract_sha256, 'CLI contract pin differs')
    contract = read(args.contract)
    need(contract['schema'] == 'NecTo_BB150k_self_export_contract_v1' and contract['step'] == 150000,
         'Wrong BB150k export contract')
    native = read(pinned(contract['nll_contract']))
    configuration = pinned(native['evaluation_config'])
    cfg = read(configuration)
    arms = [a for a in cfg['arms'] if a['name'] == 'H30_atom_bb_allKreg']
    need(len(arms) == 1, 'Require final BB arm')
    arm = arms[0]
    checkpoint = pinned(contract['checkpoint'])
    need(sha(checkpoint) == 'a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890',
         'Final paper checkpoint differs')
    request_path = pinned(contract['request']) if 'request' in contract else Path(arm['run_dir'])/'evaluation_queue/step150000.json'
    request = read(request_path)
    need(request['step'] == 150000 and request['identity']['seed'] == 42, 'Formal request identity differs')
    # The owning factory constrains the physical checkpoint node to the formal
    # run. Keep the paper freeze as scientific identity, loading only a formal
    # request node whose full bytes are identical; do not modify that factory.
    load_checkpoint = pinned(dict(path=request['checkpoint'], sha256=request['checkpoint_sha256']))
    need(sha(load_checkpoint) == sha(checkpoint), 'Formal checkpoint differs from the frozen paper weights')
    panel = Path(native['panel_root'])
    original = read(pinned(native['original_contract']))
    for name, digest in original['files_sha256'].items():
        need(sha(panel/name) == digest, 'Panel asset differs: '+name)
    records = [json.loads(line) for line in (panel/'monitor.jsonl').read_text().splitlines() if line.strip()]
    need(len(records) == contract['expected_structures'] == 763, 'Panel structure count differs')
    need(sum(r['length'] for r in records) == contract['expected_raw_positions'], 'Raw panel count differs')
    cluster = cluster_components(records)
    need(len(set(cluster.values())) == 564, 'Global cluster component count differs')
    assignment, costs = assignments(records, args.shards)
    need(0 <= args.shard_index < args.shards, 'Shard index out of range')
    sources_sha = {name: sha(Path(__file__).with_name(name))
        for name in ('NecTo_export_self.py', 'self_exposure.py', 'self_metadata.py')}
    if args.mode == 'gate':
        selected_ids = {str(x) for x in contract['gate_input_ids']}
        selected = [r for r in records if str(r['input_id']) in selected_ids]
        need(len(selected) == len(selected_ids) and len(selected) >= 4, 'Fixed gate members absent')
    else:
        gate = read(pinned(contract['gate_receipt']))
        need(gate['state'] == 'passed' and gate['checkpoint_sha256'] == sha(checkpoint)
             and gate['worker_sources_sha256'] == sources_sha, 'Required matching real gate not passed')
        selected = [r for r in records if assignment[str(r['input_id'])] == args.shard_index]
    if args.limit_structures is not None:
        need(args.mode == 'gate', 'Extraction cannot silently limit the frozen panel')
        selected = sorted(selected, key=lambda r: (r['length'], int(r['input_id'])))[:args.limit_structures]
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == 'extract':
        (args.output/'per_structure').mkdir()
    for name, expected in arm['native_source_pins'].items():
        need(sha(Path(arm['native_code_root'])/name) == expected, 'Native source differs: '+name)
    sys.path.insert(0, str(arm['native_code_root']))
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    identity = runtime(torch)
    source = read(pinned(native['source_config']))
    adapter = load(pinned(native['adapter']), 'NecToSelfD0')
    legacy, atoms = adapter.dependencies(source['legacy'], source['atoms'])
    factory = load(pinned(arm['factory_source']), 'NecToSelfFactory')
    model, payload = factory.load_checkpoint(load_checkpoint, device='cuda:0', config=arm)
    need(payload['step'] == 150000 and payload['identity'] == request['identity'], 'Loaded checkpoint identity differs')
    model.float().eval()
    binding = dict(schema='NecTo_BB150k_self_binding_v1', model='H30_atom_bb_allKreg', seed=42,
        step=150000, checkpoint=ref(checkpoint), actual_load_checkpoint=ref(load_checkpoint),
        frozen_and_loaded_checkpoint_bytes_equal=True, request=ref(request_path), contract=ref(args.contract),
        nll_contract=contract['nll_contract'], configuration=ref(configuration), adapter=native['adapter'],
        source_config=native['source_config'], process=identity, worker_sources_sha256=sources_sha,
        self_sign='model self_energy=-SelfNet(self_input13)', aa_order=AA,
        masking='single target hides only its identity/SC; other allowed chemistry visible',
        exposure='H30 960-point target-free virtual-site probe; not native side-chain SASA',
        precision='FP32 SelfNet; FP64 exposure; no AMP/TF32/compile',
        scientific_sources=dict(model=ref(inspect.getfile(type(model))), self_net=ref(inspect.getfile(type(model.self_net)))),
        global_components=564, shard_index=args.shard_index, shards=args.shards,
        assignment_costs=costs, training_modified=False)
    write(args.output/'binding.json', binding)
    rows, gates, eligible_count, raw_count = [], [], 0, 0
    with (panel/'inputs.pack').open('rb') as pack, torch.no_grad():
        before = os.fstat(pack.fileno())
        for record in sorted(selected, key=lambda r: (r['length'], int(r['input_id']))):
            pack.seek(record['offset'])
            blob = pack.read(record['nbytes'])
            need(len(blob) == record['nbytes'] and hashlib.sha256(blob).hexdigest() == record['blob_sha'], 'Raw blob differs')
            raw = legacy.normalize(torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False))
            need(legacy.content_hash(raw) == record['content_sha'] and len(raw['seq']) == record['length'], 'Normalized content differs')
            if args.mode == 'gate':
                gates.append(gate_structure(torch, model, adapter, atoms, raw, contract, record))
            else:
                info = export_structure(torch, model, adapter, atoms, raw, contract, record, cluster[str(record['input_id'])], args.output)
                rows.append(info)
                eligible_count += info['eligible_targets']
                raw_count += info['length']
            progress(args.output/'progress.json', dict(mode=args.mode, completed=len(rows)+len(gates), total=len(selected),
                eligible_positions=eligible_count, raw_positions=raw_count, last_protein_id=str(record['input_id']),
                elapsed_seconds=time.monotonic()-started))
        after = os.fstat(pack.fileno())
    need((before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns), 'Pack changed')
    if args.mode == 'gate':
        write(args.output/'gate_receipt.json', dict(schema='NecTo_BB150k_self_gate_v1',
            state='passed' if args.limit_structures is None else 'partial_gate_only', checkpoint_sha256=sha(checkpoint),
            binding=binding, structures=gates, worker_sources_sha256=sources_sha, elapsed_seconds=time.monotonic()-started))
    else:
        write(args.output/'manifest.json', dict(schema='NecTo_BB150k_self_shard_v1', state='complete', binding=binding,
            structures=rows, structure_count=len(rows), eligible_positions=eligible_count, raw_positions=raw_count,
            cluster_mapping_global=cluster, expected_total_targets=contract['expected_targets'], elapsed_seconds=time.monotonic()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--contract', required=True, type=Path)
    parser.add_argument('--contract-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('gate', 'extract'))
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--limit-structures', type=int)
    args = parser.parse_args()
    try:
        run(args)
    except BaseException as error:
        if args.output.is_dir() and not (args.output/'failure.json').exists():
            write(args.output/'failure.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
