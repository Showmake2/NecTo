#!/usr/bin/env python3
"""Train one H30 backbone-atom replica on one visible GPU."""

import argparse
from datetime import timedelta
import fcntl
from pathlib import Path
import random
import socket
import statistics
from types import SimpleNamespace

import h30_atom_bb_factory as f


def replica_exact(model, optimizer, owning, device):
    import torch
    import torch.distributed as dist

    values = dict(model.state_dict())
    for name, parameter in model.named_parameters():
        for key, value in optimizer.state.get(parameter, {}).items():
            values[f'AdamW:{name}:{key}'] = value
    digest = bytes.fromhex(owning.state_digest(values))
    local = torch.tensor(list(digest), dtype=torch.uint8, device=device)
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, local)
    f.need(all(torch.equal(other, local) for other in peers), 'Replicated model or AdamW state differs')


def build_follower(args, cfg, configured, data, contract, recovery, identity, worker):
    import torch

    a10, source, owning, _, _, _ = configured
    model, base, spec, _ = f.build_model(cfg, configured, args.device, atoms=data.atoms)
    optim = contract['optimizer']
    optimizer = torch.optim.AdamW(model.parameters(), lr=owning.learning_rate(0, contract),
                                  betas=tuple(optim['betas']), eps=optim['eps'], weight_decay=optim['weight_decay'])
    if recovery is None:
        return model, optimizer, 0
    state = torch.load(f.pin(recovery), map_location='cpu', weights_only=False)
    step = state['step']
    launch = f.read(Path(cfg['run_dir'])/'launch.json')
    f.need(launch['identity'] == identity and launch['base_config'] == base, 'Recovery launch differs')
    f.compare_model_spec(cfg, launch['model_spec'], spec, source)
    f.need(state['schema'] == a10.RECOVERY_SCHEMA and state['identity'] == identity
           and state['parameter_names'] == [name for name, _ in model.named_parameters()]
           and type(step) is int and 0 <= step <= f.END and recovery['step'] == step
           and state['generation'] == recovery['generation'] and state['draw_offset'] == step*16,
           'Recovery identity, parameter order or cursor differs')
    modules = dict(model.named_modules())
    f.need(set(modules) == set(state['training_modes']) and len(state['rng']['cuda']) == 1,
           'Recovery modes or per-rank CUDA RNG layout differs')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    worker.conditional_optimizer_check(model, optimizer, step)
    for name, module in modules.items():
        module.training = state['training_modes'][name]
    owning.restore_rng(state['rng'])
    return model, optimizer, step


def run(args):
    import numpy as np
    import torch
    import torch.distributed as dist

    cfg, original = f.load_config(args.config, args.config_sha256)
    f.need(socket.gethostname() == cfg['expected_host'] and args.world in f.WORLD_SIZES and 0 <= args.rank < args.world,
           'Wrong training host or rank')
    configured = f.configure(cfg, original)
    a10, source, owning, native, _, _ = configured
    from validation.runtime import current_gpu_memory

    f.parent_factory(cfg['parent_sources'])
    serial = f.imported(cfg['parent_sources']['NecTo_train_H30_atom.py'], 'NecToH30BBSerialTrain')
    serial.f = f
    worker = f.imported(cfg['a10_sources']['NecTo_train_formal_atom.py'], 'NecToH30BBAllKWorker')
    f.need(worker.formal is a10, 'Frozen all-K worker loaded a different A10 factory')
    ddp = f.imported(cfg['train_sources']['ddp_update.py'], 'NecToH30BBDDPUpdate')
    contract = f.read(source['scientific_contract'])
    f.need(contract['training']['effective_structures_per_update'] == 16
           and owning.learning_rate(100000, contract) == owning.learning_rate(f.END-1, contract) == 3e-5,
           'Original whole16/LR schedule differs')
    draws, schedule = f.sampling_arrays(cfg, source)
    f.need(torch.cuda.device_count() == 1, 'Expose exactly one physical GPU per rank')
    runtime = owning.setup_runtime(args)
    resources = current_gpu_memory(cfg['minimum_free_mib'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    identity = f.identity(cfg, args.config_sha256, original, configured, args.world)
    data = f.open_data(cfg, source, owning)
    try:
        dist.init_process_group('nccl', init_method=args.rendezvous, rank=args.rank,
                                world_size=args.world, timeout=timedelta(minutes=4))
        props = torch.cuda.get_device_properties(args.device)
        gpu_math = (props.name, props.major, props.minor, props.multi_processor_count)
        all_props = [None]*args.world
        dist.all_gather_object(all_props, gpu_math)
        f.need(all(value == gpu_math for value in all_props), 'Different GPUs can change the frozen CUDA noise draws')

        def control(step=None):
            value = torch.tensor([-1 if step is None else step], dtype=torch.int64, device=args.device)
            dist.broadcast(value, src=0)
            return int(value.item())

        def args_for(step):
            task = int(schedule[step*16, 0])
            f.need(0 <= task < len(owning.KINDS), 'Invalid frozen task schedule')
            return (data, draws[step*16:(step+1)*16].tolist(), owning.KINDS[task],
                    cfg['seed'], step, contract, args.device, owning, native, cfg['regularizer']['scope'])

        def parallel(model, optimizer, params, *, first):
            if first:
                replica_exact(model, optimizer, owning, args.device)
            result = ddp.update(model, optimizer, *params, capture_full_K=worker.capture_full_K)
            if first or result['step'] % f.INTERVAL == 0:
                replica_exact(model, optimizer, owning, args.device)
            return result

        if args.benchmark_steps is not None:
            f.need(not args.resume and 1 <= args.benchmark_steps <= f.END, 'Invalid independent benchmark')
            model, optimizer, _ = build_follower(args, cfg, configured, data, contract, None, identity, worker)
            rows = []
            for step in range(args.benchmark_steps):
                result = parallel(model, optimizer, args_for(step), first=step == 0)
                result['ranking_eligible'] = False
                rows.append(result)
            replica_exact(model, optimizer, owning, args.device)
            if args.rank == 0:
                times = [row['seconds_including_prepare_IO'] for row in rows]
                owning.atomic_json(args.output_dir/'benchmark.json',
                                   dict(schema='NecTo_H30_atom_bb_parallel_benchmark_v1',
                                        world_size=args.world, seed=cfg['seed'], start_step=0,
                                        steps=args.benchmark_steps, timed=rows, replica_exact=True,
                                        mean_seconds=statistics.mean(times), median_seconds=statistics.median(times),
                                        mean_after_first_two_seconds=statistics.mean(times[2:]) if len(times) > 2 else None,
                                        ranking_eligible=False, writes_formal_run=False))
            return

        out = Path(cfg['run_dir'])
        if args.rank == 0:
            f.need(out.exists() == args.resume, 'Fresh run requires a new path; resume requires the committed run')
            out.mkdir(parents=True, exist_ok=args.resume)
            with (out/'worker.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                for folder in ('checkpoints', 'evaluation_queue', 'recovery', 'history'):
                    (out/folder).mkdir(exist_ok=True)
                pointer = out/'recovery_pointer.json'
                if args.resume:
                    f.need(f.read(out/'identity.json') == identity, 'Resume identity differs')
                    value = f.read(pointer)
                    recovery = value['latest']
                    f.need(value['schema'] == 'NecTo_formal_atom_recovery_pointer_v1'
                           and value['generations'][-1] == recovery
                           and Path(recovery['path']).resolve().parent == out/'recovery',
                           'Wrong committed resume pointer')
                else:
                    f.need(not pointer.exists(), 'Fresh start encountered a recovery pointer')
                    owning.atomic_json(out/'identity.json', identity)
                    recovery = None
                dist.broadcast_object_list([recovery], src=0)
                first = True

                def update_and_report(model, optimizer, *params):
                    nonlocal first
                    control(params[4])
                    result = parallel(model, optimizer, params, first=first)
                    if first:
                        owning.atomic_json(args.output_dir/'first_update.json',
                                           dict(source=recovery, world_size=args.world, result=result, replica_exact=True))
                        first = False
                    return result

                delegate = SimpleNamespace(update=update_and_report,
                                           conditional_optimizer_check=worker.conditional_optimizer_check)
                serial.train(args, cfg, configured, delegate, data, draws, schedule, contract,
                             runtime, resources, out, identity)
                control()
        else:
            recovery_value = [None]
            dist.broadcast_object_list(recovery_value, src=0)
            model, optimizer, expected = build_follower(
                args, cfg, configured, data, contract, recovery_value[0], identity, worker)
            first = True
            while (step := control()) >= 0:
                f.need(step == expected, 'Unexpected global cursor')
                parallel(model, optimizer, args_for(step), first=first)
                first = False
                expected += 1
    finally:
        data.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--identity-receipt', type=Path, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--world', type=int, required=True, choices=f.WORLD_SIZES)
    parser.add_argument('--rendezvous', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--benchmark-steps', type=int)
    args = parser.parse_args()
    args.device = 'cuda:0'
    args.stop_after_updates = None
    run(args)
