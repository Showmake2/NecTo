#!/usr/bin/env python3
"""Fresh H30-atom all-K run with the original formal A10 update."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

sys.dont_write_bytecode = True
import h30_atom_factory as f


def restore_trace(path, trace_bytes, step, history):
    with path.open('r+b') as trace:
        size = os.fstat(trace.fileno()).st_size
        f.need(type(trace_bytes) is int and 0 <= trace_bytes <= size, 'Committed trace prefix missing')
        if trace_bytes:
            trace.seek(max(0, trace_bytes-262144))
            tail = trace.read(min(trace_bytes, 262144))
            f.need(tail.endswith(b'\n') and json.loads(tail[:-1].rsplit(b'\n', 1)[-1])['step'] == step, 'Committed trace endpoint differs')
        else:
            f.need(step == 0, 'Empty committed trace at a nonzero step')
        if size > trace_bytes:
            trace.seek(trace_bytes)
            with (history/f'uncommitted_trace_{time.time_ns()}.jsonl').open('xb') as copy:
                shutil.copyfileobj(trace, copy)
                copy.flush()
                os.fsync(copy.fileno())
            trace.truncate(trace_bytes)
            trace.flush()
            os.fsync(trace.fileno())


def run(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    cfg, original = f.load_config(args.config, args.config_sha256)
    configured = f.configure(cfg, original)
    a10, source, owning, native, _, _ = configured
    worker = f.imported(cfg['a10_sources']['NecTo_train_formal_atom.py'], 'NecTo_H30_atom_original_update')
    f.need(worker.formal is a10, 'Original update loaded a different A10 factory')
    contract = f.read(source['scientific_contract'])
    f.need(contract['training']['effective_structures_per_update'] == 16
           and owning.learning_rate(100000, contract) == owning.learning_rate(f.END-1, contract) == 3e-5,
           'Frozen batch/LR contract differs')
    draws, schedule = f.sampling_arrays(cfg, source)

    import numpy as np
    import torch
    from validation.runtime import current_gpu_memory, data_arguments

    runtime = owning.setup_runtime(args)
    resources = current_gpu_memory(cfg['minimum_free_mib'])
    f.need(torch.cuda.device_count() == 1, 'One visible GPU required')
    out = Path(cfg['run_dir'])
    f.need(not out.exists() or args.resume, 'Existing run requires --resume')
    out.mkdir(parents=True, exist_ok=args.resume)
    with (out/'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in ('checkpoints', 'evaluation_queue', 'recovery', 'history'):
            (out/folder).mkdir(exist_ok=True)
        identity = f.identity(cfg, args.config_sha256, original, configured)
        identity_path = out/'identity.json'
        if identity_path.exists():
            f.need(f.read(identity_path) == identity, 'Existing run identity differs')
        else:
            f.need(not (out/'recovery_pointer.json').exists(), 'Committed recovery has no run identity')
            owning.atomic_json(identity_path, identity)
        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        data = owning.Data(data_arguments(source))
        try:
            train(args, cfg, configured, worker, data, draws, schedule, contract, runtime, resources, out, identity)
        finally:
            data.close()


def train(args, cfg, configured, worker, data, draws, schedule, contract, runtime, resources, out, identity):
    import torch

    a10, source, owning, native, _, _ = configured
    pointer = out/'recovery_pointer.json'
    trace_path = out/'training.jsonl'
    committed = pointer.exists()
    model, base, model_spec, initialization = f.build_model(cfg, configured, args.device, atoms=data.atoms, verify_initial=not committed)
    opt_cfg = contract['optimizer']
    optimizer = torch.optim.AdamW(model.parameters(), lr=owning.learning_rate(0, contract),
                                  betas=tuple(opt_cfg['betas']), eps=opt_cfg['eps'], weight_decay=opt_cfg['weight_decay'])
    names = [name for name, _ in model.named_parameters()]
    modules = dict(model.named_modules())
    step, generation, last_saved = 0, -1, -1
    latest = None
    config_ref = f.ref(args.config.resolve(), args.config_sha256)
    if committed:
        launch = f.read(out/'launch.json')
        f.need(launch['identity'] == identity and launch['base_config'] == base, 'Committed launch model/configuration differs')
        f.compare_model_spec(cfg, launch['model_spec'], model_spec, source)
        model_spec = launch['model_spec']
        pointers = f.read(pointer)
        latest = pointers['latest']
        f.need(pointers['schema'] == 'NecTo_formal_atom_recovery_pointer_v1' and pointers['generations'][-1] == latest
               and Path(latest['path']).resolve().parent == out/'recovery', 'Committed recovery pointer differs')
        state = torch.load(f.pin(latest), map_location='cpu', weights_only=False)
        step = state['step']
        f.need(state['schema'] == a10.RECOVERY_SCHEMA and state['identity'] == identity and state['parameter_names'] == names, 'Recovery identity or parameter order differs')
        f.need(type(step) is int and 0 <= step <= f.END and latest['step'] == step
               and latest['generation'] == state['generation'] and state['draw_offset'] == step*16, 'Recovery step, generation or draw offset differs')
        f.need(set(state['training_modes']) == set(modules) and len(state['rng']['cuda']) == 1, 'Recovery mode or CUDA RNG layout differs')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        worker.conditional_optimizer_check(model, optimizer, step)
        for name, module in modules.items():
            module.training = state['training_modes'][name]
        restore_trace(trace_path, state['trace_bytes'], step, out/'history')
        owning.restore_rng(state['rng'])
        generation, last_saved = state['generation'], step
        del state
    else:
        f.need(not trace_path.exists() or trace_path.stat().st_size == 0, 'Nonempty training trace without a committed recovery')
        owning.atomic_json(out/'initialization.json', initialization)
        owning.atomic_json(out/'launch.json', dict(runtime=runtime, GPU_before=resources, identity=identity,
                           training_config=config_ref, base_config=base, model_spec=model_spec))

    stop = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    last_save = time.monotonic()
    with trace_path.open('ab') as trace:
        def save(permanent=False):
            nonlocal generation, latest, last_saved, last_save
            if last_saved == step:
                return
            trace.flush()
            os.fsync(trace.fileno())
            worker.conditional_optimizer_check(model, optimizer, step)
            generation += 1
            name = f'step{step:06d}.pt' if permanent else f'rolling{generation%2}.pt'
            path = out/'recovery'/name
            value = dict(schema=a10.RECOVERY_SCHEMA, identity=identity, step=step, draw_offset=step*16,
                         generation=generation, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rng=owning.capture_rng(), trace_bytes=trace.tell(), parameter_names=names,
                         training_modes={n: m.training for n, m in modules.items()},
                         conditional_optimizer_policy='grad_None parameters may have no state; individual Adam counters are not global step')
            owning.atomic_torch(path, value)
            previous = latest
            latest = dict(**f.ref(path), step=step, generation=generation)
            owning.atomic_json(pointer, dict(schema='NecTo_formal_atom_recovery_pointer_v1', latest=latest,
                                             generations=[x for x in (previous, latest) if x is not None]))
            last_saved, last_save = step, time.monotonic()

        def checkpoint_and_queue():
            save(permanent=True)
            path = out/'checkpoints'/f'step{step:06d}.pt'
            if path.exists():
                existing = torch.load(path, map_location='cpu', weights_only=False)
                f.need(existing['schema'] == a10.CHECKPOINT_SCHEMA and existing['identity'] == identity
                       and existing['step'] == step and existing['training_config'] == config_ref
                       and owning.state_digest(existing['model']) == owning.state_digest(model.state_dict()), 'Existing checkpoint differs')
            else:
                owning.atomic_torch(path, dict(schema=a10.CHECKPOINT_SCHEMA, step=step, variant=f.VARIANT, seed=cfg['seed'],
                                    model=model.state_dict(), base_config=base, identity=identity, model_spec=model_spec, training_config=config_ref))
            if step == 0:
                return
            request = dict(schema='NecTo_R2_formal_atom_evaluation_request_v1', protocol='NecTo_R2_formal_atom_PPI_v1',
                           step=step, variant=f.VARIANT, seed=cfg['seed'], identity=identity, checkpoint=str(path), checkpoint_sha256=f.sha(path),
                           ranking_eligible=True, mode='formal', backend='r2', run_dir=str(out), training_config=config_ref,
                           required_evaluation='PPI_SPCC_NDCG_full_quantitative', wait_for_metrics=False)
            path = out/'evaluation_queue'/f'step{step:06d}.json'
            if path.exists():
                f.need(f.read(path) == request, 'Existing formal evaluation request differs')
            else:
                owning.atomic_json(path, request)

        if step % f.INTERVAL == 0:
            checkpoint_and_queue()
        first_step = step
        while step < f.END and not stop[0] and (args.stop_after_updates is None or step-first_step < args.stop_after_updates):
            task = int(schedule[step*16, 0])
            f.need(0 <= task < len(owning.KINDS), 'Invalid frozen task schedule')
            ids = draws[step*16:(step+1)*16].tolist()
            result = worker.update(model, optimizer, data, ids, owning.KINDS[task], cfg['seed'], step, contract,
                                   args.device, owning, native, cfg['regularizer']['scope'])
            step += 1
            trace.write((json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n').encode())
            print(json.dumps({k: result[k] for k in ('step', 'kind', 'nll', 'reg', 'loss', 'grad_norm', 'lr', 'seconds_including_prepare_IO')}), flush=True)
            if step % 10 == 0:
                trace.flush()
            if step % f.INTERVAL == 0:
                checkpoint_and_queue()
            elif time.monotonic()-last_save >= cfg['recovery_interval_seconds'] or stop[0]:
                save()
            if step % 10 == 0 or step == first_step+1:
                owning.atomic_json(out/'state.json', dict(step=step, draw_offset=step*16, stage='training_async_PPI', ranking_eligible=True, eval_pending=True))
        save(permanent=step % f.INTERVAL == 0)
    done = step == f.END
    stage = 'train_done_eval_pending' if done else 'stopped_recoverable'
    owning.atomic_json(out/'completion.json', dict(schema='NecTo_formal_atom_training_completion_v1', state=stage, step=step,
                       training_complete=done, eval_pending=True, all_scientific_evaluation_complete=False, identity=identity, latest_recovery=latest))
    owning.atomic_json(out/'state.json', dict(step=step, draw_offset=step*16, stage=stage, ranking_eligible=True, eval_pending=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--identity-receipt', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-updates', type=int)
    args = parser.parse_args()
    f.need(args.stop_after_updates is None or args.stop_after_updates > 0, 'Positive update limit required')
    run(args)
