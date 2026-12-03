"""Run one logical 16-structure update across local NCCL ranks.

Every rank calls update with the same frozen inputs and a replica of the
committed model and optimizer. Set the rank's current CUDA device first.
The caller owns process-group initialization, checkpoints, and GPU assignment.
"""

import hashlib
import time


STRUCTURES_PER_UPDATE = 16
K_ELEMENTS = 19**2
ALL_K = 'all_generated_K'
HH_ONLY = 'actual_HH_only'


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _all_objects(value, dist, group, world_size):
    if world_size == 1:
        return [value]
    result = [None] * world_size
    dist.all_gather_object(result, value, group=group)
    return result


def _prepare_local(model, data, groups, kind, seed, step, contract, device, owning, native):
    import torch
    from adapter.d0_adapter import adapt
    from pottsenergy.graph import edge_mask, reciprocal_slot
    from proteinpotts.full_data import sample_targets
    from proteinpotts.upstream import load_upstream

    coupling_support = load_upstream().coupling_support
    prepared = []
    for j, group in groups:
        payloads = [data.load(input_id) for input_id in group]
        sampler = owning.sampler_batch(payloads)
        draw_seed = seed * 1000000 + step * 32 + j
        noise_seed = draw_seed + 100000000
        targets = sample_targets(sampler, kind, draw_seed, 48)
        _need(not bool((targets & ~sampler['mask']).any()), 'Owning sampler selected ineligible target')
        _need(bool((targets.sum(-1) > 0).all()), 'Empty structure target mask')
        items = [adapt(payload, targets[row, :len(payload['seq'])].nonzero().flatten(), data.atoms)
                 for row, payload in enumerate(payloads)]
        context, labels = owning.collate_contexts(items)
        context = owning.add_noise(owning.to_device(context, device),
                                   contract['training']['coordinate_noise_std_angstrom'], noise_seed)
        labels = labels.to(device)
        # Preserve the legacy byte stream for each hash, including padded rows.
        mask_bytes = targets.numpy().tobytes()
        noise_bytes = (native.tensor_bytes(context['backbone'])
                       + native.tensor_bytes(context['sidechain_coordinates']))
        with torch.no_grad():
            index = model.base.features._dist(context['backbone'][:, :, 1].float(), context['valid'].float())[1]
            keep = edge_mask(index, reciprocal_slot(index), context['valid'].float())
            keep = coupling_support(context['backbone'], index, keep, model.base.config.coupling_cutoff)
            neighbor_targets = context['targets'][torch.arange(len(group), device=device)[:, None, None], index]
            hh = keep & context['targets'][..., None] & neighbor_targets
            full_count, hh_count = (x * K_ELEMENTS for x in torch.stack((keep.sum(), hh.sum())).tolist())
        context['common_E_idx'] = index
        context['common_geometry_mask'] = context['valid'].clone()
        record = dict(microbatch=j, input_ids=list(group), structures=len(group), draw_seed=draw_seed,
                      noise_seed=noise_seed, target_counts=context['targets'].sum(-1).cpu().tolist(),
                      HH_denominator=hh_count, all_K_denominator=full_count)
        prepared.append((context, labels, record, mask_bytes, noise_bytes))
    return prepared


def _reduce_gradients(parameters, device, dist, group, world_size):
    import torch

    if world_size == 1:
        return sum(parameter.grad is not None for parameter in parameters)

    # AdamW distinguishes an unused parameter from an active zero-gradient one.
    active = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=device)
    dist.all_reduce(active, op=dist.ReduceOp.MAX, group=group)
    buckets = {}
    for parameter, used in zip(parameters, active.tolist()):
        if used:
            buckets.setdefault(parameter.dtype, []).append(parameter)

    with torch.no_grad():
        for dtype, bucket in buckets.items():
            flat = torch.empty(sum(p.numel() for p in bucket), dtype=dtype, device=device)
            offset = 0
            for parameter in bucket:
                view = flat.narrow(0, offset, parameter.numel()).view(parameter.shape)
                if parameter.grad is None:
                    view.zero_()
                else:
                    view.copy_(parameter.grad)
                offset += parameter.numel()
            # Each local objective already uses the global denominators.
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
            offset = 0
            for parameter in bucket:
                view = flat.narrow(0, offset, parameter.numel()).view(parameter.shape)
                if parameter.grad is None:
                    parameter.grad = torch.empty_like(parameter)
                parameter.grad.copy_(view)
                offset += parameter.numel()
    return sum(len(bucket) for bucket in buckets.values())


def _merge_records(payloads, groups, full_count, hh_count, denominator):
    errors = [payload['error'] for payload in payloads if payload['error'] is not None]
    _need(not errors, 'Rank forward/backward failed: ' + ' | '.join(errors))
    _need(all(payload['plan'] == payloads[0]['plan'] for payload in payloads), 'Rank update plans differ')
    ordered = sorted((entry for payload in payloads for entry in payload['results']),
                     key=lambda entry: entry[0]['microbatch'])
    _need([entry[0]['microbatch'] for entry in ordered] == list(range(len(groups))),
          'Distributed microbatch ownership must be complete and disjoint')
    _need([entry[0]['input_ids'] for entry in ordered] == groups, 'Distributed input order differs')
    _need(sum(entry[0]['structures'] for entry in ordered) == STRUCTURES_PER_UPDATE,
          'Distributed structure weighting differs')
    _need(sum(entry[0]['all_K_denominator'] for entry in ordered) == full_count
          and sum(entry[0]['HH_denominator'] for entry in ordered) == hh_count,
          'Distributed denominator ledger differs')

    target_hash, noise_hash = hashlib.sha256(), hashlib.sha256()
    nll = reg = 0.0
    targets = correct = atoms = 0
    records = []
    for record, mask_bytes, noise_bytes, local_nll, numerator, n_targets, n_correct, n_atoms in ordered:
        records.append(record)
        target_hash.update(mask_bytes)
        noise_hash.update(noise_bytes)
        nll += local_nll * record['structures'] / STRUCTURES_PER_UPDATE
        reg += numerator / denominator if denominator else 0.0
        targets += n_targets
        correct += n_correct
        atoms += n_atoms
    return dict(nll=nll, reg=reg, targets=targets, correct=correct, atom_records=atoms,
                target_sha256=target_hash.hexdigest(), noise_sha256=noise_hash.hexdigest(),
                microbatch_records=records)


def _seed_local_torch(torch, value):
    torch.random.default_generator.manual_seed(value)
    torch.cuda.manual_seed(value)


def update(model, opt, data, ids, kind, seed, step, contract, device, owning, native, scope,
           *, capture_full_K=None, group=None):
    """Preserve owning mask/noise streams and the whole-batch objective.

    Pass the frozen worker's ``capture_full_K`` for all-K. In multi-rank
    execution, dropout is seeded by update and global microbatch index.
    Single-rank execution keeps the old sequential dropout stream. SUM
    reduction changes FP32 accumulation order when multiple ranks have work.
    """
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    _need(scope in (ALL_K, HH_ONLY), 'Unrecognized regularizer scope')
    _need(scope != ALL_K or callable(capture_full_K), 'Pass the frozen all-K capture function')
    _need(len(ids) == STRUCTURES_PER_UPDATE, 'Exactly 16 structures required')
    _need(group is None or dist.is_initialized(), 'Process group is not initialized')
    rank = dist.get_rank(group) if dist.is_initialized() else 0
    world_size = dist.get_world_size(group) if dist.is_initialized() else 1
    _need(world_size >= 1 and 0 <= rank < world_size, 'Rank is outside the training group')
    if world_size > 1:
        _need(dist.get_backend(group) == 'nccl', 'The distributed GPU update requires NCCL')
    device = torch.device(device)
    _need(device.type == 'cuda' and device.index in (None, torch.cuda.current_device()),
          'Set the rank CUDA device before entering the update')
    torch.cuda.synchronize(device)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)

    groups = prepared = []
    error = None
    try:
        groups = owning.group_ids(data.source, ids, contract['training']['microbatch_token_limit'])
        groups = [list(map(int, item)) for item in groups]
        _need(all(groups) and [i for item in groups for i in item] == list(map(int, ids)),
              'Owning grouping did not preserve the full ordered draw')
        local = [(j, item) for j, item in enumerate(groups) if j % world_size == rank]
        prepared = _prepare_local(model, data, local, kind, seed, step, contract, device, owning, native)
    except Exception as exc:
        error = f'rank {rank}: {type(exc).__name__}: {exc}'
    totals = torch.tensor([sum(item[2]['all_K_denominator'] for item in prepared),
                           sum(item[2]['HH_denominator'] for item in prepared), int(error is not None)],
                          dtype=torch.int64, device=device)
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=group)
    full_count, hh_count, failed = totals.tolist()
    if failed:
        errors = _all_objects(error, dist, group, world_size)
        raise RuntimeError('Rank preparation failed: ' + ' | '.join(value for value in errors if value))
    denominator = full_count if scope == ALL_K else hh_count

    results = []
    error = None
    step_seed = seed * 1000000 + step
    lr = None
    try:
        lr = owning.learning_rate(step, contract)
        model.train()
        opt.zero_grad(set_to_none=True)
        for param_group in opt.param_groups:
            param_group['lr'] = lr
        _seed_local_torch(torch, step_seed)
        for context, labels, record, mask_bytes, noise_bytes in prepared:
            j = record['microbatch']
            if world_size > 1 and len(groups) > 1:
                # j=0 uses the original seed; j>0 gets a separate stream,
                # independent of rank and rank count.
                dropout_seed = step_seed + j * 0x9E3779B9
                _seed_local_torch(torch, dropout_seed)
                record['dropout_seed'] = dropout_seed
            if scope == ALL_K:
                with capture_full_K(model) as captured:
                    output = model(context)
                numerator = captured['numerator']
                _need(captured['denominator'] == record['all_K_denominator'], 'Forward all-K count differs')
            else:
                output = model(context)
                numerator = output['reg_numerator']
            _need(torch.equal(output['E_idx'], context['common_E_idx'])
                  and int(output['reg_denominator']) == record['HH_denominator'],
                  'Forward graph or HH count differs from preparation')
            _need(all(bool(torch.isfinite(output[key]).all())
                      for key in ('self_energy', 'atom_energy', 'K_energy', 'reg_numerator')),
                  'Nonfinite forward')
            logits = model.logits(output, labels)
            mask = output['targets']
            per_site = F.cross_entropy(logits.transpose(1, 2), labels.clamp(0, 19), reduction='none')
            nll = ((per_site * mask).sum(-1) / mask.sum(-1)).mean()
            loss = native.whole_micro_loss(nll, numerator, record['structures'], denominator)
            _need(bool(torch.isfinite(loss)), 'Nonfinite objective')
            loss.backward()
            results.append((record, mask_bytes, noise_bytes, float(nll.detach()), float(numerator.detach()),
                            int(mask.sum()), int(((logits.argmax(-1) == labels) & mask).sum()),
                            len(output['atom_energy'])))
    except Exception as exc:
        error = f'rank {rank}: {type(exc).__name__}: {exc}'
    plan = (groups, kind, seed, step, lr, scope)
    payloads = _all_objects(dict(error=error, plan=plan, results=results), dist, group, world_size)
    result = _merge_records(payloads, groups, full_count, hh_count, denominator)

    parameters = list(model.parameters())
    active = _reduce_gradients(parameters, device, dist, group, world_size)
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, contract['optimizer']['gradient_clip_norm'],
                                              error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize(device)
    resources = torch.tensor([time.monotonic() - started, torch.cuda.max_memory_allocated(device),
                              torch.cuda.max_memory_reserved(device)], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(resources, op=dist.ReduceOp.MAX, group=group)
    seconds, allocated, reserved = resources.tolist()
    dropout = 'per_global_microbatch' if world_size > 1 and len(groups) > 1 else 'original_sequential'
    result.update(step=step + 1, input_ids=list(map(int, ids)), kind=kind, lr=lr,
                  loss=result['nll'] + native.COEFFICIENT * result['reg'], grad_norm=float(grad_norm),
                  effective_structures=STRUCTURES_PER_UPDATE, microbatches=len(groups),
                  regularizer_denominator=denominator, regularizer_scope=scope,
                  actual_HH_denominator=hh_count, zero_HH_wholebatch=hh_count == 0,
                  zero_regularizer_denominator=denominator == 0, parameters_with_grad=active,
                  parameters_grad_None=len(parameters) - active, seconds_including_prepare_IO=seconds,
                  peak_allocated_bytes=int(allocated), peak_reserved_bytes=int(reserved),
                  distributed_world_size=world_size, distributed_working_ranks=min(world_size, len(groups)),
                  dropout_stream=dropout, ranking_eligible=True)
    return result
