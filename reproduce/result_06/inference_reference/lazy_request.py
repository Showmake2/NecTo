"""Frozen coverage expansion: propose masks, then score their actual contexts.

The fixed-context table is a proposal surrogate ONLY. Its bounds are not bounds
on the native context-dependent NecTo score. No oracle/reference is readable.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

R = Path(os.environ['NECTO_BENCHMARK_INPUTS']) if 'NECTO_BENCHMARK_INPUTS' in os.environ else None
MODEL = '459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parts(ev, sites):
    answer = [(1, list(range(len(sites))), ev.cache['complex', sites])]
    if ev.task == 'ppi':
        for partner in (0, 1):
            ids = (ev.item['partner'] == partner).nonzero().flatten().tolist()
            inverse = {p: i for i, p in enumerate(ids)}
            cols = [j for j, p in enumerate(sites) if p in inverse]
            if cols:
                answer.append((-1, cols, ev.cache['p' + str(partner), tuple(inverse[sites[j]] for j in cols)]))
    return answer


def dense(ev, sites, np):
    n = len(sites)
    fields = np.zeros((n, 21), dtype=np.float64)
    pairs = np.zeros((n, n, 21, 21), dtype=np.float64)
    for sign, cols, table in parts(ev, sites):
        for i, j in enumerate(cols):
            fields[j] += sign * table['fields'][i]
        for i, j, matrix in table['pairs']:
            pairs[cols[i], cols[j]] += sign * matrix
    return fields, pairs


def surrogate_matrix(ev, pool, k, np, single_fields=None):
    """Upper bounds on fixed-surrogate score, never native-score pruning."""
    f, p = dense(ev, pool, np)
    wt = ev.item['S'][list(pool)].numpy()
    u = f - f[np.arange(len(pool)), wt, None]
    v = np.zeros_like(p)
    for i, j in itertools.combinations(range(len(pool)), 2):
        a = p[i, j]
        u[i] += a[:, wt[j]] - a[wt[i], wt[j]]
        u[j] += a[wt[i], :] - a[wt[i], wt[j]]
        v[i, j] = a - a[:, wt[j], None] - a[wt[i], None, :] + a[wt[i], wt[j]]
    if single_fields is not None:
        # Native single-mutant marginals improve the proposal surrogate, but
        # do not make its cross-context bounds valid for the native objective.
        u = np.asarray(single_fields, dtype=np.float64)
    result = np.zeros((len(pool), len(pool)), dtype=np.float64)
    for i, j in itertools.combinations(range(len(pool)), 2):
        ai = [a for a in range(20) if a != wt[i]]
        aj = [a for a in range(20) if a != wt[j]]
        scores = (u[i, :, None] + u[j, None, :]) / (k - 1) + v[i, j]
        result[i, j] = result[j, i] = scores[np.ix_(ai, aj)].max()
    return result


def propose(matrix, k, budget, seed, torch, np, device, chains=128, steps=64):
    """Exactly-k position SA on GPU; fixed budget, deterministic seed."""
    n = len(matrix)
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.as_tensor(matrix, device=device)
    state = torch.rand((chains, n), device=device, generator=gen).argsort(dim=1)[:, :k].sort(dim=1).values
    rows = torch.arange(chains, device=device)
    def value(s):
        return sum(q[s[:, i], s[:, j]] for i, j in itertools.combinations(range(k), 2))
    scores = value(state)
    trajectory = [state.clone()]
    scale = max(float(np.std(matrix[np.triu_indices(n, 1)])), 1.e-6)
    for t in range(steps):
        proposal = state.clone()
        col = torch.randint(k, (chains,), device=device, generator=gen)
        occupied = torch.zeros((chains, n), device=device, dtype=torch.bool)
        occupied.scatter_(1, state, True)
        noise = torch.rand((chains, n), device=device, generator=gen).masked_fill(occupied, -1.)
        proposal[rows, col] = noise.argmax(dim=1)
        proposal = proposal.sort(dim=1).values
        new = value(proposal)
        temperature = scale * (0.01 ** (t / max(steps - 1, 1)))
        accept = torch.log(torch.rand((chains,), device=device, generator=gen).clamp_min(1.e-30)) < (new - scores) / temperature
        state = torch.where(accept[:, None], proposal, state)
        scores = torch.where(accept, new, scores)
        trajectory.append(state.clone())
    seen = {tuple(map(int, s)) for s in torch.cat(trajectory).cpu().tolist()}
    # Fallback uses random masks, never oracle identities or native scores.
    rng = np.random.default_rng(seed)
    while len(seen) < min(budget, math.comb(n, k)):
        seen.add(tuple(sorted(rng.choice(n, k, replace=False).tolist())))
    ranked = sorted(seen, key=lambda s: (-sum(matrix[i, j] for i, j in itertools.combinations(s, 2)), s))
    # Enumerate cheap proxy position scores only. No native model evaluation,
    # amino-acid expansion or reference lookup occurs in this coverage guard.
    # Preserve SA-derived diversity and add every globally top-budget proxy mask.
    global_ranked = sorted(itertools.combinations(range(n), k),
                           key=lambda s: (-sum(matrix[i, j] for i, j in itertools.combinations(s, 2)), s))
    sa_selected = ranked[:budget]
    guard_selected = global_ranked[:budget]
    covered = sorted(set(sa_selected) | set(guard_selected))
    assert set(guard_selected) <= set(covered)
    return covered, {'chains': chains, 'steps': steps, 'unique_masks_visited': len(seen),
                     'sa_selected_masks': len(sa_selected), 'proxy_guard_budget': budget,
                     'proxy_masks_scored': math.comb(n, k), 'proxy_guard_selected_masks': len(guard_selected),
                     'proxy_guard_added_masks': len(set(guard_selected)-set(sa_selected)),
                     'selected_masks': len(covered), 'native_score_pruning': False,
                     'coverage_rule': 'union of SA-retained masks and complete top-budget proxy ranking',
                     'proxy_coverage_global_top_budget_verified': True}


def expand(ev, pool, selected, k, torch, np, device):
    """All 19^k amino-acid assignments for each selected actual target set."""
    digits = np.array(list(itertools.product(range(19), repeat=k)), dtype=np.int64)
    wt = ev.item['S'][list(pool)].numpy()
    alternatives = np.array([[a for a in range(20) if a != w] for w in wt])
    winners = []
    for start in range(0, len(selected), 32):
        batch = selected[start:start + 32]
        fields, pairs, natives, aa = [], [], [], []
        for local in batch:
            sites = tuple(pool[i] for i in local)
            f, p = dense(ev, sites, np)
            fields.append(f)
            pairs.append(p)
            natives.append(wt[list(local)])
            aa.append(alternatives[np.array(local)[None, :], digits])
        f = torch.as_tensor(np.array(fields), device=device)
        p = torch.as_tensor(np.array(pairs), device=device)
        native = torch.as_tensor(np.array(natives), device=device)
        states = torch.as_tensor(np.array(aa), device=device)
        r = torch.arange(len(batch), device=device)[:, None]
        scores = torch.zeros(states.shape[:2], device=device, dtype=torch.float64)
        for i in range(k):
            scores += f[r, i, states[:, :, i]] - f[r, i, native[:, i, None]]
        for i, j in itertools.combinations(range(k), 2):
            scores += p[r, i, j, states[:, :, i], states[:, :, j]] - p[r, i, j, native[:, i, None], native[:, j, None]]
        # The input alphabet order is lexical. Stable sorting preserves ties.
        best = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :10]
        values = scores.gather(1, best).cpu().numpy()
        ids = best.cpu().numpy()
        for row, local in enumerate(batch):
            for j in range(10):
                winners.append({'candidate': list(local) + aa[row][ids[row, j]].tolist(), 'score': float(values[row, j])})
    return sorted(winners, key=lambda x: (-x['score'], x['candidate']))[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', required=True)
    ap.add_argument('--order', type=int, choices=[2, 3], required=True)
    ap.add_argument('--method', choices=['Exhaustive', 'LazySA'], required=True)
    ap.add_argument('--native-single-proxy', action='store_true')
    ap.add_argument('--dual-proxy', action='store_true')
    ap.add_argument('--seed', type=int, default=20261023)
    ap.add_argument('--mask-budget', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if R is None: raise RuntimeError('Set NECTO_BENCHMARK_INPUTS to the external roster20/input directory before running inference.')
    assert not args.out.exists()
    def guard(event, values):
        if event == 'open' and isinstance(values[0], (str, bytes)):
            name = os.fsdecode(values[0])
            if '/exact/' in name or '/references/' in name or '/requests/' in name and name != str(args.out):
                raise RuntimeError('Oracle/other-request access forbidden')
    sys.addaudithook(guard)
    cold = load('cold_source', Path(__file__).with_name('a1_resident.py'))
    row = next(x for x in json.loads((R / 'roster20.json').read_text()) if x['key'] == args.key)
    b, _, engine, descriptors, model = cold.load_resident(SimpleNamespace(device='cuda:0'))
    assert model['model_identity']['inference_checkpoint_sha256'] == MODEL
    from cached_preparation import evaluator_class
    torch, np = b.torch, b.np
    cls = evaluator_class(b)
    pool = tuple(row['sites20'])
    budget = args.mask_budget
    assert 1 <= budget <= math.comb(len(pool), args.order)
    with torch.inference_mode():
        clock = cold.WorkflowClock(b, engine.device)
        with clock.stage('raw_input_seconds'):
            raw = Path(row['source_file']).read_bytes()
            selected_text = '\n'.join(line for line in raw.decode().splitlines()
                                      if line.startswith(('ATOM  ', 'HETATM')) and len(line) > 21
                                      and line[21] in row['left_chains'] + row['right_chains']) + '\nEND\n'
            item, records = b.build_item(b.parse_pdb(selected_text), dict(task='ppi' if row['task'] == 'ppi' else 'ddg',
                                                                       left=row['left_chains'], right=row['right_chains']))
            original_keys = tuple(item)
        with clock.stage('geometry_descriptors_seconds'):
            ev = cls(engine, item, row['task'])
            assert not ev.cache and ev.count == 0
            for unit in ev.units.values():
                unit['site'] = descriptors(unit['X'][None].to(ev.device), unit['mask'][None].to(ev.device).float())[0].cpu()
        surrogate_contexts = 0
        proposal = None
        if args.method == 'LazySA':
            with clock.stage('surrogate_context_seconds'):
                ev.ensure([pool])
                single_fields = None
                if args.native_single_proxy:
                    ev.ensure([(p,) for p in pool])
                    single_fields = []
                    for p in pool:
                        field, _ = dense(ev, (p,), np)
                        single_fields.append(field[0] - field[0, int(item['S'][p])])
                surrogate_contexts = ev.count
                matrix = surrogate_matrix(ev, pool, args.order, np, single_fields)
                second_matrix = surrogate_matrix(ev, pool, args.order, np) if args.dual_proxy else None
            with clock.stage('position_SA_seconds'):
                selected, proposal = propose(matrix, args.order, budget, args.seed, torch, np, engine.device)
                if args.dual_proxy:
                    assert args.native_single_proxy
                    second, second_proof = propose(second_matrix, args.order, budget, args.seed, torch, np, engine.device)
                    selected = sorted(set(selected) | set(second))
                    proposal = {'views': [proposal, second_proof], 'selected_masks': len(selected),
                                'per_view_mask_budget': budget, 'native_score_pruning': False}
            if args.native_single_proxy:
                # Do not reuse singleton score outputs in final PPI batches.
                # Structure/atom feature caches can be reused exactly.
                proxy_ev = ev
                ev = cls(engine, item, row['task'])
                for name, unit in ev.units.items():
                    unit['site'] = proxy_ev.units[name]['site']
                ev.structures = proxy_ev.structures
                ev.count = surrogate_contexts
        else:
            selected = list(itertools.combinations(range(len(pool)), args.order))
        with clock.stage('selected_native_context_seconds'):
            ev.ensure([tuple(pool[i] for i in s) for s in selected])
        with clock.stage('full_alphabet_expansion_and_exact_ranking_seconds'):
            top = expand(ev, pool, selected, args.order, torch, np, engine.device)
        with clock.stage('output_JSON_seconds'):
            native = [int(item['S'][p]) for p in pool]
            answer, answer_sha, answer_bytes = cold.materialize_top10({'top10': top}, records, row, native, args.order)
        total = clock.elapsed()
        count_inside_timer = ev.count
        # Native scoring and canonical identity checks occur AFTER return timing.
        assert hashlib.sha256(raw).hexdigest() == row['source_sha256']
        assert cold.sha(row['input']) == row['input_sha256']
        canonical = torch.load(row['input'], map_location='cpu', weights_only=False)
        for name in original_keys:
            x, y = item[name], canonical['item'][name]
            assert (torch.equal(x, y) and x.dtype == y.dtype) if isinstance(x, torch.Tensor) else x == y
        assert cold.encode(records) == cold.encode(canonical['records'])
        changes = [{pool[i]: int(a) for i, a in zip(x['candidate'][:args.order], x['candidate'][args.order:])} for x in top]
        # Compare with the original unoptimized evaluator using identical
        # target grouping and batch shapes, under the frozen FP64 readout.
        # The convenience API returns lower-precision scores and is not the
        # FP64 numerical-reference contract used in the earlier benchmark.
        from a1_training_reference import PreparedContextPotts as TrainingModel
        from proteinpotts.data import collate,make_context,to_device
        parity_batch=to_device(collate([item]),engine.device)
        parity_targets=torch.zeros_like(parity_batch['mask']);parity_targets[0,[pool[i] for i in selected[0]]]=True
        parity_context=make_context(parity_batch,parity_targets)
        training_out=TrainingModel.forward(engine.model,parity_context)
        inference_out=engine.model(parity_context)
        training_parity=max(float((training_out[k]-inference_out[k]).abs().max()) for k in ['field','K','reg'])
        assert training_parity==0, 'A1 training-forward parity failed'
        del training_out,inference_out,parity_batch,parity_context
        original = b.Evaluator(engine, item, row['task'])
        for name, unit in original.units.items():
            unit['site'] = ev.units[name]['site']
        original.ensure([tuple(pool[i] for i in s) for s in selected])
        expected = original.cached(changes)
        table_error_bound = 0.
        for key, old in original.cache.items():
            new = ev.cache[key]
            bound = 2 * float(np.max(np.abs(old['fields'] - new['fields']), axis=1).sum())
            assert [(i, j) for i, j, _ in old['pairs']] == [(i, j) for i, j, _ in new['pairs']]
            for (_, _, x), (_, _, y) in zip(old['pairs'], new['pairs']):
                bound += 2 * float(np.max(np.abs(x - y)))
            table_error_bound = max(table_error_bound, bound)
        native_error = float(np.max(np.abs(np.asarray(expected) - np.array([x['score'] for x in top]))))
        numerical_pass = bool(np.allclose(expected, [x['score'] for x in top], atol=1.e-8, rtol=1.e-10) and table_error_bound <= 1.e-8)
        result = dict(status='complete' if numerical_pass else 'numerical_gate_failed', key=args.key,
                      order=args.order, method=args.method, seed=args.seed, length=row['length'],
                      end_to_end_seconds=total, stage_seconds=clock.stages,
                      selected_masks=[list(x) for x in selected], mask_budget=budget if proposal else None,
                      proposal=proposal, surrogate_contexts=surrogate_contexts,
                      native_single_proxy=args.native_single_proxy,
                      dual_proxy=args.dual_proxy,
                      native_contexts=count_inside_timer - surrogate_contexts,
                      total_contexts=count_inside_timer, all_native_masks=math.comb(len(pool), args.order),
                      full_sequence_evaluations=len(selected) * 19 ** args.order,
                      top10=answer, answer_sha256=answer_sha, answer_bytes=answer_bytes,
                      native_score_error=native_error, native_numerical_pass=numerical_pass,
                      per_component_all_sequence_score_error_bound=table_error_bound,
                      training_forward_error=training_parity,
                      native_audit='original uncached evaluator, same target grouping and batch shapes, FP64 readout',
                      source_sha256=row['source_sha256'], input_sha256=row['input_sha256'], model=model,
                      reference_access='forbidden; external audit only after process exit',
                      score_definition='original actual-target-set NecTo; WT reference; PPI complex minus partners',
                      proposal_definition='two proxy views; SA candidates union complete proxy top-budget coverage; NOT native-score bounds; no native pruning',
                      timing='resident model; raw input through full Top10 JSON; native audit excluded; empty real caches',
                      source_pins={str(p): cold.sha(p) for p in [Path(__file__), Path(__file__).with_name('cached_preparation.py'), Path(__file__).with_name('a1_resident.py')]},
                      finished=time.time())
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps({k: result[k] for k in ['status', 'key', 'order', 'method', 'end_to_end_seconds', 'total_contexts', 'native_score_error']}), flush=True)
        if not numerical_pass:
            raise RuntimeError('Original score numerical equivalence gate failed; receipt retained')


if __name__ == '__main__':
    main()
