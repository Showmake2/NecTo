"""Low-cost relocation check using frozen stage tables and sampled backgrounds.

No training, model inference, comparison method or new timing experiment runs.
R2/R3 sample whole backgrounds (never arbitrary rows within a correlation).
R1/R4/R5/R6 execute the existing inexpensive saved-table postprocessing.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import platform
import sys
import traceback

import numpy as np
import pandas as pd
import run as replay


def check_saved_outputs(number, out):
    specifications = {
        1: [('training_composition.csv', ['source'], ['training_inputs','fraction'])],
        4: [],  # Current p53-MDM2 runner independently checks its saved state identities and closure.
        5: [('ablation_summary.csv', ['condition','version','task','step','metric'], ['groups','n','weighted_mean','weighted_median'])],
        6: [('paired_speedup_summary.csv', ['task','order'], ['pairs','paired_speedup_median','exhaustive_seconds_mean','accelerated_seconds_mean','minimum_recall10'])]
    }
    return {name: replay.check_columns(replay.read(out/name), replay.read(Path(__file__).resolve().parent/'expected_outputs'/f'result_{number:02}'/name), keys, columns)
            for name, keys, columns in specifications[number]}


def compare(rows, identity, metric, actual, expected, tolerance=1e-11):
    a, b = float(actual), float(expected)
    if np.isfinite(a) != np.isfinite(b):
        raise AssertionError((identity, metric, 'finite-value mask mismatch', a, b))
    delta = abs(a-b) if np.isfinite(a) else 0.0
    if delta >= tolerance:
        raise AssertionError((identity, metric, a, b, delta, tolerance))
    rows.append(dict(identity=identity, metric=metric, actual=a, expected=b,
                     absolute_difference=delta, tolerance=tolerance))


def sample2(src, out, rng, count):
    from genotype_inventory import audit as audit_inventory
    inventory = audit_inventory(src, out/'genotype_inventory')
    wide = replay.read(src/'raw_units_scores.csv.gz')
    reference = replay.read(src/'per_background.csv')
    methods = json.loads((src/'raw_export_manifest.json').read_text('utf8'))['methods']
    population = sorted(wide.group.unique())
    selected = rng.choice(population, size=min(count, len(population)), replace=False).tolist()
    comparisons = []
    hashes = []
    for group in selected:
        g = wide[wide.group == group]
        for method in methods:
            observed = g[np.isfinite(replay.number(g[method]))]
            ref = reference[(reference.group == group) & (reference.method == method)]
            if not len(observed):
                if len(ref):
                    raise AssertionError((group, method, 'unexpected empty-coverage reference'))
                hashes.append(dict(group=group, method=method, n=0, status='no finite scores; reference also absent'))
                continue
            if len(ref) != 1:
                raise AssertionError((group, method, 'reference key count', len(ref)))
            ref = ref.iloc[0]
            calculated = replay.metrics(replay.number(observed.y), replay.number(observed[method]))
            identity = f'{group} / {method}'
            for metric, key in [('n','n'), ('SPCC','SPCC'), ('NDCG','NDCG_high_10')]:
                compare(comparisons, identity, metric, calculated[key], ref[metric])
            digest = hashlib.sha256(''.join(str(x)+'\n' for x in sorted(observed.unit_id)).encode()).hexdigest()
            if digest != str(ref.unit_IDs_LF_sha256):
                raise AssertionError((identity, 'effective observation IDs differ'))
            hashes.append(dict(group=group, method=method, n=len(observed), sha256=digest, status='matched'))
    pd.DataFrame(comparisons).to_csv(out/'sample_comparisons.csv', index=False)
    pd.DataFrame(hashes).to_csv(out/'effective_ids.csv', index=False)
    return dict(level='sampled complete backgrounds: frozen unit scores to SPCC/NDCG',
                sampled_backgrounds=selected, available_backgrounds=len(population), methods=methods,
                comparisons=len(comparisons), maximum_absolute_difference=max(r['absolute_difference'] for r in comparisons),
                effective_ID_hashes_matched=True, full_result_replay=False, genotype_inventory=inventory)


def sample3(src, out, rng, count):
    labels = replay.read(src/'labels.csv')
    exact = labels[labels.censoring == 'none']
    scores = replay.read(src/'baseline_scores.csv.gz')
    scores = scores[scores.method != 'NecTo']
    necto = replay.read(src/'necto_predictions.csv').rename(columns={'id':'prediction_id'})
    necto['method'] = 'NecTo'
    scores = pd.concat([scores[['method','prediction_id','score']], necto[['method','prediction_id','score']]], ignore_index=True)
    if scores.duplicated(['method','prediction_id']).any():
        raise AssertionError('Duplicate prediction keys')
    population = sorted(exact.background.unique())
    selected = rng.choice(population, size=min(count, len(population)), replace=False).tolist()
    reference = replay.read(src/'reference_per_background_metrics.csv')
    reference['group'] = pd.to_numeric(reference['group'])
    comparisons, coverage = [], []
    for method, s in scores.groupby('method', sort=True):
        merged = exact[exact.background.isin(selected)].merge(s[['prediction_id','score']], on='prediction_id', how='left', validate='many_to_one')
        for background, g in merged.groupby('background', sort=True):
            values = replay.metrics(replay.number(g.experimental_binding_score), replay.number(g.score))
            coverage.append(dict(method=method, background=background, label_observations=len(g), effective_n=values['n'], reason=values['reason']))
            for metric in ['SPCC','NDCG_high_10','NDCG_low_10']:
                ref = reference[(reference.method == method) & (reference['group'] == background) & (reference.metric == metric)]
                identity = f'{background} / {method}'
                if np.isfinite(values[metric]):
                    if len(ref) != 1:
                        raise AssertionError((identity, metric, 'reference key count', len(ref)))
                    compare(comparisons, identity, metric, values[metric], ref.iloc[0].value)
                    compare(comparisons, identity, metric+'_n', values['n'], ref.iloc[0]['n'])
                else:
                    if len(ref):
                        raise AssertionError((identity, metric, 'undefined metric unexpectedly present'))
                    compare(comparisons, identity, metric, np.nan, np.nan)
    pd.DataFrame(comparisons).to_csv(out/'sample_comparisons.csv', index=False)
    pd.DataFrame(coverage).to_csv(out/'sample_coverage.csv', index=False)
    return dict(level='sampled complete backgrounds: saved labels/predictions to SPCC and both NDCG tails',
                sampled_backgrounds=selected, available_backgrounds=len(population), methods=sorted(scores.method.unique()),
                comparisons=len(comparisons), maximum_absolute_difference=max(r['absolute_difference'] for r in comparisons),
                observation_multiplicity_retained=True, full_result_replay=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=20261030)
    p.add_argument('--backgrounds', type=int, default=8)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'output'/('smoke-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')))
    args = p.parse_args()
    if args.backgrounds < 1:
        p.error('--backgrounds must be positive')
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error('Choose a new or empty output directory; previous checks are preserved.')
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(mode='saved-stage-table pipeline check', seed=args.seed, backgrounds_requested=args.backgrounds,
                   started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), platform=platform.platform(),
                   dependencies=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, matplotlib=replay.matplotlib.__version__),
                   results={}, new_training=False, new_model_inference=False, new_timing=False)
    try:
        receipt['input_files_verified'] = replay.verify_manifest()
        receipt['input_manifest_sha256'] = hashlib.sha256((replay.DATA/'manifest.json').read_bytes()).hexdigest()
        examples = Path(__file__).resolve().parent/'expected_outputs'
        entries = json.loads((examples/'manifest.json').read_text('utf8'))['files']
        for item in entries:
            blob = (examples/item['path']).read_bytes()
            if len(blob) != item['bytes'] or hashlib.sha256(blob).hexdigest() != item['sha256']:
                raise ValueError('Saved output example differs: '+item['path'])
        receipt['saved_output_examples_verified'] = len(entries)
    except Exception:
        receipt['input_verification_error'] = traceback.format_exc()
        replay.emit_json(out/'smoke_receipt.json', receipt)
        raise
    for number in range(1,7):
        dest = out/f'result_{number:02}'
        dest.mkdir()
        print(f'Checking Result {number} from saved stage inputs...', flush=True)
        try:
            if number in (2,3):
                rng = np.random.default_rng(args.seed+number)
                result = globals()[f'sample{number}'](replay.DATA/f'result_{number:02}', dest, rng, args.backgrounds)
                if number==2: result['current_manuscript']=replay._current(2,dest)
            else:
                result = getattr(replay,f'result{number}')(replay.DATA/f'result_{number:02}', dest)
                result['saved_output_parity'] = check_saved_outputs(number, dest)
                result['execution_scope'] = 'existing inexpensive saved-table postprocessing; upstream experiments reused'
            result['status'] = 'passed'
        except Exception:
            result = dict(status='failed', error=traceback.format_exc())
            print(result['error'], file=sys.stderr, flush=True)
        replay.emit_json(dest/'receipt.json', result)
        receipt['results'][str(number)] = result
        replay.emit_json(out/'smoke_receipt.json', receipt)
    receipt['finished_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt['status'] = 'passed' if all(x['status']=='passed' for x in receipt['results'].values()) else 'failed'
    replay.emit_json(out/'smoke_receipt.json', receipt)
    lines=['# Saved-table pipeline check', '', f"Status: **{receipt['status']}**. Seed: {args.seed}. Verified inputs: {receipt['input_files_verified']}.", '',
           '| Result | Status | Scope | Evidence |','|---|---|---|---|']
    for i, result in receipt['results'].items():
        lines.append(f"| {i} | {result['status']} | {result.get('level','Execution failed')} | [receipt](result_{int(i):02}/receipt.json) |")
    lines += ['', 'R2/R3 use whole sampled backgrounds and all supplied methods; expected and observed values are in each `sample_comparisons.csv`. R2 also checks effective-ID hashes; R3 keeps censoring and repeated observations. Other results run their small saved-table calculation paths.', '',
              'This validates the selected downstream execution paths. It does not rerun the original training, benchmark predictions, attribution generation, structural processing or hardware timings. Original-layout figures and model/web smoke checks are separate.', '',
              '[Machine-readable receipt](smoke_receipt.json)']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f"{receipt['status']}: {out}", flush=True)
    return 0 if receipt['status']=='passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
