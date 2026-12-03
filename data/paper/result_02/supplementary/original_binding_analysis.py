"""Freeze Figure 2e's common IDs and summarize Figure 4 a/b/c exact-I results."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
ROOT = Path('/cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3')
HIST = ROOT / 'paper_results_BB150k_20261115_v1'
OUT = ROOT / 'NecTo_Figure4_ExactI_20261125_v1'
FIG2_ID_SHA = '8067520cffd53938912e6ad2ed6265430be3fc9187e8cb17529618fd80731560'
FIG2_SPCC = 0.4306204625639219
ORIGINAL_SHA = 'a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890'
FILTERED_SHA = 'c17a3c4ddc9c91c400ec8bf130b5dee3d5564d00f52be87ba65334fa6a233e85'
BASELINE_LABELS = {
    'labels': (HIST / 'inputs/reference/PPI_labels.csv', '87dab1b6bf699c028d2acbeab05ce3c047491be100ab5184744c053c11fb31fc'),
    'baselines': (HIST / 'inputs/reference/PPI_baseline_scores.csv.gz', '42975e157d77684b3859f03ee4b7f108f3f331e5316f78485482ba2a148e4553'),
    'components': (HIST / 'result3/components/component.csv', 'c7189076021ac581085b2691dfd4af63e8e33b57e715e17f80e51fa80458fb02'),
    'exposure': (HIST / 'inputs/exposure/two_query_delta_v1/complex_homology_delta.csv', 'adb39670d945f33713ce2703f0399a0c29044709e37b0480d40f958ed5ac5356'),
    'blocks': (HIST / 'inputs/reference/PPI_related_blocks.csv', '34bc837572295377deb93b534129ab5795d75743585ca81b6e4b880982a1e686'),
}
API_SHA = '2ef71bf45479c7eac9f2c93e867dae3033dc268eb2745f0cd4b56bdebedd992a'
MATH_SHA = 'c44e0d069cf03b577fd0e51acafe26ab25dea1dc41c67a11201770e597ebab81'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ref(path):
    return {'path': str(path), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=False,
                       na_values=['', 'NA', 'NaN', 'nan'])


def sorted_hash(values):
    return hashlib.sha256((''.join(f'{v}\n' for v in sorted(values))).encode('utf-8')).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix+'.pending')
    with temporary.open('w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write('\n')
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def write_csv(path, frame):
    temporary = path.with_suffix(path.suffix+'.pending')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def validate_inputs():
    files = {}
    for identifier, (path, pin) in BASELINE_LABELS.items():
        need(sha(path) == pin, 'Frozen input mismatch: '+identifier)
        files[identifier] = path
    return files


def frozen_api():
    path = HIST / 'code/aggregation/NecTo_aggregate_BB150k_result3.py'
    math_path = HIST / 'code/math_source/run.py'
    need(sha(path) == API_SHA and sha(math_path) == MATH_SHA, 'Historical metric implementation changed')
    spec = importlib.util.spec_from_file_location('NecToFig4FrozenFig2Stats', path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api, api.helper().load_math(math_path)


def join(prediction, labels, rename):
    need(len(prediction) == 4697 and prediction.id.is_unique and set(prediction.id) == set(labels.prediction_id),
         'Exact original 4697-ID prediction scope changed')
    need(np.allclose(prediction.I_atom, prediction.I_cross_c+prediction.I_cross_HH, atol=1e-12, rtol=0),
         'Interface component sum differs')
    index = prediction.set_index('id')
    need(labels.prediction_id.map(index.context).equals(labels.reference_context_id),
         'Prediction and experimental contexts differ')
    need(labels.prediction_id.map(index.mutation_order).equals(labels.mutation_order),
         'Joint mutation order differs')
    return labels.assign(**{rename: labels.prediction_id.map(index.I_atom)})


def bg_stats(frame, score, api, math):
    contexts = frame.groupby('background', sort=True).reference_context_id.agg(['first','nunique'])
    need(contexts['nunique'].eq(1).all(), 'One frozen experimental background spans multiple contexts')
    rows = api.background_table(frame, score, score, 'complete_coverage', 'all', math).set_index('background')
    return rows[['n','SPCC','observation_IDs_LF_sha256']].rename(
        columns={'SPCC':'rho','observation_IDs_LF_sha256':'members_sha256'}).assign(context=contexts['first'])


def prepare(files, api, math):
    _, labels = api.labels_table(api.read_csv(files['labels']))
    original = api.read_csv(files['components']).rename(columns={
        'id':'prediction_id', 'context':'reference_context_id', 'I_atom':'original',
    })
    keys = ['prediction_id','reference_context_id','mutation_order']
    frame = labels.merge(original[keys+['original']], on=keys, validate='many_to_one')
    need(len(frame) == 5291 and frame.observation_id.is_unique, 'Exact Figure2 join changed')
    comparators = api.baseline_table(api.read_csv(files['baselines']))
    wide = comparators.pivot(index='prediction_id', columns='method', values='score').reindex(frame.prediction_id)
    names = wide.columns[np.isfinite(wide).all(axis=0)].tolist()
    need(len(names) == 13, 'Complete-coverage Fig2 comparator roster differs')
    frame[names] = wide[names].to_numpy()
    scores = {name: bg_stats(frame, name, api, math) for name in ['original',*names]}
    table = scores['original']
    eligible = np.isfinite(pd.DataFrame({name: tab.rho for name, tab in scores.items()})).all(axis=1)
    cohort = frame.loc[frame.background.isin(table.index[eligible])].copy()
    table = table.loc[eligible].copy()
    need((len(table), len(cohort), int(table.n.sum())) == (255,5089,5089), 'Fig2 cohort count differs')
    need(sorted_hash(cohort.observation_id) == FIG2_ID_SHA, 'Fig2 cohort ID hash differs')
    need(abs(np.average(table.rho, weights=table.n) - FIG2_SPCC) < 1e-12, '150k published Figure2 point differs')
    blocks = read_csv(files['blocks']).set_index('context').related_block
    need(blocks.index.is_unique and blocks.notna().all(), 'Pinned bootstrap partition invalid')
    exposure = read_csv(files['exposure']).set_index('context').least_matched_query90
    need(exposure.index.is_unique and set(frame.reference_context_id) <= set(exposure.index),
         'Pinned alignment audit does not cover the original structural roster')
    table['block'] = table.context.map(blocks)
    table['bin'] = table.context.map(exposure).apply(identity_bin)
    need(table.block.notna().all(), 'Missing related-block ID in fixed Fig2 cohort')
    return labels, cohort, table


def identity_bin(ident):
    if pd.isna(ident):
        return 'No qualifying hit'
    if ident < 0.70:
        return '30–<70%'
    if ident < 1 - 1e-8:
        return '70–<100%'
    return '100%'


def bootstrap(table, vector, seed=20261104, replicates=10000):
    summary = pd.DataFrame(dict(block=table.block, n=table.n, val=vector*table.n))
    arrays = summary.groupby('block', sort=True)[['n','val']].sum().to_numpy()
    if len(arrays) < 10:
        return [None, None]
    rng = np.random.default_rng(seed)
    output = []
    for start in range(0, replicates, 250):
        selected = rng.integers(0, len(arrays), size=(min(250,replicates-start),len(arrays)))
        samples = arrays[selected].sum(axis=1)
        output.extend(samples[:,1]/samples[:,0])
    return [float(v) for v in np.quantile(output,[.025,.975])]


def panel_b(table):
    rows = []
    all_n = 0
    for label in ('No qualifying hit', '30–<70%', '70–<100%', '100%'):
        tab = table.loc[table.bin == label]
        low, high = bootstrap(tab, tab.rho)
        n = int(tab.n.sum())
        all_n += n
        rows.append(dict(bin=label, weighted_mean=float(np.average(tab.rho, weights=tab.n)), CI025=low, CI975=high,
                         backgrounds=len(tab), observations=n, contexts=tab.context.nunique(), related_blocks=tab.block.nunique(),
                         ci_state='estimated_related_blocks' if low is not None else 'NA_fewer_than_10_related_blocks',
                         seed=20261104, replicates=10000))
    need(all_n == 5089, 'Fixed Fig2 observation denominator changed after binning')
    return pd.DataFrame(rows)


def node_table(arm, step, labels, fixed, reference, api, math):
    path = OUT / 'nodes' / f'{arm}_step{step:06d}'
    result = path / 'I_scores.csv'
    marker = path / 'receipt.json'
    if not marker.exists():
        return None, None
    receipt = read(marker)
    need(receipt['state'] == 'complete' and receipt['step'] == step and receipt['contexts'] == 264
         and receipt['predictions'] == 4697, 'Incomplete curve point')
    need(sha(result) == receipt['I_scores_sha256'], 'I output SHA changed')
    if arm == 'excluded':
        need(receipt['checkpoint_sha256'] == FILTERED_SHA, 'Filtered 150k checkpoint differs')
    full = join(read_csv(result), labels, 'measured')
    current = full.loc[full.observation_id.isin(fixed.observation_id)]
    stat = bg_stats(current, 'measured', api, math).reindex(reference.index)
    need(stat[['n','context','members_sha256']].equals(reference[['n','context','members_sha256']]),
         'Exact Fig2 background/observation weighting changed')
    need(np.isfinite(stat.rho).all(), 'At least one fixed background became undefined; refuse to shrink the cohort')
    return stat, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only-b', action='store_true')
    args = parser.parse_args()
    files = validate_inputs()
    api, math = frozen_api()
    labels, cohort, reference = prepare(files, api, math)
    out = OUT / 'analysis'
    write_csv(out / 'ppi_identity_bins_fig2_I.csv', panel_b(reference))
    write_csv(out / 'ppi_fig2_fixed_roster.csv', cohort[['observation_id','prediction_id','background','reference_context_id','mutation_order']])
    report = dict(state='original_b_ready', exact_observation_ID_LF_sha256=FIG2_ID_SHA,
                  backgrounds=255, observations=5089, readout='Figure2e I_atom, all mutation orders',
                  baseline_methods_in_reference=13, original150k=FIG2_SPCC, original_checkpoint_sha256=ORIGINAL_SHA,
                  frozen_metric_api_sha256=API_SHA, frozen_metric_math_sha256=MATH_SHA,
                  inputs={key:ref(path) for key,path in files.items()},
                  analysis_source_sha256=sha(__file__),
                  outputs={'identity_b':ref(out / 'ppi_identity_bins_fig2_I.csv'),
                           'fixed_roster':ref(out / 'ppi_fig2_fixed_roster.csv')})
    if not args.only_b:
        after, completion = node_table('excluded', 150000, labels, cohort, reference, api, math)
        if after is not None:
            delta = after.rho - reference.rho
            low, high = bootstrap(reference, delta)
            write_json(out / 'ppi_excluded_paired_fig2_I.json', dict(
                original=FIG2_SPCC, filtered=float(np.average(after.rho, weights=reference.n)),
                delta=float(np.average(delta, weights=reference.n)), ci_low=low, ci_high=high,
                backgrounds=255, observations=5089, related_blocks=reference.block.nunique(),
                observation_ID_LF_sha256=FIG2_ID_SHA, original_checkpoint_sha256=ORIGINAL_SHA,
                filtered_checkpoint_sha256=FILTERED_SHA, replicates=10000, seed=20261104,
                after=completion, method='paired percentile interval over existing Fig2 related-complex training-exposure block IDs'))
            report['outputs']['baseline_c'] = ref(out / 'ppi_excluded_paired_fig2_I.json')

        curve = []
        pending = []
        for step in range(10000, 150000, 10000):
            stats, node = node_table('original', step, labels, cohort, reference, api, math)
            if stats is None:
                pending.append(step)
            else:
                curve.append(dict(step=step, weighted_spcc=float(np.average(stats.rho, weights=reference.n)),
                                  backgrounds=255, observations=5089, checkpoint_sha256=node['checkpoint_sha256'],
                                  observation_ID_LF_sha256=FIG2_ID_SHA,
                                  I_scores_sha256=node['I_scores_sha256'], evaluator_sha256=node['evaluator_sha256']))
        if not pending:
            curve.append(dict(step=150000, weighted_spcc=FIG2_SPCC, backgrounds=255, observations=5089,
                              checkpoint_sha256=ORIGINAL_SHA, observation_ID_LF_sha256=FIG2_ID_SHA,
                              I_scores_sha256=sha(files['components']), evaluator_sha256='canonical_Figure2_component_aggregation'))
            write_csv(out / 'ppi_curve_fig2_I.csv', pd.DataFrame(curve))
            report['outputs']['curve_a'] = ref(out / 'ppi_curve_fig2_I.csv')
        report['curve_pending_steps'] = pending
        report['state'] = 'all_ready' if not pending and after is not None else 'partial_waiting_for_nodes'
    write_json(out / 'ppi_fig2_I_analysis_receipt.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
