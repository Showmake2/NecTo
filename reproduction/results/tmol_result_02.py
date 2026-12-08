"""Recompute the 15-method Figure 2 comparison from frozen TMol predictions.

The original 14-method cohort determines membership. TMol scores never select
rows. This route runs statistics, not TMol or any other prediction engine.
"""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd

from .common import digest, read, save, spcc, write_json

METHOD = 'TMol-local-FastRelax'
COUNTS = {'folding': (366334, 664, 370451), 'binding': (5089, 255, 4697)}
TOLERANCE = 2e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+value)))


def id_hash(ids):
    return hashlib.sha256(('\n'.join(sorted(map(str, ids)))+'\n').encode()).hexdigest()


def verify_manifest(folder):
    folder = Path(folder).resolve()
    manifest = read_json(folder/'manifest.json')
    files = manifest['files']
    required = {f'{task}/{name}' for task in COUNTS for name in
                ('comparison.csv', 'per_background.csv', 'metrics.json', 'coverage.json', 'scored_units.csv.gz')}
    require(required <= set(files), 'TMol manifest is missing a complete result table')
    for name, entry in files.items():
        path = (folder/name).resolve()
        require(path.is_relative_to(folder) and path != folder, 'TMol manifest path escapes its data directory')
        require(path.is_file(), 'Missing TMol asset: '+name)
        require(path.stat().st_size == entry['size'] and digest(path) == entry['sha256'],
                'TMol asset size/SHA256 mismatch: '+name)
    return dict(path='paper/result_02/tmol/manifest.json', sha256=digest(folder/'manifest.json'), files=len(files))


def verify_sources(data_root, sources):
    """Map recorded source locators to this checkout, never to author paths."""
    checked = []
    for locator, expected in sources.items():
        marker = '/NecTo-main/data/'
        require(marker in locator, 'Unrecognized archived data locator: '+locator)
        relative = locator.split(marker, 1)[1]
        target = (Path(data_root)/relative).resolve()
        require(target.is_relative_to(Path(data_root).resolve()), 'Archived data locator escapes local data')
        require(target.is_file() and digest(target) == expected, 'Frozen reference changed or missing: '+relative)
        checked.append(dict(path=relative, sha256=expected))
    return checked


def verify_coverage(coverage, task):
    observations, backgrounds, sources = COUNTS[task]
    require(coverage.get('task') == task and coverage.get('status') == 'complete'
            and coverage.get('full_cohort') is True and coverage.get('full_prediction_coverage') is True,
            'Archived TMol full-coverage gate failed: '+task)
    for key, expected in [('expected_prediction_ids', sources), ('successful_prediction_ids', sources),
                          ('missing_prediction_ids', 0), ('evaluated_observations', observations),
                          ('evaluated_backgrounds', backgrounds)]:
        require(coverage.get(key) == expected, 'Archived TMol coverage differs: '+task+'/'+key)
    require(coverage.get('ranked_backgrounds_retained') is True, 'Original ranked backgrounds were not retained')
    for record in [coverage, *([coverage['repair']] if 'repair' in coverage else [])]:
        for key in ('invalid_files', 'duplicate_prediction_ids', 'unexpected_prediction_ids', 'missing_prediction_ids'):
            require(record.get(key, 0) == 0, 'Archived TMol prediction error: '+task+'/'+key)
    if task == 'binding':
        repair = coverage.get('repair', {})
        require(coverage.get('base_complete_prediction_ids') == 4676
                and coverage.get('base_failed_prediction_ids') == 21
                and repair.get('expected_prediction_ids') == repair.get('successful_prediction_ids') == 21
                and coverage.get('base_files_unchanged') is True,
                'Archived binding base/repair coverage differs')
    protocols = coverage.get('protocols', coverage.get('repair', {}).get('protocols', []))
    require(bool(protocols), 'Archived TMol protocol is missing')
    for record in protocols:
        protocol = record['contract']
        require(protocol.get('name') == 'TMol-1.0-local-FastRelax-ddG-v1'
                and protocol.get('tmol_version') == '1.0.0'
                and protocol.get('independent_trajectories') == 3
                and protocol.get('shell_angstrom') == 10.0
                and protocol.get('score_units') == 'TMol score units'
                and protocol.get('labels_used') is False,
                'Archived TMol protocol/version/units differ')
    return dict(status='complete', source_predictions=sources, observations=observations,
                backgrounds=backgrounds, protocol_sha256=[p['protocol_sha256'] for p in protocols])


def folding_frame(base, coverage):
    folder = base/'folding'
    raw = read(folder/'raw_units_scores.csv.gz', dtype={'unit_id': str, 'group': str})
    require(raw.unit_id.notna().all() and raw.unit_id.is_unique, 'Duplicate or missing original folding unit ID')
    backgrounds = read(folder/'raw_backgrounds.csv.gz', dtype={'group': str}).set_index('group')
    require(backgrounds.index.is_unique, 'Duplicate original folding background')
    methods = read(folder/'current_comparison.csv').method.tolist()
    require(len(methods) == len(set(methods)) == 14 and METHOD not in methods, 'Original 14 folding methods changed')
    # Preserve the original all-method selection, then restrict to free energy.
    finite = raw[np.isfinite(raw[['y', *methods]]).all(axis=1)]
    grouped = finite.groupby('group', sort=True)
    valid = grouped.size().gt(2) & grouped[['y', *methods]].nunique().gt(1).all(axis=1)
    selected = pd.concat([group for name, group in grouped if valid.loc[name]], ignore_index=True)
    selected = selected[selected.group.map(backgrounds.endpoint).isin(['ddG', 'absolute_dG'])].copy()
    require((len(selected), selected.group.nunique()) == COUNTS['folding'][:2], 'Original folding cohort changed')
    with np.load(folder/'current_scatter_coordinates.npz', allow_pickle=False) as archive:
        points = archive['stability']
    yg = selected.groupby('group').y
    yz = (selected.y-yg.transform('mean'))/yg.transform('std', ddof=0)
    require(points.shape == (len(selected), 2) and np.allclose(yz, points[:, 0], rtol=0, atol=1e-10),
            'Folding labels or saved coordinate order changed')
    references = []
    for chunk in pd.read_csv(folder/'interaction_unit_predictions.csv.gz', chunksize=200000,
                             float_precision='round_trip', usecols=['method', 'unit_id', 'score']):
        references.append(chunk.loc[chunk.method.eq('Full_interaction'), ['unit_id', 'score']])
    current = pd.concat(references, ignore_index=True)
    require(current.unit_id.notna().all() and current.unit_id.is_unique, 'Duplicate current NecTo folding score')
    selected['NecTo'] = selected.unit_id.map(current.set_index('unit_id').score)
    ids = set(selected.unit_id)
    membership = []
    for chunk in pd.read_csv(base/'inference/stability/source_row_membership.csv.gz', chunksize=200000,
                             usecols=['id', 'unit_id'], dtype=str):
        membership.append(chunk[chunk.unit_id.isin(ids)])
    membership = pd.concat(membership, ignore_index=True)
    require(len(membership) == COUNTS['folding'][2] and membership.id.notna().all()
            and membership.id.is_unique and set(membership.unit_id) == ids,
            'Folding source-to-unit identity or multiplicity changed')
    require(id_hash(membership.id) == coverage['required_id_LF_sha256'], 'Folding source-ID roster hash differs')
    identity = dict(unit_ids_sha256=id_hash(selected.unit_id), source_ids_sha256=id_hash(membership.id),
                    source_predictions=len(membership), unit_aggregation='mean of every mapped source-row score')
    return selected, methods, 'group', 'y', 'unit_id', identity


def binding_frame(base):
    folder = base/'binding'
    labels = read(folder/'labels.csv')
    labels = labels[labels.censoring.eq('none')].copy()
    require(len(labels) == 5291 and labels.observation_id.notna().all() and labels.observation_id.is_unique,
            'Quantitative binding observations changed')
    component = read(folder/'component.csv').rename(columns={
        'id': 'prediction_id', 'context': 'reference_context_id', 'I_atom': 'NecTo'})
    require(len(component) == 4697 and component.prediction_id.is_unique
            and set(component.prediction_id) == set(labels.prediction_id), 'Complete binding prediction identities changed')
    keys = ['prediction_id', 'reference_context_id', 'mutation_order']
    frame = labels.merge(component[keys+['NecTo']], on=keys, how='left', validate='many_to_one')
    external = read(folder/'baseline_scores.csv.gz').pivot(index='prediction_id', columns='method', values='score')
    external = external.reindex(frame.prediction_id)
    names = [name for name in external.columns[np.isfinite(external).all(axis=0)] if name != 'NecTo']
    require(len(names) == 13 and METHOD not in names, 'Original 13 binding baseline methods changed')
    for name in names:
        frame[name] = external[name].to_numpy()
    methods = ['NecTo', *names]
    columns = ['experimental_binding_score', *methods]
    eligible = [name for name, group in frame.groupby('background', sort=True)
                if len(group) > 2 and np.isfinite(group[columns]).all().all()
                and group[columns].nunique().gt(1).all()]
    selected = frame[frame.background.isin(eligible)].copy()
    require((len(selected), len(eligible)) == COUNTS['binding'][:2], 'Original binding cohort changed')
    require(id_hash(selected.observation_id) == '8067520cffd53938912e6ad2ed6265430be3fc9187e8cb17529618fd80731560',
            'Original binding observation roster hash differs')
    identity = dict(observation_ids_sha256=id_hash(selected.observation_id),
                    source_ids_sha256=id_hash(component.prediction_id), source_predictions=len(component),
                    unique_common_prediction_ids=selected.prediction_id.nunique(),
                    observation_policy='Retain every exact experimental observation; no averaging')
    return selected, methods, 'background', 'experimental_binding_score', 'observation_id', identity


def attach_scores(frame, scores, key, group, label):
    required = {key, group, label, 'NecTo', 'FoldX', METHOD}
    require(required <= set(scores.columns), 'TMol scored-table columns missing')
    require(scores[key].notna().all() and scores[key].is_unique, 'Duplicate or missing TMol row ID')
    require(len(frame) == len(scores) and set(frame[key]) == set(scores[key]), 'TMol fixed-cohort row coverage differs')
    aligned = scores.set_index(key).loc[frame[key]]
    require(np.array_equal(frame[group].to_numpy(), aligned[group].to_numpy()), 'TMol background mapping differs')
    for column in [label, 'NecTo', 'FoldX']:
        require(np.array_equal(frame[column].to_numpy(), aligned[column].to_numpy()),
                'Frozen label/reference score changed: '+column)
    if key == 'observation_id':
        require(np.array_equal(frame.prediction_id.to_numpy(), aligned.prediction_id.to_numpy()),
                'TMol observation-to-prediction mapping differs')
    require(np.isfinite(aligned[METHOD]).all(), 'Nonfinite TMol score; no cohort reduction or imputation')
    result = frame.copy()
    result[METHOD] = aligned[METHOD].to_numpy()
    return result


def strict_metrics(frame, methods, group, label):
    require(len(methods) == len(set(methods)), 'Duplicate method name')
    require(np.isfinite(frame[[label, *methods]].to_numpy(float)).all(), 'Nonfinite full-cohort value')
    records = []
    for background, subset in frame.groupby(group, sort=True):
        for method in methods:
            value = spcc(subset[label], subset[method])
            require(math.isfinite(value), 'Undefined rank correlation on fixed background: '+str(background)+'/'+method)
            records.append(dict(background=background, method=method, n=len(subset), SPCC=value))
    table = pd.DataFrame(records)
    grouping = frame.groupby(group)
    yz = (frame[label]-grouping[label].transform('mean'))/grouping[label].transform('std', ddof=0)
    summary = []
    for method in methods:
        per = table[table.method.eq(method)]
        sz = (frame[method]-grouping[method].transform('mean'))/grouping[method].transform('std', ddof=0)
        summary.append(dict(method=method, weighted_SPCC=float(np.average(per.SPCC, weights=per.n)),
                            PCC_z=float(np.corrcoef(yz, sz)[0, 1]), backgrounds=len(per), observations=int(per.n.sum())))
    return table, pd.DataFrame(summary).sort_values('weighted_SPCC', ascending=False).reset_index(drop=True)


def compare_archived(table, summary, folder):
    expected = read(folder/'comparison.csv').set_index('method')
    actual = summary.set_index('method').reindex(expected.index)
    require(set(summary.method) == set(expected.index) and len(expected) == 15, 'Archived 15-method set differs')
    for column in ['weighted_SPCC', 'PCC_z']:
        require(np.allclose(actual[column], expected[column], atol=TOLERANCE, rtol=0),
                'Recalculated comparison differs: '+column)
    for column in ['observations', 'backgrounds']:
        require(np.array_equal(actual[column], expected[column]), 'Comparison denominator changed: '+column)
    archived = read(folder/'per_background.csv', dtype={'background': str})
    current = table.assign(background=table.background.astype(str))
    require(not archived.duplicated(['background', 'method']).any(), 'Duplicate archived background metric')
    joined = current.merge(archived, on=['background', 'method'], how='outer', indicator=True,
                           suffixes=('_new', '_known'), validate='one_to_one')
    require(joined._merge.eq('both').all() and np.array_equal(joined.n_new, joined.n_known),
            'Archived per-background membership or weights changed')
    require(np.allclose(joined.SPCC_new, joined.SPCC_known, rtol=0, atol=TOLERANCE),
            'Recalculated per-background correlations differ')
    return float(np.max(np.abs(joined.SPCC_new-joined.SPCC_known)))


def run(data_root, output):
    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    require(not output.is_relative_to(data_root) and not output.is_relative_to(Path(__file__).resolve().parents[2]/'code'),
            'Outputs must be separate from frozen data and code')
    targets = [f'tmol_{task}_{name}.csv' for task in COUNTS for name in ('comparison', 'per_background')]
    targets += ['tmol_focused_comparison.csv', 'tmol_receipt.json']
    require(not any((output/name).exists() for name in targets), 'Choose a new TMol output directory')
    base = data_root/'paper/result_02'
    folder = base/'tmol'
    manifest = verify_manifest(folder)
    results, tables, summaries = {}, {}, {}
    for task in COUNTS:
        archived = read_json(folder/task/'coverage.json')
        metrics = read_json(folder/task/'metrics.json')
        coverage = verify_coverage(archived, task)
        if task == 'binding':
            # The completed panel contains 4,676 original and 21 repaired IDs.
            coverage['protocol_sha256'] = list(dict.fromkeys([
                metrics['base_protocol_sha256'], metrics['repair_protocol_sha256'], *coverage['protocol_sha256']]))
            coverage.update(original_source_predictions=4676, repaired_source_predictions=21)
        sources = verify_sources(data_root, archived.get('source_files', metrics.get('source_files', {})))
        require(bool(sources), 'Archived reference data pins are missing: '+task)
        values = folding_frame(base, archived) if task == 'folding' else binding_frame(base)
        frame, methods, group, label, key, identity = values
        scores = read(folder/task/'scored_units.csv.gz', dtype={key: frame[key].dtype, group: frame[group].dtype})
        combined = attach_scores(frame, scores, key, group, label)
        table, summary = strict_metrics(combined, [*methods, METHOD], group, label)
        error = compare_archived(table, summary, folder/task)
        tables[task], summaries[task] = table, summary
        results[task] = dict(status='passed', coverage=coverage, identity=identity, reference_inputs=sources,
                             maximum_per_background_SPCC_difference=error,
                             TMol_weighted_SPCC=float(summary.loc[summary.method.eq(METHOD), 'weighted_SPCC'].iloc[0]))
    # Both full tasks pass before any scientific table is written.
    output.mkdir(parents=True, exist_ok=True)
    focused = []
    for task in COUNTS:
        save(tables[task], output, f'tmol_{task}_per_background.csv')
        save(summaries[task], output, f'tmol_{task}_comparison.csv')
        focused.append(summaries[task][summaries[task].method.isin(['NecTo', 'FoldX', METHOD])].assign(task=task))
    save(pd.concat(focused, ignore_index=True), output, 'tmol_focused_comparison.csv')
    receipt = dict(schema='NecTo-TMol-result02-reanalysis-v1', result=2, addon='tmol', status='passed',
                   execution='frozen_prediction_reanalysis', model_forward=0, physical_energy_evaluations=0,
                   all_requested_numeric_panels_reproduced=True, all_paper_panels_reproduced=False,
                   method=METHOD, protocol='Study-defined fixed-backbone local TMol FastRelax',
                   score_units='Native TMol score units',
                   score_direction='Higher is more favourable; scores already carry the archived negative-energy-difference sign',
                   cohort='Original 14-method common cohort, fixed before TMol scores; no method-dependent rescreening',
                   aggregation='Observation-count-weighted within-background average-rank Spearman; PCC_z uses population SD within background',
                   validation_scope='Recomputed all 15 methods from saved row scores; verified archived complete source-prediction and protocol receipts',
                   raw_physics='Trajectory and endpoint-energy regeneration is a separate physical calculation',
                   manifest=manifest, results=results, numerical_panel_coverage=['Figure 2c: 15-method folding comparison',
                                                                            'Figure 2d: 15-method binding comparison'])
    write_json(output/'tmol_receipt.json', receipt)
    return receipt
