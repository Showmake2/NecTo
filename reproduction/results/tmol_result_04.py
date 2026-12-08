"""Reanalyse the complete TMol native-contact comparison in Figure 4g,h."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .common import digest, read, save, write_json


CLASSES = ('sc_sc_hbond', 'salt_bridge', 'sc_bb_hbond', 'nonpolar', 't_pi_pi', 'cation_pi')
COUNTS = dict(zip(CLASSES, (201, 521, 2805, 9223, 126, 30)))
SCOPES = ('sidechain_only', 'full_residue')
STRATA = ('observed_complete_target_and_partner', 'modeled_contact')
TERMS = ('fa_ljatr', 'fa_ljrep', 'fa_lk', 'fa_elec', 'hbond',
         'lk_ball_iso', 'lk_ball', 'lk_bridge', 'lk_bridge_uncpl')
IDENTITY = ('class_id', 'contact_id', 'native_query', 'pdb', 'chain', 'target',
            'partner', 'partner_atoms', 'cluster_id', 'partner_mask')
METRICS = ('magnitude', 'share_percent')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def _csv(path):
    return read(path, keep_default_na=False,
                dtype={'pdb': str, 'cluster_id': str, 'chain': str})


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _jsonl(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return pd.DataFrame(json.loads(line) for line in stream if line.strip())


def validate_manifest(root):
    """Check the portable package, retaining the original scientific pin lineage."""
    manifest = _json(root / 'manifest.json')
    for name, entry in manifest.items():
        path = (root / name).resolve()
        need(path.is_relative_to(root.resolve()), 'Package path escapes its data directory')
        need(path.is_file(), 'Missing TMol contact asset: ' + name)
        need(path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'],
             'TMol contact asset hash/size mismatch: ' + name)
    return manifest


def _pin(root, manifest, name, expected):
    current = digest(root / name)
    if current == expected:
        return
    entry = manifest.get(name, {})
    need(current == entry.get('sha256') and expected == entry.get('original_source_sha256')
         and name in {'inputs/contract.json', 'inputs/structures.csv', 'inputs/contract.md'},
         'Original TMol source pin mismatch: ' + name)


def identity_digest(roster, columns=IDENTITY):
    text = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                   for row in roster[list(columns)].itertuples(index=False, name=None))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def validate_scope_identities(scores, roster):
    """Reject duplicate, absent and misidentified members before aggregation."""
    need({'contact_index', 'scope'} <= set(scores), 'Missing contact/scope identifiers')
    need(roster.contact_index.is_unique, 'Duplicate frozen contact index')
    need(not scores.duplicated(['contact_index', 'scope']).any(), 'Duplicate contact/scope row')
    expected = {(int(i), scope) for i in roster.contact_index for scope in SCOPES}
    actual = set(scores[['contact_index', 'scope']].itertuples(index=False, name=None))
    need(len(scores) == len(expected) and actual == expected,
         'Incomplete or unexpected two-scope contact membership')
    indexed = roster.set_index('contact_index')
    repeated = [key for key in roster if key != 'contact_index' and key in scores]
    for key in repeated:
        need(scores[key].eq(scores.contact_index.map(indexed[key])).all(),
             'Contact identity mismatch: ' + key)
    result = scores.drop(columns=repeated).merge(roster, on='contact_index',
                                                validate='many_to_one', how='left')
    need(not any(key.endswith(('_x', '_y')) for key in result), 'Ambiguous identity merge')
    return result


def validated_scalar(row):
    """Rebuild scalar magnitude and share from the archived signed accounting."""
    fields = ('key_signed_sum', 'magnitude', 'share_numerator', 'share_denominator',
              'share', 'share_percent')
    need(all(isinstance(row[key], (int, float)) and not isinstance(row[key], bool)
             and math.isfinite(row[key]) for key in fields), 'Nonfinite contact scalar')
    term_values = row['key_by_term_signed']
    need(set(term_values) == set(TERMS), 'Nine-term contact accounting is incomplete')
    need(all(math.isfinite(value) for value in term_values.values()), 'Nonfinite physical term')
    need(math.isclose(math.fsum(term_values.values()), row['key_signed_sum'],
                      rel_tol=1e-12, abs_tol=1e-9), 'Signed physical-term sum does not close')
    magnitude = abs(row['key_signed_sum'])
    numerator, denominator = row['share_numerator'], row['share_denominator']
    need(denominator > 0 and 0 <= numerator <= denominator + 1e-9,
         'Invalid contact-share numerator or denominator')
    share = numerator / denominator
    for value, expected in ((row['magnitude'], magnitude), (row['share'], share),
                            (row['share_percent'], 100 * share)):
        need(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-9),
             'Archived contact scalar disagrees with signed accounting')
    return magnitude, 100 * share


def hierarchy(frame, keys, metrics=METRICS):
    """Give contacts equal weight within structures, then structures within clusters."""
    metrics = list(metrics)
    structure = frame.groupby([*keys, 'cluster_id', 'pdb'], sort=True)[metrics].mean().reset_index()
    cluster = structure.groupby([*keys, 'cluster_id'], sort=True)[metrics].mean().reset_index()
    summary = cluster.groupby(keys, sort=True)[metrics].mean()
    size = frame.groupby(keys, sort=True).agg(n_contacts=('contact_index', 'nunique'),
                                             n_structures=('pdb', 'nunique'),
                                             n_clusters=('cluster_id', 'nunique'))
    return structure, cluster, summary.join(size).reset_index()


def _strata(frame, keys):
    structure, cluster, summary = hierarchy(frame, [*keys, 'source_geometry_stratum'])
    levels = [SCOPES if key == 'scope' else (0, 150000) if key == 'step'
              else CLASSES for key in keys] + [STRATA]
    complete = pd.MultiIndex.from_product(levels, names=[*keys, 'source_geometry_stratum']).to_frame(index=False)
    summary = complete.merge(summary, how='left', on=[*keys, 'source_geometry_stratum'], validate='one_to_one')
    for key in ('n_contacts', 'n_structures', 'n_clusters'):
        summary[key] = summary[key].fillna(0).astype(int)
    summary['coverage_status'] = np.where(summary.n_contacts > 0, 'complete_within_stratum',
                                           'empty_predefined_stratum')
    return structure, cluster, summary


def _compare(fresh, expected, keys, numeric):
    expected = expected.copy()
    for column in numeric:
        expected[column] = pd.to_numeric(expected[column], errors='raise' if not expected[column].eq('').any() else 'coerce')
    table = fresh.merge(expected, on=keys, how='outer', suffixes=('_new', '_saved'),
                        validate='one_to_one', indicator=True)
    need(len(table) == len(fresh) == len(expected) and table['_merge'].eq('both').all(),
         'Saved summary membership differs: ' + ','.join(keys))
    error = 0.0
    for key in numeric:
        a = table[key + '_new'].to_numpy(float)
        b = table[key + '_saved'].to_numpy(float)
        need(np.allclose(a, b, atol=2e-9, rtol=1e-12, equal_nan=True),
             'Recalculated summary differs: ' + key)
        good = np.isfinite(a) & np.isfinite(b)
        if good.any():
            error = max(error, float(np.abs(a[good] - b[good]).max()))
    return error


def paired_correlations(frame, x, y):
    a, b = frame[x].to_numpy(float), frame[y].to_numpy(float)
    need(np.isfinite(a).all() and np.isfinite(b).all(), 'Incomplete correlation pair')
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None, None
    pearson = float(np.corrcoef(a, b)[0, 1])
    rank_a = pd.Series(a).rank(method='average').to_numpy()
    rank_b = pd.Series(b).rank(method='average').to_numpy()
    return pearson, float(np.corrcoef(rank_a, rank_b)[0, 1])


def correlations(pairs, class_means):
    rows = []

    def add(scope, metric, level, label, frame):
        pearson, spearman = paired_correlations(frame, 'tmol_' + metric, 'necto_' + metric)
        rows.append(dict(scope=scope, metric=metric, level=level, class_id=label, n=len(frame),
                         n_structures=int(frame.pdb.nunique()) if 'pdb' in frame else 0,
                         n_clusters=int(frame.cluster_id.nunique()) if 'cluster_id' in frame else 0,
                         pearson_r=pearson, spearman_rho=spearman))

    for scope, data in pairs.groupby('scope', sort=False):
        for metric in METRICS:
            add(scope, metric, 'individual_contacts', 'all', data)
            add(scope, metric, 'individual_contacts_observed_only', 'all', data[~data.modeled_contact])
            for label in CLASSES:
                group = data[data.class_id.eq(label)]
                add(scope, metric, 'individual_contacts', label, group)
                fields = ['tmol_' + metric, 'necto_' + metric]
                structure = group.groupby(['cluster_id', 'pdb'], sort=True)[fields].mean().reset_index()
                add(scope, metric, 'structure_means_within_class', label, structure)
                cluster = structure.groupby('cluster_id', sort=True)[fields].mean().reset_index()
                add(scope, metric, 'cluster_means_within_class', label, cluster)
            add(scope, metric, 'six_class_means', 'all', class_means[class_means.scope.eq(scope)])
    return pd.DataFrame(rows)


def reanalyse(root: Path, output: Path):
    """Read one complete portable TMol contact package; never load a model."""
    root, output = Path(root), Path(output)
    manifest = validate_manifest(root)
    contract = _json(root / 'inputs/contract.json')
    complete = _json(root / 'receipts/COMPLETE.json')
    physical_audit = _json(root / 'receipts/independent_atom_audit.json')
    need(complete['status'] == 'complete' and complete['all_rows_complete']
         and physical_audit['passed'], 'Original complete physical audit did not pass')
    need(complete['contacts'] == 12906 and complete['physical_rows'] == 25812
         and complete['structures_scored'] == 197, 'Original physical cohort differs')
    names = {'contacts': 'contacts.csv', 'structures': 'structures.csv', 'counts': 'counts.csv',
             'atom_slot_names': 'atom_slot_names.json', 'necto_reference': 'necto_reference.csv',
             'necto_sixclass_summary': 'necto_sixclass_summary.csv', 'necto_cluster_means': 'necto_cluster_means.csv'}
    for key, filename in names.items():
        _pin(root, manifest, 'inputs/' + filename, contract['outputs'][key]['sha256'])
    roster = _csv(root / 'inputs/contacts.csv')
    need(len(roster) == 12906 and set(roster.contact_index) == set(range(12906))
         and all(roster[key].is_unique for key in ('contact_index', 'contact_id', 'native_query')),
         'Expected exactly 12906 unique frozen contacts')
    need(roster.groupby('class_id').size().to_dict() == COUNTS, 'Six-class contact counts differ')
    need(roster.pdb.nunique() == 197 and roster.cluster_id.nunique() == 195,
         'Final structure/sequence-cluster counts differ')
    need(roster.groupby('pdb').cluster_id.nunique().eq(1).all(), 'Structure/cluster mapping differs')
    need(identity_digest(roster) == contract['row_identity']['sha256']
         == complete['frozen_row_identity_sha256'], 'Frozen contact identity digest differs')
    structures = _csv(root / 'inputs/structures.csv')
    need(len(structures) == 198 and structures.pdb.is_unique, '198-structure input panel differs')
    need(set(roster.pdb) <= set(structures.pdb), 'Contact structure absent from input panel')

    physical = validate_scope_identities(_jsonl(root / 'outputs/tmol_contacts.jsonl.gz'), roster)
    need(physical.status.eq('ready').all(), 'A physical contact was not ready')
    need(physical.modeled_contact.map(type).eq(bool).all(), 'Modeled-contact flags must be boolean')
    need(physical.source_geometry_stratum.eq(np.where(physical.modeled_contact, STRATA[1], STRATA[0])).all(),
         'Modeled-contact flags disagree with geometry strata')
    scalars = [validated_scalar(row) for row in physical.to_dict(orient='records')]
    physical['magnitude'], physical['share_percent'] = np.asarray(scalars).T
    for row in physical.itertuples(index=False):
        need(int(row.partner_mask).bit_count() == row.n_partner_atoms
             == len(row.visible_partner_atoms) == len(row.visible_partner_atom_names),
             'Visible partner support differs from the frozen mask')
        need(row.n_atoms == row.n_expected == len(row.key_atoms) == len(row.key_atom_names),
             'Specified atom/ring support is incomplete')
    flags = physical[['contact_index', 'modeled_contact', 'source_geometry_stratum']].drop_duplicates()
    need(len(flags) == 12906 and flags.contact_index.is_unique and int(flags.modeled_contact.sum()) == 16,
         'Two scopes disagree on the 16 modeled contact identities')
    geometry = _csv(root / 'outputs/contact_geometry_strata.csv')
    flag_check = flags.merge(geometry, on='contact_index', suffixes=('_new', '_saved'), validate='one_to_one')
    need(len(flag_check) == 12906 and all(flag_check[key + '_new'].eq(flag_check[key + '_saved']).all()
         for key in ('modeled_contact', 'source_geometry_stratum')), 'Saved geometry strata differ')

    ref = _csv(root / 'inputs/necto_reference.csv')
    need(len(ref) == 12906 and ref.contact_index.is_unique
         and set(ref.contact_index) == set(roster.contact_index), 'NecTo reference coverage differs')
    indexed = roster.set_index('contact_index')
    for key in ('contact_id', 'class_id', 'native_query', 'pdb', 'cluster_id', 'partner_mask'):
        need(ref[key].eq(ref.contact_index.map(indexed[key])).all(), 'NecTo reference identity mismatch: ' + key)
    blocks = []
    for step in (0, 150000):
        prefix = f'step{step:06d}_'
        values = ref[[prefix + key for key in ('wt_signed', 'magnitude', 'share', 'share_percent')]]
        need(np.isfinite(values.to_numpy(float)).all(), 'Nonfinite NecTo native-channel values')
        need(np.allclose(ref[prefix + 'magnitude'], np.abs(ref[prefix + 'wt_signed']), atol=1e-12, rtol=0)
             and ref[prefix + 'share'].between(0, 1).all()
             and np.allclose(ref[prefix + 'share_percent'], 100 * ref[prefix + 'share'], atol=1e-12, rtol=0),
             'NecTo magnitude/share arithmetic differs')
        block = ref[['contact_index', 'contact_id', 'native_query', 'class_id', 'pdb', 'cluster_id']].copy()
        block['step'] = step
        block['magnitude'] = np.abs(ref[prefix + 'wt_signed'])
        block['share_percent'] = 100 * ref[prefix + 'share']
        blocks.append(block)
    native = pd.concat(blocks, ignore_index=True).merge(flags, on='contact_index', validate='many_to_one')
    annotated = _jsonl(root / 'outputs/necto_reference_annotated.jsonl.gz')
    native_error = _compare(native, annotated, ['contact_index', 'step', 'class_id', 'contact_id',
                            'native_query', 'pdb', 'cluster_id', 'modeled_contact', 'source_geometry_stratum'], METRICS)

    ts, tc, tm = hierarchy(physical, ['scope', 'class_id'])
    ns, nc, nm = hierarchy(native, ['step', 'class_id'])
    tss, tsc, tsm = _strata(physical, ['scope', 'class_id'])
    nss, nsc, nsm = _strata(native, ['step', 'class_id'])
    counts = ['n_contacts', 'n_structures', 'n_clusters']
    checks = [
        (tm, 'tmol_sixclass_summary.csv', ['scope', 'class_id'], [*METRICS, *counts]),
        (ts, 'tmol_structure_means.csv', ['scope', 'class_id', 'cluster_id', 'pdb'], METRICS),
        (tc, 'tmol_cluster_means.csv', ['scope', 'class_id', 'cluster_id'], METRICS),
        (nm, 'necto_sixclass_recomputed.csv', ['step', 'class_id'], [*METRICS, *counts]),
        (tsm, 'tmol_strata_sixclass_summary.csv', ['scope', 'class_id', 'source_geometry_stratum'], [*METRICS, *counts]),
        (nsm, 'necto_strata_sixclass_summary.csv', ['step', 'class_id', 'source_geometry_stratum'], [*METRICS, *counts]),
    ]
    errors = {filename: _compare(frame, _csv(root / 'outputs' / filename), keys, numeric)
              for frame, filename, keys, numeric in checks}
    errors['native_annotated_contact_values'] = native_error
    comparison = tm.rename(columns={key: 'tmol_' + key for key in METRICS}).merge(
        nm.rename(columns={key: 'necto_' + key for key in METRICS}),
        on=['class_id', *counts], validate='many_to_many')
    comparison['tmol_magnitude_units'] = 'TMol native score units'
    comparison['necto_magnitude_units'] = 'NecTo native-channel model score units'
    comparison['share_units'] = 'percent'
    errors['comparison_sixclass.csv'] = _compare(comparison, _csv(root / 'outputs/comparison_sixclass.csv'),
                                                ['scope', 'step', 'class_id'],
                                                ['tmol_magnitude', 'tmol_share_percent', 'necto_magnitude', 'necto_share_percent', *counts])

    pairs = physical[['scope', 'contact_index', 'contact_id', 'class_id', 'pdb', 'cluster_id',
                      'modeled_contact', *METRICS]].rename(columns={key: 'tmol_' + key for key in METRICS})
    pairs = pairs.merge(native[native.step.eq(150000)][['contact_index', *METRICS]].rename(
                        columns={key: 'necto_' + key for key in METRICS}), on='contact_index', validate='many_to_one')
    means = comparison[comparison.step.eq(150000)].copy()
    corr = correlations(pairs, means)
    main = corr[corr.scope.eq('sidechain_only') & corr.level.eq('six_class_means')].copy()
    need(len(main) == 2 and all(main.n.eq(6)), 'Figure 4 class correlations require six paired class means')
    labels = main.set_index('metric').pearson_r
    need(f'{labels["magnitude"]:.3f}' == '0.805' and f'{labels["share_percent"]:.3f}' == '0.703',
         'Current Figure 4g,h rounded Pearson labels do not match the complete cohort')

    observed_t = tsm[tsm.source_geometry_stratum.eq(STRATA[0])]
    observed_n = nsm[nsm.step.eq(150000) & nsm.source_geometry_stratum.eq(STRATA[0])]
    sensitivity = []
    for method, full, observed, keys in [('TMol', tm, observed_t, ['scope', 'class_id']),
                                        ('NecTo', nm[nm.step.eq(150000)], observed_n, ['class_id'])]:
        joined = full.merge(observed, on=keys, suffixes=('_all', '_observed'), validate='one_to_one')
        for row in joined.to_dict(orient='records'):
            for metric in METRICS:
                sensitivity.append(dict(method=method, scope=row.get('scope', 'native_channel'),
                    class_id=row['class_id'], metric=metric, all_contacts=row[metric + '_all'],
                    observed_only=row[metric + '_observed'],
                    observed_minus_all=row[metric + '_observed'] - row[metric + '_all'],
                    n_all=row['n_contacts_all'], n_observed=row['n_contacts_observed']))
    cluster_pairs = tc.rename(columns={key: 'tmol_' + key for key in METRICS}).merge(
        nc[nc.step.eq(150000)].drop(columns='step').rename(columns={key: 'necto_' + key for key in METRICS}),
        on=['class_id', 'cluster_id'], validate='many_to_many')
    tables = {'tmol_contact_recalculation.csv.gz': physical.drop(columns=['key_by_term_signed']),
              'native_contact_recalculation.csv.gz': native, 'tmol_structure_means.csv': ts,
              'tmol_cluster_means.csv': tc, 'tmol_sixclass_summary.csv': tm,
              'necto_structure_means.csv': ns, 'necto_cluster_means.csv': nc,
              'necto_sixclass_summary.csv': nm, 'comparison_sixclass.csv': comparison,
              'tmol_strata_sixclass_summary.csv': tsm, 'necto_strata_sixclass_summary.csv': nsm,
              'paired_contact_scores.csv.gz': pairs, 'paired_correlations.csv': corr,
              'figure4gh_class_means.csv': means, 'figure4gh_cluster_pairs.csv': cluster_pairs,
              'modeled_contact_sensitivity.csv': pd.DataFrame(sensitivity)}
    for name, frame in tables.items():
        save(frame, output, name)
    receipt = dict(result=4, extension='TMol native-contact comparison',
        status='complete', execution='frozen_complete_contact_reanalysis', model_forward=0,
        force_field_evaluations=0, numerical_panels=['Figure 4g', 'Figure 4h'],
        contacts=12906, physical_rows=25812, structures=197, sequence_clusters=195,
        input_panel_structures=198, class_counts=COUNTS, target_scopes=list(SCOPES),
        main_target_scope='sidechain_only', modeled_contacts=16, observed_only_contacts=12890,
        aggregation='equal contacts within structure; equal structures within cluster; equal clusters',
        magnitude='absolute value of the signed specified-atom or six-ring-carbon sum',
        share='100 * sum of specified-atom absolute contributions / sum of visible partner-heavy-atom absolute contributions',
        unit_definitions=dict(tmol_magnitude='TMol native score units',
                              necto_magnitude='NecTo native-channel model score units', share='percent'),
        current_six_class_correlations=json.loads(main.to_json(orient='records', double_precision=15)),
        maximum_saved_table_errors=errors,
        original_atom_audit=dict(passed=physical_audit['passed'],
            events_replayed_in_this_run=False, contact_count=physical_audit['contact_count'],
            maximum_official_blockpair_error=physical_audit['maximum_official_blockpair_absolute_error'],
            maximum_atom_projection_error=physical_audit['maximum_projection_absolute_error']),
        correlation_units='six class means, individual contacts, structure means and cluster means are reported separately',
        verified_package_files=len(manifest), source_manifest_sha256=digest(root / 'manifest.json'),
        outputs={name: digest(output / name) for name in tables})
    write_json(output / 'receipt.json', receipt)
    return receipt


def run(data_root: Path, output: Path):
    return reanalyse(Path(data_root) / 'paper/result_04/tmol', Path(output))
