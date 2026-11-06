"""Reconstruct Figure 2a's genotype inventory from the preserved unit identities."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def compare(actual, expected, keys, columns):
    a = actual.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    assert a.index.is_unique and b.index.is_unique
    assert a.index.equals(b.index), ('inventory keys', keys)
    assert np.allclose(a[columns].to_numpy(float), b[columns].to_numpy(float),
                       rtol=0, atol=1e-12, equal_nan=True), ('inventory values', columns)
    return len(a)


def audit(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_csv(src/'unit_genotype_mapping.csv.gz', dtype=str)
    units = pd.read_csv(src/'raw_units_scores.csv.gz', usecols=['unit_id','group','order'])
    backgrounds = pd.read_csv(src/'raw_backgrounds.csv.gz', dtype=str)
    assert mapping.unit_id.is_unique and units.unit_id.is_unique
    assert set(mapping.unit_id) == set(units.unit_id)
    assert mapping.notna().all().all()
    data = units.merge(mapping, on='unit_id', validate='one_to_one')
    data = data.merge(backgrounds[['group','reference_sequence_sha256']], on='group', validate='many_to_one')
    assert data.reference_sequence_sha256.notna().all()
    ids = [hashlib.sha256(json.dumps([g,t], sort_keys=True).encode()).hexdigest()
           for g,t in zip(data.group, data.genotype_id)]
    assert ids == data.unit_id.tolist(), 'Unit IDs do not match the original group/genotype SHA256 recipe'
    consistency = data.groupby('genotype_id').agg(references=('reference_sequence_sha256','nunique'), orders=('order','nunique'))
    assert (consistency == 1).all().all()
    unique = data.drop_duplicates('genotype_id')
    proteins = unique.groupby('reference_sequence_sha256').size().rename('n_variants').reset_index().rename(columns={'reference_sequence_sha256':'reference_sha256'})
    global_rows = compare(proteins, pd.read_csv(src/'composition_global_variants_per_protein.csv'), ['reference_sha256'], ['n_variants'])

    membership = pd.read_csv(src/'raw_source_membership.csv.gz')
    names = {'megascale_single':'MegaScale','megascale_double':'MegaScale','fireprot_single':'FireProt',
             'fireprotdb_ge3':'FireProt','m1261':'M1261','ptmul':'PTMul','s669':'S669','s571':'S571',
             'thermomutdb_ge3':'ThermoMutDB','cianferoni_sh3':'SH3'}
    assert set(membership.dataset) == set(names)
    membership['dataset'] = membership.dataset.map(names)
    members = membership.merge(data, on='unit_id', validate='many_to_one').drop_duplicates(['dataset','genotype_id'])
    members['single'] = (members.order == 1).astype(int)
    members['double'] = (members.order == 2).astype(int)
    members['multiple'] = (members.order >= 3).astype(int)
    per_protein = members.groupby(['dataset','reference_sequence_sha256']).agg(n_variants=('genotype_id','size'),single=('single','sum'),double=('double','sum'),multiple=('multiple','sum')).reset_index().rename(columns={'reference_sequence_sha256':'reference_sha256'})
    source_rows = compare(per_protein, pd.read_csv(src/'composition_variants_per_protein.csv'), ['dataset','reference_sha256'], ['n_variants','single','double','multiple'])
    orders = members.groupby(['dataset','order']).size().rename('n_variants').reset_index().rename(columns={'order':'mutation_count'})
    order_rows = compare(orders, pd.read_csv(src/'composition_mutation_count_distribution.csv'), ['dataset','mutation_count'], ['n_variants'])
    summary = []
    for dataset, g in members.groupby('dataset'):
        n = per_protein.loc[per_protein.dataset == dataset, 'n_variants']
        summary.append(dict(dataset=dataset, variants=len(g), proteins=len(n), single=int(g.single.sum()),double=int(g.double.sum()),multiple=int(g.multiple.sum()),min_variants=int(n.min()),q1=n.quantile(.25),median=n.median(),q3=n.quantile(.75),max_variants=int(n.max()),max_mutation_count=int(g.order.max())))
    summary = pd.DataFrame(summary)
    summary_rows = compare(summary, pd.read_csv(src/'composition_dataset_summary.csv'), ['dataset'], list(summary.columns[1:]))
    multiplicity = data.groupby('genotype_id').agg(endpoint_units=('unit_id','size'),reference_sha256=('reference_sequence_sha256','first'),mutation_count=('order','first')).reset_index()
    repeats = multiplicity[multiplicity.endpoint_units > 1]
    counts = multiplicity.groupby('endpoint_units').size().rename('unique_genotypes').reset_index()
    for name, frame in [('global_variants_per_protein',proteins),('source_variants_per_protein',per_protein),('source_mutation_counts',orders),('source_inventory_summary',summary),('multi_endpoint_genotypes',repeats),('endpoint_multiplicity',counts)]:
        frame.to_csv(out/(name+'.csv'), index=False)
    receipt = dict(status='passed', unit_rows=len(data), unique_genotypes=len(unique), unique_reference_proteins=len(proteins),
                   repeated_endpoint_units=len(data)-len(unique), genotypes_with_multiple_units=len(repeats),
                   source_genotype_memberships=len(members), cross_source_extra_memberships=len(members)-len(unique),
                   compared_rows=dict(global_proteins=global_rows,source_proteins=source_rows,mutation_counts=order_rows,source_summaries=summary_rows),
                   all_unit_IDs_rederived=True, all_units_mapped=True,
                   source_genotype_definition='SHA256 of JSON [reference-sequence SHA256, sorted zero-based (position, mutant amino acid) pairs], as preserved by the original canonicalization.',
                   scope='Independently deduplicates preserved canonical genotype identities and compares all Figure 2a inventory summaries; does not rerun upstream sequence canonicalization or model inference.')
    assert (len(data),len(unique),len(proteins)) == (369093,366997,597)
    pd.DataFrame([{k:receipt[k] for k in ['unit_rows','unique_genotypes','unique_reference_proteins','repeated_endpoint_units','genotypes_with_multiple_units','source_genotype_memberships','cross_source_extra_memberships']}]).to_csv(out/'inventory_totals.csv',index=False)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'data/results/result_02')
    args = parser.parse_args()
    print(json.dumps(audit(args.data,args.output),indent=2))
