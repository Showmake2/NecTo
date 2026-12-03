# Original SHA256: dab92830a2ce52204c0ed0d0b24c876e5f75e3c0323acf195b5f5b56a3e17ccb
"""Re-use the native-contact figure roster; normalize per query before averaging."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STEPS = list(range(0, 150001, 10000))
GROUP = ['class_id', 'cluster_id', 'structure_id', 'contact_id']
ROSTER = HERE / 'paired_registry.csv.gz'
STRATA = HERE / 'expected_counts.csv'
OUTPUTS = ['atom_share.csv', 'simultaneous.csv', 'coverage.csv', 'statistics_receipt.json']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    original = HERE.parents[2] / '2026-11-28_Figure4d_atom_learning/native_contact_trajectories/statistics/NecTo_aggregate_native.py'
    spec = importlib.util.spec_from_file_location('NecToNative', original)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    query, pairs, counts, expected = native.manifest()
    assert len(query) == 48338 and len(counts) == 6
    pairs[GROUP + ['native_query','query_index']].to_csv(ROSTER, index=False, compression={'method':'gzip','mtime':0})
    counts.join(expected['seed']).to_csv(STRATA)
    return {'source': str(original), 'source_sha256': sha(original), 'physical_query_hash': sha(native.ORIGINAL/'physical_queries.csv.gz'),
            'expected_counts': counts.to_dict(orient='index'), 'query_count': len(query), 'pair_rows': len(pairs),
            'paired_registry_sha256': sha(ROSTER), 'strata_sha256': sha(STRATA)}


def load_steps(raw, steps):
    pairmask = None
    rows = []
    audit = {}
    for step in steps:
        path = raw / f'step{step:06d}.npz'
        with np.load(path, allow_pickle=False) as z:
            ids = np.argsort(z['query_index'])
            assert np.array_equal(z['query_index'][ids], np.arange(48338))
            num, den, share = (z[k][ids].astype(float) for k in ('num','den','share'))
            mask, found, total, expected = (z[k][ids].astype('int64')
                for k in ('partner_mask','n_atoms','n_partner_atoms','n_expected'))
            settings = np.column_stack((mask, found, total, expected))
            if pairmask is None:
                pairmask = settings
            else:
                assert np.array_equal(settings, pairmask), f'Atom identities or support changed at {step}'
            assert ((found >= 0) & (found <= expected) & (found <= total) & (total <= 14)).all()
            assert np.array_equal(np.fromiter((int(m).bit_count() for m in mask), dtype=int), total)
            assert not np.isinf(share).any()
            valid = (found == expected) & (total > 0) & (den > 0) & np.isfinite(den) & np.isfinite(num)
            assert np.array_equal(valid, np.isfinite(share)), step
            assert (num[valid] >= 0).all() and (share[valid] >= 0).all() and (share[valid] <= 1.000001).all()
            assert np.allclose(num[valid]/den[valid], share[valid], rtol=2e-6, atol=2e-7)
            audit[step] = {'sha256': sha(path), 'finite_queries': int(valid.sum()),
                 'incomplete_members': int((found != expected).sum()), 'complete_zero_denominator': int(((found==expected)&(den==0)).sum())}
            rows.append(share)
    return np.stack(rows, axis=1), audit


def aggregates(values, pairs, counts, steps):
    pos = pairs.native_query.to_numpy()
    back = pairs.query_index.to_numpy()
    valid = np.isfinite(values).all(axis=1)
    finite_pairs = pairs.loc[valid[pos] & valid[back]].copy()
    estimates, simultaneous, coverage = [], [], []
    for cls, expected in counts.iterrows():
        block = finite_pairs.loc[finite_pairs.class_id==cls].copy()
        assert not block.empty
        counts_here = {'n_contacts':block.contact_id.nunique(),'n_control_rows':len(block),
                       'n_clusters':block.cluster_id.nunique(),'n_structures':block.structure_id.nunique()}
        metrics = list(counts_here)
        coverage.append(dict(class_id=cls, **counts_here, **{'registered_'+key:int(expected[key]) for key in metrics}))
        cluster_tables = []
        # Each comparison pairs one contact with 1--3 alternative targets, each
        # equally weighted within that contact, then equal contacts/structures/clusters.
        weights = np.ones(len(block))
        for depth in range(1,len(GROUP)):
            weights /= block.groupby(GROUP[:depth])[GROUP[depth]].transform('nunique').to_numpy()
        weights /= block.groupby(GROUP).query_index.transform('size').to_numpy()
        assert abs(weights.sum()-1)<1e-12
        for id_field in ['native_query','query_index']:
            table = pd.DataFrame(values[block[id_field].to_numpy()], index=pd.MultiIndex.from_frame(block[GROUP]), columns=steps)
            cluster_t = table.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
            assert np.allclose(np.einsum('i,ij->j',weights,table.to_numpy()),cluster_t.mean(axis=0),rtol=0,atol=1e-12)
            cluster_tables.append(cluster_t)
        assert cluster_tables[0].index.equals(cluster_tables[1].index)
        real, background = (table.to_numpy() for table in cluster_tables)
        gap = real - background
        n = len(gap)
        assert n == counts_here['n_clusters'] and n > 1
        rng = np.random.default_rng(int(expected.seed))
        index = rng.integers(n,size=(5000,n))
        record = pd.DataFrame(dict(class_id=cls,step=steps,**counts_here))
        for col, prefix, data in [('mean_contact','contact',real),('mean_background','background',background),('paired_diff','diff',gap)]:
            point = data.mean(axis=0)
            boot = np.concatenate([data[ix].mean(axis=1) for ix in np.array_split(index,25)])
            record[col] = point
            record[prefix+'_lo'],record[prefix+'_hi'] = np.quantile(boot,[.025,.975],axis=0)
            if 0 in steps:
                i = steps.index(0)
                change = point-point[i]
                resamples = boot-boot[:,[i]]
                record[prefix+'_change_vs_0'] = change
                record[prefix+'_change_lo'],record[prefix+'_change_hi'] = np.quantile(resamples,[.025,.975],axis=0)
                if steps==STEPS:
                    se=resamples.std(axis=0,ddof=1)
                    active=se>0
                    assert active.sum()==len(steps)-1 and not active[i]
                    largest=np.max(np.abs((resamples[:,active]-change[active])/se[active]),axis=1)
                    critical=float(np.quantile(largest,.95,method='higher'))
                    low,high=change-critical*se,change+critical*se
                    simultaneous.append(pd.DataFrame(dict(class_id=cls, step=steps, series=prefix, change_vs_0=change,
                            point_lo=record[prefix+'_change_lo'], point_hi=record[prefix+'_change_hi'],
                            simultaneous_lo=low, simultaneous_hi=high, n_clusters=n, critical_value=critical)))
        estimates.append(record)
    return pd.concat(estimates, ignore_index=True), (pd.concat(simultaneous, ignore_index=True) if simultaneous else None), pd.DataFrame(coverage)


def run(args):
    if args.prepare:
        manifest = prepare()
        (HERE/'registry_receipt.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return
    steps = sorted({int(step) for step in args.steps.split(',')}) if args.steps else STEPS
    assert steps and set(steps) <= set(STEPS)
    register = json.loads((HERE/'registry_receipt.json').read_bytes())
    assert sha(ROSTER)==register['paired_registry_sha256'] and sha(STRATA)==register['strata_sha256']
    pairs = pd.read_csv(ROSTER, dtype={'structure_id':str,'cluster_id':str})
    counts = pd.read_csv(STRATA).set_index('class_id')
    shares,audit=load_steps(args.raw,steps)
    means,bands,cov=aggregates(shares,pairs,counts,steps)
    dest = HERE if steps==STEPS else HERE/'preview'
    dest.mkdir(exist_ok=True)
    means.to_csv(dest/OUTPUTS[0],index=False)
    if bands is not None:
        bands.to_csv(dest/OUTPUTS[1],index=False)
    cov.to_csv(dest/OUTPUTS[2],index=False)
    receipt = dict(steps=steps, raw=audit, registry_sha256=sha(ROSTER), output_csv_sha256=sha(dest/OUTPUTS[0]),
                   zero_denominator='undefined, omitted; complete trajectory required',
                   support='per-query 14-bit partner atom mask, observed member count, partner count and expected count identical across checkpoints',
                   weighting='equal background queries per contact then equal contacts within structure, equal structures per sequence cluster, equal clusters',
                   checks='each mean independently recomputed as explicit inverse-frequency weighted sum over matched queries; denominator and share matched per query',
                   row_count=len(means), bootstrap=5000, complete=steps==STEPS)
    (dest/OUTPUTS[3]).write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(cov.to_string(index=False))
    print(means[means.step.isin([0,50000,100000,150000])][['class_id','step','mean_contact','mean_background']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--steps',default='')
    p.add_argument('--raw',type=Path,default=HERE.parent/'scored')
    run(p.parse_args())
