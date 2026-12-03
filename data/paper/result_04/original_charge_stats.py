"""Structure-then-cluster balanced paired summary of frozen signed scores."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parent
B = 20000
SEED = 20261128


def mean_columns(rows):
    return [statistics.mean(col) for col in zip(*rows, strict=True)]


def percentile(vals, p):
    a = sorted(vals)
    i = (len(a)-1)*p
    k = int(i)
    return a[k] + (a[min(k+1,len(a)-1)]-a[k])*(i-k)


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        wr = csv.DictWriter(stream, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def summarize(shell, raw):
    pairs = defaultdict(dict)
    for r in raw:
        d = pairs[r['match_id']]
        assert r['charge_class'] in ('KK','KDE') and r['charge_class'] not in d
        d[r['charge_class']] = r
    out = []
    structures = defaultdict(list)
    for key, pair in sorted(pairs.items()):
        assert set(pair) == {'KK','KDE'}
        k, de = pair['KK'],pair['KDE']
        assert k['pdb'] == de['pdb'] and k['cluster'] == de['cluster'] and k['shell']==de['shell']==shell
        meta = dict(shell=shell, match_id=key, pdb=k['pdb'], cluster=k['cluster'], acid=de['partner_aa'],
                    kk_masked=int(k['target_resnum']), kk_partner=int(k['partner_resnum']),
                    kde_masked=int(de['target_resnum']), kde_partner=int(de['partner_resnum']))
        a = float(k['wt_signed']) if k['wt_signed'] else None
        b = float(de['wt_signed']) if de['wt_signed'] else None
        d = (a-b) if a is not None and b is not None else None
        meta.update(kk=a, kde=b, kk_minus_kde=d)
        if d is not None:
            structures[k['cluster'],k['pdb']].append((a,b,d))
        out.append(meta)
    by_cluster = defaultdict(list)
    for (cl, pdb), values in structures.items():
        by_cluster[cl].append(mean_columns(values))
    clusters = [mean_columns(values) for values in by_cluster.values()]
    finite = [r for r in out if r['kk_minus_kde'] is not None]
    records = []
    if clusters:
        point = mean_columns(clusters)
        rng = random.Random(SEED)
        reps = [mean_columns(rng.choices(clusters, k=len(clusters))) for _ in range(B)] if len(clusters)>1 else []
        for ix, (name, key) in enumerate([('Lys-Lys', 'kk'),('Lys-Asp/Glu','kde'),('Lys-Lys minus Lys-Asp/Glu','kk_minus_kde')]):
            values = [r[key] for r in finite]
            bs = [v[ix] for v in reps]
            records.append(dict(shell=shell, measure=name, cluster_balanced=point[ix],
                                cluster_bootstrap_025=percentile(bs,.025) if bs else None,
                                cluster_bootstrap_975=percentile(bs,.975) if bs else None,
                                pair_weighted_mean=statistics.mean(values),pair_median=statistics.median(values),
                                n_lt0=sum(v<0 for v in values),n_gt0=sum(v>0 for v in values),n_zero=sum(v==0 for v in values)))
    meta = dict(pair_rows=len(out), complete_pairs=len(finite), complete_structures=len(structures), complete_clusters=len(clusters),
                complete_KD=sum(r['acid']=='D' for r in finite),complete_KE=sum(r['acid']=='E' for r in finite),
                kk_finite=sum(r['wt_signed']!='' for r in raw if r['charge_class']=='KK'),
                kde_finite=sum(r['wt_signed']!='' for r in raw if r['charge_class']=='KDE'),
                same_target=sum(r['kk_masked']==r['kde_masked'] for r in finite),
                records=records)
    return meta, out, records


def main():
    filepath = ROOT/'signed_scores.csv'
    with filepath.open(encoding='utf-8-sig', newline='') as f:
        raw = list(csv.DictReader(f))
    assert all(r['shell'] in ('direct','outer') for r in raw)
    meta = dict(signed_scores_sha256=hashlib.sha256(filepath.read_bytes()).hexdigest(), bootstrap_replicates=B, seed=SEED,
                estimand='primary direct (<=4A) and secondary outer (>4 and <=6A) separately. Within each, average complete pairs by structure, then by sequence cluster, with equal weights',
                interval='percentile bootstrap over whole sequence clusters, paired endpoints resampled together; unavailable with fewer than two clusters',
                shells={})
    pairs, sums = [], []
    for shell in ['direct','outer']:
        tab, rows, summaries = summarize(shell, [r for r in raw if r['shell']==shell])
        meta['shells'][shell]=tab
        pairs.extend(rows)
        sums.extend(summaries)
    same, _, _ = summarize('outer',[r for r in raw if r['shell']=='outer' and int(r['same_target'])==1])
    meta['outer_same_target']=same
    for entry in same['records']:
        entry['shell']='outer_same_target'
        sums.append(entry)
    if pairs:
        save(ROOT/'signed_pairs.csv', pairs)
    if sums:
        save(ROOT/'signed_summary.csv', sums)
    (ROOT/'signed_statistics.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print(json.dumps(meta, indent=2))


if __name__=='__main__':
    main()
