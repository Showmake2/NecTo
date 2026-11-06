import os
"""Ablation PPI table on the unified 5,099 cohort: per-background SPCC vectors + weighted mean,
for the figure's PPI column (violin points + weighted-mean diamond) and delta-vs-reference."""
import csv,json,math,gzip
from pathlib import Path
from collections import defaultdict
P=Path(os.environ['NECTO_HISTORICAL_OUTPUT_ROOT'])
ROOT=P/'ppi_ddg5426_20261029_v1'
def rank(x):
    idx=sorted(range(len(x)),key=lambda i:x[i]);out=[0.0]*len(x);i=0
    while i<len(idx):
        j=i
        while j+1<len(idx) and x[idx[j+1]]==x[idx[i]]:j+=1
        a=(i+j)/2.0+1.0
        for k in range(i,j+1):out[idx[k]]=a
        i=j+1
    return out
def spcc(y,s):
    a=rank(y);b=rank(s);n=len(a)
    ma=sum(a)/n;mb=sum(b)/n
    va=sum((v-ma)**2 for v in a);vb=sum((v-mb)**2 for v in b)
    if va<=0 or vb<=0:return None
    return sum((a[i]-ma)*(b[i]-mb) for i in range(n))/math.sqrt(va*vb)

with gzip.open(P/'ppi_paired_conformer_prod_20261026_v1/delivery/joined_records.csv.gz','rt') as f:
    jr=list(csv.DictReader(f))
obs=[]
for r in jr:
    if r['label_family']!='binding_ddg' or r['censoring'] not in ('','none'):continue
    v=float(r['label_normalized'])
    y=-v if r['label_direction']=='higher_is_weaker_binding' else v
    obs.append(dict(bg=r['background'],ctx=r['reference_context_id'],pid=r['prediction_id'],y=y))
by=defaultdict(list)
for o in obs: by[o['bg']].append(o)
keep={bg:v for bg,v in by.items() if len(v)>=3}

def per_group(table):
    out=[]
    for bg,v in keep.items():
        pts=[(o['y'],table[(o['ctx'],o['pid'])]) for o in v if (o['ctx'],o['pid']) in table]
        if len(pts)<3:continue
        y=[p[0] for p in pts];s=[p[1] for p in pts]
        if max(y)==min(y) or max(s)==min(s):continue
        rho=spcc(y,s)
        if rho is None:continue
        out.append((bg,rho,len(pts)))
    w=sum(n for _,_,n in out)
    return out,(sum(r*n for _,r,n in out)/w if w else None),w

def load_pred(job):
    f=ROOT/'results'/job/'predictions.csv'
    if not f.exists():return None
    d={}
    with open(f,newline='') as fh:
        for r in csv.DictReader(fh):
            if r['status']=='scored' and r['score'] not in ('','None'):
                d[(r['context'],r['id'])]=float(r['score'])
    return d

# reference: authoritative A1/150k
unr={}
for r in csv.DictReader(open(P/'ppi_paired_conformer_prod_20261026_v1/delivery/predictions_unrelaxed.csv')):
    try:unr[r['id']]=float(r['score'])
    except:pass
ref_table={(o['ctx'],o['pid']):unr[o['pid']] for o in obs if o['pid'] in unr}
ref_groups,ref_mean,ref_n=per_group(ref_table)

ROWS=[('Canonical','canonical_only_seed42'),('Additional','additional_only_seed42'),
      ('No side chains','noSC_seed42'),('No coupling','noPC_seed42'),('Neither SC/J','noBoth_seed42'),
      ('Single','single_only_seed42'),('Pair','pair_only_seed42'),
      ('Random','random_only_seed42'),('Full','full_only_seed42')]
steps=[int(json.loads((ROOT/'jobs'/f'{v}_s{s:06d}.json').read_text())['step'])
       for _,v in ROWS for s in [0] if (ROOT/'jobs'/f'{v}_s000000.json').exists()]

avail={}
for job in sorted((ROOT/'results').iterdir()) if (ROOT/'results').is_dir() else []:
    c=job/'complete.json'
    if c.exists():
        try:info=json.loads(c.read_text())
        except Exception:continue
        avail[(info.get('version'),info.get('step'))]=job.name
common=max([s for s in range(10000,150001,10000)
            if all((v,s) in avail for _,v in ROWS)] or [0])
print('Available rows:',len(ROWS),'| Common completed steps:',common or 'none')
rec={'reference':{'label':'Ref. (A1 150k)','weighted_SPCC':ref_mean,'effective_n':ref_n,
                  'groups':len(ref_groups)},
     'cohort':{'observations':ref_n,'backgrounds':len(ref_groups),
               'note':'joined background grouping; n>=3; effective-n weighted'},
     'common_step':common,'rows':[]}
for label,ver in ROWS:
    entry={'label':label,'version':ver}
    if common and (ver,common) in avail:
        t=load_pred(avail[(ver,common)])
        gs,m,n=per_group(t)
        entry.update(step=common,weighted_SPCC=m,effective_n=n,groups=len(gs),
                     delta_vs_ref=(m-ref_mean) if m is not None else None,
                     group_spcc=[[bg,round(r,10),k] for bg,r,k in gs])
    entry['latest_step']=max([s for (v,s) in avail if v==ver] or [0])
    ls=entry['latest_step']
    if ls and (ver,ls) in avail:
        t=load_pred(avail[(ver,ls)]);gs,m,n=per_group(t)
        entry.update(latest_SPCC=m,latest_effective_n=n,latest_groups=len(gs),
                     latest_delta=(m-ref_mean) if m is not None else None)
    rec['rows'].append(entry)
json.dump(rec,open(ROOT/'ablation_5099.json','w'),ensure_ascii=False,indent=1)
print('\n%-16s %10s %10s %10s'%('condition','SPCC@common','Δ vs Ref','latest'))
print('%-16s %10.6f %10s %10s'%('Ref.(A1 150k)',ref_mean,'—','150k'))
for e in rec['rows']:
    print('%-16s %10s %10s %s'%(e['label'],
        ('%.6f'%e['weighted_SPCC']) if e.get('weighted_SPCC') is not None else 'NA',
        ('%+.6f'%e['delta_vs_ref']) if e.get('delta_vs_ref') is not None else 'NA',
        ('%.6f@%dk'%(e['latest_SPCC'],e['latest_step']//1000)) if e.get('latest_SPCC') is not None else 'NA'))
