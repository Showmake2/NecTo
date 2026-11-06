import os
"""Unified 5,099-observation ddG metric (joined `background` grouping, effective-n weighted).
Scores are read from per-(context,id) prediction tables, so the grouping is independent of
how predictions were produced. Validates the A1/150k anchor against the published 0.415985."""
import csv,json,math,os,sys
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
def ndcg(y,s):
    n=len(y);lo=min(y);span=max(y)-lo
    rel=[(v-lo)/span for v in y];k=max(1,n//10)
    disc=[1/math.log2(i+2) for i in range(n)]
    order=sorted(range(n),key=lambda i:-s[i])
    rr=[rel[i] for i in order];ss=[s[i] for i in order]
    dcg=0.0;i=0
    while i<k:
        j=i+1
        while j<n and ss[j]==ss[i]:j+=1
        m=sum(rr[i:j])/(j-i)
        dcg+=m*sum(disc[i:min(j,k)]);i=j
    ideal=sum(sorted(rel,reverse=True)[:k][t]*disc[t] for t in range(k))
    return dcg/ideal if ideal>0 else None

# ---- frozen 5,099 cohort from joined_records ----
rows=list(csv.DictReader(open(P/'ppi_paired_conformer_prod_20261026_v1/delivery/joined_records.csv.gz'.replace('.csv.gz','.csv.gz')))
           ) if False else None
import gzip
with gzip.open(P/'ppi_paired_conformer_prod_20261026_v1/delivery/joined_records.csv.gz','rt') as f:
    jr=list(csv.DictReader(f))
obs=[]
for r in jr:
    if r['label_family']!='binding_ddg':continue
    if r['censoring'] not in ('','none'):continue
    v=float(r['label_normalized'])
    y=-v if r['label_direction']=='higher_is_weaker_binding' else v
    obs.append(dict(bg=r['background'],ctx=r['reference_context_id'],pid=r['prediction_id'],y=y))
by=defaultdict(list)
for o in obs: by[o['bg']].append(o)
keep={bg:v for bg,v in by.items() if len(v)>=3}
print('5,099-observation contract: backgrounds=%d observations=%d (original rows=%d)'%(len(keep),sum(len(v) for v in keep.values()),len(obs)))

def metrics(score_by_ctxpid,label=''):
    tot=0.0;wsum=0;hs=[];ls=[];gs=0
    for bg,v in keep.items():
        pts=[]
        for o in v:
            s=score_by_ctxpid.get((o['ctx'],o['pid']))
            if s is None:continue
            pts.append((o['y'],s))
        if len(pts)<3:continue
        y=[p[0] for p in pts];s=[p[1] for p in pts]
        if max(y)==min(y) or max(s)==min(s):continue
        rho=spcc(y,s)
        if rho is None:continue
        n=len(pts);tot+=rho*n;wsum+=n;gs+=1
        h=ndcg(y,s);l=ndcg([-t for t in y],[-t for t in s])
        if h is not None:hs.append((h,n))
        if l is not None:ls.append((l,n))
    if not wsum:return None
    wl=lambda a: sum(v*n for v,n in a)/sum(n for _,n in a) if a else None
    return dict(SPCC=tot/wsum,effective_n=wsum,groups=gs,NDCG_high_10=wl(hs),NDCG_low_10=wl(ls),label=label)

def load_predictions(job_dir):
    f=Path(job_dir)/'predictions.csv'
    if not f.exists():return {}
    d={}
    with open(f,newline='') as fh:
        for r in csv.DictReader(fh):
            if r['status']=='scored' and r['score'] not in ('','None'):
                d[(r['context'],r['id'])]=float(r['score'])
    return d

if __name__=='__main__':
    # anchor validation from the authoritative unrelaxed file
    unr={}
    for r in csv.DictReader(open(P/'ppi_paired_conformer_prod_20261026_v1/delivery/predictions_unrelaxed.csv')):
        try:unr[r['id']]=float(r['score'])
        except:pass
    m55=metrics({(o['ctx'],o['pid']):unr[o['pid']] for o in obs if o['pid'] in unr},'A1-150k(anchor)')
    print('ANCHOR',json.dumps(m55,ensure_ascii=False))
    print('%s'%('Expected SPCC=0.415985  ' + ('OK' if abs(m55['SPCC']-0.415985)<1e-5 else 'MISMATCH')))
    # per finished job
    res=[]
    rd=ROOT/'results'
    if rd.is_dir():
        for job in sorted(rd.iterdir()):
            if not job.is_dir():continue
            sj=job/'complete.json'
            if not sj.exists():continue
            info=json.loads(sj.read_text())
            m=metrics(load_predictions(job),job.name)
            if m:
                m.update(version=info.get('version'),step=info.get('step'),
                         checkpoint_sha256=info.get('checkpoint_sha256'),
                         reused=info.get('reused_ids'),new=info.get('newly_scored_ids'))
                res.append(m)
    res.sort(key=lambda r:(r['version'],r['step']))
    out=ROOT/'metrics_5099.csv'
    if res:
        fields=['version','step','SPCC','NDCG_high_10','NDCG_low_10','effective_n','groups','reused','new','checkpoint_sha256']
        with open(out,'w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=fields);w.writeheader()
            for r in res: w.writerow({k:r.get(k) for k in fields})
        print('\nComputed %d checkpoints -> %s'%(len(res),out))
        for r in res[:20]:
            print('  %-26s %6d  SPCC=%.6f  NDCGhi=%.6f  n=%d'%(r['version'],r['step'],r['SPCC'],r['NDCG_high_10'],r['effective_n']))
    else:
        print('\nNo completed checkpoints yet')
