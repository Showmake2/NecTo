import os
"""Metrics for the four fixed-weight gate cells on the unified 5,099 ddG cohort."""
import json,csv,math,gzip
from pathlib import Path
from collections import defaultdict
P=Path(os.environ['NECTO_HISTORICAL_OUTPUT_ROOT'])
ROOT=P/'ppi_ddg5426_20261029_v1'
def rank(x):
    idx=sorted(range(len(x)),key=lambda i:x[i]);o=[0.0]*len(x);i=0
    while i<len(idx):
        j=i
        while j+1<len(idx) and x[idx[j+1]]==x[idx[i]]:j+=1
        a=(i+j)/2.0+1.0
        for k in range(i,j+1):o[idx[k]]=a
        i=j+1
    return o
def spcc(y,s):
    a=rank(y);b=rank(s);n=len(a);ma=sum(a)/n;mb=sum(b)/n
    va=sum((v-ma)**2 for v in a);vb=sum((v-mb)**2 for v in b)
    if va<=0 or vb<=0:return None
    return sum((a[i]-ma)*(b[i]-mb) for i in range(n))/math.sqrt(va*vb)
def ndcg(y,s):
    n=len(y);lo=min(y);sp=max(y)-lo
    if sp<=0:return None
    rel=[(v-lo)/sp for v in y];k=max(1,n//10);disc=[1/math.log2(i+2) for i in range(n)]
    order=sorted(range(n),key=lambda i:-s[i]);rr=[rel[i] for i in order];ss=[s[i] for i in order]
    dcg=0.0;i=0
    while i<k:
        j=i+1
        while j<n and ss[j]==ss[i]:j+=1
        dcg+=(sum(rr[i:j])/(j-i))*sum(disc[i:min(j,k)]);i=j
    ideal=sum(sorted(rel,reverse=True)[t]*disc[t] for t in range(k))
    return dcg/ideal if ideal>0 else None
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
keep={b:v for b,v in by.items() if len(v)>=3}
grid=json.loads((ROOT/'results_physics'/'grid.json').read_text())
out=[]
for cell,rows in grid.items():
    tab={(r['context'],r['id']):r['score'] for r in rows if r['status']=='scored' and r['score'] is not None}
    tot=0.0;w=0;gs=0;hi=[];lo=[];neg=0
    for b,v in keep.items():
        pts=[(o['y'],tab[(o['ctx'],o['pid'])]) for o in v if (o['ctx'],o['pid']) in tab]
        if len(pts)<3:continue
        y=[p[0] for p in pts];s=[p[1] for p in pts]
        if max(y)==min(y) or max(s)==min(s):continue
        rho=spcc(y,s)
        if rho is None:continue
        n=len(pts);tot+=rho*n;w+=n;gs+=1
        if rho<0:neg+=1
        h=ndcg(y,s);l=ndcg([-t for t in y],[-t for t in s])
        if h is not None:hi.append((h,n))
        if l is not None:lo.append((l,n))
    wl=lambda a: sum(v*n for v,n in a)/sum(n for _,n in a) if a else None
    out.append(dict(cell=cell,SPCC=tot/w,NDCG_high_10=wl(hi),NDCG_low_10=wl(lo),
                    effective_n=w,groups=gs,negative_groups=neg))
full=[r for r in out if r['cell']=='full'][0]['SPCC']
for r in out: r['delta_vs_full']=r['SPCC']-full
names={'full':'Ref. (gates 1,1)','exposure_only':'No exposure (1,0)',
       'packing_only':'No packing (0,1)','no_physics':'Neither prior (0,0)'}
for r in out: r['label']=names[r['cell']]
with open(ROOT/'physics_cells_5099.csv','w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=['cell','label','SPCC','delta_vs_full','NDCG_high_10','NDCG_low_10','effective_n','groups','negative_groups'])
    wr.writeheader();wr.writerows(out)
print('%-24s %10s %10s %10s %10s'%('cell','SPCC','delta','NDCG_hi','NDCG_lo'))
for r in out:
    print('%-24s %10.6f %+10.6f %10.6f %10.6f'%(r['label'],r['SPCC'],r['delta_vs_full'],r['NDCG_high_10'],r['NDCG_low_10']))
