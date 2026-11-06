"""Reanalysis of supplied predictions; no training, inference or fitted weights."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from types import SimpleNamespace
def pearson(x,y):return SimpleNamespace(statistic=float(np.corrcoef(x,y)[0,1]))
def spearman(x,y):return pearson(pd.Series(x).rank(),pd.Series(y).rank())
def kendall(x,y):
 x=np.asarray(x);y=np.asarray(y);num=nx=ny=0
 for i in range(len(x)-1):
  a=np.sign(x[i+1:]-x[i]);b=np.sign(y[i+1:]-y[i]);num+=np.sum(a*b);nx+=np.count_nonzero(a);ny+=np.count_nonzero(b)
 return SimpleNamespace(statistic=float(num/np.sqrt(nx*ny)))
stats=SimpleNamespace(pearsonr=pearson,spearmanr=spearman,kendalltau=kendall)
R=Path(__file__).resolve().parent/'output';R.mkdir(exist_ok=True)
for d in ['data','output','qa']:(R/d).mkdir(exist_ok=True)
PUBLIC=Path(__file__).resolve().parents[3]/'data/results/result_03'
lab=pd.read_csv(PUBLIC/'labels.csv',keep_default_na=False,float_precision='round_trip');exact=lab[lab.censoring=='none'].copy()
assert len(lab)==5400 and len(exact)==5291
n=pd.read_csv(PUBLIC/'necto_predictions.csv',float_precision='round_trip')[['id','score']].rename(columns={'id':'prediction_id','score':'NecTo'})
f=pd.read_csv(PUBLIC/'baseline_scores.csv.gz',float_precision='round_trip');f=f[f.method=='FoldX'][['prediction_id','score']].rename(columns={'score':'FoldX'})
j=exact.merge(n,on='prediction_id',validate='many_to_one').merge(f,on='prediction_id',how='left',validate='many_to_one')
common=j[np.isfinite(j.NecTo)&np.isfinite(j.FoldX)].copy()
u=common[['background','prediction_id','NecTo','FoldX']].drop_duplicates(['background','prediction_id'])
for m in ['NecTo','FoldX']:u[m+'_rank']=u.groupby('background')[m].rank(method='average',pct=True)
u['Fusion']=.5*(u.NecTo_rank+u.FoldX_rank)
common=common.merge(u[['background','prediction_id','Fusion','NecTo_rank','FoldX_rank']],on=['background','prediction_id'],validate='many_to_one')
common.to_csv(R/'data/common_observations.csv',index=False)
def ndcg(y,v):
 rel=(y-y.min())/np.ptp(y);n=len(y);k=max(1,n//10);d=1/np.log2(np.arange(n)+2)
 o=np.argsort(-v,kind='stable');s=v[o];r=rel[o];num=0.;i=0
 while i<n and i<k:
  end=i+1
  while end<n and s[end]==s[i]:end+=1
  num+=r[i:end].mean()*d[i:min(end,k)].sum();i=end
 return num/np.dot(np.sort(rel)[::-1][:k],d[:k])
metrics=['SPCC','NDCG_high_10','NDCG_low_10'];methods=['NecTo','FoldX','Fusion'];rows=[]
for bg,q in common.groupby('background'):
 y=q.experimental_binding_score.to_numpy();nq=len(q)
 for m in methods:
  v=q[m].to_numpy();r=dict(background=bg,context=q.reference_context_id.iloc[0],source=q.source_dataset.iloc[0],n=nq,method=m,SPCC=np.nan,NDCG_high_10=np.nan,NDCG_low_10=np.nan)
  if nq>=3 and np.ptp(y)>0:
   if np.ptp(v)>0:r['SPCC']=stats.spearmanr(y,v).statistic
   r['NDCG_high_10']=ndcg(y,v);r['NDCG_low_10']=ndcg(-y,-v)
  rows.append(r)
per=pd.DataFrame(rows);per.to_csv(R/'data/per_background_metrics.csv',index=False)
summary=[];paired=[];rng=np.random.default_rng(20261029)
for metric in metrics:
 wide=per.pivot(index='background',columns='method',values=metric).dropna()
 meta=per[per.method=='NecTo'].set_index('background').loc[wide.index]
 clusters=meta.context.unique();ix=pd.Categorical(meta.context,categories=clusters).codes
 # Cluster bootstrap resamples reference contexts, preserving all associated assays and rows.
 count=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=10000)
 w=meta.n.to_numpy();den=count@np.bincount(ix,weights=w,minlength=len(clusters))
 for m in methods:
  value=wide[m].to_numpy();boot=count@np.bincount(ix,weights=w*value,minlength=len(clusters))/den
  lo,hi=np.quantile(boot,[.025,.975]);summary.append(dict(metric=metric,method=m,backgrounds=len(wide),observations=int(w.sum()),contexts=len(clusters),weighted_mean=np.average(value,weights=w),macro_mean=np.mean(value),median=np.median(value),negative_backgrounds=int((value<0).sum()) if metric=='SPCC' else None,ci_low=lo,ci_high=hi))
 for baseline in ['NecTo','FoldX']:
  delta=(wide.Fusion-wide[baseline]).to_numpy();boot=count@np.bincount(ix,weights=w*delta,minlength=len(clusters))/den
  lo,hi=np.quantile(boot,[.025,.975]);paired.append(dict(metric=metric,comparison='Fusion - '+baseline,weighted_delta=np.average(delta,weights=w),ci_low=lo,ci_high=hi,improved=int((delta>1e-12).sum()),worse=int((delta< -1e-12).sum()),tied=int((abs(delta)<=1e-12).sum()),backgrounds=len(wide)))
summary=pd.DataFrame(summary);summary.to_csv(R/'output/performance_summary.csv',index=False);pd.DataFrame(paired).to_csv(R/'output/paired_gain.csv',index=False)

print('Saved 50:50 rank fusion, matched-background metrics and 10000 context-bootstrap intervals to',R)
