"""Independent saved-data verification; no model inference."""
from pathlib import Path
from paper_common import *
import itertools

def verify(D,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 labels=read(D/'labels.csv');exact=labels[labels.censoring.eq('none')].copy();scores=read(D/'baseline_scores.csv.gz');scores=scores[scores.method.ne('NecTo')]
 nc=read(D/'necto_predictions.csv').rename(columns={'id':'prediction_id'});nc['method']='NecTo'
 scores=pd.concat([scores[['method','prediction_id','score']],nc[['method','prediction_id','score']]],ignore_index=True)
 wide=scores.pivot(index='prediction_id',columns='method',values='score');methods=wide.columns.tolist()
 j=exact.merge(wide,on='prediction_id',how='left',validate='many_to_one')
 assert labels.observation_id.is_unique and len(j)==5291
 csv(labels.groupby(['source_dataset','order'],as_index=False).size(),out/'panel_a_composition.csv')
 apoints=labels.groupby(['source_dataset','background'],as_index=False).size().rename(columns={'size':'observations'})
 csv(apoints,out/'panel_a_background_points.csv')
 def calc(frame,setting=''):
  rows=[]
  for bg,g in frame.groupby('background',sort=True):
   for method in methods:
    r=metrics(g.experimental_binding_score,g[method]);rows.append(dict(method=method,group=bg,source_dataset=g.source_dataset.iloc[0],context=g.reference_context_id.iloc[0],setting=setting,**r))
  return pd.DataFrame(rows)
 def long(frame):
  v=frame.melt(id_vars=['method','group','source_dataset','context','setting','n','reason'],value_vars=['SPCC','NDCG_high_10','NDCG_low_10'],var_name='metric',value_name='value')
  return v[v.value.notna()].copy()
 native=calc(j);points=long(native)
 native_proof=parity(points,read(D/'reference_per_background_metrics.csv'),['method','metric','group'],['n','value'])
 csv(native,out/'panel_c_backgrounds_including_NA.csv');csv(points,out/'panel_c_all_points.csv')
 counts=[]
 for (method,metric),g in points.groupby(['method','metric']):
  counts.append(dict(method=method,metric=metric,points=len(g),observations=int(g.n.sum()),mean=np.average(g.value,weights=g.n)))
 csv(pd.DataFrame(counts),out/'panel_c_counts.csv')
 for metric,g in points[points.method.eq('NecTo')].groupby('metric'):csv(g,out/f'panel_c_necto_{metric}_points.csv')
 exclusions=native[native.method.eq('NecTo')&native.SPCC.isna()];csv(exclusions,out/'panel_c_necto_exclusions.csv')
 source_proof=parity(points,read(D/'supplement_S1_per_background.csv'),['method','metric','group','source_dataset'],['n','value'])
 common=j[np.isfinite(j[methods]).all(axis=1)].copy();refobs=read(D/'supplement_S2_common_observations.csv')
 assert set(common.observation_id)==set(refobs.observation_id) and len(common)==4710
 common_full=calc(common);common_points=long(common_full)
 keep=common_points.groupby(['group','metric']).method.nunique();eligible=keep[keep.eq(len(methods))].index
 common_points=common_points[common_points.set_index(['group','metric']).index.isin(eligible)]
 common_proof=parity(common_points,read(D/'supplement_S2_common_background.csv'),['method','metric','group'],['n','value'])
 csv(common_points,out/'supplement_08_common_points.csv')
 strat=pd.concat([calc(j[j.order.eq(1)],'Single'),calc(j[j.order.eq(2)],'Double'),calc(j[j.order.ge(3)],'Multiple')],ignore_index=True)
 strat_points=long(strat);strat_proof=parity(strat_points,read(D/'supplement_S3_per_background.csv'),['setting','method','metric','group'],['n','value'])
 csv(strat_points,out/'supplement_09_order_points.csv')
 print('Result 3 main and all supplementary background metrics independently matched.',flush=True)
 # Recompute all 45 context-bootstrap intervals with the original fixed seeds.
 ciref=read(D/'supplement_S2_paired_CI.csv').set_index(['method','metric']);cirows=[]
 for mi,metric in enumerate(['SPCC','NDCG_high_10','NDCG_low_10']):
  t=common_points[common_points.metric.eq(metric)];nc=t[t.method.eq('NecTo')].set_index('group').sort_index();contexts=sorted(nc.context.unique());ctx=pd.Categorical(nc.context,categories=contexts).codes
  rng=np.random.default_rng(20261029+mi);mult=rng.multinomial(len(contexts),np.ones(len(contexts))/len(contexts),size=2000)
  w=nc.n.to_numpy();den=mult@np.bincount(ctx,weights=w,minlength=len(contexts))
  for method in methods:
   if method=='NecTo':continue
   other=t[t.method.eq(method)].set_index('group').loc[nc.index];delta=nc.value.to_numpy()-other.value.to_numpy();v=mult@np.bincount(ctx,weights=w*delta,minlength=len(contexts))/den
   lo,hi=np.quantile(v,[.025,.975]);row=ciref.loc[(method,metric)];mean=np.average(delta,weights=w)
   assert np.max(np.abs([lo-row.CI_low,hi-row.CI_high,mean-row.weighted_mean]))<1e-11
   cirows.append(dict(method=method,metric=metric,contexts=len(contexts),points=len(nc),observations=int(w.sum()),mean=mean,CI_low=lo,CI_high=hi))
 csv(pd.DataFrame(cirows),out/'supplement_08_paired_CI_recomputed.csv')
 curve=read(D/'reference_source_data_learning_SPCC.csv');nll=read(D/'reference_source_data_validation_NLL.csv');csv(curve,out/'panel_b_SPCC_points.csv');csv(nll,out/'panel_b_NLL_points.csv')
 ss=[]
 for panel,t,keys in [('S7',points,['source_dataset']),('S8',common_points,[]),('S9',strat_points,['setting'])]:
  for key,g in t.groupby(keys+['method','metric']):
   ss.append(dict(panel=panel,stratum=str(key[:-2]),method=key[-2],metric=key[-1],points=len(g),observations=int(g.n.sum()),mean=np.average(g.value,weights=g.n)))
 csv(pd.DataFrame(ss),out/'supplement_counts_and_means.csv')
 receipt=dict(main= native_proof,source=source_proof,common=common_proof,mutation_order=strat_proof,paired_intervals_checked=len(cirows),main_points=len(points))
 js(out/'receipt.json',receipt);return receipt
