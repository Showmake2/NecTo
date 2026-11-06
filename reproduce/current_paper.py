"""Recalculate the current Figure 3d/e, Figure 4e and Supplements 16/17.

The input is saved predictions plus explicit upstream exposure/homology/mapping
metadata. No retraining, predictor installation or new inference is involved.
"""
from pathlib import Path
import argparse
from paper_common import *
R=Path(__file__).resolve().parents[1]

def run(out):
 N=R/'data/results/result_03/generalization';A=N;S=R/'data/results/result_04'
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 
 labels=read(R/'data/results/result_03/labels.csv');pred=read(R/'data/results/result_03/necto_predictions.csv')
 d=labels[labels.censoring.eq('none')].merge(pred[['id','score','cycle_I','cycle_F','cycle_G']],left_on='prediction_id',right_on='id',validate='many_to_one')
 d['FG']=d.cycle_F+d.cycle_G
 assert np.nanmax(abs(d.score-d.cycle_I-d.FG))<1e-12
 component_rows=[]
 for bg,g in d.groupby('background'):
  for method,col in [('I only','cycle_I'),('F + G','FG'),('I + F + G','score')]:
   component_rows.append(dict(background=bg,method=method,source_dataset=g.source_dataset.iloc[0],**metrics(g.experimental_binding_score,g[col])))
 component_all=pd.DataFrame(component_rows)
 parity(component_all,read(S/'component_backgrounds.csv'),['background','method'],['n','SPCC','NDCG_high_10','NDCG_low_10'])
 csv(component_all,out/'component_backgrounds_with_NA.csv')
 component_points=component_all[component_all.SPCC.notna()].copy();csv(component_points,out/'figure4e_points.csv')
 component_summary=[dict(method=method,points=len(g),observations=int(g.n.sum()),weighted_SPCC=np.average(g.SPCC,weights=g.n)) for method,g in component_points.groupby('method')]
 parity(pd.DataFrame(component_summary),read(S/'component_summary.csv'),['method'],['points','observations','weighted_SPCC'])
 csv(pd.DataFrame(component_summary),out/'component_summary.csv')
 
 labels=read(R/'data/results/result_03/labels.csv');pred=read(R/'data/results/result_03/necto_predictions.csv');d=labels[labels.censoring.eq('none')].merge(pred[['id','score']],left_on='prediction_id',right_on='id',validate='many_to_one')
 base=read(A/'per_background_with_strata.csv');base=base[base.method.eq('NecTo')&base.SPCC.notna()&(base.n>2)]
 ref=read(R/'data/results/result_03/reference_per_background_metrics.csv');ref=ref[ref.method.eq('NecTo')&ref.metric.eq('SPCC')].rename(columns={'group':'background','value':'SPCC'})
 proof=parity(base,ref,['background'],['n','SPCC'])
 def aggregate(t,keys):
  t=t.copy();t['num']=t.n*t.SPCC
  return t.groupby(keys).agg(n=('n','sum'),num=('num','sum'),backgrounds=('SPCC','size')).reset_index().assign(SPCC=lambda x:x.num/x.n)
 cp=read(A/'complex_points.csv');sc=read(A/'source_complex_points.csv')
 parity(aggregate(base,['context']),cp,['context'],['n','num','backgrounds','SPCC'])
 parity(aggregate(base,['source','context']),sc,['source','context'],['n','num','backgrounds','SPCC'])
 mapping=read(N/'mutation_chain_mapping.csv');m=labels.merge(pred[['id','score']],left_on='prediction_id',right_on='id',validate='many_to_one').merge(mapping,left_on=['prediction_id','reference_context_id'],right_on=['prediction_id','context'],validate='many_to_one')
 rows=[]
 for (bg,chains),g in m.groupby(['background','mutated_chains']):
  g=g[g.censoring.eq('none')];met=metrics(g.experimental_binding_score,g.score);rows.append(dict(background=bg,mutated_chains=chains,n=met['n'],SPCC=met['SPCC']))
 mb=read(A/'mutated_chain_backgrounds.csv');mb['mutated_chains']=mb.mutated_chains.astype(str)
 computed=pd.DataFrame(rows);proof2=parity(computed,mb,['background','mutated_chains'],['n','SPCC'])
 mc=read(A/'mutated_chain_points.csv');eligible=mb[mb.SPCC.notna()];parity(aggregate(eligible,['source','unit']),mc,['source','unit'],['n','num','backgrounds','SPCC'])
 single=eligible[eligible.mutated_chain_count.eq(1)];mp=aggregate(single,['unit']);metadata=single.groupby('unit').agg(sampled=('sampled','first'),homology_bin=('homology_bin','first'),block=('block','first')).reset_index();mp=mp.merge(metadata,validate='one_to_one',on='unit')
 assert len(mp)==223 and mp.n.sum()==4204 and len(single)==310
 marks=read(N/'reference_plot_points.csv');pointchecks=[]
 def compare_marks(figure,panel,t,value='SPCC'):
  plotted=marks[marks.figure.eq(figure)&marks.panel.eq(panel)]
  # A source membership can intentionally duplicate a complex/chain identifier.
  aa=sorted(zip(np.round(plotted.value,12),plotted.n.astype(int)));bb=sorted(zip(np.round(t[value],12),t.n.astype(int)))
  assert aa==bb,(figure,panel,len(aa),len(bb))
  pointchecks.append(dict(figure=figure,panel=panel,plotted_rows=len(plotted),input_rows=len(t),observations=int(t.n.sum()),match=True))
 compare_marks('Figure3_generalization_panels','d',sc);compare_marks('Figure3_generalization_panels','e',mp)
 compare_marks('Supplement_generalization','a',cp);compare_marks('Supplement_generalization','b',cp);compare_marks('Supplement_generalization','c',mc[mc.mutated_chain_count.eq(1)])
 bins=['no_hit_30','30_to_50','50_to_70','70_to_90','90_to_100','aligned_100'];binrows=[]
 for name,t in [('Fig3e',mp),('Supplement16a',cp)]:
  for b in bins:
   g=t[t.homology_bin.eq(b)];binrows.append(dict(panel=name,bin=b,points=len(g),observations=int(g.n.sum()),weighted_SPCC=np.average(g.SPCC,weights=g.n) if len(g) else np.nan))
 csv(pd.DataFrame(binrows),out/'homology_counts.csv');csv(sc,out/'figure3d_points.csv');csv(mp,out/'figure3e_points.csv')
 summary=[]
 for label,g in [('full_chain_set_not_sampled',cp[~cp.sampled]),('no_exact_chain_sampled',cp[~cp.any_chain_sampled]),('mutation_chain_not_sampled',mp[~mp.sampled]),('mutation_chain_no_hit',mp[mp.homology_bin.eq('no_hit_30')])]:
  summary.append(dict(group=label,points=len(g),observations=int(g.n.sum()),weighted_SPCC=np.average(g.SPCC,weights=g.n),blocks=g.block.nunique()))
 # Independently reconstruct exposure differences and their shared block-bootstrap intervals.
 effects=read(A/'source_exposure_differences.csv');erows=[]
 for row in effects.itertuples():
  t=base.copy() if row.scope=='Pooled' else base[base.source.eq(row.scope)].copy();t['num']=t.n*t.SPCC
  lo=hi=np.nan;a=t[t[row.definition]];b=t[~t[row.definition]];diff=np.average(a.SPCC,weights=a.n)-np.average(b.SPCC,weights=b.n)
  if a.related_block.nunique()>=10 and b.related_block.nunique()>=10:
   arms=[]
   for flag in [False,True]:
    v=t[t[row.definition].eq(flag)].groupby('related_block')[['num','n']].sum();v.columns=[str(c)+'_'+str(flag) for c in v.columns];arms.append(v)
   arr=pd.concat(arms,axis=1).fillna(0).to_numpy();rng=np.random.default_rng(20261028);draw=[]
   for _ in range(20):
    v=arr[rng.integers(len(arr),size=(250,len(arr)))].sum(axis=1);v=v[(v[:,1]>0)&(v[:,3]>0)];draw.extend(v[:,2]/v[:,3]-v[:,0]/v[:,1])
   lo,hi=np.quantile(draw,[.025,.975])
  erows.append(dict(scope=row.scope,definition=row.definition,difference=diff,CI_low=lo,CI_high=hi))
 ep=parity(pd.DataFrame(erows),effects,['scope','definition'],['difference','CI_low','CI_high']);csv(pd.DataFrame(erows),out/'supplement16_exposure_CI_recomputed.csv')
 # Current component tables were independently recalculated in audit_result_04.py.
 current=component_points;wide=current.pivot(index='background',columns='method',values='SPCC').dropna().rename(columns={'I only':'I','F + G':'FG','I + F + G':'Full'}).reset_index()
 j=read(S/'paired_analysis/paired_backgrounds.csv');parity(wide,j,['background'],['I','FG','Full']);assert len(j)==256 and j.n.sum()==5092
 for col in ['FG','I']:assert abs(j['Full_minus_'+col]-(j.Full-j[col])).max()<1e-12
 t=pd.concat([j.rename(columns={'Full_minus_FG':'SPCC'}),j.rename(columns={'Full_minus_I':'SPCC'})],ignore_index=True);compare_marks('Supplement_paired_gain','a',t)
 summ=read(S/'paired_analysis/paired_summary.csv');sr=[]
 for (scope,weighting),group in summ.groupby(['scope','weighting']):
  t=j.copy() if scope=='All' else j[j.source.eq(scope)].copy();w=t.n.to_numpy(float) if weighting!='background' else np.ones(len(t))
  if weighting=='context':w=w/t.groupby('context').n.transform('sum').to_numpy()
  z=pd.DataFrame(t[['I','FG','Full']].to_numpy()*w[:,None],columns=['I','FG','Full']);z['den']=w;z['block']=t.context.to_numpy();arr=z.groupby('block',sort=True)[['I','FG','Full','den']].sum().to_numpy();rng=np.random.default_rng(20261031);draw=[]
  if len(arr)>=10:
   for _ in range(40):
    v=arr[rng.integers(len(arr),size=(250,len(arr)))].sum(axis=1);draw.append(v[:,:3]/v[:,3,None])
   dist=np.concatenate(draw);diffs=dist[:,[2,2]]-dist[:,[1,0]];quant=np.quantile(diffs,[.025,.975,.0125,.9875],axis=0)
  else:quant=np.full((4,2),np.nan)
  means=arr[:,:3].sum(axis=0)/arr[:,3].sum()
  for index,col in enumerate(['FG','I']):
   sr.append(dict(scope=scope,weighting=weighting,contrast='Full_minus_'+col,Full=means[2],comparator=means[1-index],difference=means[2]-means[1-index],CI_low=quant[0,index],CI_high=quant[1,index],familywise_CI_low=quant[2,index],familywise_CI_high=quant[3,index]))
 sp=parity(pd.DataFrame(sr),summ,['scope','weighting','contrast'],['Full','comparator','difference','CI_low','CI_high','familywise_CI_low','familywise_CI_high']);csv(pd.DataFrame(sr),out/'supplement17_CI_recomputed.csv')
 related=j.merge(read(A/'complex_homology.csv')[['context','related_block']],on='context',validate='many_to_one');z=pd.DataFrame(related[['I','FG','Full']].to_numpy()*related.n.to_numpy()[:,None],columns=['I','FG','Full']);z['den']=related.n.to_numpy();z['block']=related.related_block.to_numpy();arr=z.groupby('block',sort=True)[['I','FG','Full','den']].sum().to_numpy();assert len(arr)==65
 rng=np.random.default_rng(20261031);draw=[]
 for _ in range(40):
  v=arr[rng.integers(len(arr),size=(250,len(arr)))].sum(axis=1);v=v[:,:3]/v[:,3,None];draw.append(v[:,[2,2]]-v[:,[1,0]])
 lo,hi=np.quantile(np.concatenate(draw),[.025,.975],axis=0);refrel=read(S/'paired_analysis/related_block_summary.csv');relatedrows=[]
 for i,col in enumerate(['FG','I']):
  r=refrel[refrel.scope.eq('All')&refrel.weighting.eq('observation')&refrel.contrast.eq('Full_minus_'+col)].iloc[0]
  assert abs(lo[i]-r.CI_low)<1e-12 and abs(hi[i]-r.CI_high)<1e-12
  relatedrows.append(dict(contrast='Full_minus_'+col,blocks=65,CI_low=lo[i],CI_high=hi[i]))
 csv(pd.DataFrame(relatedrows),out/'supplement17_related_block_CI_recomputed.csv')
 csv(pd.DataFrame(pointchecks),out/'point_counts.csv');csv(pd.DataFrame(summary),out/'main_new_claims.csv');csv(computed,out/'mutation_chain_backgrounds_recomputed.csv')
 receipt={'existing_R3_background_parity':proof,'mutation_chain_background_parity':proof2,'complex_points':len(cp),'source_complex_memberships':len(sc),'single_mutation_chain_backgrounds':len(single),'single_mutation_chain_unique_units':len(mp),'single_mutation_chain_source_memberships':len(mc[mc.mutated_chain_count.eq(1)]),'single_mutation_chain_observations':int(single.n.sum()),'multi_chain_observations':int(eligible[eligible.mutated_chain_count.gt(1)].n.sum()),'observations_losing_eligibility_after_subdivision':int(5099-eligible.n.sum()),'point_checks':pointchecks,'new_main_claims':summary,'exposure_CI_parity':ep,'component_CI_parity':sp,'current_manuscript_aligned':True,'limitations':['Training exposure/sequence-search/mutation-chain mapping are supplied stage metadata; no new training-log scan, homology search or structural remapping was performed.','This addendum independently recalculates scores, memberships, plotted values and the saved context-bootstrap intervals.']}
 receipt['component_summary']=component_summary;js(out/'receipt.json',receipt);return receipt

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,default=R/'reproduce/output/current_paper')
 args=parser.parse_args();result=run(args.output)
 print('Current manuscript analyses verified: '+str(args.output))
