"""Independent saved-data verification; no model inference."""
from pathlib import Path
from paper_common import *
import itertools

def verify(D,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 candidates=read(D/'candidate_scores.csv');terms=read(D/'candidate_contributions_long.csv');heat=read(D/'displayed_heatmap.csv').set_index('Unnamed: 0')
 assert len(candidates)==20 and len(terms)==740 and not terms.duplicated(['term','residue_id','candidate']).any()
 summed=terms.pivot_table(index='candidate',columns='term',values='value',aggfunc='sum').loc[candidates.candidate]
 np.testing.assert_allclose(summed[['I','F','G']],candidates[['I','F','G']],atol=1e-12,rtol=0)
 np.testing.assert_allclose(heat.sum(axis=0).loc[candidates.candidate],candidates.score,atol=1e-12,rtol=0)
 for term in ['F','G','I']:
  selected=[label[2:] for label in heat.index if label.startswith(term+' ') and 'Other' not in label]
  for name,row in heat[heat.index.str.startswith(term+' ')].iterrows():
   group=terms[terms.term.eq(term)];label=name[2:]
   subset=group[~group.label.isin(selected)] if 'Other' in label else group[group.label.eq(label)]
   assert np.allclose(subset.groupby('candidate').value.sum().loc[row.index],row.to_numpy(float),atol=1e-12,rtol=0)
 csv(terms,out/'panel_b_all_contribution_rows.csv');csv(heat.reset_index(),out/'panel_b_displayed_heatmap.csv')
 case=read(D/'case_same_assay_8.csv');ref=read(D/'case_statistics.csv').set_index('Unnamed: 0');case_stats=[]
 y=case.experiment.to_numpy();perms=np.array(list(itertools.permutations(range(8))));yp=y[perms];yr=pd.Series(y).rank().to_numpy();yrp=yr[perms]
 def corr_rows(v,s):return ((v-v.mean(axis=1,keepdims=True))@(s-s.mean()))/np.sqrt(((v-v.mean(axis=1,keepdims=True))**2).sum(axis=1)*((s-s.mean())**2).sum())
 ii,jj=np.triu_indices(8,1);yd=np.sign(yp[:,ii]-yp[:,jj])
 for method in ['without_I','score']:
  s=case[method].to_numpy();sr=pd.Series(s).rank().to_numpy();pc=corr_rows(yp,s);sp=corr_rows(yrp,sr);sd=np.sign(s[ii]-s[jj]);tau=(yd@sd)/np.sqrt((yd!=0).sum(axis=1)*(sd!=0).sum())
  actual=np.array([pc[0],sp[0],tau[0]]);pvals=[np.mean(np.abs(x)>=abs(v)-1e-12) for x,v in zip([pc,sp,tau],actual)]
  values=dict(method=method,n=8,Pearson_r=actual[0],Spearman_rho=actual[1],Kendall_tau_b=actual[2],OLS_R2=actual[0]**2,p_Pearson=pvals[0],p_Spearman=pvals[1],p_Kendall=pvals[2])
  for k in values:
   if k not in ['method','n']:assert abs(values[k]-ref.loc[method,k])<1e-11,(method,k)
  case_stats.append(values)
 csv(case,out/'panel_c_d_eight_observations.csv');csv(pd.DataFrame(case_stats),out/'panel_c_d_statistics_recomputed.csv')
 
 # Fusion: reconstruct within-background unique-candidate ranks, then restore measurements.
 common=read(D/'supplement_common_observations.csv');u=common[['background','prediction_id','NecTo','FoldX']].drop_duplicates(['background','prediction_id']).copy()
 for m in ['NecTo','FoldX']:u[m+'_rank']=u.groupby('background')[m].rank(method='average',pct=True)
 u['Fusion']=.5*(u.NecTo_rank+u.FoldX_rank)
 check=common.merge(u[['background','prediction_id','Fusion','NecTo_rank','FoldX_rank']],on=['background','prediction_id'],suffixes=('','_recomputed'),validate='many_to_one')
 for c in ['Fusion','NecTo_rank','FoldX_rank']:assert np.nanmax(abs(check[c]-check[c+'_recomputed']))<1e-12
 fr=[]
 for bg,g in common.groupby('background'):
  for method in ['NecTo','FoldX','Fusion']:fr.append(dict(background=bg,context=g.reference_context_id.iloc[0],source=g.source_dataset.iloc[0],method=method,**metrics(g.experimental_binding_score,g[method])))
 fr=pd.DataFrame(fr);fusionproof=parity(fr,read(D/'supplement_per_background_metrics.csv'),['method','background'],['n','SPCC','NDCG_high_10','NDCG_low_10'])
 fs=[];fp=[];rng=np.random.default_rng(20261029)
 for metric in ['SPCC','NDCG_high_10','NDCG_low_10']:
  wide=fr.pivot(index='background',columns='method',values=metric).dropna();meta=fr[fr.method.eq('NecTo')].set_index('background').loc[wide.index]
  clusters=meta.context.unique();ix=pd.Categorical(meta.context,categories=clusters).codes;w=meta.n.to_numpy();mult=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=10000);den=mult@np.bincount(ix,weights=w,minlength=len(clusters))
  for method in ['NecTo','FoldX','Fusion']:
   v=wide[method].to_numpy();bs=mult@np.bincount(ix,weights=w*v,minlength=len(clusters))/den;lo,hi=np.quantile(bs,[.025,.975])
   fs.append(dict(method=method,metric=metric,points=len(wide),observations=int(w.sum()),weighted_mean=np.average(v,weights=w),CI025=lo,CI975=hi))
   p=meta.reset_index()[['background','context','n']].copy();p['method']=method;p['metric']=metric;p['value']=v;fp.append(p)
 csv(pd.concat(fp,ignore_index=True),out/'supplement_11_matched_points.csv');csv(pd.DataFrame(fs),out/'supplement_11_fusion_summary.csv')
 corr=read(D/'supplement_correlation_unique_context_predictions.csv');unique=common.drop_duplicates(['reference_context_id','prediction_id'])
 assert len(unique)==len(corr)==4697 and set(zip(unique.reference_context_id,unique.prediction_id))==set(zip(corr.reference_context_id,corr.prediction_id))
 pearson=np.corrcoef(corr.NecTo,corr.FoldX)[0,1];spearman=np.corrcoef(corr.NecTo.rank(),corr.FoldX.rank())[0,1]
 fx=read(D/'foldx_energy_closure_audit.csv');fxfull=read(D/'foldx_full_residue_binding_response.csv');reps=read(D/'foldx_key_residue_replicates.csv')
 assert len(fx)==5 and len(fxfull)==1015 and len(reps)==35
 fullsum=fxfull.total.sum();physical=fx.binding_score.mean();assert abs(fullsum-physical)<3e-6
 receipt=dict(case_statistics=case_stats,candidate_rows=len(candidates),contribution_rows=len(terms),matrix_shape=list(heat.shape),fusion_background_parity=fusionproof,fusion_summary=fs,unique_correlation_points=len(corr),Pearson=pearson,SPCC=spearman,FoldX_allocation_sum=fullsum,FoldX_total_mean=physical)
 js(out/'receipt.json',receipt);return receipt
