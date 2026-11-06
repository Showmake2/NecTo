"""Lightweight replay of current manuscript addenda from saved numerical records.

No model is loaded. Missing graph edges and unquantified experimental endpoints
remain missing. The 150k NLL path aggregates saved per-structure evaluations.
"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def close(a,b,tol=1e-11):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=tol,equal_nan=True)


def result1(data,out):
    frame=read(data/'model_training/figure_1a_heatmap.csv')
    assert frame.shape==(8,21) and list(frame.columns[1:])==list('ACDEFGHIKLMNPQRSTVWY')
    assert frame['D'].eq(0).all() and np.isfinite(frame.iloc[:,1:].to_numpy(float)).all()
    frame.to_csv(out/'figure_1a_heatmap.csv',index=False)
    return {'heatmap_rows':8,'candidate_amino_acids':20,'WT_D_column_zero':True,'scope':'Saved coupling table checked; no new structure encoding.'}


def result2(data,out):
    from exposure_checks import run as exposure
    return exposure(data.parent/'result_02',out)

def result3(data,out):
    base=data/'ppi_readouts'; obs=read(base/'additive_observations.csv');obs=obs[obs.cohort.eq('figure4_fixed')].copy()
    case=json.loads((base/'figure_3a_D102W.json').read_text()); c=case['components'];close(c['I']+c['F']+c['G'],c['score'])
    dump(out/'figure_3a_D102W.json',case)
    assert len(obs)==5092 and obs.background.nunique()==256
    prob=read(base/'potts_logratio_observations.csv'); native=read(base/'rebuilt_cab_observations.csv')
    keys=['observation_id','prediction_id','background','reference_context_id']
    assert not obs.duplicated(keys).any() and not prob.duplicated(keys).any() and not native.duplicated(keys).any()
    merged=obs.merge(prob[keys+['Potts log-ratio','C','A','B','D']],on=keys,validate='one_to_one').merge(native[keys+['Native_C_minus_A_minus_B','native_C','native_A','native_B']],on=keys,validate='one_to_one')
    assert len(merged)==5092
    close(merged['Full+FoldX'],merged.Full+merged.FoldX)
    close(merged['I+F+FoldX'],merged['I+F']+merged.FoldX)
    close(merged['Potts log-ratio'],merged.C)
    close(merged['Native_C_minus_A_minus_B'],merged.native_C-merged.native_A-merged.native_B)
    # Recover I and F+G from existing saved NecTo per-prediction component rows.
    root=data.parents[0]
    pred=read(root/'result_03/necto_predictions.csv')
    pred=pred[['id','cycle_I','cycle_F','cycle_G']].rename(columns={'id':'prediction_id'})
    merged=merged.merge(pred,on='prediction_id',validate='many_to_one')
    merged['Interface']=merged.cycle_I;merged['F+G']=merged.cycle_F+merged.cycle_G
    close(merged.Full,merged.cycle_I+merged.cycle_F+merged.cycle_G,2e-10)
    close(merged['I+F'],merged.cycle_I+merged.cycle_F,2e-10)
    methods=['Interface','Potts log-ratio','Native_C_minus_A_minus_B','I+F','Full','FoldX','Full+FoldX','F+G']
    expected=[.3171837358659973,.3168011990491781,.385, .40054297347036244,.41744026922434385,.3863883777226497,.45932166075417535,.36614944951339556]
    rows=[]
    for group,g in merged.groupby('background',sort=True):
        for method in methods:
            x=g[method];y=g.experimental_binding_score
            assert np.isfinite(x).all() and np.isfinite(y).all() and len(g)>2 and x.nunique()>1 and y.nunique()>1
            rows.append(dict(background=group,method=method,n=len(g),SPCC=float(x.rank(method='average').corr(y.rank(method='average')))))
    points=pd.DataFrame(rows);summary=[]
    for method,e in zip(methods,expected):
        g=points[points.method.eq(method)];value=float(np.average(g.SPCC,weights=g.n))
        if method=='Native_C_minus_A_minus_B':assert round(value,3)==e
        else:close(value,e)
        summary.append(dict(method=method,backgrounds=len(g),observations=int(g.n.sum()),weighted_SPCC=value))
    points.to_csv(out/'readout_per_background.csv',index=False);pd.DataFrame(summary).to_csv(out/'readout_summary.csv',index=False);merged.to_csv(out/'fusion_observations.csv',index=False)
    pairs=read(base/'NecTo_FoldX_unique_prediction_pairs.csv')
    assert len(pairs)==4697 and pairs.prediction_id.nunique()==4697
    rho=float(pairs.NecTo.rank(method='average').corr(pairs.FoldX.rank(method='average')));close(rho,.6040026923131029)
    pairs.to_csv(out/'correlation_unique_variants.csv',index=False)
    pd.DataFrame([dict(n=len(pairs),contexts=pairs.reference_context_id.nunique(),SPCC=rho)]).to_csv(out/'correlation_summary.csv',index=False)
    return {'shared_observations':5092,'backgrounds':256,'readouts':8,'unique_prediction_correlation_n':4697,'correlation_SPCC':rho,'scope':'Raw binding-oriented scores added with coefficient one; no rank transformation or refit. Joint Potts log-ratio is the intact-table endpoint C, not sitewise pseudolikelihood.'}


def result4(data,out):
    base=data/'p53_mdm2';matrix=read(base/'interface_matrix.csv');sites=read(base/'p53_endpoints12.csv');states=read(base/'all40_state_profiles.csv');top=read(base/'top20_figure.csv');fields=read(base/'anchor_field_scores.csv')
    assert len(matrix)==1020 and matrix.p53_variant.nunique()==12 and matrix.mdm2_partner.nunique()==85
    active=matrix.status.eq('active');assert active.sum()==338 and matrix.loc[~active,'delta_J'].isna().all()
    selected=matrix[active].copy();selected['abs_delta_J']=selected.delta_J.abs();top_calculated=selected.nlargest(20,'abs_delta_J')
    assert set(zip(top_calculated.p53_variant,top_calculated.mdm2_partner))==set(zip('B:'+top.p53_mutation,'A:'+top.MDM2_label))
    assert len(top)==20 and top.MDM2_label.nunique()==14
    for t in top.itertuples():
        x=matrix[(matrix.p53_variant=='B:'+t.p53_mutation)&(matrix.mdm2_partner=='A:'+t.MDM2_label)]
        assert len(x)==1;close(t.delta_j,x.iloc[0].delta_J)
    nearest=selected.nsmallest(20,'WT_min_heavy_distance_A');overlap=len(set(zip(top_calculated.p53_variant,top_calculated.mdm2_partner))&set(zip(nearest.p53_variant,nearest.mdm2_partner)));assert overlap==9
    assert len(sites)==12 and len(states)==40
    close(sites.model_D,sites.model_I+sites.model_F+sites.model_G)
    close(states.D,states.I+states.F+states.G)
    assert set(sites.loc[sites.measurement_status.eq('ND'),'label'])=={'F19','W23'}
    ranked=sites.sort_values('model_D').head(4);assert set(ranked.label)=={'F19','W23','L26','L22'}
    close(fields.local_field_component,fields.complex_field_change-fields.mdm2_masked_field_change)
    close(fields.total,fields.interface_component+fields.local_field_component+fields.within_chain_component)
    examples={}
    for mutation,partner in [('W23A','G58'),('F19A','G58'),('W23A','L54')]:
        row=matrix[(matrix.p53_variant=='B:'+mutation)&(matrix.mdm2_partner=='A:'+partner)].iloc[0]
        examples[mutation+'_'+partner]={'delta_J':float(row.delta_J),'WT_min_heavy_distance_A':float(row.WT_min_heavy_distance_A)}
    f19=states[states.mutation.eq('F19L')].iloc[0];w23=states[states.mutation.eq('W23L')].iloc[0]
    assert f19.I>0 and f19.I+f19.F<0 and w23[['I','F','G']].lt(0).all()
    for src,name in [(matrix,'p53_interface_matrix.csv'),(top,'p53_top20.csv'),(sites,'p53_sites.csv'),(states,'anchor_states.csv'),(fields,'anchor_field_components.csv')]:src.to_csv(out/name,index=False)
    audit={'interface_rows':1020,'active_edges':338,'absent_graph_edges_retained':682,'top20_MDM2_partners':14,'top20_distance_overlap':overlap,'Ala_sites':12,'anchor_states':40,'unquantified_Ala_endpoints':['F19A','W23A'],'key_contacts':examples,'F19L':{'I':float(f19.I),'F':float(f19.F),'G':float(f19.G),'D':float(f19.D)},'W23L':{'I':float(w23.I),'F':float(w23.F),'G':float(w23.G),'D':float(w23.D)},'scope':'Saved model contributions and published experimental endpoint transcription; no new inference, and experimental endpoints are not pair-level ground truth.'}
    dump(out/'p53_audit.json',audit);return audit


def result5(data,out):
    base=data/'nll_150k';reference=read(base/'reference_nll_150k.csv')
    monitor=[json.loads(x) for x in (base/'monitor.jsonl').read_text().splitlines() if x];meta={x['input_id']:x for x in monitor}
    masks=[json.loads(x) for x in (base/'fixed_masks.jsonl').read_text().splitlines() if x];fixed={x['input_id']:x for x in masks}
    assert len(meta)==len(fixed)==763 and set(meta)==set(fixed)
    names={'Single':'single_only_seed42','Pair':'pair_only_seed42','Random':'random_only_seed42','Full':'full_only_seed42','Mixed':'A1_seed42'}
    rows=[]
    for name,model in names.items():
        records=[json.loads(x) for x in (base/(name+'_per_structure.jsonl')).read_text().splitlines() if x];assert len(records)==3052
        seen=set();clusters={}
        for row in records:
            ident=row['input_id'];kind=row['kind'];key=(ident,kind);assert key not in seen;seen.add(key)
            assert row['content_sha']==meta[ident]['content_sha']==fixed[ident]['content_sha']
            assert row['targets']==len(fixed[ident]['targets'][kind])
            source=meta[ident]['source'];group=meta[ident]['clusters70'];assert group
            for cluster in group:
                values=clusters.setdefault((source,kind,cluster),[0.,0.]);weight=1/len(group);values[0]+=row['nll']*weight;values[1]+=weight
        assert set(seen)=={(i,k) for i in meta for k in ['single','pair','block','all']}
        for mask in ['single','pair','block','all']:
            source_means=[]
            for source in ['afdb','plinder','teddymer']:
                values=[a/b for (s,k,c),(a,b) in clusters.items() if s==source and k==mask];source_means.append(float(np.mean(values)))
            rows.append(dict(model=model,step=150000,evaluation_mask=mask,NLL=float(np.mean(source_means))))
    frame=pd.DataFrame(rows);mixed=frame[frame.model.eq('A1_seed42')].set_index('evaluation_mask').NLL
    frame['delta_NLL']=[r.NLL-mixed[r.evaluation_mask] for r in frame.itertuples()]
    joined=frame.merge(reference,on=['model','step','evaluation_mask'],suffixes=('','_reference'),validate='one_to_one');assert len(joined)==20
    close(joined.NLL,joined.NLL_reference);close(joined.delta_NLL,joined.delta_NLL_reference)
    frame['checkpoint_sha256']=joined.checkpoint_sha256.to_numpy();frame.to_csv(out/'nll_150k.csv',index=False)
    audit={'step':150000,'models':5,'masks':4,'evaluated_structures':763,'primary_plotted_structures':762,'per_structure_records':15260,'aggregation':'Within source: fractional multi-cluster membership; equal 70%-identity clusters. Three sources equally weighted.','maximum_absolute_reference_error':float(np.max(np.abs(joined.NLL-joined.NLL_reference))),'scope':'Saved per-structure NLL evaluations reaggregated; no model forward passes.'}
    nd=data/'ablation_ndcg';ref=read(nd/'reference_dual_ndcg.csv');st=read(nd/'stability_per_background.csv.gz');ppi=read(nd/'ppi_ndcg_stage.csv');assert len(ref)==len(ppi)==6 and len(st)==5635
    records=[]
    for row in ref.itertuples(index=False):
        g=st[st.cell.eq(row.version_or_cell)];baseg=st[st.cell.eq('full')];assert len(g)==len(baseg)==805 and int(g.n.sum())==368275
        pp=ppi[ppi.version_or_cell.eq(row.version_or_cell)].iloc[0]
        for end in ['high','low']:
            metric='NDCG_'+end+'_10';v=float(np.average(g[metric],weights=g.n));r=float(np.average(baseg[metric],weights=baseg.n))
            close(v-r,getattr(row,'delta_stability_'+end+'_10'));close(float(pp['ndcg_'+end+'_10'])-float(pp['reference_'+end+'_10']),getattr(row,'delta_ppi_'+end+'_10'))
        records.append(row._asdict())
    pd.DataFrame(records).to_csv(out/'ablation_dual_ndcg.csv',index=False)
    audit['ablation_dual_ndcg_conditions']=6;audit['stability_NDCG_background_records']=5635
    audit['ablation_ndcg_scope']='Stability means reaggregated from seven saved complete-background metric sets. PPI stage aggregates and both-task delta arithmetic checked; raw predictor inference not repeated.'
    dump(out/'nll_150k_audit.json',audit)
    return audit


def run(result,data,out):
    """data is the data/results directory; out is one result's output directory."""
    result=int(result);out=Path(out)/'current_manuscript';out.mkdir(parents=True,exist_ok=True)
    if result not in [1,2,3,4,5]:return {}
    report={1:result1,2:result2,3:result3,4:result4,5:result5}[result](Path(data)/'current_20261106',out)
    dump(out/'receipt.json',{'status':'passed','result':result,**report});return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--result',required=True,type=int,choices=[1,2,3,4,5]);p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.result,a.data,a.output)
