"""Current ED1–4 numerical analyses, from observation/background-level inputs."""
import importlib.util,json,itertools
import numpy as np
import pandas as pd
from .common import read,save,write_json,spcc

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api);return api

def compare(fresh,known,keys,columns):
    tab=fresh.merge(known,on=keys,suffixes=('_new','_known'),validate='one_to_one')
    assert len(tab)==len(fresh)==len(known)
    error=0.
    for c in columns:
        a=tab[c+'_new'].to_numpy(float);b=tab[c+'_known'].to_numpy(float)
        assert np.allclose(a,b,atol=2e-12,rtol=0,equal_nan=True),c
        finite=np.isfinite(a)&np.isfinite(b)
        if finite.any():error=max(error,float(np.abs(a[finite]-b[finite]).max()))
    return error

def folding(data,raw,chosen,backgrounds,methods,out):
    s=data.parent/'supplementary';api=load(s/'original_folding_supplement.py','NecToFoldSuppMath')
    info=backgrounds[['reference_sequence_sha256','family','block','context']].rename(columns={'reference_sequence_sha256':'protein'})
    stats=api.background_stats(chosen).join(info,validate='one_to_one')
    strata=api.paired_rows('all',stats)+api.paired_rows('without_MegaScale',stats[stats.family.ne('MegaScale')])
    for family,g in stats.groupby('family',sort=True):strata+=api.paired_rows(family,g)
    strata=pd.DataFrame(strata)
    err=compare(strata,read(s/'fold_expected_strata.csv'),['stratum','weighting'],['necto_spcc','pottsmpnn_spcc','delta','ci_low','ci_high'])
    save(strata,out,'ED1_folding_source_weighting.csv')
    membership=read(s/'raw_source_membership.csv.gz').set_index('unit_id')
    mapping=read(s/'unit_genotype_mapping.csv.gz').set_index('unit_id')
    registered=raw.assign(family=raw.group.map(backgrounds.family),endpoint=raw.group.map(backgrounds.endpoint),dataset=raw.unit_id.map(membership.dataset),genotype_id=raw.unit_id.map(mapping.genotype_id))
    common=chosen.assign(family=chosen.group.map(backgrounds.family),dataset=chosen.unit_id.map(membership.dataset),genotype_id=chosen.unit_id.map(mapping.genotype_id))
    def counts(frame,suffix):return frame.groupby(['family','dataset']).agg(n=('unit_id','size'),backgrounds=('group','nunique')).add_suffix('_'+suffix)
    count_table=counts(registered[registered.endpoint.eq('ddG')],'registered_ddg').join(counts(common,'common')).fillna(0).astype(int).reset_index()
    save(count_table,out,'ED1_folding_source_composition.csv')
    mega=set(registered.loc[registered.family.eq('MegaScale'),'genotype_id'])
    residual=api.select_common(common[common.family.ne('MegaScale')&~common.genotype_id.isin(mega)],methods)
    strict=api.background_stats(residual).join(info)
    cross=pd.DataFrame(api.paired_rows('without_any_MegaScale_genotype',strict))
    err=max(err,compare(cross,read(s/'fold_expected_cross_source.csv'),['stratum','weighting'],['necto_spcc','pottsmpnn_spcc','delta','ci_low','ci_high']))
    save(cross,out,'ED1_folding_cross_source_sensitivity.csv')
    archived=read(s/'fold_readouts.csv').pivot(index='group',columns='method',values='SPCC')
    readouts=stats[['n','block','protein']].join(archived)
    names=['Full','Full_surface','Full_interaction'];value,ci=api.summarize(readouts,names,'variant_weighted')
    result=pd.DataFrame([dict(readout=m,spcc=value[i],ci_low=ci[0,i],ci_high=ci[1,i],**api.size(stats)) for i,m in enumerate(names)])
    err=max(err,compare(result,read(s/'fold_expected_readouts.csv'),['readout'],['spcc','ci_low','ci_high']))
    save(result,out,'ED1_folding_readout_components.csv')
    pairs=[]
    for a,b in itertools.combinations(names,2):
        val,interval=api.summarize(readouts.assign(diff=readouts[b]-readouts[a]),['diff'],'variant_weighted')
        pairs.append(dict(readout=b,reference=a,delta=val[0],ci_low=interval[0,0],ci_high=interval[1,0]))
    pairs=pd.DataFrame(pairs);err=max(err,compare(pairs,read(s/'fold_expected_readout_pairs.csv'),['readout','reference'],['delta','ci_low','ci_high']))
    save(pairs,out,'ED1_folding_readout_paired.csv')
    exposure=read(data/'exposure_protein_exposure_homology.csv').set_index('context').query90
    identities=stats.context.map(exposure)
    stats['bin']=np.select([identities.isna(),identities.lt(.7),identities.lt(1-1e-8)],['No hit','30–<70%','70–<100%'],default='100%')
    contract=json.loads((s/'fold_bootstrap_contract.json').read_text(encoding='utf-8'))
    seed=contract['provenance']['stab']['seed_reinitialized_each_stratum'];rows=[]
    for label in ['No hit','30–<70%','70–<100%','100%']:
        g=stats[stats.bin.eq(label)];block=g.assign(numerator=g.NecTo*g.n).groupby('block',sort=True)[['numerator','n']].sum().to_numpy()
        rng=np.random.default_rng(seed);draw=block[rng.integers(len(block),size=(5000,len(block)))].sum(axis=1)
        q=np.quantile(draw[:,0]/draw[:,1],[.025,.25,.5,.75,.975])
        rows.append(dict(bin=label,value=float(np.average(g.NecTo,weights=g.n)),lo=q[0],q1=q[1],median=q[2],q3=q[3],hi=q[4],observations=int(g.n.sum()),backgrounds=len(g),proteins=g.protein.nunique(),blocks=len(block)))
    hom=pd.DataFrame(rows);err=max(err,compare(hom,read(s/'fold_homology_expected.csv'),['bin'],['value','lo','q1','median','q3','hi','observations']))
    save(hom,out,'ED3_folding_homology_bins.csv')
    energy=registered[registered.endpoint.isin(['ddG','absolute_dG'])]
    contexts=backgrounds.loc[backgrounds.index.isin(energy.group)].groupby('reference_sequence_sha256').context.first()
    values=contexts.map(exposure)
    bins=np.select([values.isna(),values.lt(.7),values.lt(1-1e-8)],['No hit','30–<70%','70–<100%'],default='100%')
    census=pd.Series(bins).value_counts().reindex(['No hit','30–<70%','70–<100%','100%'])
    assert len(values)==556 and census.tolist()==[56,55,117,328]
    save(pd.DataFrame(dict(bin=census.index,reference_sequences=census.values,percent=100*census.values/len(values))),out,'ED3e_folding_full_benchmark_identity_composition.csv')
    return dict(numerical_panels=['ED1','ED3b/e folding'],source_weighting_rows=len(strata),homology_bins=4,maximum_reference_error=err)

def binding(data,selected,out):
    s=data.parent/'supplementary';api=load(s/'original_binding_analysis.py','NecToBindingIdentityMath')
    exposure=read(s/'binding_homology.csv').set_index('context').least_matched_query90
    blocks=read(s/'binding_blocks.csv').set_index('context').related_block
    filtered=read(s/'binding_filtered_I_scores.csv').set_index('id').I_atom
    frame=selected.assign(filtered=selected.prediction_id.map(filtered))
    assert np.isfinite(frame.filtered).all()
    rows=[]
    for bg,g in frame.groupby('background',sort=True):
        assert g.reference_context_id.nunique()==1
        context=g.reference_context_id.iloc[0]
        rows.append(dict(background=bg,context=context,block=blocks.loc[context],bin=api.identity_bin(exposure.loc[context]),n=len(g),rho=spcc(g.experimental_binding_score,g.NecTo),filtered=spcc(g.experimental_binding_score,g.filtered)))
    table=pd.DataFrame(rows)
    hom=api.panel_b(table)
    err=compare(hom,read(s/'binding_homology_expected.csv'),['bin'],['weighted_mean','CI025','CI975','observations','related_blocks'])
    save(hom,out,'ED3_binding_homology_bins.csv')
    census=exposure.map(api.identity_bin).value_counts().reindex(['No qualifying hit','30–<70%','70–<100%','100%'])
    assert len(exposure)==264 and census.tolist()==[34,24,52,154]
    save(pd.DataFrame(dict(bin=census.index,structural_contexts=census.values,percent=100*census.values/len(exposure))),out,'ED3e_binding_full_benchmark_identity_composition.csv')
    delta=table.filtered-table.rho;low,high=api.bootstrap(table,delta)
    result=dict(original=float(np.average(table.rho,weights=table.n)),filtered=float(np.average(table.filtered,weights=table.n)),delta=float(np.average(delta,weights=table.n)),ci_low=low,ci_high=high,backgrounds=len(table),observations=int(table.n.sum()),related_blocks=table.block.nunique(),replicates=10000,seed=20261104)
    expected=json.loads((s/'binding_filtered_expected.json').read_text(encoding='utf-8'))
    err=max(err,max(abs(result[k]-expected[k]) for k in ['original','filtered','delta','ci_low','ci_high']))
    assert err<2e-12
    write_json(out/'ED2_binding_filtered_paired.json',result)
    save(table,out,'ED2_ED3_binding_backgrounds.csv')
    return dict(numerical_panels=['ED2 binding endpoint','ED3 binding identity bins'],maximum_reference_error=err)

def ablations(data,out):
    s=data/'supplementary'
    folding=pd.concat([read(s/'ablation_folding_full_backgrounds.csv.gz'),read(s/'ablation_folding_mutant_backgrounds.csv.gz')],ignore_index=True)
    binding=read(s/'ablation_binding_backgrounds.csv.gz').rename(columns={'background':'group','rho':'spcc','related_block':'block'})
    expected=read(data/'learning_curves.csv').set_index('step');rows=[]
    for task,frame,n,bg in [('folding',folding,366334,664),('binding',binding,5089,255)]:
        for (model,step),g in frame.groupby(['model','step'],sort=True):
            assert len(g)==bg and g.n.sum()==n and g.group.is_unique
            point=float(np.average(g.spcc,weights=g.n))
            assert abs(point-expected.loc[step,task+'_'+model])<2e-12
            rows.append(dict(task=task,model=model,step=int(step),weighted_spcc=point,observations=n,backgrounds=bg))
    assert len(rows)==90
    save(pd.DataFrame(rows),out,'ED8_three_model_curves_from_backgrounds.csv')
    reference=read(data/'self_ablation_paired.csv');pairs=[]
    for record in reference.itertuples():
        source=folding if record.task=='folding' else binding
        frame=source[source.step.eq(record.step)]
        a=frame[frame.model.eq(record.model_a)].set_index('group');b=frame[frame.model.eq(record.model_b)].set_index('group').reindex(a.index)
        assert a[['n','block']].equals(b[['n','block']])
        v=pd.DataFrame(dict(block=a.block,n=a.n,num=a.n*(a.spcc-b.spcc))).groupby('block',sort=True)[['n','num']].sum().to_numpy()
        rng=np.random.default_rng(record.seed);draws=[]
        for start in range(0,record.resamples,250):
            z=v[rng.integers(len(v),size=(min(250,record.resamples-start),len(v)))].sum(axis=1);draws.extend(z[:,1]/z[:,0])
        lo,hi=np.quantile(draws,[.025,.975]);point=float(v[:,1].sum()/v[:,0].sum())
        assert np.allclose([point,lo,hi],[record.delta,record.ci_low,record.ci_high],atol=2e-12,rtol=0)
        pairs.append(dict(task=record.task,model_a=record.model_a,model_b=record.model_b,delta=point,ci_low=lo,ci_high=hi))
    save(pd.DataFrame(pairs),out,'ED8_three_model_endpoint_paired.csv')
    return dict(curve_points=90,paired_endpoint_contrasts=len(pairs),source='per-background correlations, not saved final curve means')
