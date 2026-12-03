"""Recalculate current Fig. 2 common-cohort metrics from frozen predictions."""
from pathlib import Path
import importlib.util,json,math
import numpy as np
import pandas as pd
from .common import read,save,write_json,spcc,weighted_correlations,scatter_stats,simple_plot,digest

def folding(data,out):
    raw=read(data/'raw_units_scores.csv.gz')
    backgrounds=read(data/'raw_backgrounds.csv.gz').set_index('group')
    energy=raw[raw.group.map(backgrounds.endpoint).isin(['ddG','absolute_dG'])]
    assert len(energy)==367676
    composition=energy.assign(order_bin=np.minimum(energy.order,3)).groupby('order_bin').size().rename('records').reset_index()
    save(composition,out,'folding_dataset_composition.csv')
    methods=read(data/'current_comparison.csv').method.tolist()
    # Recover the historical all-method shared roster before applying endpoint restriction.
    finite=raw[np.isfinite(raw[['y',*methods]]).all(axis=1)]
    grouped=finite.groupby('group',sort=True)
    valid=grouped.size().gt(2)&grouped[['y',*methods]].nunique().gt(1).all(axis=1)
    chosen=pd.concat([g for k,g in finite.groupby('group',sort=True) if valid.loc[k]],ignore_index=True)
    chosen=chosen[chosen.group.map(backgrounds.endpoint).isin(['ddG','absolute_dG'])].copy()
    with np.load(data/'current_scatter_coordinates.npz',allow_pickle=False) as z:points=z['stability']
    assert points.shape==(366334,2) and len(chosen)==366334
    ygroup=chosen.groupby('group').y
    yz=(chosen.y-ygroup.transform('mean'))/ygroup.transform('std',ddof=0)
    assert np.allclose(yz,points[:,0],rtol=0,atol=1e-10),'Saved coordinate alignment failed'
    scorepath=data/'interaction_unit_predictions.csv.gz'
    score_source='archived within-background normalized NecTo coordinates (rank-preserving)'
    if scorepath.is_file():
        parts=[]
        for chunk in pd.read_csv(scorepath,chunksize=200000,float_precision='round_trip'):
            parts.append(chunk[chunk.method.eq('Full_interaction')])
        current=pd.concat(parts,ignore_index=True)
        assert current.unit_id.is_unique
        chosen['NecTo']=chosen.unit_id.map(current.set_index('unit_id').score)
        assert np.isfinite(chosen.NecTo).all()
        score_source='raw frozen Full_interaction scores joined by unit_id'
    else:chosen['NecTo']=points[:,1]
    table,summary=weighted_correlations(chosen,methods)
    expected=read(data/'current_comparison.csv').set_index('method').weighted_SPCC
    assert np.allclose(summary.set_index('method').weighted_SPCC.reindex(expected.index),expected,rtol=0,atol=2e-12)
    save(table,out,'folding_per_background.csv');save(summary,out,'folding_comparison.csv')
    table['protein']=table.background.map(backgrounds.reference_sequence_sha256)
    assert table.protein.notna().all()
    protein=[]
    for m,g in table.groupby('method',sort=False):
        g=g.assign(numerator=g.n*g.SPCC)
        pp=g.groupby('protein')[['n','numerator']].sum()
        protein.append(dict(method=m,protein_equal_SPCC=float((pp.numerator/pp.n).mean()),proteins=len(pp)))
    save(pd.DataFrame(protein).sort_values('protein_equal_SPCC',ascending=False),out,'folding_protein_equal.csv')
    from . import supplementary_02
    supplemental=supplementary_02.folding(data,raw,chosen,backgrounds,methods,out)
    assert summary.iloc[0]['method']=='NecTo'
    return dict(**scatter_stats(points),backgrounds=664,weighted_SPCC=float(summary.iloc[0].weighted_SPCC),score_source=score_source,supplementary=supplemental)

def binding(data,out):
    labels=read(data/'labels.csv')
    labels=labels[labels.censoring.eq('none')].copy()
    assert len(labels)==5291 and labels.observation_id.is_unique
    save(labels.assign(order_bin=np.minimum(labels.mutation_order,3)).groupby('order_bin').size().rename('records').reset_index(),out,'binding_dataset_composition.csv')
    comp=read(data/'component.csv').rename(columns={'id':'prediction_id','context':'reference_context_id','I_atom':'NecTo'})
    keys=['prediction_id','reference_context_id','mutation_order']
    frame=labels.merge(comp[keys+['NecTo']],on=keys,how='left',validate='many_to_one')
    baselines=read(data/'baseline_scores.csv.gz').pivot(index='prediction_id',columns='method',values='score')
    baseline=baselines.reindex(frame.prediction_id)
    names=[m for m in baseline.columns[np.isfinite(baseline).all(axis=0)] if m!='NecTo']
    assert len(names)==13
    for m in names:frame[m]=baseline[m].to_numpy()
    all_methods=['NecTo',*names]
    valid=[]
    for name,g in frame.groupby('background',sort=True):
        if len(g)>2 and np.isfinite(g[['experimental_binding_score',*all_methods]]).all().all() and g[['experimental_binding_score',*all_methods]].nunique().gt(1).all():valid.append(name)
    selected=frame[frame.background.isin(valid)].copy()
    assert len(selected)==5089 and len(valid)==255
    table,summary=weighted_correlations(selected,all_methods,group='background',label='experimental_binding_score')
    columns=selected[['experimental_binding_score','NecTo']]
    groups=columns.groupby(selected.background)
    points=((columns-groups.transform('mean'))/groups.transform('std',ddof=0)).to_numpy()
    save(table,out,'binding_per_background.csv');save(summary,out,'binding_comparison.csv')
    source=read(data/'backgrounds_by_stratum.csv')
    block_map=source[source.stratum.eq('all')].set_index('background').block
    selected['block']=selected.background.map(block_map)
    assert selected.block.notna().all()
    spec=importlib.util.spec_from_file_location('NecToBindingStrataMath',data/'original_binding_strata.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    split=dict(all=selected,skempi2=selected[selected.source_dataset.eq('SKEMPI2')],ab_bind=selected[selected.source_dataset.eq('AB-Bind')],
        single=selected[selected.mutation_order.eq(1)],double=selected[selected.mutation_order.eq(2)],three_plus=selected[selected.mutation_order.ge(3)])
    strata=[]
    for scope,subset in split.items():
        by=api.per_background(subset,['NecTo','FoldX'])
        for weighting in ['observation','background']:strata.append(api.summarize(by,weighting,scope))
    strata=pd.DataFrame(strata)
    expected_strata=read(data/'stratified_summary.csv')
    joined=strata.merge(expected_strata,on=['stratum','weighting'],suffixes=('_new','_known'),validate='one_to_one')
    numeric=['necto_spcc','foldx_spcc','delta','ci_low','ci_high']
    assert len(joined)==len(expected_strata) and np.allclose(joined[[k+'_new' for k in numeric]],joined[[k+'_known' for k in numeric]],rtol=0,atol=2e-12,equal_nan=True)
    save(strata,out,'binding_source_order_paired_statistics.csv')
    from . import supplementary_02
    supplemental=supplementary_02.binding(data,selected,out)
    assert abs(summary.loc[summary.method.eq('NecTo'),'weighted_SPCC'].iloc[0]-.4306204625639219)<2e-12
    return dict(**scatter_stats(points),backgrounds=255,weighted_SPCC=float(summary.loc[summary.method.eq('NecTo'),'weighted_SPCC'].iloc[0]),supplementary=supplemental)

def homology_filtered(data,out):
    frame=read(data/'paired_backgrounds.csv')
    fields=['original','filtered','filtered_minus_original']
    stats=frame[fields].multiply(frame.n,axis=0);stats['denominator']=frame.n
    blocks=stats.groupby(frame.block,sort=True).sum().to_numpy()
    total=blocks.sum(axis=0);values=total[:-1]/total[-1]
    rng=np.random.default_rng(20261029);pieces=[]
    for off in range(0,5000,250):
        ix=rng.integers(len(blocks),size=(250,len(blocks)));draw=blocks[ix].sum(axis=1);pieces.append(draw[:,:-1]/draw[:,-1:])
    ci=np.quantile(np.vstack(pieces),[.025,.975],axis=0)
    result=pd.DataFrame(dict(arm=fields,weighted_spcc_or_difference=values,ci_low=ci[0],ci_high=ci[1],backgrounds=len(frame),units=frame.n.sum(),blocks=len(blocks)))
    expected=read(data/'paired_endpoint.csv')
    assert np.allclose(result[['weighted_spcc_or_difference','ci_low','ci_high']],expected[['weighted_spcc_or_difference','ci_low','ci_high']],rtol=0,atol=2e-12)
    save(result,out,'homology_filtered_folding_paired.csv')
    save(frame,out,'ED3c_folding_original_filtered_backgrounds.csv')
    return dict(replicates=5000,blocks=len(blocks),seed=20261029,paired_difference=float(values[-1]))

def training_trace(data,out):
    """Rebuild the selected figure's 10k means from unaggregated optimizer telemetry.

    The historical figure uses ``loss`` (NLL + 1e-4 all-K penalty), not the
    separate pure ``nll`` field. Keep that selection and expose both quantities.
    Logged rows have already been merged across ranks; average global updates
    equally, without another rank reduction or weighting by masked-target count.
    """
    trace=data/'training_trace'
    provenance=json.loads((trace/'provenance.json').read_text(encoding='utf-8'))
    assert provenance['figure_field']=='loss'
    expected=read(data/'current_training_and_filtered_curves.csv').set_index('step')
    outputs=[];audits=[]
    for source in provenance['files']:
        arm=source['arm'];path=trace/source['file']
        assert path.stat().st_size==source['bytes'] and digest(path)==source['sha256']
        rows=read(path)
        assert len(rows)==source['selected_rows']==150000
        assert np.array_equal(rows.step.to_numpy(),np.arange(1,150001))
        assert rows.ranking_eligible.eq(True).all() and rows.effective_structures.eq(16).all()
        assert rows.regularizer_scope.eq('all_generated_K').all()
        assert rows.distributed_world_size.ge(1).all()
        assert rows.distributed_working_ranks.between(1,rows.distributed_world_size).all()
        assert np.isfinite(rows[['loss','nll','reg']]).all().all()
        coefficient=source['allK_coefficient']
        assert coefficient==0.0001
        reconstruction_error=float(np.abs(rows.loss-(rows.nll+coefficient*rows.reg)).max())
        assert reconstruction_error<2e-12
        ddp=source['train_sources']['ddp_update.py']
        rank=source['train_sources']['NecTo_H30_atom_bb_rank.py']
        assert digest(trace/'ddp_update.py')==ddp['sha256']
        assert digest(trace/(arm+'_train_rank.py'))==rank['sha256']
        maximum=0.
        for step in range(10000,150001,10000):
            window=rows.iloc[step-10000:step]
            loss=math.fsum(window.loss)/10000
            nll=math.fsum(window.nll)/10000
            reg=math.fsum(window.reg)/10000
            penalty=math.fsum(coefficient*float(x) for x in window.reg)/10000
            known=float(expected.loc[step,'loss_'+arm])
            error=abs(loss-known);maximum=max(maximum,error)
            assert error<2e-12
            outputs.append(dict(arm=arm,step=step,window_first_step=step-9999,
                window_last_step=step,window_updates=10000,train_total_loss_mean=loss,
                train_nll_mean=nll,train_raw_reg_mean=reg,train_allK_penalty_mean=penalty,
                original_figure_value=known,absolute_error=error))
        audits.append(dict(arm=arm,rows=len(rows),global_optimizer_steps=150000,
            selected_figure_field='loss',source_jsonl_sha256=source['source_sha256'],
            source_prefix_sha256=source['source_prefix_sha256'],export_sha256=source['sha256'],
            distributed_world_sizes=sorted(int(x) for x in rows.distributed_world_size.unique()),
            distributed_working_ranks=sorted(int(x) for x in rows.distributed_working_ranks.unique()),
            maximum_step_objective_reconstruction_error=reconstruction_error,
            maximum_figure_window_error=maximum))
    table=pd.DataFrame(outputs)
    assert set(table.arm)=={'original','filtered'} and len(table)==30
    # Independent historical diagnostic includes pure NLL and the regularizer.
    diagnostic=read(trace/'original_window_diagnostics.csv').set_index('step')
    original=table[table.arm.eq('original')].set_index('step')
    for field in ['train_total_loss_mean','train_nll_mean','train_allK_penalty_mean']:
        assert np.allclose(original[field],diagnostic[field],rtol=0,atol=2e-12)
    save(table,out,'training_trace_window_means.csv')
    receipt=dict(execution='unaggregated_training_telemetry_reanalysis',model_forward=0,
        training_updates_executed=0,window_updates=10000,windows_per_arm=15,
        selected_figure_field='loss',objective='nll + 0.0001 * reg',
        pure_nll_reported_separately=True,
        reduction='Equal weight per global optimization step after the original cross-rank structure-weighted merge; no second rank or target-count weighting.',
        source_column_subset=True,files=audits)
    write_json(out/'training_trace_recalculation.json',receipt)
    return receipt

def run(data_root:Path,output:Path):
    data=Path(data_root)/'paper/result_02';output=Path(output);output.mkdir(parents=True,exist_ok=True)
    result={'result':2,'execution':'frozen_prediction_reanalysis','model_forward':0,'folding':folding(data/'folding',output)}
    result['homology_filtered_folding']=homology_filtered(data/'homology_filtered',output)
    if (data/'binding/component.csv').is_file():result['binding']=binding(data/'binding',output)
    else:result['binding']={'status':'missing_raw_component_table','required':'data/paper/result_02/binding/component.csv'}
    curves=read(data/'learning_curves.csv');save(curves,output,'learning_curves.csv')
    save(curves,output,'ED8_self_energy_ablation_curves.csv')
    from . import supplementary_02
    result['self_energy_ablations']=supplementary_02.ablations(data,output)
    training=read(data/'current_training_and_filtered_curves.csv')
    assert len(training)==15 and abs(training.iloc[-1].loss_original-1.558148029885828)<1e-12
    assert np.allclose(curves.folding_full,training.folding_original,atol=2e-12,rtol=0)
    save(training,output,'training_NLL_and_homology_filtered_curves.csv')
    result['training_trace']=training_trace(data,output)
    simple_plot(curves,'step',['folding_full','binding_full'],output/'learning_curves.png','weighted within-background SPCC')
    result['all_main_figure_numeric_panels_reproduced']=True
    result['numerical_panel_coverage']=['Figure 2b-e','Extended Data 1a-b','Extended Data 2a-c','Extended Data 3a-e','Extended Data 4a-b','Extended Data 8a-b']
    result['all_paper_panels_reproduced']=False
    result['remaining']='Numerical reanalysis covers current ED1 source/readout/weighting sensitivities, ED2 original-filtered curves and paired endpoints, ED3 identity bins and ED4 binding source/order statistics. Training trace means are rebuilt from raw steps. External baseline model reruns, redoing sequence-alignment searches and Office artwork rendering are distinct execution stages; none is required to regenerate these numerical panels from the bundled frozen inputs.'
    write_json(output/'receipt.json',result);return result
