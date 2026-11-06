"""Reanalyse frozen manuscript evidence, without inference or comparator installs.

Run from anywhere: python reproduce/run.py --result all --output reproduce/output
Dependencies: numpy, pandas, matplotlib. See reproduce/README.md for boundaries.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/results'
ORANGE = '#C87825'


def read(path):
    # Round-trip parsing preserves floating-point ties in saved model predictions.
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=False,
                       na_values=['', 'NA', 'NaN', 'nan'])


def number(values):
    return pd.to_numeric(values, errors='coerce').to_numpy(float)


def emit_json(path, payload):
    def convert(x):
        if isinstance(x, dict): return {str(k):convert(v) for k,v in x.items()}
        if isinstance(x, (list, tuple)): return [convert(v) for v in x]
        if isinstance(x, (float,np.floating)): return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.bool_): return bool(x)
        return x
    path.write_text(json.dumps(convert(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def saveframe(frame, out, name):
    # Undefined metrics remain empty CSV fields.
    frame.to_csv(out / name, index=False)


def frequency_median(v, w):
    i = np.argsort(v, kind='stable');v=np.asarray(v)[i];w=np.asarray(w)[i]
    c=np.cumsum(w);k=int(np.searchsorted(2*c,c[-1],side='left'))
    return float((v[k]+v[k+1])/2 if 2*c[k]==c[-1] and k+1<len(v) else v[k])


def statistics(frame, metric='value', weight='n'):
    v=number(frame[metric]);w=number(frame[weight])
    keep=np.isfinite(v)&np.isfinite(w)&(w>2)
    v=v[keep];w=w[keep]
    if not len(v): return dict(groups=0,n=0,weighted_mean=np.nan,weighted_median=np.nan,ordinary_median=np.nan)
    return dict(groups=len(v),n=int(w.sum()),weighted_mean=float(np.average(v,weights=w)),
                weighted_median=frequency_median(v,w),ordinary_median=float(np.median(v)))


def grouped(frame, keys, metrics, weight='n'):
    rows=[]
    for key,g in frame.groupby(keys,dropna=False,sort=False):
        if not isinstance(key,tuple):key=(key,)
        base=dict(zip(keys,key))
        for metric in metrics:rows.append(dict(**base,metric=metric,**statistics(g,metric,weight)))
    return pd.DataFrame(rows)


def ndcg(y, score):
    """Linear min-max gains; expected gain inside tied predicted scores."""
    n=len(y);k=max(1,n//10)
    rel=(y-y.min())/np.ptp(y)
    ix=np.argsort(-score,kind='stable');s=score[ix];r=rel[ix]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
    counts=np.diff(np.r_[starts,n])
    gains=np.add.reduceat(r,starts)/counts
    disc=np.zeros(n);disc[:k]=1/np.log2(np.arange(k)+2)
    return float(np.dot(gains,np.add.reduceat(disc,starts))/np.dot(np.sort(rel)[::-1][:k],disc[:k]))


def metrics(y, score):
    y=np.asarray(y,float);score=np.asarray(score,float)
    good=np.isfinite(y)&np.isfinite(score);y=y[good];score=score[good];n=len(y)
    result=dict(n=n,SPCC=np.nan,NDCG_high_10=np.nan,NDCG_low_10=np.nan,reason='')
    if n<=2:result['reason']='n_le_2'
    elif np.ptp(y)==0:result['reason']='constant_labels'
    else:
        if np.ptp(score)>0:
            result['SPCC']=float(pd.Series(y).rank(method='average').corr(pd.Series(score).rank(method='average')))
        else:result['reason']='constant_predictions_SPCC_only'
        result['NDCG_high_10']=ndcg(y,score)
        result['NDCG_low_10']=ndcg(-y,-score)
    return result


def check_columns(actual, reference, keys, columns, tolerance=1e-11):
    assert not actual.duplicated(keys).any(), ('duplicate actual keys',keys)
    assert not reference.duplicated(keys).any(), ('duplicate reference keys',keys)
    a=actual.set_index(keys).sort_index();b=reference.set_index(keys).sort_index()
    assert a.index.equals(b.index), ('reference key mismatch',keys,len(a),len(b))
    error=0.
    for col in columns:
        av=number(a[col]);bv=number(b[col])
        assert np.array_equal(np.isfinite(av),np.isfinite(bv)), ('NA mismatch',col)
        finite=np.isfinite(av)
        if finite.any():error=max(error,float(np.max(abs(av[finite]-bv[finite]))))
    assert error<tolerance, ('reference numerical mismatch',error)
    return dict(compared_rows=len(a),maximum_absolute_difference=error,tolerance=tolerance)


def bar_summary(frame,out,name,metric='SPCC'):
    z=frame[frame.metric==metric].sort_values('weighted_mean',ascending=True)
    fig,ax=plt.subplots(figsize=(8,max(3,len(z)*.26)),layout='constrained')
    labels=z['method'] if 'method' in z else z['condition']
    colors=[ORANGE if x=='NecTo' else '#557BA6' for x in labels]
    ax.barh(labels,z.weighted_mean,color=colors)
    ax.axvline(0,color='black',lw=.6);ax.set_xlabel('Effective-observation-weighted '+metric)
    fig.savefig(out/(name+'.png'),dpi=180);fig.savefig(out/(name+'.pdf'));plt.close(fig)


def result1(src,out):
    data=json.loads((src/'training_contract.json').read_text('utf8'))
    counts=data['internal_source_train_counts'];public=data['public_category_train_counts']
    assert sum(counts.values())==data['training_total']==1281209
    assert sum(public.values())==data['training_total']
    assert counts['canonical']+counts['pdb']==public['PDB']
    assert data['deduplicated_inputs']==data['training_total']+data['monitor_total']+data['quarantined_inputs']
    assert abs(sum(data['source_quotas_structure_draws'].values())-1)<1e-12
    frame=pd.DataFrame([dict(source=k,training_inputs=v,fraction=v/data['training_total']) for k,v in public.items()])
    saveframe(frame,out,'training_composition.csv')
    fig,ax=plt.subplots(figsize=(7,3),layout='constrained');ax.bar(frame.source,frame.training_inputs,color='#557BA6')
    ax.set_ylabel('Deduplicated training inputs');fig.savefig(out/'training_composition.png',dpi=180)
    fig.savefig(out/'training_composition.pdf');plt.close(fig)
    return dict(level='verified published count/contract aggregation',training_inputs=data['training_total'],
                limitation='Schematic artwork, training, and 100000-draw exposure simulation are not rerun.')


def result2(src,out):
    from genotype_inventory import audit as audit_inventory
    inventory = audit_inventory(src, out/'genotype_inventory')
    rawproof=None
    if (src/'raw_units_scores.csv.gz').exists():
        raw,si,pair,rawproof=stability_from_predictions(src,out)
    else:
        raw=read(src/'per_background.csv')
        si=read(src/'supplement_per_background.csv')
        pair=read(src/'supplement_paired_per_background.csv')
    summary=grouped(raw,['method','scope','view'],['SPCC','NDCG'])
    reference=read(src/'summary.csv').rename(columns={'n_backgrounds':'groups','n_variant_endpoint_pairs':'n'})
    parity=check_columns(summary,reference,['method','scope','view','metric'],['groups','n','weighted_mean','weighted_median'])
    saveframe(summary,out,'main_summary.csv');bar_summary(summary,out,'stability_weighted_SPCC')
    sisummary=grouped(si,['method','view','stratum'],['SPCC','NDCG'])
    siref=read(src/'supplement_summary.csv').rename(columns={'backgrounds':'groups'})
    siparity=check_columns(sisummary,siref,['method','view','stratum','metric'],['groups','n','weighted_mean','weighted_median'])
    saveframe(sisummary,out,'supplement_summary.csv')
    aggregation_parity=stability_extra_aggregation(si,src,out)
    pairrows=[]
    for method,g0 in pair.groupby('baseline'):
        for metric in ['SPCC','NDCG']:
            g=g0[np.isfinite(number(g0[metric]))&np.isfinite(number(g0[metric+'_other']))].copy()
            g['delta']=g[metric]-g[metric+'_other'];g['num']=g.n*g.delta
            blocks=g.groupby('block').agg(num=('num','sum'),den=('n','sum')).to_numpy()
            lo=hi=np.nan
            if len(blocks)>=10:
                rng=np.random.default_rng(20261029);draws=[]
                for _ in range(20):
                    z=blocks[rng.integers(0,len(blocks),size=(250,len(blocks)))].sum(axis=1)
                    draws.extend(z[:,0]/z[:,1])
                lo,hi=np.quantile(draws,[.025,.975])
            pairrows.append(dict(method=method,metric=metric,delta=float(np.average(g.delta,weights=g.n)),
                                 CI025=lo,CI975=hi,blocks=len(blocks),backgrounds=len(g),n=int(g.n.sum())))
    pairstats=pd.DataFrame(pairrows);saveframe(pairstats,out,'paired_block_bootstrap.csv')
    pairparity=check_columns(pairstats,read(src/'supplement_paired_summary.csv'),['method','metric'],
                            ['delta','CI025','CI975','blocks','backgrounds','n'])
    ex=read(src/'exposure_per_background_with_strata.csv')
    exposure=grouped(ex,['method','exposure_class'],['SPCC','NDCG'])
    saveframe(exposure,out,'training_exposure_summary.csv')
    curves=read(src/'learning_curve_summary.csv');nll=read(src/'monitor_all_NLL.csv')
    assert curves.step.nunique()==30 and nll.step.nunique()==30
    fig,axes=plt.subplots(1,2,figsize=(9,3),layout='constrained')
    axes[0].plot(curves.step,curves.SPCC_gt2_weighted,'o-',ms=3);axes[0].set(xlabel='Training updates',ylabel='MegaScale weighted SPCC')
    axes[1].plot(nll.step,nll.monitor_all_nll,'s-',ms=3);axes[1].set(xlabel='Training updates',ylabel='Full-mask NLL')
    fig.savefig(out/'learning_curves.png',dpi=180);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
    return dict(level='labels and saved per-unit predictions to metrics' if rawproof else 'aggregation of saved per-background metrics',main_parity=parity,supplement_parity=siparity,
                raw_prediction_parity=rawproof, genotype_inventory=inventory,
                aggregation_sensitivity_parity=aggregation_parity,
                paired_bootstrap_parity=pairparity,bootstrap=dict(draws=5000,seed=20261029,unit='related-protein block'),
                limitation='Saved score/label and source contracts are reused; model inference, source-data harmonization, homology search and NLL forward passes are not rerun.' if rawproof else 'Per-variant stability score ledgers are not bundled: individual SPCC/NDCG and consensus labels are not independently regenerated here. NLL values are saved measurements.')


def stability_extra_aggregation(si,src,out):
    def equal_protein(g,metric):
        g=g[np.isfinite(number(g[metric]))&(g.n>2)].copy()
        if not len(g):return np.nan
        g['numerator']=g.n*g[metric]
        protein=g.groupby('context').agg(numerator=('numerator','sum'),denominator=('n','sum'))
        return float((protein.numerator/protein.denominator).mean())
    rows=[]
    for (method,view,stratum),g in si.groupby(['method','view','stratum'],sort=False):
        for metric in ['SPCC','NDCG']:
            rows.append(dict(method=method,view=view,stratum=stratum,metric=metric,equal_protein_mean=equal_protein(g,metric)))
    proteins=pd.DataFrame(rows)
    parity=check_columns(proteins,read(src/'supplement_summary.csv'),['method','view','stratum','metric'],['equal_protein_mean'])
    saveframe(proteins,out,'equal_protein_summary.csv')
    rob=[]
    for method,g in si[si.view=='native'].groupby('method'):
        for metric in ['SPCC','NDCG']:
            ds=si[(si.method==method)&(si.view=='dataset')]
            means=[statistics(h,metric)['weighted_mean'] for _,h in ds.groupby('stratum')]
            means=np.asarray(means);means=means[np.isfinite(means)]
            schemes=[('Variant-weighted',statistics(g,metric)['weighted_mean']),
                ('Equal protein',equal_protein(g,metric)),('Equal dataset',float(means.mean())),
                ('Without MegaScale',statistics(g[g.family!='MegaScale'],metric)['weighted_mean'])]
            for scheme,value in schemes:rob.append(dict(method=method,metric=metric,scheme=scheme,value=value,available_datasets=len(means)))
    rob=pd.DataFrame(rob);saveframe(rob,out,'aggregation_sensitivity.csv')
    sensitivity=check_columns(rob,read(src/'supplement_aggregation_sensitivity.csv'),['method','metric','scheme'],['value','available_datasets'])
    return dict(equal_protein=parity,sensitivity=sensitivity)


def stability_from_predictions(src,out):
    """Rebuild frozen main/SI background metrics, membership and paired coverage."""
    wide=read(src/'raw_units_scores.csv.gz')
    bg=read(src/'raw_backgrounds.csv.gz').set_index('group')
    membership=read(src/'raw_source_membership.csv.gz')
    export=json.loads((src/'raw_export_manifest.json').read_text('utf8'))
    assert len(wide)==369093 and wide.unit_id.is_unique and len(bg)==1452
    assert set(wide.group)==set(bg.index)
    methods=export['methods'];assert len(methods)==14 and np.isfinite(number(wide.NecTo)).all()
    datasets={'MegaScale':['megascale_single','megascale_double'],
        'FireProt':['fireprot_single','fireprotdb_ge3'],'M1261':['m1261'],'PTMul':['ptmul'],
        'S669':['s669'],'S571':['s571'],'ThermoMutDB':['thermomutdb_ge3'],'SH3':['cianferoni_sh3']}
    dsids={name:set(membership[membership.dataset.isin(sources)].unit_id) for name,sources in datasets.items()}
    assert set().union(*dsids.values())==set(wide.unit_id)
    info=bg.to_dict('index')
    def calculate(frame,method,view,stratum,score_column=None,baseline=''):
        score_column=score_column or method
        rows=[]
        for group,g in frame.groupby('group',sort=True):
            r=metrics(number(g.y),number(g[score_column]));b=info[group]
            # Frames are filtered to this method's finite native/common coverage.
            assert r['n']==len(g)
            reason=r['reason'];sp_reason=reason if reason!='constant_predictions_SPCC_only' else 'constant_prediction'
            nd_reason=reason if reason!='constant_predictions_SPCC_only' else ''
            rows.append(dict(method=method,view=view,stratum=stratum,group=group,context=b['context'],block=b['block'],
                family=b['family'],endpoint=b['endpoint'],n=r['n'],SPCC=r['SPCC'],NDCG=r['NDCG_high_10'],
                k=max(1,r['n']//10),SPCC_NA_reason=sp_reason,NDCG_NA_reason=nd_reason,
                unit_IDs_LF_sha256=hashlib.sha256(''.join(str(x)+'\n' for x in sorted(g.unit_id)).encode()).hexdigest(),baseline=baseline))
        return pd.DataFrame(rows,columns=['method','view','stratum','group','context','block','family','endpoint','n','SPCC','NDCG','k','SPCC_NA_reason','NDCG_NA_reason','unit_IDs_LF_sha256','baseline'])
    tables=[];pairs=[];coverage=[];native=[]
    for method in methods:
        print('  Stability score-ledger metrics: '+method,flush=True)
        s=wide[np.isfinite(number(wide[method]))].copy()
        tab=calculate(s,method,'native','all');tables.append(tab)
        main=tab.copy();main['view']='native_coverage';main['scope']='main';native.append(main)
        for name,ids in dsids.items():
            ds=s[s.unit_id.isin(ids)];total=wide[wide.unit_id.isin(ids)]
            dt=calculate(ds,method,'dataset',name);tables.append(dt)
            coverage.append(dict(method=method,dataset=name,source_units=len(total),scored_units=len(ds),
                coverage_fraction=len(ds)/len(total),source_backgrounds=total.group.nunique(),
                SPCC_backgrounds=int(dt.SPCC.notna().sum()),NDCG_backgrounds=int(dt.NDCG.notna().sum()),
                SPCC_units=int(dt.loc[dt.SPCC.notna(),'n'].sum()),NDCG_units=int(dt.loc[dt.NDCG.notna(),'n'].sum()),
                source_proteins=bg.loc[bg.index.isin(total.group),'context'].nunique()))
        for stratum,mask in [('1',s.order==1),('2',s.order==2),('3+',s.order>=3)]:
            tables.append(calculate(s[mask],method,'mutation_order',stratum))
        for endpoint,g in tab.groupby('endpoint'):
            e=g.copy();e['view']='endpoint';e['stratum']=endpoint;tables.append(e)
        if method!='NecTo':
            nt=calculate(s,'NecTo','paired','all',score_column='NecTo',baseline=method)
            pt=nt.merge(tab[['group','n','SPCC','NDCG','unit_IDs_LF_sha256']],on='group',suffixes=('','_other'),validate='one_to_one')
            assert (pt.n==pt.n_other).all() and (pt.unit_IDs_LF_sha256==pt.unit_IDs_LF_sha256_other).all()
            pairs.append(pt)
    native=pd.concat(native,ignore_index=True);si=pd.concat(tables,ignore_index=True);pair=pd.concat(pairs,ignore_index=True)
    mainref=read(src/'per_background.csv');siref=read(src/'supplement_per_background.csv');pairref=read(src/'supplement_paired_per_background.csv')
    mainparity=check_columns(native,mainref,['method','group'],['n','SPCC','NDCG','k'])
    siparity=check_columns(si,siref,['method','view','stratum','group'],['n','SPCC','NDCG','k'])
    pairparity=check_columns(pair,pairref,['baseline','group'],['n','SPCC','SPCC_other','NDCG','NDCG_other'])
    # Save computed tables before the identity audit so any failed audit is
    # inspectable without rerunning the numerical calculations.
    saveframe(native,out,'raw_recomputed_main_backgrounds.csv');saveframe(si,out,'raw_recomputed_supplement_backgrounds.csv')
    saveframe(pair,out,'raw_recomputed_paired_backgrounds.csv')
    for a,b,keys in [(native,mainref,['method','group']),
        (si,siref,['method','view','stratum','group']), (pair,pairref,['baseline','group'])]:
        aa=a.set_index(keys).sort_index();bb=b.set_index(keys).sort_index()
        hashes_a=aa.unit_IDs_LF_sha256.astype(str).to_numpy();hashes_b=bb.unit_IDs_LF_sha256.astype(str).to_numpy()
        mismatch=np.flatnonzero(hashes_a!=hashes_b)
        assert not len(mismatch),('Exact effective observation IDs differ',keys,len(mismatch),
            [(str(aa.index[k]),hashes_a[k],hashes_b[k]) for k in mismatch[:3]])
    cov=pd.DataFrame(coverage)
    covparity=check_columns(cov,read(src/'supplement_coverage.csv'),['method','dataset'],
        ['source_units','scored_units','SPCC_backgrounds','NDCG_backgrounds','SPCC_units','NDCG_units'])
    saveframe(cov,out,'raw_recomputed_coverage.csv')
    return native,si,pair,dict(units=len(wide),methods=len(methods),backgrounds=len(bg),main=mainparity,
        supplementary=siparity,paired=pairparity,coverage=covparity,effective_observation_ID_hashes_equal=True,
        source_membership='Distinct dataset memberships retained; the same unit may belong to multiple source panels.')


def result3(src,out):
    labels=read(src/'labels.csv');assert len(labels)==5400
    exact=labels[labels.censoring=='none'].copy();assert len(exact)==5291
    scores=read(src/'baseline_scores.csv.gz')
    scores=scores[scores.method!='NecTo'].copy()
    necto=read(src/'necto_predictions.csv').rename(columns={'id':'prediction_id','status':'score_status'})
    necto['method']='NecTo'
    assert len(necto)==7389 and pd.to_numeric(necto.score,errors='coerce').notna().sum()==7387
    scores=pd.concat([scores,necto[['method','prediction_id','score','score_status']]],ignore_index=True)
    assert not scores.duplicated(['method','prediction_id']).any()
    rows=[];coverage=[]
    for method,s in scores.groupby('method',sort=False):
        merged=exact.merge(s[['prediction_id','score']],on='prediction_id',how='left',validate='many_to_one')
        finite=np.isfinite(number(merged.score))
        coverage.append(dict(method=method,source_label_observations=len(labels),exact_label_observations=len(exact),
                             finite_exact_observations=int(finite.sum()),missing_exact_observations=int((~finite).sum())))
        for bg,g in merged.groupby('background',sort=True):
            rows.append(dict(method=method,background=bg,source_dataset=g.source_dataset.iloc[0],
                             **metrics(number(g.experimental_binding_score),number(g.score))))
    audit=pd.DataFrame(rows);saveframe(audit,out,'per_background_with_NA.csv');saveframe(pd.DataFrame(coverage),out,'coverage.csv')
    long=audit.melt(id_vars=['method','background','source_dataset','n','reason'],
                    value_vars=['SPCC','NDCG_high_10','NDCG_low_10'],var_name='metric',value_name='value')
    long=long[long.value.notna()]
    saveframe(long,out,'per_background_metrics.csv')
    summary=[]
    for (method,metric),g in long.groupby(['method','metric'],sort=False):
        summary.append(dict(method=method,metric=metric,**statistics(g)))
    summary=pd.DataFrame(summary);saveframe(summary,out,'weighted_summary.csv')
    reference=read(src/'reference_weighted_mean_median.csv')
    parity=check_columns(summary,reference,['method','metric'],['groups','n','weighted_mean','weighted_median'])
    ref=read(src/'reference_per_background_metrics.csv').rename(columns={'group':'background'})
    ref.background=pd.to_numeric(ref.background)
    detail=check_columns(long,ref,['method','metric','background'],['n','value'])
    nec=summary[(summary.method=='NecTo')&(summary.metric=='SPCC')].iloc[0]
    assert nec['n']==5099 and nec.groups==257
    bar_summary(summary,out,'binding_ddg_weighted_SPCC')
    supplementary_parities={}
    for label,source,reference,keys in [
        ('dataset','supplement_S1_per_background.csv','supplement_S1_summary.csv',['source_dataset','method','metric']),
        ('common','supplement_S2_common_background.csv','supplement_S2_common_summary.csv',['method','metric']),
        ('mutation_order','supplement_S3_per_background.csv','supplement_S3_summary.csv',['setting','method','metric'])]:
        frozen=read(src/source);rows=[]
        for key,g in frozen.groupby(keys,sort=False):
            if not isinstance(key,tuple):key=(key,)
            rows.append(dict(**dict(zip(keys,key)),**statistics(g)))
        table=pd.DataFrame(rows);saveframe(table,out,'supplement_'+label+'_aggregation.csv')
        supplementary_parities[label]=check_columns(table,read(src/reference),keys,['groups','n','weighted_mean','weighted_median'])
    from current_paper import run as current_paper
    current=current_paper(out/'current_paper')
    from ppi_checks import verify as verify_ppi
    independent=verify_ppi(src,out/'independent_checks')
    return dict(independent_checks=independent,current_manuscript_analyses=current,level='labels and saved predictions to metrics',label_observations=5400,exact_labels=5291,
                censored_labels_excluded_from_metrics=109,deduplication='none: preserve supplied observation contract',
                all_7389_predictions_retained=True,summary_parity=parity,per_background_parity=detail,
                supplementary_saved_background_aggregation=supplementary_parities,
                limitation='Saved predictions are reused. No comparator or NecTo inference, structural relaxation, or retrospective protocol substitution.')


def result4(src,out):
    candidate=read(src/'candidate_scores.csv')
    closure=float(np.max(abs(candidate.I+candidate.F+candidate.G-candidate.score)))
    assert closure<1e-12
    saveframe(candidate.assign(reconstructed_score=candidate.I+candidate.F+candidate.G),out,'candidate_closure.csv')
    matched=read(src/'matched_background_metrics.csv')
    summary=pd.concat([grouped(matched[matched.comparison.eq('components')],['comparison','method'],['SPCC']),grouped(matched[matched.comparison.ne('components')],['comparison','method'],['SPCC','NDCG_high_10','NDCG_low_10'])],ignore_index=True)
    saveframe(summary,out,'matched_background_summary.csv')
    case=read(src/'case_same_assay_8.csv');assert len(case)==8
    case_metrics=pd.DataFrame([dict(method=col,**metrics(number(case.experiment),number(case[col]))) for col in ['without_I','score']])
    saveframe(case_metrics,out,'case_eight_observation_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3),layout='constrained')
    for ax,col in zip(axes,['without_I','score']):
        ax.scatter(case.experiment,case[col],s=28,color=ORANGE);ax.set(xlabel='Experimental binding score',ylabel=col)
    fig.savefig(out/'case_association.png',dpi=180);fig.savefig(out/'case_association.pdf');plt.close(fig)
    replicates=read(src/'foldx_key_residue_replicates.csv')
    stats=replicates.groupby('residue_id',sort=False).total.agg(['mean','std','count']).reset_index()
    assert set(stats['count'])=={5}
    saveframe(stats,out,'foldx_key_residue_mean_sd.csv')
    ref=read(src/'foldx_key_residue_summary.csv').rename(columns={'total':'mean','total_sd':'std'})
    parity=check_columns(stats,ref,['residue_id'],['mean','std'])
    full=read(src/'foldx_full_residue_binding_response.csv')
    from current_paper import run as current_paper
    current=current_paper(out/'current_paper')
    from binding_checks import verify as verify_binding
    independent=verify_binding(src,out/'independent_checks')
    return dict(independent_checks=independent,current_manuscript_analyses=current,level='saved attribution tables and technical repeats to derived statistics',candidate_closure_max_abs=closure,
                foldx_replicate_parity=parity,foldx_full_residues=len(full),foldx_full_allocation_sum=float(full.total.sum()),
                limitation='Attribution closure and association do not establish causal physical mechanisms. Saved FoldX allocations are reused; molecular images and energies are not recomputed.')


def result5(src,out):
    frame=read(src/'panel_a_backgrounds.csv')
    summary=grouped(frame,['condition','version','task','step'],['SPCC','delta_SPCC'],'effective_n')
    means=summary[summary.metric=='SPCC'].copy()
    ref=read(src/'panel_a_weighted_means.csv').rename(columns={'SPCC':'weighted_mean','effective_n':'n'})
    parity=check_columns(means,ref,['condition','version','task','step'],['groups','n','weighted_mean'])
    assert float(abs(frame.SPCC-frame.reference_SPCC-frame.delta_SPCC).max())<1e-12
    saveframe(summary,out,'ablation_summary.csv')
    for task,g in summary[summary.metric=='delta_SPCC'].groupby('task'):
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        ax.barh(g.condition,g.weighted_mean,color='#557BA6');ax.axvline(0,color='black',lw=.6)
        ax.set_xlabel(task+' weighted delta SPCC versus merged A1 150k')
        fig.savefig(out/(task+'_ablation.png'),dpi=180);fig.savefig(out/(task+'_ablation.pdf'));plt.close(fig)
    curve=read(src/'panel_b_learning_curves.csv')
    fig,ax=plt.subplots(figsize=(7,3),layout='constrained')
    for model,g in curve.groupby('model'):
        g=g.sort_values('step');ax.plot(g.step,g.SPCC,'o-',ms=3,label=model)
    ax.set(xlabel='Training updates',ylabel='PPI weighted SPCC');ax.legend(fontsize=7)
    fig.savefig(out/'data_integration_curves.png',dpi=180);fig.savefig(out/'data_integration_curves.pdf');plt.close(fig)
    nll_error=0.0  # Current 150k item-level recomputation is added by current_manuscript.
    return dict(level='matched per-background metrics to ablation summaries',background_rows=len(frame),parity=parity,
                NLL_delta_max_absolute_difference=nll_error,
                limitation='Seed 42 trajectories and background variation do not represent seed replication. Fixed-weight prior interventions remain distinct from retraining. Current NLL uses the added 150k item-level reaggregation; old 50k tables are historical inputs.')


def result6(src,out):
    raw=read(src/'measurements.csv');paired=read(src/'paired_measurements.csv')
    assert len(raw)==480 and len(paired)==240 and raw.id.is_unique and paired.pair_id.is_unique
    # Join measured methods by pair ID and verify host GPU, times, and exact pairing.
    ex=raw[raw.method=='Exhaustive'].set_index('pair_id')
    accelerated=raw[raw.method!='Exhaustive'].set_index('pair_id')
    assert len(ex)==len(accelerated)==240 and ex.index.sort_values().equals(accelerated.index.sort_values())
    q=ex[['gpu_uuid','seconds','selected_masks']].join(accelerated[['gpu_uuid','seconds','selected_masks']],lsuffix='_exhaustive',rsuffix='_accelerated',validate='one_to_one')
    assert (q.gpu_uuid_exhaustive==q.gpu_uuid_accelerated).all()
    q['recomputed_speedup']=q.seconds_exhaustive/q.seconds_accelerated
    p=paired.set_index('pair_id').join(q.recomputed_speedup)
    err=float(abs(p.speedup-p.recomputed_speedup).max());assert err<1e-12
    summary=[]
    for (task,order),g in paired.groupby(['task','order']):
        rr=raw[(raw.task==task)&(raw.order==order)]
        summary.append(dict(task=task,order=order,pairs=len(g),paired_speedup_median=float(g.speedup.median()),
            exhaustive_seconds_mean=float(rr[rr.method=='Exhaustive'].seconds.mean()),
            accelerated_seconds_mean=float(rr[rr.method!='Exhaustive'].seconds.mean()),
            minimum_recall10=float(g.recall10.min())))
    summary=pd.DataFrame(summary);saveframe(summary,out,'paired_speedup_summary.csv')
    bybackground=[]
    for (task,key,order),g in raw.groupby(['task','key','order']):
        exg=g[g.method=='Exhaustive'];acg=g[g.method!='Exhaustive'];assert len(exg)==len(acg)==3
        pairs=paired[(paired.task==task)&(paired.key==key)&(paired.order==order)]
        bybackground.append(dict(task=task,key=key,order=order,
            exhaustive_mean=float(exg.seconds.mean()),exhaustive_sd=float(exg.seconds.std(ddof=1)),
            accelerated_mean=float(acg.seconds.mean()),accelerated_sd=float(acg.seconds.std(ddof=1)),
            paired_speedup_median=float(pairs.speedup.median()),
            exhaustive_position_sets_mean=float(exg.selected_masks.mean()),accelerated_position_sets_mean=float(acg.selected_masks.mean()),
            position_set_reduction=1-float(acg.selected_masks.mean()/exg.selected_masks.mean()),
            maximum_native_score_error=float(g.native_score_error.max()),maximum_table_error_bound=float(g.table_error_bound.max())))
    backgrounds=pd.DataFrame(bybackground);assert len(backgrounds)==80
    saveframe(backgrounds,out,'per_background_statistics.csv')
    reference=read(src/'reference_background_statistics.csv')
    reference['key']=reference.task+'_'+reference.background
    reference=reference.rename(columns={'mutations':'order','exhaustive_request_s_mean':'exhaustive_mean',
        'exhaustive_request_s_sd':'exhaustive_sd','accelerated_request_s_mean':'accelerated_mean',
        'accelerated_request_s_sd':'accelerated_sd','max_score_abs_error':'maximum_native_score_error',
        'max_all_sequence_error_bound':'maximum_table_error_bound'})
    parity=check_columns(backgrounds,reference,['task','key','order'],['exhaustive_mean','exhaustive_sd',
        'accelerated_mean','accelerated_sd','paired_speedup_median','exhaustive_position_sets_mean',
        'accelerated_position_sets_mean','maximum_native_score_error','maximum_table_error_bound'])
    # Sum request stages with geometry and serialization/residual retained explicitly.
    stagecols=['raw_input_seconds','geometry_descriptors_seconds','selected_native_context_seconds',
               'full_alphabet_expansion_and_exact_ranking_seconds','output_JSON_seconds',
               'position_SA_seconds','surrogate_context_seconds']
    stages=raw.groupby(['task','order','method'])[stagecols+['seconds']].mean().reset_index()
    stages['residual_seconds']=stages.seconds-stages[stagecols].sum(axis=1)
    saveframe(stages,out,'stage_means_and_residual.csv')
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    labels=[];values=[]
    for (task,order),g in backgrounds.groupby(['task','order']):labels.append(f'{task}, order {order}');values.append(g.paired_speedup_median)
    ax.boxplot(values,tick_labels=labels);ax.axhline(1,color='black',lw=.6)
    for i,g in enumerate(values):ax.scatter(np.full(len(g),i+1),g,s=10,alpha=.5,color=ORANGE)
    ax.set_ylabel('Speedup per background\n(median of three paired ratios)')
    fig.savefig(out/'speedup_background_distributions.png',dpi=180);fig.savefig(out/'speedup_background_distributions.pdf');plt.close(fig)
    return dict(level='480 complete-request measurements and 240 pairs to statistics',requests=480,pairs=240,background_conditions=80,
                repeats_per_background_condition=3,paired_ratio_max_abs_difference=err,all_top10_recovered=bool((paired.recall10==1).all()),
                background_statistics_parity=parity,
                pooled_pair_medians=summary.to_dict('records'),limitation='Shared GPUs; technical repeats on an existing development panel. Top10 recall measures saved search identity recovery, not experimental validity. Main pooled-pair median and supplementary per-background medians are different estimators.')



# Current manuscript routing; model training and prediction implementations are unchanged.
_legacy_result1, _legacy_result2, _legacy_result3, _legacy_result4, _legacy_result5 = result1, result2, result3, result4, result5

def _current(number, out):
    from current_manuscript import run as current_run
    return current_run(number, DATA, out)

def result1(src,out):
    proof=_legacy_result1(src,out)
    proof['current_manuscript']=_current(1,out)
    return proof

def result2(src,out):
    proof=_legacy_result2(src,out)
    proof['current_manuscript']=_current(2,out)
    return proof

def result3(src,out):
    proof=_legacy_result3(src,out)
    proof['current_manuscript']=_current(3,out)
    return proof

def result4(src,out):
    return dict(level='p53-MDM2 saved state contributions to residue/pair summaries',
                current_manuscript=_current(4,out),
                limitation='Frozen state energies, coordinates and published assay annotations are inputs; no inference or experimental data collection is rerun.')

def result5(src,out):
    proof=_legacy_result5(src,out)
    proof['current_manuscript']=_current(5,out)
    proof['NLL_delta_max_absolute_difference']=proof['current_manuscript']['maximum_absolute_reference_error']
    return proof


def verify_manifest():
    manifest=json.loads((DATA/'manifest.json').read_text('utf8'))
    for item in manifest['files']:
        p=ROOT/item['path'];assert p.stat().st_size==item['bytes'],p
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],p
    return len(manifest['files'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result',default='all',choices=['all','1','2','3','4','5','6'])
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'output')
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    verified=verify_manifest();print(f'Verified {verified} frozen input files.')
    if args.verify_only:return
    args.output.mkdir(parents=True,exist_ok=True)
    receipt=dict(input_files_verified=verified,input_manifest_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),word_sha256=json.loads((DATA/'manuscript_versions.json').read_text())['word_sha256'],results={},dependencies=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    for i in range(1,7) if args.result=='all' else [int(args.result)]:
        dest=args.output/f'result_{i:02}';dest.mkdir(parents=True,exist_ok=True)
        print(f'Recomputing Result {i}...',flush=True)
        result=globals()[f'result{i}'](DATA/f'result_{i:02}',dest)
        emit_json(dest/'receipt.json',result);receipt['results'][str(i)]=result
    emit_json(args.output/'reproduction_receipt.json',receipt)
    print('Saved numerical checks, tables, and data-driven plots to '+str(args.output))


if __name__=='__main__':main()
