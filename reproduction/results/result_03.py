"""Recalculate environmental self-energy effects and audit atom channels."""
from pathlib import Path
import json,importlib.util
from collections import defaultdict
import numpy as np
import pandas as pd
from .common import read,save,write_json

AA='ACDEFGHIKLMNPQRSTVWY'

def allocation_fit(values):
    total=values.sum(axis=1)
    errors=dict.fromkeys(['equal','fixed','affine','train_mean'],0.)
    reference=float(np.square(values-values.mean(axis=0)).sum())
    for i in range(20):
        train=np.arange(20)!=i;x=total[train];y=values[train];xc=x-x.mean()
        assert np.dot(x,x)>1e-18 and np.dot(xc,xc)>1e-18
        weights=x@y/np.dot(x,x)
        slope=xc@(y-y.mean(axis=0))/np.dot(xc,xc)
        affine=y.mean(axis=0)+slope*(total[i]-x.mean())
        assert abs(weights.sum()-1)<1e-9 and abs(affine.sum()-total[i])<1e-9
        for m,p in dict(equal=total[i]/values.shape[1],fixed=weights*total[i],affine=affine,train_mean=y.mean(axis=0)).items():
            errors[m]+=float(np.square(values[i]-p).sum())
    return errors,reference

def allocations(data,out):
    largest=0.;cohorts={}
    for prefix in ['', 'native_']:
        raw=read(data/(prefix+'atom_source.csv.gz'))
        if prefix=='':
            example=raw[raw.pdb.eq('11MQ')&raw.target.eq('A:41:R')&raw.partner.eq('A:50:N')]
            scatter=[]
            for aa in AA:
                total=float(example[aa].sum())
                for r in example.itertuples():scatter.append(dict(candidate=aa,atom=r.atom,partner_total=total,atom_score=float(getattr(r,aa))))
            save(pd.DataFrame(scatter),out,'ED7a_NovoTag657_20AA_atom_partner.csv')
        rows=[]
        for (pdb,target,partner),g in raw.groupby(['pdb','target','partner'],sort=True):
            errors,reference=allocation_fit(g[list(AA)].to_numpy().T)
            rows.append(dict(pdb=pdb,target=target,partner=partner,reference=reference,**errors))
        pair=pd.DataFrame(rows)
        summary=pair.groupby('pdb')[['reference','equal','fixed','affine','train_mean']].sum()
        for m in ['equal','fixed','affine','train_mean']:summary[m]=np.sqrt(summary[m]/summary.reference)
        expected=read(data/(prefix+'per_structure.csv')).set_index('pdb')
        error=float(np.abs(summary[['equal','fixed','affine','train_mean']]-expected.loc[summary.index,['equal','fixed','affine','train_mean']]).max().max())
        assert error<2e-12
        save(summary.reset_index(),out,prefix+'atom_allocation_LOAO.csv')
        largest=max(largest,error);cohorts[prefix or 'designed']=dict(structures=len(summary),complete_pairs=len(pair))
    return largest,cohorts

def rebuild_self(data,output,self_scores=None,rsa_path=None):
    spec=importlib.util.spec_from_file_location('NecToSelfRSAMath',data/'self/original_summarize_self_rsa.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    source=Path(self_scores) if self_scores is not None else data/'inference/self_panel/reference_sites.csv.gz'
    rsa=Path(rsa_path) if rsa_path is not None else data/'self/native_rsa.csv.gz'
    if not source.is_file():return None
    structures,strata,coverage,_=api.collect(source,api.read_rsa(rsa))
    comparisons={'surface_minus_core':('surface','core'),'surface_minus_core_native_matched':('surface','core'),
        'surface_minus_core_shifted_15deg':('surface','core'),'positive_phi_minus_alpha_like':('positive_phi','alpha_like'),
        'positive_phi_minus_alpha_like_native_matched':('positive_phi','alpha_like')}
    results=[];per=[]
    for index,(contrast,(left,right)) in enumerate(comparisons.items()):
        effects,metadata=api.match_strata(strata[contrast],left,right)
        rows,by_structure,_=api.summarize(contrast,effects,metadata,structures,left,right,2000,20261124+index)
        results.extend(rows);per.extend(by_structure)
    fresh=pd.DataFrame(results);expected=read(data/'self/all_effects.csv')
    check=fresh.merge(expected,on=['contrast','aa'],suffixes=('_fresh','_known'),validate='one_to_one')
    error=max(float(np.abs(check[f+'_fresh']-check[f+'_known']).max()) for f in ['mean_difference','ci95_low','ci95_high'])
    if self_scores is None and rsa_path is None:assert error<2e-12
    save(fresh,output,'self_environment_raw_site_bootstrap.csv')
    save(pd.DataFrame(per),output,'self_environment_raw_site_per_structure.csv')
    from . import supplementary_03
    ed5=supplementary_03.run(data,source,rsa,api,output,strict=self_scores is None and rsa_path is None)
    return dict(raw_sites=int(coverage['self_sites']),rsa_records=int(coverage['rsa_records']),bootstrap=2000,max_error_against_frozen=error,fresh_source=self_scores is not None,ED5=ed5)

def run(data_root:Path,output:Path,self_scores=None,rsa_path=None):
    data=Path(data_root)/'paper/result_03';output=Path(output);output.mkdir(parents=True,exist_ok=True)
    per=read(data/'self/per_structure_effects.csv')
    selected=per[per.contrast.eq('surface_minus_core')]
    assert len(selected)==756
    mean=np.array([selected['difference_'+aa].mean() for aa in AA])
    expected=read(data/'self/20AA_surface_minus_core.csv').set_index('aa').loc[list(AA)]
    assert np.allclose(mean,expected.mean_difference,rtol=0,atol=3e-14)
    result=pd.DataFrame({'aa':list(AA),'surface_minus_core':mean,'structures':len(selected)})
    save(result,output,'self_energy_environment.csv')
    example=json.loads((data/'self/8Q35_example.json').read_text(encoding='utf-8'))
    rows=[]
    for r in example['rows']:
        raw=np.array(r['h_raw']);center=raw-raw.mean()
        for aa,value,relative in zip(AA,raw,center):rows.append(dict(author_id=r['author_id'],category=r['category'],aa=aa,raw_self=float(value),centered_self=float(relative)))
    save(pd.DataFrame(rows),output,'self_energy_8Q35_example.csv')
    atom=read(data/'atom_weights/native_atom_source.csv.gz')
    native=atom.target.str.rsplit(':',n=1).str[-1]
    channels=atom[list(AA)].to_numpy()
    indices=np.array([AA.index(x) for x in native])
    atom['native_contribution']=channels[np.arange(len(atom)),indices]
    partner=atom.groupby(['pdb','target','partner'],sort=True).native_contribution.agg(['sum','count']).reset_index()
    save(partner,output,'native_partner_residue_totals.csv')
    max_center_error=float(np.abs(channels.sum(axis=1)).max())
    # Reconstruct all 198-structure matched-control summaries, preserving original
    # per-class bootstrap seeds and cluster/structure/contact weights.
    spec=importlib.util.spec_from_file_location('NecToContactOriginalMath',data/'contacts/original_merge_six_classes.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    grouping=read(data/'contacts/sequence_clusters.csv').set_index('pdb').sequence_cluster.to_dict()
    controls=defaultdict(list)
    for r in api.rows(data/'contacts/original66_matched_controls.csv'):
        controls[r['contact_id']].append((r['kind'],abs(float(r['diff_distance_A'])),api.number(r['delta_score'])))
    old=api.make_rows(api.rows(data/'contacts/original66_contact_plot.csv'),controls,grouping,{})
    new=list(api.rows(data/'contacts/new_contact_measures.csv.gz'))
    numeric=['delta_score','mean_background_1A','mean_background_2A','matched_gain_1A','matched_gain_2A','local_magnitude_win_1A','local_magnitude_win_2A']
    for r in new:
        for field in numeric:r[field]=api.number(r[field])
    def structures(frame,column):
        v=frame.dropna(subset=[column]).groupby(['cluster_id','structure_id'])[column].mean()
        return v.groupby(level='cluster_id').mean().to_numpy()
    def estimate(v,rng):
        if not len(v):return np.nan,np.nan,np.nan
        if len(v)==1:return v[0],np.nan,np.nan
        ix=rng.integers(len(v),size=(5000,len(v)));lo,hi=np.quantile(v[ix].mean(axis=1),[.025,.975])
        return v.mean(),lo,hi
    stats=pd.DataFrame(api.summ(old+new,'pooled198',(structures,estimate)))
    expected_contacts=read(data/'contacts/pooled_six_class_results.csv')
    key=['class_id','metric']
    joined=stats.merge(expected_contacts,on=key,suffixes=('_new','_known'),validate='one_to_one')
    err=max(float(np.abs(joined[k+'_new']-joined[k+'_known']).max()) for k in ['estimate','ci_low','ci_high'])
    assert len(joined)==30 and err<2e-12
    save(stats,output,'six_class_matched_control_statistics.csv')
    for members,label,file in [(old,'old66','expected_original66.csv'),(new,'new132','expected_additional132.csv')]:
        separate=pd.DataFrame(api.summ(members,label,(structures,estimate)))
        reference=read(data/'contacts'/file)
        joined=separate.merge(reference,on=key,suffixes=('_new','_known'),validate='one_to_one')
        for field in ['estimate','ci_low','ci_high']:
            assert np.allclose(joined[field+'_new'],joined[field+'_known'],rtol=0,atol=2e-12,equal_nan=True)
        save(separate,output,'ED6_'+label+'_matched_control_statistics.csv')
    allocation_error,allocation_cohorts=allocations(data/'atom_weights',output)
    self_rebuild=rebuild_self(data,output,self_scores,rsa_path)
    cases=read(data/'inference/six_cases_reference.csv')
    assert len(cases)==18 and cases.pdb.nunique()==6
    save(cases,output,'six_illustrative_contact_candidates.csv')
    receipt=dict(result=3,execution='per_structure_and_atom_source_reanalysis',model_forward=0,matched_structures=756,atom_rows=len(atom),max_20_channel_sum_abs=max_center_error,
        matched_contact_summary_rows=len(stats),matched_contact_max_error=err,allocation_max_error=allocation_error,allocation_cohorts=allocation_cohorts,self_raw_site_analysis=self_rebuild,
        six_contact_candidate_rows=len(cases),all_main_figure_numeric_panels_reproduced=self_rebuild is not None,
        numerical_panel_coverage=['Figure 3a-c model scores','Extended Data 5a-b and Leu/Ile inset','Extended Data 6a-c, both cohorts and 1A/2A sensitivity','Extended Data 7a-b'],
        all_paper_panels_reproduced=False,remaining='All displayed statistical/model-score numerical panels are regenerated from bundled site/contact/atom records, including ED5 separation/volume/inset, ED6 cohort-specific sensitivity and ED7 scatter/allocation. Fresh model inference is a separate validated entry. Independent geometric contact annotation and Office artwork rendering are distinct stages, not missing statistical calculations.')
    write_json(output/'receipt.json',receipt);return receipt
