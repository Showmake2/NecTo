"""Rebuild all 16 native-channel contact magnitudes and shares from raw query arrays."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from .common import read,save,write_json,simple_plot

def signed_charge_table(data,output):
    import csv
    spec=importlib.util.spec_from_file_location('NecToChargeOriginalMath',data/'original_charge_stats.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    with (data/'signed_charge_raw_scores.csv').open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    meta,pairs,summary=api.summarize('direct',[r for r in raw if r['shell']=='direct'])
    assert len(pairs)==4
    fresh=pd.DataFrame(summary);known=read(data/'signed_charge_contacts.csv').query("shell == 'direct'")
    joined=fresh.merge(known,on=['shell','measure'],suffixes=('_new','_known'),validate='one_to_one')
    error=max(float(np.abs(joined[k+'_new']-joined[k+'_known']).max()) for k in ['cluster_balanced','cluster_bootstrap_025','cluster_bootstrap_975'])
    assert error<2e-12
    save(pd.DataFrame(pairs),output,'Supplementary_Table_1_direct_charge_pairs.csv')
    save(fresh,output,'Supplementary_Table_1_charge_summary.csv')
    return dict(direct_pairs=4,bootstrap=api.B,seed=api.SEED,maximum_reference_error=error)

def run(data_root:Path,output:Path,*,fresh_raw=None):
    data=Path(data_root)/'paper/result_04';output=Path(output);output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('NecToPaperShareMath',data/'original_aggregate_shares.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    steps=list(range(0,150001,10000))
    pairs=read(data/'paired_registry.csv.gz',dtype={'structure_id':str,'cluster_id':str})
    counts=read(data/'expected_counts.csv').set_index('class_id')
    raw=Path(fresh_raw) if fresh_raw is not None else data/'raw'
    magnitude_raw=raw if fresh_raw is not None else data/'raw_magnitude'
    tolerance=3e-5 if fresh_raw is not None else 2e-12
    shares,audit=api.load_steps(raw,steps)
    means,bands,coverage=api.aggregates(shares,pairs,counts,steps)
    known=read(data/'expected_shares.csv').set_index(['class_id','step'])
    fresh=means.set_index(['class_id','step'])
    err=float(np.abs(fresh.mean_contact-known.mean_contact).max())
    assert err<tolerance
    signed=[]
    for step in steps:
        with np.load(magnitude_raw/f'step{step:06d}.npz',allow_pickle=False) as z:
            order=np.argsort(z['query_index']);signed.append(np.abs(z['wt_signed'][order]))
    magnitudes=np.stack(signed,axis=1)
    mags,_,magcoverage=api.aggregates(magnitudes,pairs,counts,steps)
    target=read(data/'expected_magnitudes.csv').set_index(['class_id','step'])
    magerror=float(np.abs(mags.set_index(['class_id','step']).mean_contact-target.mean_contact).max())
    assert magerror<tolerance
    save(means,output,'native_contact_shares.csv');save(mags,output,'native_contact_magnitudes.csv')
    save(coverage,output,'contact_coverage.csv');save(bands,output,'share_simultaneous_intervals.csv')
    for cls,g in means.groupby('class_id'):
        simple_plot(g.assign(percent=100*g.mean_contact),'step',['percent'],output/f'{cls}_share.png','native partner atom contribution (%)')
    endpoints=means[means.step.eq(150000)][['class_id','n_contacts','n_structures','n_clusters','mean_contact']].to_dict('records')
    receipt=dict(result=4,execution='raw_query_reanalysis',model_forward=0,checkpoints=16,query_count=shares.shape[0],bootstrap=5000,share_max_error=err,magnitude_max_error=magerror,endpoints=endpoints,
        all_main_figure_numeric_panels_reproduced=True,numerical_panel_coverage=['Figure 4a-f','Supplementary Table 1 direct charge contacts'],all_paper_panels_reproduced=False,remaining='All six numerical contribution trajectories are rebuilt from raw queries, and Supplementary Table 1 is rebuilt from original signed charge scores. Re-running HBPLUS/PROBE/RING geometric annotation is a distinct stage. ED8 model-variant curves and paired endpoints are recalculated from per-background records in Result 2.')
    receipt['fresh_raw_input']=str(raw.resolve()) if fresh_raw is not None else None
    receipt['reference_tolerance']=tolerance
    receipt['supplementary_table_1']=signed_charge_table(data,output)
    write_json(output/'receipt.json',receipt);return receipt
