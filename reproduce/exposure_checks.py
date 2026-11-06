"""Reaggregate the current Figure 2d-f from saved complete-background metrics.

Input: the existing Result 2 exposure_per_background_with_strata.csv.
No inference, sampling-trace reconstruction or alignment search is performed.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

SOURCES=[('MegaScale','MegaScale'),('FireProt_author_single','FireProt (single)'),('FireProt_direct','FireProt (other)'),('GeoStab','GeoStab'),('PTMul','PTMul'),('ThermoMutDB','ThermoMutDB')]

def audit(src,out):
    src=Path(src);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ex=pd.read_csv(src/'exposure_per_background_with_strata.csv',float_precision='round_trip')
    ex=ex[(ex.method=='NecTo')&ex.SPCC.notna()&(ex.n>2)].copy()
    assert len(ex)==805 and ex.n.sum()==368275
    assert ex.same_input_sampled.isin([False,True]).all()
    ex['num']=ex.n*ex.SPCC
    ex['source_group']=np.where(ex.family.eq('MegaScale'),'MegaScale','Other sources')
    for col in ['same_input_sampled','block','homology_bin']:
        assert ex.groupby('context')[col].nunique().le(1).all()
    def protein_rows(keys):
        return ex.groupby(keys+['context'],as_index=False).agg(num=('num','sum'),n=('n','sum'),sampled=('same_input_sampled','first'),block=('block','first'),homology_bin=('homology_bin','first')).assign(SPCC=lambda a:a.num/a.n)
    d=protein_rows(['source_group']);e=protein_rows([])
    assert len(d)==466 and len(e)==465
    rows=[]
    for (source,sampled),g in d.groupby(['source_group','sampled'],sort=False):
        rows.append(dict(panel='d',group=source,sampled=bool(sampled),proteins=len(g),n=int(g.n.sum()),weighted_mean=float(g.num.sum()/g.n.sum())))
    for homology,g in e.groupby('homology_bin',sort=False):
        rows.append(dict(panel='e',group=homology,sampled=None,proteins=len(g),n=int(g.n.sum()),weighted_mean=float(g.num.sum()/g.n.sum())))
    summary=pd.DataFrame(rows)
    expected={('MegaScale',True):.735,('MegaScale',False):.657,('Other sources',True):.410,('Other sources',False):.475}
    for key,val in expected.items():
        row=summary[(summary.panel=='d')&(summary['group']==key[0])&(summary.sampled==key[1])].iloc[0]
        assert round(row.weighted_mean,3)==val
    effects=[];groups=[]
    for source,label in SOURCES:
        g=ex[ex.family==source];a=g[g.same_input_sampled];b=g[~g.same_input_sampled]
        assert len(a)>0 and len(b)>0
        ka,kb=a.block.nunique(),b.block.nunique()
        difference=float(a.num.sum()/a.n.sum()-b.num.sum()/b.n.sum())
        eligible=min(ka,kb)>=10
        low=high=np.nan
        if eligible:
            frames=[]
            for flag in [False,True]:
                z=g[g.same_input_sampled==flag].groupby('block').agg(num=('num','sum'),den=('n','sum'))
                z.columns=[f'{c}_{flag}' for c in z.columns];frames.append(z)
            arr=pd.concat(frames,axis=1).fillna(0).to_numpy();rng=np.random.default_rng(20261028);u=[];v=[]
            for _ in range(20):
                t=arr[rng.integers(0,len(arr),size=(250,len(arr)))].sum(axis=1)
                good=(t[:,1]>0)&(t[:,3]>0)
                u.extend(t[good,0]/t[good,1]);v.extend(t[good,2]/t[good,3])
            u=np.asarray(u);v=np.asarray(v)
            low,high=np.quantile(v-u,[.025,.975])
            assert len(u)==5000 and low<0<high
            for flag,draws in [(False,u),(True,v)]:
                t=g[g.same_input_sampled==flag];ci=np.quantile(draws,[.025,.975])
                groups.append(dict(source=source,label=label,sampled=flag,weighted_mean=float(t.num.sum()/t.n.sum()),CI025=float(ci[0]),CI975=float(ci[1]),proteins=int(t.context.nunique()),blocks=int(t.block.nunique()),n=int(t.n.sum())))
        effects.append(dict(source=source,label=label,sampled_proteins=int(a.context.nunique()),not_sampled_proteins=int(b.context.nunique()),sampled_blocks=int(ka),not_sampled_blocks=int(kb),difference=difference,CI025=float(low) if eligible else np.nan,CI975=float(high) if eligible else np.nan,shown_in_current_figure=eligible))
    assert len(groups)==8 and sum(x['shown_in_current_figure'] for x in effects)==4
    for name,frame in [('d_protein_points.csv',d),('e_protein_points.csv',e),('exposure_plotted_means.csv',summary),('f_group_weighted_means_and_CI.csv',pd.DataFrame(groups)),('f_source_exposure_effects.csv',pd.DataFrame(effects))]:
        frame.to_csv(out/name,index=False)
    record=dict(status='passed',eligible_backgrounds=805,effective_observations=368275,d_source_protein_points=466,e_unique_protein_points=465,f_source_groups=8,f_shown_sources=4,bootstrap_resamples=5000,bootstrap_seed=20261028,uncertainty='Joint related-protein block draws within source; marginal group and sampled-minus-unsampled intervals derived from the same draws. Current Figure 2f plots group means only; contrast CIs are source data.',scope='Saved exposure strata and per-background metrics reaggregated. No new model scoring, training-trace reconstruction or sequence alignment.')
    (out/'exposure_audit.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    return record

def run(data,out):
    """data: data/results/result_02; out: result_02/current_manuscript."""
    return audit(data,out)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(audit(a.data,a.output),indent=2))
