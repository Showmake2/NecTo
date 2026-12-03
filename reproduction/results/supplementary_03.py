"""ED5 per-site candidate separation and Leu/Ile contrasts, from raw 20-state sites."""
import numpy as np
import pandas as pd
from .common import read,save

def run(data,source,rsa,api,out,strict=True):
    keys=['protein_id','position',*api.SITE_IDENTITY];columns=['h_'+aa for aa in api.AA_ORDER]
    raw=read(source,usecols=keys+['cluster_id','phi_rad','psi_rad']+columns)
    rs=read(rsa,usecols=keys+['rsa','model_eligible','native_complete'])
    sites=raw.merge(rs[rs.model_eligible.eq(1)],on=keys,validate='one_to_one')
    assert len(sites)==len(raw)
    sites=sites.dropna(subset=['rsa','phi_rad','psi_rad'])
    sites=sites[sites.native_complete.eq(1)&(sites.rsa.le(.05)|sites.rsa.ge(.25))].copy()
    sites['environment']=np.where(sites.rsa.le(.05),'buried','surface')
    for angle in ['phi','psi']:sites[angle]=((np.degrees(sites[angle+'_rad'])+180)%360//30).astype(int)
    h=sites[columns].to_numpy(copy=True);h-=h.mean(axis=1,keepdims=True);sites[columns]=h
    sites['site_gap']=(np.sort(h,axis=1)@(2*np.arange(20)-19))/190
    group=sites.groupby(['protein_id','chain_index','phi','psi','environment'],sort=True)
    counts=group.size().unstack('environment').dropna();weights=counts.min(axis=1)
    assert int(counts.buried.sum())==47171 and int(counts.surface.sum())==83061
    means=group[columns+['site_gap']].mean()
    def collapse(environment):
        m=means.xs(environment,level='environment').loc[counts.index]
        return m.mul(weights,axis=0).groupby('protein_id').sum().div(weights.groupby('protein_id').sum(),axis=0)
    core,surface=collapse('buried'),collapse('surface')
    blocks=sites[['protein_id','cluster_id']].drop_duplicates().set_index('protein_id').loc[core.index,'cluster_id']
    assert len(core)==756 and blocks.nunique()==557
    points=pd.DataFrame(dict(sequence_block=blocks,surface_gap=surface.site_gap,buried_gap=core.site_gap)).reset_index()
    expected=read(data/'self/expected_structure_gaps.csv')
    merged=points.merge(expected,on='protein_id',suffixes=('_new','_known'),validate='one_to_one')
    error=max(float(np.abs(merged[k+'_new']-merged[k+'_known']).max()) for k in ['surface_gap','buried_gap'])
    if strict:assert error<2e-12
    save(points,out,'ED5a_structure_candidate_separation.csv')
    c=core[columns].mean().to_numpy();s=surface[columns].mean().to_numpy();i,j=np.triu_indices(20,k=1)
    diff=(surface[columns]-core[columns]).to_numpy()
    lo,hi=api.component_bootstrap(diff[:,i]-diff[:,j],blocks.to_numpy(),2000,20261124)
    pairs=pd.DataFrame(dict(candidate_1=np.array(list(api.AA_ORDER))[i],candidate_2=np.array(list(api.AA_ORDER))[j],buried_h1_minus_h2=c[i]-c[j],surface_h1_minus_h2=s[i]-s[j],change_surface_minus_buried=(s-c)[i]-(s-c)[j],change_pointwise_95_low=lo,change_pointwise_95_high=hi))
    expected_pairs=read(data/'self/candidate_pairs.csv')
    for field in pairs.columns[2:]:error=max(error,float(np.abs(pairs[field]-expected_pairs[field]).max()))
    if strict:assert error<2e-12
    save(pairs,out,'ED5_candidate_pair_contrasts.csv')
    volume=read(data/'self/expected_volume_means.csv')
    volume['buried_mean']=c;volume['surface_mean']=s
    save(volume,out,'ED5b_volume_and_candidate_means.csv')
    leu=pd.DataFrame(dict(buried=core.h_L-core.h_I,surface=surface.h_L-surface.h_I));leu['surface_minus_buried']=leu.surface-leu.buried
    lo,hi=api.component_bootstrap(leu.to_numpy(),blocks.to_numpy(),2000,20261124)
    save(pd.DataFrame(dict(environment=leu.columns,Leu_minus_Ile=leu.mean().to_numpy(),pointwise_95_low=lo,pointwise_95_high=hi)),out,'ED5b_Leu_Ile_inset.csv')
    gap=surface.site_gap-core.site_gap;lo,hi=api.component_bootstrap(gap.to_numpy()[:,None],blocks.to_numpy(),2000,20261124)
    return dict(structures=756,sequence_blocks=557,structures_buried_gap_above_surface=int((gap<0).sum()),mean_surface_minus_buried=float(gap.mean()),ci_low=float(lo[0]),ci_high=float(hi[0]),candidate_pairs=190,maximum_reference_error=error)
