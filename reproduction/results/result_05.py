"""Recalculate Figure 5 atom attribution sums from original WT/Mut channels."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
from .common import read,save,write_json

THREE=dict(zip('ACDEFGHIKLMNPQRSTVWY',['Ala','Cys','Asp','Glu','Phe','Gly','His','Ile','Lys','Leu','Met','Asn','Pro','Gln','Arg','Ser','Thr','Val','Trp','Tyr']))

def run(data_root:Path,output:Path):
    data=Path(data_root)/'paper/result_05';output=Path(output);output.mkdir(parents=True,exist_ok=True)
    ci2=read(data/'ci2/folding_atoms.csv');pcna=read(data/'pcna/partner_atoms.csv')
    assert np.allclose(ci2.wt-ci2.mutant,ci2.contribution,rtol=0,atol=2e-12)
    assert np.allclose(pcna.wt-pcna.mutant,pcna.contribution,rtol=0,atol=2e-12)
    b=ci2[ci2.variant.eq('D55G')].copy();c=pcna[pcna.name.eq('TS145/146RR')].copy()
    assert len(b)==100 and len(c)==280 and set(c['copy'])=={'B','D'}
    b['residue_name']=b.residue.map(THREE)+b.number.astype(str)
    c['residue_name']=c.partner_res.map(THREE)+c.partner_number.astype(str)
    ranking=[]
    for label,frame,divisor in [('b',b,1),('c',c,2)]:
        grouped=frame.groupby(['residue_name','atom_name'],sort=True)[['wt','mutant','contribution']].sum()/divisor
        grouped=grouped.rename(columns={'contribution':'wt_minus_mutant'}).reset_index().rename(columns={'residue_name':'residue','atom_name':'atom'})
        grouped['case']=label;ranking.append(grouped)
    ranking=pd.concat(ranking,ignore_index=True)
    known=read(data/'expected_atom_ranking.csv')
    compare=known.merge(ranking,on=['case','residue','atom'],validate='one_to_one',suffixes=('_known','_new'),how='outer',indicator=True)
    assert compare._merge.eq('both').all(),compare[compare._merge.ne('both')].to_dict('records')
    error=max(float(np.abs(compare[k+'_known']-compare[k+'_new']).max()) for k in ['wt','mutant','wt_minus_mutant'])
    assert error<2e-12
    ranking=ranking.sort_values(['case','wt_minus_mutant'],ascending=[True,False]);save(ranking,output,'atom_ranking.csv')
    raw_scores=read(data/'ci2/folding_scores.csv').set_index('variant').score
    sums=ci2.groupby('variant').contribution.sum()
    assert np.allclose(sums,raw_scores.reindex(sums.index),rtol=0,atol=2e-12)
    pscore=read(data/'pcna/score_by_variant.csv').set_index('name')
    psums=pcna.groupby(['name','copy']).contribution.sum().unstack()
    assert np.allclose(psums.B,pscore.score_B.reindex(psums.index),rtol=0,atol=2e-12)
    assert np.allclose(psums.D,pscore.score_D.reindex(psums.index),rtol=0,atol=2e-12)
    save(psums.assign(mean=(psums.B+psums.D)/2).reset_index(),output,'pcna_variant_score_closure.csv')
    stored=json.loads((data/'web/native_result.json').read_bytes())['report']
    website=pd.DataFrame(stored['rows'])
    assert len(website)==74 and np.allclose(website.wt-website.mutant,website.delta,rtol=0,atol=2e-12)
    assert abs(math.fsum(website.delta)-stored['score'])<2e-12
    h44=website[website.number.eq(44)&website.atom_name.eq('O')&website.chain.eq('A')]
    assert len(h44)==1
    save(website,output,'website_AB_atom_terms.csv')
    receipt=dict(result=5,execution='raw_atom_channel_reanalysis',model_forward=0,atom_max_error=error,ci2_D55G_score=float(b.contribution.sum()),pcna_double_score_mean=float(c.contribution.sum()/2),website_S146R_chain_A_score=float(website.delta.sum()),website_His44_O=h44[['wt','mutant','delta']].iloc[0].to_dict(),website_context='A/B-only WT structure; different from A/C/E trimer examples',all_main_figure_numeric_panels_reproduced=True,all_paper_panels_reproduced=False,remaining='New structural rendering and model-forward parity are separate from this numerical replay; original experimental assays are cited, not repeated.')
    write_json(output/'receipt.json',receipt);return receipt
