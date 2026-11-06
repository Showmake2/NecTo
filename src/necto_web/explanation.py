"""Auditable fixed-table score decomposition, not a causal explanation."""
import math
import torch
from .canonical import component_scores
from .engine import ALPHABET, build_item, collate, make_context, to_device

def table_terms(output, native, mutant, partner):
    """Canonical FP64 zero-sum-gauge terms. Each undirected edge appears once."""
    from pottsenergy.cim.pottsenergy_adapter import _helmert_basis
    device=output['field'].device
    native=torch.as_tensor(native,device=device,dtype=torch.long)
    mutant=torch.as_tensor(mutant,device=device,dtype=torch.long)
    field=output['field'][0].double()*output['mask'][0,:,None]
    ids=torch.arange(len(native),device=device)
    fields=(field[ids,mutant]-field[ids,native]).cpu().tolist()
    neighbors=output['E_idx'][0]
    source=ids[:,None].expand_as(neighbors)
    affected=mutant!=native
    keep=output['edge_keep'][0]&(source<neighbors)&(affected[:,None]|affected[neighbors])
    edges=[]
    if keep.any():
        left=source[keep];right=neighbors[keep];reverse=output['slot'][0][keep]
        k=.5*(output['K'][0][keep].double()+output['K'][0,right,reverse].double().transpose(-1,-2))
        basis=torch.from_numpy(_helmert_basis(field.shape[-1])).to(device)
        value=torch.einsum('pi,pij,pj->p',basis[mutant[left]],k,basis[mutant[right]])-torch.einsum('pi,pij,pj->p',basis[native[left]],k,basis[native[right]])
        edges=[(i,j,v) for i,j,v in zip(left.cpu().tolist(),right.cpu().tolist(),value.cpu().tolist())]
    reference=float(component_scores(output,0,mutant[None],native,partner)['complex'][0])
    total=math.fsum(fields)+math.fsum(v for _,_,v in edges)
    if not math.isclose(total,reference,rel_tol=1e-10,abs_tol=1e-9):
        raise ValueError('The canonical decomposition did not reconcile.')
    return fields,edges,reference

def allocate(fields,edges):
    """Equal endpoint allocation; field stays on its own residue."""
    pair=[0.]*len(fields)
    for i,j,value in edges:
        pair[i]+=value/2
        pair[j]+=value/2
    return [f+p for f,p in zip(fields,pair)],pair

@torch.inference_mode()
def explain(engine,structure,request,candidate):
    item,residues=build_item(structure,request)
    lookup={r['id']:i for i,r in enumerate(residues)}
    changes={lookup[m['residue_id']]:ALPHABET.index(m['mutant']) for m in candidate['mutations']}
    native_score=engine.score(item,[changes],request['task'])[0]
    if not math.isclose(native_score,candidate['score'],rel_tol=1e-6,abs_tol=1e-5):
        raise ValueError('The candidate could not be reproduced; rerun the screen before explaining it.')
    recomputed_native_score=native_score
    native_score=float(candidate['score'])
    n=len(residues); components={}; fields=[0.]*n; pair=[0.]*n; pair_map={}
    def context(label,sub,global_ids,local_changes,coefficient):
        if not local_changes:
            components[label]={'score':0.,'coefficient':coefficient,'per_residue':[0.]*n}
            return
        batch=to_device(collate([sub]),engine.device)
        targets=torch.zeros_like(batch['mask']);targets[0,list(local_changes)]=True
        full=engine.model(make_context(batch,targets),return_full=True)['full']
        mutant=sub['S'].clone()
        for p,a in local_changes.items():mutant[p]=a
        f,e,score=table_terms(full,sub['S'],mutant,sub['partner'])
        total,p=allocate(f,e);mapped=[0.]*n
        for local,g in enumerate(global_ids):
            mapped[g]=total[local]
            fields[g]+=coefficient*f[local];pair[g]+=coefficient*p[local]
        for a,b,v in e:
            i,j=sorted((global_ids[a],global_ids[b]))
            entry=pair_map.setdefault((i,j),{'complex':0.,'partner_a':0.,'partner_b':0.})
            entry[label]+=v
        components[label]={'score':score,'coefficient':coefficient,'per_residue':mapped}
    context('complex',item,list(range(n)),changes,1.)
    if request['task']=='ppi':
        for p,label in ((0,'partner_a'),(1,'partner_b')):
            ids=(item['partner']==p).nonzero().flatten()
            inverse={int(g):i for i,g in enumerate(ids)}
            local={inverse[g]:a for g,a in changes.items() if g in inverse}
            sub={k:v[ids].clone() for k,v in item.items() if isinstance(v,torch.Tensor)}
            sub['chain_id']='partner'
            context(label,sub,ids.tolist(),local,-1.)
    sign=1 if request['direction']=='increase' else -1
    rows=[]
    for i,r in enumerate(residues):
        entry=dict(residue_id=r['id'],chain=r['chain'],number=r['number'],insertion=r['icode'],
                   residue=r['aa'],label=f"{r['chain'].strip() or '_'}:{r['aa']}{r['number']}{r['icode']}",
                   mutated=i in changes,mutant=ALPHABET[changes[i]] if i in changes else None,
                   field=fields[i],pair=pair[i],total=fields[i]+pair[i],
                   objective_contribution=sign*(fields[i]+pair[i]))
        entry.update({label:components.get(label,{}).get('per_residue',[0.]*n)[i] for label in ('complex','partner_a','partner_b')})
        rows.append(entry)
    edges=[]
    for (i,j),v in pair_map.items():
        total=v['complex']-v['partner_a']-v['partner_b']
        edges.append(dict(left=residues[i]['id'],right=residues[j]['id'],
                          left_label=rows[i]['label'],right_label=rows[j]['label'],
                          total=total,objective_contribution=sign*total,
                          cross_partner=bool(item['partner'][i]!=item['partner'][j]),**v))
    total=math.fsum(r['total'] for r in rows)
    residual=native_score-total
    tolerance=1e-4+1e-5*abs(native_score)
    if abs(residual)>tolerance:
        raise ValueError('Decomposition differs from the native score beyond numerical tolerance.')
    rows.sort(key=lambda r:(-abs(r['total']),r['residue_id']))
    edges.sort(key=lambda r:-abs(r['total']))
    return dict(candidate_rank=candidate['rank'],mutation=candidate['mutation'],task=request['task'],
        scoring_mode='ddg_conditional_fp32' if request['task']=='ddg' else 'ppi_regraph_partners_fp64',
        direction=request['direction'],native_score=native_score,recomputed_native_score=recomputed_native_score,decomposed_score=total,
        rounding_residual=residual,reconciled=True,reconciliation_tolerance=tolerance,
        positive_sum=math.fsum(max(0,r['total']) for r in rows),
        negative_sum=math.fsum(min(0,r['total']) for r in rows),
        components={k:{'score':v['score'],'coefficient':v['coefficient']} for k,v in components.items()},
        residues=rows,pairs=edges,structure_sha256=structure['sha256'],identity=engine.identity,
        method='Fixed masked context; canonical FP64 zero-sum-gauge field and undirected pair deltas',
        allocation='Each pair contribution is split equally between its two endpoints. Local fields stay on their residue.',
        sign_convention='Positive increases the NecTo score; negative decreases it. Colors follow this score sign, including for a decrease objective.',
        limitations='An algebraic explanation of this model score, not a causal attribution of encoder inputs or an experimentally established mechanism. Contributions depend on the fixed gauge and endpoint allocation. Zero does not imply biological irrelevance. The input structure is not a relaxed mutant structure.',
        precision='Canonical terms use FP64. The displayed residual retains any difference from the original stability FP32 conditional readout; PPI retains its canonical FP64 readout.')
