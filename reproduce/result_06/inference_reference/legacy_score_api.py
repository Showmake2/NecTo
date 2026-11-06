"""Exact score-function extraction from the frozen original source."""
import re,time
from collections import defaultdict
import numpy as np
import torch
from proteinpotts.atoms import ALPHABET
from proteinpotts.data import collate,make_context,to_device
from proteinpotts.upstream import load_upstream
COMPONENTS=['complex','field','interface','intra','epistasis','interface_epistasis','additive']
_BASES={}
def parse_mutations(text,reference):
    result=[]
    for token in str(text).split(':'):
        match=re.fullmatch(r'([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])',token)
        if not match:raise ValueError(f'Unsupported substitution {token}')
        wt,pos,mut=match.groups();pos=int(pos)-1
        if not 0<=pos<len(reference) or reference[pos]!=wt:raise ValueError(f'WT mismatch {token}')
        result.append((pos,ALPHABET.index(mut)))
    result.sort()
    if len({p for p,a in result})!=len(result):raise ValueError('Repeated declared position')
    return tuple(result)


def compact_scores(model,out,row,sites,states,native):
    """Evaluate only target fields and undirected target edges, in float64.

    No expansion of the 20**k candidate space is required. This is exactly the
    direct energy difference in this output table, not a path approximation.
    """
    device=out['field'].device
    sites=torch.as_tensor(sites,device=device,dtype=torch.long)
    states=torch.as_tensor(states,device=device,dtype=torch.long)
    native=native.to(device)
    fields=out['field'][row,sites].double()
    reference=fields[torch.arange(len(sites),device=device),native[sites]].sum()
    score=fields.gather(1,states.T).sum(0)-reference
    neighbors=out['E_idx'][row];source=torch.arange(len(neighbors),device=device)[:,None].expand_as(neighbors)
    keep=out['edge_keep'][row]&(source<neighbors)
    if keep.any():
        left=source[keep];right=neighbors[keep]
        position=torch.full((len(native),),-1,device=device,dtype=torch.long)
        position[sites]=torch.arange(len(sites),device=device)
        if (position[left]<0).any() or (position[right]<0).any():raise ValueError('Edge outside fixed target set')
        q=model.base.gauge.Q.double();coupling=out['K'][row][keep].double()
        ql=q[states[:,position[left]]];qr=q[states[:,position[right]]]
        mutant=torch.einsum('vpi,pij,vpj->v',ql,coupling,qr)
        wild=torch.einsum('pi,pij,pj->',q[native[left]],coupling,q[native[right]])
        score=score+mutant-wild
    return torch.where((states==native[sites]).all(-1),torch.zeros_like(score),score)


@torch.inference_mode()
def score_variants(model,item,texts,reference,device,max_tokens=4096,max_batch=32,progress=None):
    variants=[parse_mutations(t,reference) for t in texts]
    groups=defaultdict(list)
    for index,variant in enumerate(variants):groups[tuple(p for p,a in variant)].append(index)
    keys=sorted(groups);result=np.empty(len(variants),dtype=np.float64)
    if 'site' not in item:
        item['site']=load_upstream().site_descriptors(item['X'][None].to(device),item['mask'][None].to(device).float())[0].cpu()
    batch_size=max(1,min(max_batch,max_tokens//len(reference)))
    started=time.monotonic();last=started
    for start in range(0,len(keys),batch_size):
        part=keys[start:start+batch_size];batch=to_device(collate([item]*len(part)),device)
        targets=torch.zeros_like(batch['mask'])
        for row,sites in enumerate(part):targets[row,list(sites)]=True
        output=model(make_context(batch,targets))
        for row,sites in enumerate(part):
            indices=groups[sites]
            # Bound matrix evaluation for unusually large repeated target sets.
            for begin in range(0,len(indices),2048):
                chosen=indices[begin:begin+2048]
                states=[[a for p,a in variants[i]] for i in chosen]
                values=compact_scores(model,output,row,sites,states,item['S'])
                result[chosen]=values.cpu().numpy()
        if progress and time.monotonic()-last>15:
            progress(dict(contexts_done=min(start+batch_size,len(keys)),contexts_total=len(keys),seconds=time.monotonic()-started))
            last=time.monotonic()
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite stability predictions')
    orders=np.asarray([sum(a!=int(item['S'][p]) for p,a in v) for v in variants])
    return result,orders,len(keys)

def subunit_item(item,partner):
    ids=(item['partner']==partner).nonzero().flatten()
    if not len(ids):raise ValueError('Empty binding partner')
    result={key:value[ids].clone() for key,value in item.items() if isinstance(value,torch.Tensor) and key!='site'}
    result['chain_id']=item['chain_id']+f'_partner{partner}'
    return result,ids


def component_scores(output,row,states,native,partner):
    """Canonical FP64 field and undirected pair deltas in one fixed table.

    Reciprocal averaging and the analytic Helmert basis match the existing
    PottsEnergy PPI export, including its precision convention.
    """
    device=output['field'].device
    native=torch.as_tensor(native,device=device,dtype=torch.long)
    states=torch.as_tensor(states,device=device,dtype=torch.long)
    partner=torch.as_tensor(partner,device=device,dtype=torch.long)
    field=output['field'][row].double()*output['mask'][row,:,None]
    field_delta=(field.gather(1,states.T)-field.gather(1,native[:,None])).sum(0)
    zero=torch.zeros(len(states),device=device,dtype=torch.float64)
    interface=zero.clone();intra=zero.clone();epi=zero.clone();interface_epi=zero.clone()
    neighbors=output['E_idx'][row]
    source=torch.arange(len(native),device=device)[:,None].expand_as(neighbors)
    affected=(states!=native).any(0)
    keep=output['edge_keep'][row]&(source<neighbors)&(affected[:,None]|affected[neighbors])
    if keep.any():
        left=source[keep];right=neighbors[keep]
        reverse=output['slot'][row][keep]
        coupling=.5*(output['K'][row][keep].double()+output['K'][row,right,reverse].double().transpose(-1,-2))
        vocab=field.shape[-1];key=(str(device),vocab)
        if key not in _BASES:
            from pottsenergy.cim.pottsenergy_adapter import _helmert_basis
            _BASES[key]=torch.from_numpy(_helmert_basis(vocab)).to(device)
        basis=_BASES[key]
        l,r=basis[states[:,left]],basis[states[:,right]]
        wl,wr=basis[native[left]],basis[native[right]]
        delta=torch.einsum('vpi,pij,vpj->vp',l,coupling,r)-torch.einsum('pi,pij,pj->p',wl,coupling,wr)
        cross=partner[left]!=partner[right]
        interface=delta[:,cross].sum(1);intra=delta[:,~cross].sum(1)
        cycle=torch.einsum('vpi,pij,vpj->vp',l-wl,coupling,r-wr)
        epi=cycle.sum(1);interface_epi=cycle[:,cross].sum(1)
    complete=field_delta+interface+intra
    return dict(complex=complete,field=field_delta,interface=interface,intra=intra,
        epistasis=epi,interface_epistasis=interface_epi,additive=complete-epi)


@torch.inference_mode()
def score_changes(model,item,changes,device,max_tokens=2048,max_batch=8):
    """All effective mutation sites share one target-hidden structural table."""
    groups=defaultdict(list)
    for i,change in enumerate(changes):
        effective={p:a for p,a in change.items() if a!=int(item['S'][p])}
        groups[tuple(sorted(effective))].append((i,effective))
    result={key:np.zeros(len(changes),dtype=np.float64) for key in COMPONENTS}
    keys=sorted(k for k in groups if k)
    if 'site' not in item:
        item['site']=load_upstream().site_descriptors(item['X'][None].to(device),item['mask'][None].to(device).float())[0].cpu()
    count=max(1,min(max_batch,max_tokens//len(item['S'])))
    for begin in range(0,len(keys),count):
        part=keys[begin:begin+count];batch=to_device(collate([item]*len(part)),device)
        targets=torch.zeros_like(batch['mask'])
        for row,sites in enumerate(part):targets[row,list(sites)]=True
        full=model(make_context(batch,targets),return_full=True)['full']
        for row,sites in enumerate(part):
            group=groups[sites];states=item['S'][None].repeat(len(group),1)
            for i,(_,change) in enumerate(group):
                for site,aa in change.items():states[i,site]=aa
            values=component_scores(full,row,states,item['S'],item['partner'])
            indices=[i for i,_ in group]
            for key in result:result[key][indices]=values[key].cpu().numpy()
    if any(not np.isfinite(values).all() for values in result.values()):raise FloatingPointError('Nonfinite PPI energy')
    return result

