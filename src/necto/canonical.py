import torch
_BASES = {}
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