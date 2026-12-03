"""Full-atom loading, explicit observation masks and block target sampling."""
from pathlib import Path
import hashlib
import torch

from .atoms import element_table, encode_sequence


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_chain(path, chain_id=None, *, include_unknown=False):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    x = payload["xyz"].float()
    s = encode_sequence(payload["seq"])
    if x.shape != (len(s), 14, 3) or payload["mask"].shape != (len(s), 14):
        raise ValueError(f"Expected RosettaFold atom14 payload: {path}")
    chemical = element_table()[s] > 0
    observed = payload["mask"].bool() & x.isfinite().all(-1) & chemical
    valid = observed[:, :4].all(-1)
    if not include_unknown:
        valid = valid & (s < 20)
    x = torch.where(observed[..., None], x, torch.zeros_like(x))
    return dict(X=x[:, :4].clone(), X14=x, S=s, atom_mask=observed,
                mask=valid, chain_id=chain_id or Path(path).stem)


def collate(items):
    if not items:
        raise ValueError("Empty batch")
    b, n = len(items), max(len(x["S"]) for x in items)
    result = dict(X=torch.zeros(b,n,4,3), X14=torch.zeros(b,n,14,3),
        S=torch.full((b,n),20,dtype=torch.long), atom_mask=torch.zeros(b,n,14,dtype=torch.bool),
        mask=torch.zeros(b,n,dtype=torch.bool),
        residue_idx=torch.arange(n)[None].expand(b,-1).clone(),
        chain_idx=torch.ones(b,n,dtype=torch.long), chain_ids=[x["chain_id"] for x in items])
    for row,item in enumerate(items):
        length=len(item["S"])
        for key in ["X","X14","S","atom_mask","mask"]:
            result[key][row,:length]=item[key]
    if all("site" in item for item in items):
        result["site"] = torch.zeros(b,n,items[0]["site"].shape[-1])
        for row,item in enumerate(items): result["site"][row,:len(item["S"])]=item["site"]
    return result


def make_context(batch, targets):
    """Remove target information BEFORE any coordinate or graph featurization.

    Answers are deliberately absent from the returned object. In particular,
    neither hidden atom presence, chemistry, nor coordinates survive here.
    The backbone-only valid-residue mask is supplied independently of targets.
    """
    valid=batch["mask"].bool()
    targets=targets.bool()
    if targets.shape != valid.shape or (targets & ~valid).any() or not targets.any(-1).all():
        raise ValueError("Each chain needs nonempty valid targets")
    visible=valid & ~targets
    seq=torch.where(visible,batch["S"],torch.full_like(batch["S"],20))
    elements=element_table().to(seq.device)[seq][...,4:]
    atom_visible=batch["atom_mask"][...,4:].bool() & visible[...,None] & (elements>0)
    xyz=batch["X14"][...,4:,:]
    atom_visible=atom_visible & xyz.isfinite().all(-1)
    xyz=torch.where(atom_visible[...,None],xyz,torch.zeros_like(xyz))
    elements=torch.where(atom_visible,elements,torch.zeros_like(elements))
    context=dict(backbone=batch["X"],valid=valid,targets=targets,visible=visible,
        sequence=seq,sidechain_coordinates=xyz,atom_visible=atom_visible,elements=elements,
        residue_idx=batch["residue_idx"],chain_idx=batch["chain_idx"])
    if "site" in batch: context["site"]=batch["site"]
    return context


def sample_targets(batch, kind, seed, k_neighbors=48):
    """CPU RNG independent of model RNG. Pairs prefer nonlocal reciprocal contacts."""
    valid=batch["mask"].detach().cpu().bool()
    ca=batch["X"][:,:,1].detach().cpu()
    generator=torch.Generator().manual_seed(int(seed))
    targets=torch.zeros_like(valid)
    for row in range(len(valid)):
        sites=valid[row].nonzero().flatten()
        if not len(sites): raise ValueError("Chain has no valid residues")
        order=sites[torch.randperm(len(sites),generator=generator)]
        if kind=="all": chosen=sites
        elif kind=="single": chosen=order[:1]
        elif kind=="pair":
            if len(sites)<2: raise ValueError("Pair requires two residues")
            distances=torch.cdist(ca[row,sites],ca[row,sites])
            idx=distances.topk(min(k_neighbors,len(sites)),largest=False).indices
            graph=torch.zeros_like(distances,dtype=torch.bool).scatter_(1,idx,True)
            graph=graph & graph.T & ~torch.eye(len(sites),dtype=torch.bool)
            contact=graph & (distances<10.) & ((sites[:,None]-sites[None,:]).abs()>2)
            pairs=torch.triu(contact if contact.any() else graph,diagonal=1).nonzero()
            if not len(pairs): raise ValueError("No reciprocal target pair")
            pair=pairs[torch.randint(len(pairs),(1,),generator=generator).item()]
            chosen=sites[pair]
        elif kind=="block":
            fraction=.15+.35*torch.rand((),generator=generator).item()
            chosen=order[:max(2,round(len(sites)*fraction))]
        else: raise ValueError(kind)
        targets[row,chosen]=True
    return targets.to(batch["mask"].device)


def to_device(batch, device):
    return {key:value.to(device) if isinstance(value,torch.Tensor) else value for key,value in batch.items()}
