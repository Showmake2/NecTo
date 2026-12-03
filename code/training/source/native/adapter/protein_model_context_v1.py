"""Allowlist-only D1 protein_adapter_v2 -> singleton-batched R1 context.

No metadata, provenance, charge/aromatic cache, native hidden atom count or
supervision buffer is passed to the encoder. RF atom14 slot order is preserved.
"""
import numpy as np
import torch

SCHEMA = "NecTo_protein_adapter_v2_RF_atom14"
INPUT_FIELDS = frozenset(("sequence", "node_mask", "target_mask", "backbone_xyz", "backbone_mask", "chain_idx", "residue_idx", "peptide_edge_index", "atom14_xyz", "atom14_mask", "atom14_z", "atom14_charge", "atom14_charge_known", "atom14_aromatic", "atom14_aromatic_known"))
CONTEXT_FIELDS = frozenset(("backbone", "valid", "targets", "visible", "sequence", "sidechain_coordinates", "atom_visible", "elements", "residue_idx", "chain_idx", "chain_breaks", "backbone_mask"))


def integer(value, shape, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iu" or a.shape != shape:
        raise ValueError("invalid integer shape/type: " + name)
    return torch.from_numpy(a.astype(np.int64, copy=True))


def boolean(value, shape, name):
    a = np.asarray(value)
    if a.dtype.kind != "b" or a.shape != shape:
        raise ValueError("invalid bool shape/type: " + name)
    return torch.from_numpy(a.copy())


def coordinates(value, shape, name):
    a = np.asarray(value)
    if a.dtype.kind != "f" or a.shape != shape:
        raise ValueError("invalid coordinate shape/type: " + name)
    return torch.from_numpy(a.astype(np.float32, copy=True))


def topology_breaks(edges, chain, valid):
    """Only explicit linear peptide adjacency, never native AA or SC geometry."""
    n = len(chain)
    pairs = set()
    for a, b in edges.tolist():
        if not 0 <= a < n or not 0 <= b < n or a == b:
            raise ValueError("invalid peptide topology endpoint")
        if chain[a] != chain[b]:
            raise ValueError("cross-chain peptide topology cannot be silently accepted")
        if not bool(valid[a]) or not bool(valid[b]):
            raise ValueError("peptide topology includes an invalid backbone node")
        if abs(a-b) != 1:
            raise ValueError("nonadjacent peptide topology cannot be represented by linear chain_breaks")
        pairs.add((min(a,b), max(a,b)))
    breaks = torch.ones(n, dtype=torch.bool)
    for i in range(1, n):
        breaks[i] = bool(chain[i] != chain[i-1]) or (i-1, i) not in pairs
    return breaks


def to_model_context(adapted):
    """Return {context,labels,targets,audit}; labels/targets are encoder-external.

    labels: full readout buffer, 0..19 on known valid sites, -1 unknown/invalid;
    targets: masked target labels only, -1 elsewhere. Returned tensors are copies.
    Context input sequence maps both adapter UNK21 and MASK22 to network20.
    """
    if adapted.get("schema") != SCHEMA:
        raise ValueError("only audited RF-order protein_adapter_v2 is supported")
    inputs = adapted["inputs"]
    if set(inputs) != INPUT_FIELDS:
        raise ValueError("protein input allowlist differs")
    n = np.asarray(inputs["sequence"]).shape
    if len(n) != 1 or n[0] <= 0:
        raise ValueError("nonempty unbatched protein input required")
    n = n[0]
    sequence = integer(inputs["sequence"], (n,), "sequence")
    if bool((~(((sequence >= 0) & (sequence < 20)) | (sequence == 21) | (sequence == 22))).any()):
        raise ValueError("adapter sequence must use AA0..19/UNK21/MASK22")
    valid = boolean(inputs["node_mask"], (n,), "node_mask")
    target = boolean(inputs["target_mask"], (n,), "target_mask")
    if not bool(target.any()) or bool((target & ~valid).any()) or not torch.equal(sequence == 22, target):
        raise ValueError("invalid target mask or MASK22 does not match targets")
    supervision = integer(adapted["targets"], (n,), "targets")
    if bool(((supervision[target] < 0) | (supervision[target] >= 20)).any()) or bool((supervision[~target] != -1).any()):
        raise ValueError("target-only 20AA supervision required outside encoder")
    backbone = coordinates(inputs["backbone_xyz"], (n,4,3), "backbone_xyz")
    bbmask = boolean(inputs["backbone_mask"], (n,4), "backbone_mask")
    if not bool(torch.isfinite(backbone[bbmask & valid[:,None]]).all()):
        raise ValueError("nonfinite observed backbone")
    # Invalid nodes may retain observed=true/NaN in the raw representation.
    # Clear every coordinate/mask before encoding; NaN * 0 is never relied on.
    bbmask = bbmask & valid[:,None]
    backbone = torch.where(bbmask[...,None], backbone, 0.)
    # Independently agree with adapter_v2's target-free frame-valid node mask.
    bb64 = backbone.double()
    a, b = bb64[:,0]-bb64[:,1], bb64[:,2]-bb64[:,1]
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    sine = torch.linalg.cross(a,b).norm(dim=-1)/(na*nb).clamp_min(1e-30)
    good = bbmask.all(-1) & backbone.isfinite().all(-1).all(-1) & (na>1e-6) & (nb>1e-6) & (sine>1e-6)
    if not torch.equal(good, valid):
        raise ValueError("node_mask differs from allowed observed backbone/frame contract")
    chain = integer(inputs["chain_idx"], (n,), "chain_idx")
    residue = integer(inputs["residue_idx"], (n,), "residue_idx")
    raw_edges = np.asarray(inputs["peptide_edge_index"])
    if raw_edges.ndim != 2 or raw_edges.shape[1] != 2:
        raise ValueError("peptide topology requires E x 2")
    edges = integer(raw_edges, raw_edges.shape, "peptide_edge_index")
    breaks = topology_breaks(edges, chain, valid)
    xyz = coordinates(inputs["atom14_xyz"], (n,14,3), "atom14_xyz")[:,4:]
    observed = boolean(inputs["atom14_mask"], (n,14), "atom14_mask")[:,4:]
    z = integer(inputs["atom14_z"], (n,14), "atom14_z")[:,4:]
    known = (sequence >= 0) & (sequence < 20)
    visible = valid & ~target & known
    must_be_cleared = valid & ~visible
    if bool(observed[must_be_cleared].any()) or bool((z[must_be_cleared] != 0).any()) or bool((xyz[must_be_cleared] != 0).any()):
        raise ValueError("target/unknown/invalid sidechain was not completely cleared upstream")
    observed = observed & visible[:,None]
    if not bool(torch.isfinite(xyz[observed]).all()):
        raise ValueError("nonfinite observed sidechain")
    allowed_z = (z == 6) | (z == 7) | (z == 8) | (z == 16)
    if bool((observed & ~allowed_z).any()):
        raise ValueError("observed sidechain element outside C/N/O/S")
    element = torch.zeros_like(z)
    for atomic_number, model_type in ((6,1),(7,2),(8,3),(16,4)):
        element[z == atomic_number] = model_type
    element = torch.where(observed, element, 0)
    xyz = torch.where(observed[...,None], xyz, 0.)
    network_sequence = torch.where(visible, sequence, 20)
    context = dict(backbone=backbone[None], valid=valid[None], targets=target[None], visible=visible[None],
        sequence=network_sequence[None], sidechain_coordinates=xyz[None], atom_visible=observed[None], elements=element[None],
        residue_idx=residue[None], chain_idx=chain[None], chain_breaks=breaks[None], backbone_mask=bbmask[None])
    if set(context) != CONTEXT_FIELDS:
        raise AssertionError("R1 context allowlist changed")
    labels = torch.where(valid & known, sequence, -1)
    labels[target] = supervision[target]
    return dict(context=context, labels=labels[None], targets=supervision[None],
        audit=dict(schema="NecTo_D1_to_R1_context_v1", protein_nodes=n, targets=int(target.sum()),
            unknown_backbone_nodes=int((valid & (sequence==21)).sum()), observed_sidechain_atoms=int(observed.sum()),
            chain_breaks=int(breaks.sum()), backbone_retained_by_mask=True, labels_external_to_encoder=True,
            unused_inputs=["atom14_charge","atom14_charge_known","atom14_aromatic","atom14_aromatic_known"],
            topology_policy="explicit adjacent peptide edges; no SC/identity/author-number continuity inference"))
