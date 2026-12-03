"""Explicit fixed-g1 adaptation of owning ProteinMPNN ProteinFeatures.forward.

Only neighbor selection is overridden. All 25 RBF channels, positional encoding,
trainable edge_embedding and norm_edges are evaluated anew in this forward.
No monkeypatch, no cross-update neural cache, no C/A/B neighbor replenishment.
"""
import torch


def features_on_common_graph(features, x, valid, residue_idx, chain_idx,
                             neighbors, common_geometry_mask):
    if features.augment_eps != 0:
        raise ValueError("noise must already be applied exactly once")
    b, l = valid.shape
    if neighbors.dtype != torch.long or neighbors.shape[:2] != (b, l):
        raise ValueError("common_E_idx must be int64[B,L,K]")
    if neighbors.shape[-1] != min(features.top_k, l):
        raise ValueError("common graph must retain owning g1 neighbor count")
    if common_geometry_mask.shape != valid.shape:
        raise ValueError("common_geometry_mask[B,L] required for x0 distances")
    if bool(((neighbors < 0) | (neighbors >= l)).any()):
        raise ValueError("common neighbor index out of range")
    delta1, delta2 = x[:, :, 1] - x[:, :, 0], x[:, :, 2] - x[:, :, 1]
    cb = (-0.58273431 * torch.cross(delta1, delta2, dim=-1)
          + 0.56802827 * delta1 - 0.54067466 * delta2 + x[:, :, 1])
    ca, n, carbon, oxygen = x[:, :, 1], x[:, :, 0], x[:, :, 2], x[:, :, 3]
    pair_mask = common_geometry_mask[:, None].float() * common_geometry_mask[:, :, None].float()
    dense = pair_mask * ((ca[:, None] - ca[:, :, None]).square().sum(-1) + 1e-6).sqrt()
    dense = dense + (1 - pair_mask) * dense.max(-1, keepdim=True).values
    distances = dense.gather(2, neighbors)
    if not bool(torch.isfinite(distances).all()):
        raise ValueError("nonfinite common x0/g1 distances")
    pairs = ((n, n), (carbon, carbon), (oxygen, oxygen), (cb, cb),
             (ca, n), (ca, carbon), (ca, oxygen), (ca, cb),
             (n, carbon), (n, oxygen), (n, cb), (cb, carbon),
             (cb, oxygen), (oxygen, carbon), (n, ca), (carbon, ca),
             (oxygen, ca), (cb, ca), (carbon, n), (oxygen, n), (cb, n),
             (carbon, cb), (oxygen, cb), (carbon, oxygen))
    channels = [features._rbf(distances)]
    channels.extend(features._get_rbf(left, right, neighbors) for left, right in pairs)
    offset = (residue_idx[:, :, None] - residue_idx[:, None, :]).gather(2, neighbors)
    same_chain = (chain_idx[:, :, None] == chain_idx[:, None, :]).long().gather(2, neighbors)
    positional = features.embeddings(offset.long(), same_chain)
    edge = features.norm_edges(features.edge_embedding(torch.cat((positional, *channels), -1)))
    return edge, neighbors
