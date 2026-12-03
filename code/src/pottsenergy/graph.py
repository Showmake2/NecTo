"""Undirected coupling graph over the encoder's directed kNN neighbourhood.

The encoder emits a *directed* k-nearest-neighbour graph: ``E_idx[b,i,k]`` is
the k-th neighbour of residue ``i``.  A pseudo-likelihood only corresponds to a
self-consistent joint energy when the coupling graph is undirected, so the
coupling term is restricted to *mutual* neighbours -- pairs where each residue
appears in the other's neighbour list.

:func:`reciprocal_slot` finds, for every directed edge ``(i -> j)``, the slot
``k'`` such that ``E_idx[b,j,k'] == i``, or ``-1`` when no reverse edge exists.
It is implemented with a sort plus a binary search over the ``B*L*K`` edge keys
rather than an ``[B,L,L]`` incidence table, so its memory stays linear in the
number of edges and long chains do not blow up.
"""

from __future__ import annotations

import torch
from torch import Tensor


def reciprocal_slot(E_idx: Tensor) -> Tensor:
    """Slot of the reverse edge for every directed edge; ``-1`` when absent."""

    if E_idx.dim() != 3:
        raise ValueError(f"E_idx must be [B,L,K], got {tuple(E_idx.shape)}")
    batch, length, neighbours = E_idx.shape
    device = E_idx.device
    source = (
        torch.arange(length, device=device)
        .view(1, length, 1)
        .expand(batch, length, neighbours)
        .reshape(batch, -1)
        .to(torch.int64)
    )
    target = E_idx.reshape(batch, -1).to(torch.int64)
    forward_key = source * length + target
    reverse_key = target * length + source

    order = torch.argsort(forward_key, dim=1)
    sorted_key = torch.gather(forward_key, 1, order)
    position = torch.searchsorted(sorted_key, reverse_key).clamp(
        max=length * neighbours - 1
    )
    found = torch.gather(sorted_key, 1, position) == reverse_key
    original = torch.gather(order, 1, position)
    slot = torch.where(found, original % neighbours, torch.full_like(original, -1))
    return slot.reshape(batch, length, neighbours)


def edge_mask(E_idx: Tensor, slot: Tensor, mask: Tensor) -> Tensor:
    """Directed edges that carry a coupling: no self loop, mutual, both valid."""

    batch, length, neighbours = E_idx.shape
    index = torch.arange(length, device=E_idx.device).view(1, length, 1)
    not_self = E_idx != index
    mutual = slot >= 0
    neighbour_valid = (
        torch.gather(mask, 1, E_idx.reshape(batch, -1)).reshape(
            batch, length, neighbours
        )
        > 0
    )
    return not_self & mutual & neighbour_valid & (mask.unsqueeze(-1) > 0)


def gather_reverse(tensor: Tensor, E_idx: Tensor, slot: Tensor, keep: Tensor) -> Tensor:
    """Gather ``tensor`` at the reverse edge of every directed edge.

    ``tensor`` is ``[B,L,K,...]``; the reverse of edge ``(i,k)`` lives at flat
    edge index ``E_idx[i,k] * K + slot[i,k]``.  Entries without a reverse edge
    are zeroed so no stale value can carry gradient.
    """

    batch, length, neighbours = E_idx.shape
    trailing = tensor.shape[3:]
    flat = (E_idx.clamp(min=0) * neighbours + slot.clamp(min=0)).reshape(batch, -1)
    width = int(torch.tensor(trailing).prod().item()) if trailing else 1
    source = tensor.reshape(batch, length * neighbours, width)
    gathered = torch.gather(source, 1, flat.unsqueeze(-1).expand(-1, -1, width))
    gathered = gathered.reshape(batch, length, neighbours, *trailing)
    fill = keep.reshape(batch, length, neighbours, *([1] * len(trailing)))
    return torch.where(fill, gathered, torch.zeros_like(gathered))
