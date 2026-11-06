"""Zero-sum gauge by construction, via a fixed orthonormal basis.

The baseline heads fix the gauge by subtracting the amino-acid mean from the
generated tables.  That works but forces the whole head to fp32: bf16's
eight-bit mantissa puts the relative error of the mean subtraction near 1e-2,
which is larger than the couplings themselves.

Here the gauge is structural instead.  ``Q`` is a fixed ``[21,20]`` Helmert
basis with orthonormal columns and ``Qᵀ1 = 0``.  Writing

    f = Q g        (g in R^20)
    J = Q K Qᵀ     (K in R^{20x20})

gives ``J1 = QK(Qᵀ1) = 0`` and ``1ᵀJ = 0`` exactly, for free, in any precision:
there is no cancellation anywhere, only a fixed orthonormal mixing.  Three
consequences, all of them wins:

* no mean subtraction, so the head no longer needs fp32;
* the coupling generator emits 400 numbers instead of 441 (the zero-sum
  subspace of a 21x21 matrix is exactly 20x20 = 400-dimensional);
* the gauge tests become identities rather than tolerances.

The symmetrisation commutes with the basis --- ``(QKQᵀ)ᵀ = QKᵀQᵀ`` --- so the
reverse-edge average can be taken in ``K`` space, on 400 numbers instead of 441.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

VOCAB = 21
ZERO_SUM_DIM = VOCAB - 1


def helmert_basis(vocab: int = VOCAB, dtype=torch.float32) -> Tensor:
    """``[vocab, vocab-1]`` with orthonormal columns, every column summing to 0."""

    basis = torch.zeros(vocab, vocab - 1, dtype=dtype)
    for k in range(1, vocab):
        scale = 1.0 / (k * (k + 1)) ** 0.5
        basis[:k, k - 1] = scale
        basis[k, k - 1] = -k * scale
    return basis


class ZeroSumGauge(nn.Module):
    """Holds ``Q`` and lifts zero-sum coordinates to the 21-state axes."""

    def __init__(self, vocab: int = VOCAB) -> None:
        super().__init__()
        self.vocab = vocab
        self.register_buffer("Q", helmert_basis(vocab), persistent=False)

    def lift_field(self, g: Tensor) -> Tensor:
        """``[...,20] -> [...,21]`` with the amino-acid axis summing to zero."""

        return g @ self.Q.t().to(g.dtype)

    def rows(self, state: Tensor) -> Tensor:
        """``Q[state]``: the 20-vector attached to each chosen amino acid."""

        return self.Q.to(dtype=torch.float32)[state]

    def couple_at(self, K: Tensor, neighbour_state: Tensor) -> Tensor:
        """``J_ij(., s_j)`` as ``[B,L,K,21]`` without ever forming ``[...,21,21]``.

        ``J[:, b] = Q K Q[b, :]ᵀ``, so one contraction with the neighbour's row
        of ``Q`` and one lift is enough.  The full table is 21x larger and is
        never needed by the pseudo-likelihood.
        """

        q_row = self.rows(neighbour_state).to(K.dtype)           # [B,L,K,20]
        reduced = torch.einsum("blkmn,blkn->blkm", K, q_row)     # [B,L,K,20]
        return self.lift_field(reduced)                          # [B,L,K,21]

    def full(self, K: Tensor) -> Tensor:
        """Full ``[...,21,21]``; tests and export only, never in training."""

        Q = self.Q.to(K.dtype)
        return torch.einsum("am,...mn,bn->...ab", Q, K, Q)
