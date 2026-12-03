import numpy as np
def _helmert_basis(vocab: int) -> np.ndarray:
    """Match PottsEnergy's fixed orthonormal zero-sum basis exactly."""

    basis = np.zeros((vocab, vocab - 1), dtype=np.float64)
    for k in range(1, vocab):
        scale = 1.0 / np.sqrt(k * (k + 1))
        basis[:k, k - 1] = scale
        basis[k, k - 1] = -k * scale
    return basis