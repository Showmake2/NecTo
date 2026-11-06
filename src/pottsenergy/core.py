"""Shared PottsEnergy constants, upstream loader, and training loss."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor



VOCAB = 21
UNKNOWN = 20
PROTEINMPNN_COMMIT = "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57"


def official_proteinmpnn_module(source_dir: str | Path | None = None):
    """Import the pinned official ProteinMPNN source without copying it."""

    if not source_dir:
        source_dir = Path(__file__).resolve().parents[1] / "necto" / "_vendor" / "proteinmpnn"
    source_dir = Path(source_dir).resolve()
    source = source_dir / "protein_mpnn_utils.py"
    if not source.is_file():
        raise FileNotFoundError(f"official ProteinMPNN source not found: {source}")
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    module = importlib.import_module("protein_mpnn_utils")
    if Path(module.__file__).resolve() != source:
        raise RuntimeError(f"protein_mpnn_utils resolved elsewhere: {module.__file__}")
    return module


def pottsenergy_loss(
    model: Any,
    out: dict[str, Tensor],
    sequence: Tensor,
    *,
    w_masked: float = 0.3,
    w_reg: float = 1e-4,
    mask_rate: float = 0.15,
    objective: str = "pl",
    thin_power: float = 1.0,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Pseudo-likelihood plus partial-context loss and coupling regularization."""

    valid = out["mask"] > 0
    logits = model.pl_logits(out, sequence)
    loss_pl = torch.nn.functional.cross_entropy(logits[valid], sequence[valid])

    if objective == "anyorder":
        rate = torch.rand(
            sequence.shape[0], 1, device=sequence.device, generator=generator
        )
        if thin_power != 1.0:
            rate = rate.pow(thin_power)
        draw = torch.rand(sequence.shape, device=sequence.device, generator=generator)
        dropped = (draw >= rate) & valid
    elif objective == "pl":
        draw = torch.rand(sequence.shape, device=sequence.device, generator=generator)
        dropped = (draw < mask_rate) & valid
    else:
        raise ValueError(f"unknown objective {objective!r}")

    if bool(dropped.any()):
        keep = (~dropped).to(out["field"].dtype)
        masked_logits = model.gen_logits(out, sequence, context_keep=keep)
        loss_masked = torch.nn.functional.cross_entropy(
            masked_logits[dropped], sequence[dropped]
        )
    else:
        loss_masked = logits.new_zeros(())

    loss_reg = model.reg_term(out)
    loss = loss_pl + w_masked * loss_masked + w_reg * loss_reg
    with torch.no_grad():
        predicted = logits[..., :UNKNOWN].argmax(-1)
        target = valid & (sequence != UNKNOWN)
        recovery = (predicted[target] == sequence[target]).float().mean()
    return {
        "loss": loss,
        "pl": loss_pl.detach(),
        "masked": loss_masked.detach(),
        "reg": loss_reg.detach(),
        "recovery": recovery,
    }

