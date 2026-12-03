"""Canonical PottsEnergy architecture used by the paper.

The migrated project intentionally exposes one model: a ProteinMPNN structure
encoder followed by zero-sum Potts fields, factored reciprocal couplings, and
two fixed physical field descriptors. Historical architecture-search branches
remain in the read-only source repositories and are not part of this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.utils.checkpoint as checkpointing
from torch import Tensor, nn

from .core import official_proteinmpnn_module
from .gauge import ZERO_SUM_DIM, ZeroSumGauge
from .graph import edge_mask, gather_reverse, reciprocal_slot


@dataclass
class PottsEnergyConfig:
    """Configuration for the single supported PottsEnergy architecture."""

    encoder_type: str = "pottsenergy"
    k_neighbors: int = 48
    augment_eps: float = 0.2
    dropout: float = 0.1
    n_layers: int = 4
    grad_checkpoint: bool = True
    hidden_dim: int = 110
    rank: int = 12
    d_aa: int = 32
    physics_field: bool = True
    coupling_cutoff: float = 0.0
    coupling: str = "factored"
    local_hidden: bool = False
    source_dir: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PottsEnergyConfig":
        """Load the canonical config, accepting only the frozen checkpoint alias."""

        normalized = dict(payload)
        legacy_encoder = normalized.pop("arm", None)
        if "encoder_type" not in normalized and legacy_encoder is not None:
            normalized["encoder_type"] = (
                "pottsenergy" if legacy_encoder == "SCALE" else legacy_encoder
            )
        known = cls.__dataclass_fields__
        unknown = sorted(set(normalized).difference(known))
        if unknown:
            raise TypeError(f"unsupported PottsEnergy configuration keys: {unknown}")
        config = cls(**normalized)
        if config.encoder_type != "pottsenergy":
            raise ValueError(
                f"unsupported encoder_type {config.encoder_type!r}; expected 'pottsenergy'"
            )
        if config.coupling != "factored":
            raise ValueError("PottsEnergy requires the factored coupling readout")
        if config.local_hidden:
            raise ValueError("PottsEnergy does not use a hidden prediction head")
        return config


class FieldHead(nn.Module):
    """Map encoded sites to zero-sum amino-acid fields."""

    def __init__(self, width: int, gauge: ZeroSumGauge) -> None:
        super().__init__()
        self.gauge = gauge
        self.net = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, ZERO_SUM_DIM),
        )

    def forward(self, node_state: Tensor, mask: Tensor) -> Tensor:
        reduced = self.net(node_state.float())
        return self.gauge.lift_field(reduced) * mask.unsqueeze(-1).float()


class FactoredCouplingHead(nn.Module):
    """Produce reciprocal reduced-coordinate Potts couplings."""

    def __init__(
        self,
        width: int,
        gauge: ZeroSumGauge,
        rank: int = 12,
        d_aa: int = 32,
    ) -> None:
        super().__init__()
        self.gauge = gauge
        self.rank = rank
        self.d_aa = d_aa
        self.embedding = nn.Parameter(
            torch.randn(ZERO_SUM_DIM, d_aa) / math.sqrt(d_aa)
        )
        self.left = nn.Linear(width, rank * d_aa, bias=False)
        self.right = nn.Linear(width, rank * d_aa, bias=False)
        nn.init.normal_(self.left.weight, std=0.02)
        nn.init.normal_(self.right.weight, std=0.02)

    def tables(
        self,
        edge_state: Tensor,
        neighbours: Tensor,
        reciprocal: Tensor,
        keep: Tensor,
    ) -> Tensor:
        batch, length, n_neighbours, _ = edge_state.shape
        shape = (batch, length, n_neighbours, self.rank, self.d_aa)
        embedding = self.embedding.float()
        left = torch.einsum(
            "ad,nlkrd->nlkra", embedding, self.left(edge_state.float()).view(*shape)
        )
        right = torch.einsum(
            "cd,nlkrd->nlkrc", embedding, self.right(edge_state.float()).view(*shape)
        )
        reduced = torch.einsum("nlkra,nlkrc->nlkac", left, right)
        reduced = reduced / math.sqrt(self.rank)
        reverse = gather_reverse(reduced, neighbours, reciprocal, keep)
        reduced = 0.5 * (reduced + reverse.transpose(-1, -2))
        return reduced * keep[..., None, None]


_HYDROPHOBICITY = {
    "A": 0.31,
    "R": -1.01,
    "N": -0.60,
    "D": -0.77,
    "C": 1.54,
    "Q": -0.22,
    "E": -0.64,
    "G": 0.00,
    "H": 0.13,
    "I": 1.80,
    "L": 1.70,
    "K": -0.99,
    "M": 1.23,
    "F": 1.79,
    "P": 0.72,
    "S": -0.04,
    "T": 0.26,
    "W": 2.25,
    "Y": 0.96,
    "V": 1.22,
}
_VOLUME = {
    "A": 88.6,
    "R": 173.4,
    "N": 114.1,
    "D": 111.1,
    "C": 108.5,
    "Q": 143.8,
    "E": 138.4,
    "G": 60.1,
    "H": 153.2,
    "I": 166.7,
    "L": 166.7,
    "K": 168.6,
    "M": 162.9,
    "F": 189.9,
    "P": 112.7,
    "S": 89.0,
    "T": 116.1,
    "W": 227.8,
    "Y": 193.6,
    "V": 140.0,
}
_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
SASA_CB_COLUMN = 4
NB10_COLUMN = 1
SASA_RADII = (1.55, 1.70, 1.70, 1.52, 1.90)
SASA_PROBE = 1.4


def _property_table(values: dict[str, float]) -> Tensor:
    raw = torch.tensor(
        [values.get(amino_acid, 0.0) for amino_acid in _ALPHABET[:20]],
        dtype=torch.float32,
    )
    standardized = (raw - raw.mean()) / raw.std()
    return torch.cat([standardized, torch.zeros(1)])


class PhysicsField(nn.Module):
    """Add fixed hydrophobic-exposure and volume-packing field shapes."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("hydro", _property_table(_HYDROPHOBICITY))
        self.register_buffer("volume", _property_table(_VOLUME))
        self.scale = nn.Parameter(torch.tensor([0.5, 0.5]))

    def forward(self, site: Tensor) -> Tensor:
        exposure = site[..., SASA_CB_COLUMN].unsqueeze(-1)
        packing = site[..., NB10_COLUMN].unsqueeze(-1)
        return (
            self.scale[0] * self.hydro * exposure
            + self.scale[1] * self.volume * packing
        )


def virtual_cb(coordinates: Tensor) -> Tensor:
    """Return ProteinMPNN's virtual C-beta coordinate."""

    b = coordinates[:, :, 1, :] - coordinates[:, :, 0, :]
    c = coordinates[:, :, 2, :] - coordinates[:, :, 1, :]
    a = torch.cross(b, c, dim=-1)
    return (
        -0.58273431 * a
        + 0.56802827 * b
        - 0.54067466 * c
        + coordinates[:, :, 1, :]
    )


def residue_frames(coordinates: Tensor) -> Tensor:
    """Build a right-handed N-CA-C frame for each residue."""

    nitrogen, alpha_carbon, carbon = coordinates[:, :, 0:3].unbind(2)
    first = torch.nn.functional.normalize(
        carbon - alpha_carbon, dim=-1, eps=1e-6
    )
    direction = nitrogen - alpha_carbon
    second = torch.nn.functional.normalize(
        direction - (direction * first).sum(-1, keepdim=True) * first,
        dim=-1,
        eps=1e-6,
    )
    third = torch.cross(first, second, dim=-1)
    return torch.stack([first, second, third], dim=-1)


def _pairwise_distance(left: Tensor, right: Tensor) -> Tensor:
    """Compute stable fp32 Euclidean distances without matrix expansion."""

    return torch.cdist(
        left, right, compute_mode="donot_use_mm_for_euclid_dist"
    )


def _sphere_points(
    count: int = 64,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    index = torch.arange(count, device=device, dtype=dtype) + 0.5
    phi = torch.acos(1.0 - 2.0 * index / count)
    theta = math.pi * (1.0 + 5.0**0.5) * index
    return torch.stack(
        [theta.cos() * phi.sin(), theta.sin() * phi.sin(), phi.cos()], dim=-1
    )


@torch.no_grad()
def backbone_sasa(
    coordinates: Tensor,
    mask: Tensor,
    n_points: int = 64,
    n_neighbours: int = 40,
) -> Tensor:
    """Estimate whole-residue and virtual-C-beta solvent-accessible area."""

    batch, length = mask.shape
    device = coordinates.device
    dtype = torch.float32
    cb = virtual_cb(coordinates)
    positions = torch.cat(
        [coordinates[:, :, :4, :], cb.unsqueeze(2)], dim=2
    ).to(dtype)
    positions = positions.reshape(batch, length * 5, 3)
    radii = torch.tensor(SASA_RADII, device=device, dtype=dtype) + SASA_PROBE
    radii = radii.repeat(length).unsqueeze(0).expand(batch, -1).clone()
    alive = mask.to(dtype).repeat_interleave(5, dim=1)
    radii = radii * alive
    positions = positions + (1.0 - alive).unsqueeze(-1) * 1.0e4

    points = _sphere_points(n_points, device=device, dtype=dtype)
    frames = residue_frames(coordinates).to(dtype)
    local_points = torch.einsum("blij,pj->blpi", frames, points)
    all_points = local_points.unsqueeze(2).expand(
        batch, length, 5, n_points, 3
    )
    all_points = all_points.reshape(batch, length * 5, n_points, 3)

    total = positions.shape[1]
    take = min(n_neighbours, total - 1)
    area = torch.zeros(batch, total, device=device, dtype=dtype)
    step = max(1, 8192 // max(n_points, 1))
    for start in range(0, total, step):
        stop = min(start + step, total)
        centre = positions[:, start:stop]
        distances = _pairwise_distance(centre, positions)
        self_index = torch.arange(start, stop, device=device)
        self_index = self_index.view(1, -1, 1).expand(batch, stop - start, 1)
        distances.scatter_(2, self_index, float("inf"))
        indices = distances.topk(take, dim=2, largest=False).indices
        neighbour_positions = torch.gather(
            positions.unsqueeze(1).expand(batch, stop - start, total, 3),
            2,
            indices.unsqueeze(-1).expand(batch, stop - start, take, 3),
        )
        neighbour_radii = torch.gather(
            radii.unsqueeze(1).expand(batch, stop - start, total), 2, indices
        )
        probes = (
            centre.unsqueeze(2)
            + radii[:, start:stop, None, None] * all_points[:, start:stop]
        )
        probe_distances = (
            probes.unsqueeze(3) - neighbour_positions.unsqueeze(2)
        ).norm(dim=-1)
        exposed = (probe_distances >= neighbour_radii.unsqueeze(2)).all(dim=3)
        exposed = exposed.to(dtype).mean(dim=2)
        area[:, start:stop] = (
            4.0 * math.pi * radii[:, start:stop] ** 2 * exposed
        )
    per_atom = area.reshape(batch, length, 5)
    output = torch.stack([per_atom.sum(-1), per_atom[..., 4]], dim=-1)
    return output * mask.to(dtype).unsqueeze(-1)


@torch.no_grad()
def site_descriptors(coordinates: Tensor, mask: Tensor) -> Tensor:
    """Return the 13 residue-identity-independent site descriptors."""

    dtype = torch.float32
    valid_sites = mask.to(dtype)
    cb = virtual_cb(coordinates).to(dtype)
    ca = coordinates[:, :, 1, :].to(dtype)
    pairwise = _pairwise_distance(cb, cb)
    valid_pairs = valid_sites.unsqueeze(1) * valid_sites.unsqueeze(2)
    counts = [
        ((pairwise < radius).to(dtype) * valid_pairs).sum(-1) - valid_sites
        for radius in (8.0, 10.0, 12.0)
    ]

    outward = torch.nn.functional.normalize(cb - ca, dim=-1, eps=1e-6)
    relative = ca.unsqueeze(1) - ca.unsqueeze(2)
    side = torch.einsum("blkc,blc->blk", relative.transpose(1, 2), outward)
    within = (
        (_pairwise_distance(ca, ca) < 13.0).to(dtype) * valid_pairs
    )
    hse_up = (within * (side > 0).to(dtype)).sum(-1) - valid_sites
    hse_down = (within * (side <= 0).to(dtype)).sum(-1)

    nitrogen = coordinates[:, :, 0, :].to(dtype)
    carbon = coordinates[:, :, 2, :].to(dtype)

    def dihedral(p0: Tensor, p1: Tensor, p2: Tensor, p3: Tensor) -> Tensor:
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1_normalized = torch.nn.functional.normalize(b1, dim=-1, eps=1e-6)
        v = b0 - (b0 * b1_normalized).sum(-1, keepdim=True) * b1_normalized
        w = b2 - (b2 * b1_normalized).sum(-1, keepdim=True) * b1_normalized
        return torch.atan2(
            (torch.cross(b1_normalized, v, dim=-1) * w).sum(-1),
            (v * w).sum(-1),
        )

    phi = torch.nn.functional.pad(
        dihedral(carbon[:, :-1], nitrogen[:, 1:], ca[:, 1:], carbon[:, 1:]),
        (1, 0),
    )
    psi = torch.nn.functional.pad(
        dihedral(nitrogen[:, :-1], ca[:, :-1], carbon[:, :-1], nitrogen[:, 1:]),
        (0, 1),
    )
    links = (ca[:, 1:] - ca[:, :-1]).norm(dim=-1)
    plausible = ((links - 3.8).abs() < 1.0).to(dtype)
    adjacent_valid = plausible * valid_sites[:, :-1] * valid_sites[:, 1:]
    valid_previous = torch.nn.functional.pad(adjacent_valid, (1, 0))
    valid_next = torch.nn.functional.pad(adjacent_valid, (0, 1))

    sasa_whole, sasa_cb = backbone_sasa(coordinates, mask).unbind(-1)
    centre = (
        (cb * valid_sites.unsqueeze(-1)).sum(1, keepdim=True)
        / valid_sites.sum(1).clamp(min=1)[:, None, None]
    )
    radial = (cb - centre).norm(dim=-1)
    scale = (
        (radial * valid_sites).sum(1, keepdim=True)
        / valid_sites.sum(1, keepdim=True).clamp(min=1)
    )
    features = torch.stack(
        [
            counts[0] / 10.0,
            counts[1] / 15.0,
            counts[2] / 20.0,
            sasa_whole / 60.0,
            sasa_cb / 30.0,
            hse_up / 15.0,
            hse_down / 15.0,
            phi.sin() * valid_previous,
            phi.cos() * valid_previous,
            psi.sin() * valid_next,
            psi.cos() * valid_next,
            radial / scale.clamp(min=1e-3),
            torch.ones_like(radial),
        ],
        dim=-1,
    )
    return features * valid_sites.unsqueeze(-1)


def coupling_support(
    coordinates: Tensor,
    neighbours: Tensor,
    keep: Tensor,
    cutoff: float,
) -> Tensor:
    """Optionally restrict Potts couplings to a virtual-C-beta distance."""

    if cutoff <= 0:
        return keep
    cb = virtual_cb(coordinates)
    distances = _pairwise_distance(cb, cb)
    edge_distances = torch.gather(distances, 2, neighbours)
    return keep & (edge_distances <= cutoff)


class PottsEnergy(nn.Module):
    """Structure-conditioned, gauge-fixed Potts energy model."""

    def __init__(self, config: PottsEnergyConfig) -> None:
        super().__init__()
        self.config = config
        official = official_proteinmpnn_module(config.source_dir)
        self._gather_nodes = official.gather_nodes
        self.gauge = ZeroSumGauge()
        width = config.hidden_dim
        self.features = official.ProteinFeatures(
            width,
            width,
            top_k=config.k_neighbors,
            augment_eps=config.augment_eps,
        )
        self.W_e = nn.Linear(width, width, bias=True)
        self.node_init = nn.Parameter(torch.zeros(width))
        self.layers = nn.ModuleList(
            official.EncLayer(width, width * 2, dropout=config.dropout)
            for _ in range(config.n_layers)
        )
        # The canonical configuration fixes these retired optional heads off,
        # but inference helpers still inspect their public attributes when
        # materializing fields and couplings directly from ``encode`` output.
        self.field_view = 0
        self.site_basis = None
        self.hidden_head = None
        self.gen_field_head = None
        self.gen_coupling_head = None
        self.field_head = FieldHead(width, self.gauge)
        self.physics_field = PhysicsField() if config.physics_field else None
        self.coupling_head = FactoredCouplingHead(
            width, self.gauge, config.rank, config.d_aa
        )

    def parameter_counts(self) -> dict[str, int]:
        def count(module: nn.Module | None) -> int:
            return 0 if module is None else sum(
                parameter.numel() for parameter in module.parameters()
            )

        encoder = (
            count(self.features)
            + count(self.W_e)
            + count(self.layers)
            + self.node_init.numel()
        )
        field = count(self.field_head) + count(self.physics_field)
        coupling = count(self.coupling_head)
        head_total = field + coupling
        return {
            "encoder": encoder,
            "field": field,
            "coupling": coupling,
            "hidden": 0,
            "lambda": 0,
            "generative": 0,
            "head_total": head_total,
            "total": encoder + head_total,
        }

    def encode(
        self,
        coordinates: Tensor,
        mask: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        edges, neighbours = self.features(
            coordinates, mask, residue_index, chain_index
        )
        batch, length, _, _ = edges.shape
        edge_state = self.W_e(edges)
        node_state = (
            self.node_init.to(edges.dtype).view(1, 1, -1)
            .expand(batch, length, -1)
            * mask.unsqueeze(-1)
        )
        attend = mask.unsqueeze(-1) * self._gather_nodes(
            mask.unsqueeze(-1), neighbours
        ).squeeze(-1)
        use_checkpoint = self.config.grad_checkpoint and self.training
        for layer in self.layers:
            if use_checkpoint:
                node_state, edge_state = checkpointing.checkpoint(
                    layer,
                    node_state,
                    edge_state,
                    neighbours,
                    mask,
                    attend,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                node_state, edge_state = layer(
                    node_state, edge_state, neighbours, mask, attend
                )
        return node_state, edge_state, neighbours

    def forward(
        self,
        coordinates: Tensor,
        mask: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
    ) -> dict[str, Tensor]:
        node_state, edge_state, neighbours = self.encode(
            coordinates, mask, residue_index, chain_index
        )
        reciprocal = reciprocal_slot(neighbours)
        keep = edge_mask(neighbours, reciprocal, mask)
        keep = coupling_support(
            coordinates, neighbours, keep, self.config.coupling_cutoff
        )
        field = self.field_head(node_state, mask)
        if self.physics_field is not None:
            site = site_descriptors(coordinates, mask).to(node_state.dtype)
            field = field + self.physics_field(site) * mask.unsqueeze(-1).to(field.dtype)
        return {
            "field": field,
            "K": self.coupling_head.tables(
                edge_state, neighbours, reciprocal, keep
            ),
            "E_idx": neighbours,
            "slot": reciprocal,
            "edge_keep": keep,
            "mask": mask,
        }

    @staticmethod
    def _neighbour_states(output: dict[str, Tensor], sequence: Tensor) -> Tensor:
        batch, length, n_neighbours = output["E_idx"].shape
        return torch.gather(
            sequence, 1, output["E_idx"].reshape(batch, -1)
        ).reshape(batch, length, n_neighbours)

    def pairwise_term(
        self,
        output: dict[str, Tensor],
        sequence: Tensor,
        context_keep: Tensor | None,
    ) -> Tensor:
        batch, length, n_neighbours = output["E_idx"].shape
        coupling = self.gauge.couple_at(
            output["K"], self._neighbour_states(output, sequence)
        )
        coupling = coupling * output["edge_keep"].unsqueeze(-1)
        if context_keep is not None:
            neighbours_kept = torch.gather(
                context_keep, 1, output["E_idx"].reshape(batch, -1)
            ).reshape(batch, length, n_neighbours)
            coupling = coupling * neighbours_kept.unsqueeze(-1)
        return coupling.sum(dim=2)

    def pl_logits(
        self,
        output: dict[str, Tensor],
        sequence: Tensor,
        context_keep: Tensor | None = None,
    ) -> Tensor:
        return output["field"] + self.pairwise_term(
            output, sequence, context_keep
        )

    def gen_logits(
        self,
        output: dict[str, Tensor],
        sequence: Tensor,
        context_keep: Tensor | None = None,
    ) -> Tensor:
        return self.pl_logits(output, sequence, context_keep)

    def pl_logit_parts(
        self, output: dict[str, Tensor], sequence: Tensor
    ) -> dict[str, Tensor]:
        field = output["field"]
        coupling = self.pairwise_term(output, sequence, None)
        hidden = torch.zeros_like(field)
        return {
            "field": field,
            "coupling": coupling,
            "hidden": hidden,
            "full": field + coupling,
        }

    def energy(self, output: dict[str, Tensor], sequence: Tensor) -> Tensor:
        batch, length, n_neighbours = output["E_idx"].shape
        site = torch.gather(
            output["field"], 2, sequence.unsqueeze(-1)
        ).squeeze(-1)
        site = site * output["mask"]
        coupling = self.gauge.couple_at(
            output["K"], self._neighbour_states(output, sequence)
        )
        selected = torch.gather(
            coupling,
            3,
            sequence[..., None, None].expand(batch, length, n_neighbours, 1),
        ).squeeze(-1)
        score = site.sum(1) + 0.5 * (
            selected * output["edge_keep"]
        ).sum((1, 2))
        return -score

    @staticmethod
    def reg_term(output: dict[str, Tensor]) -> Tensor:
        keep = output["edge_keep"][..., None, None]
        denominator = keep.sum().clamp(min=1.0) * ZERO_SUM_DIM**2
        return (output["K"].pow(2) * keep).sum() / denominator


POTTSENERGY_MODEL_CONFIG: dict[str, Any] = {
    "encoder_type": "pottsenergy",
    "n_layers": 4,
    "hidden_dim": 110,
    "local_hidden": False,
    "coupling": "factored",
    "rank": 12,
    "d_aa": 32,
    "physics_field": True,
}


def build_pottsenergy(**overrides: Any) -> PottsEnergy:
    """Build the canonical paper model with optional size/runtime overrides."""

    return PottsEnergy(
        PottsEnergyConfig.from_dict({**POTTSENERGY_MODEL_CONFIG, **overrides})
    )
