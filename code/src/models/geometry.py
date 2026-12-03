"""NecTo v3 target-free site geometry; no candidate side-chain placement.

The slow occlusion reference is FP64 and uses the exact same fixed directions,
radii and <= boundary as the chunked implementation. These are explicit v1
implementation choices requiring contract pins, not measured side-chain SASA.
"""
import math
from typing import Tuple

import torch
from torch import Tensor

PROXY_VERSION = "NecTo_site_proxy_v1_fibonacci960_R2_probe1p4_boundary_le"
R_REF = 2.0
SOLVENT_PROBE = 1.4


def fibonacci_directions(n: int = 960, *, device=None, dtype=torch.float64) -> Tensor:
    if n < 1:
        raise ValueError("sphere directions require positive n")
    k = torch.arange(n, dtype=dtype, device=device)
    z = 1.0 - 2.0 * (k + 0.5) / n
    phi = k * (math.pi * (3.0 - math.sqrt(5.0)))
    radius = torch.sqrt((1.0 - z.square()).clamp_min(0))
    return torch.stack((radius * phi.cos(), radius * phi.sin(), z), dim=-1)


def query_frames(backbone: Tensor, target_valid: Tensor, *, eps=1e-8) -> Tuple[Tensor, Tensor]:
    """Return common virtual-CB query and [local_axis,global_coordinate] frame.

    N,CA,C,O occupy the leading 4 rows. The same N/CA/C rule is used for Gly.
    Degenerate/missing target geometry fails instead of leaking real CB/native AA.
    """
    if backbone.shape[-2:] != (4, 3) or target_valid.shape != backbone.shape[:-2]:
        raise ValueError("backbone[...,4,3] and matching target_valid required")
    if target_valid.dtype != torch.bool:
        raise TypeError("target_valid must be bool")
    x = backbone.double()
    if not bool(torch.isfinite(x[target_valid]).all()):
        raise ValueError("nonfinite target backbone")
    n, ca, carbon = x[..., 0, :], x[..., 1, :], x[..., 2, :]
    b, c = ca - n, carbon - ca
    cross = torch.cross(b, c, dim=-1)
    if bool(((b.norm(dim=-1) < eps) | (c.norm(dim=-1) < eps) |
             (cross.norm(dim=-1) < eps))[target_valid].any()):
        raise ValueError("degenerate N/CA/C target frame")
    # Fixed standard virtual-CB linear/cross construction; never uses real CB.
    q = ca - 0.58273431 * cross + 0.56802827 * b - 0.54067466 * c
    e1 = c / c.norm(dim=-1, keepdim=True).clamp_min(eps)
    to_n = n - ca
    tangent = to_n - (to_n * e1).sum(-1, keepdim=True) * e1
    e2 = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(eps)
    e3 = torch.cross(e1, e2, dim=-1)
    frame = torch.stack((e1, e2, e3), dim=-2)
    q = torch.where(target_valid[..., None], q, torch.zeros_like(q))
    frame = torch.where(target_valid[..., None, None], frame, torch.zeros_like(frame))
    return q, frame


def _validate_environment(xyz, radii, visible):
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError("environment_xyz must be [B,A,3]")
    if radii.shape != xyz.shape[:-1] or visible.shape != radii.shape or visible.dtype != torch.bool:
        raise ValueError("radii/visible must be [B,A], visible bool")
    if not bool(torch.isfinite(xyz[visible]).all() and torch.isfinite(radii[visible]).all()):
        raise ValueError("nonfinite visible atom geometry")
    if bool((radii[visible] <= 0).any()):
        raise ValueError("visible atom radius must be positive")


def site_accessibility(backbone: Tensor, targets: Tensor, environment_xyz: Tensor,
                       atom_radii: Tensor, visible: Tensor, *, directions=None,
                       point_chunk=120, atom_chunk=256) -> Tensor:
    """FP64 target accessibility[B,L], using only caller-audited visible atoms.

    Caller must delete ALL hidden target side chains before this call; backbone
    atoms remain legitimate occluders. No cutoff silently drops far occluders.
    Values on nontarget positions are zero placeholders, not measured exposure.
    """
    if point_chunk < 1 or atom_chunk < 1:
        raise ValueError("positive chunk sizes required")
    _validate_environment(environment_xyz, atom_radii, visible)
    q, frame = query_frames(backbone, targets)
    dirs = fibonacci_directions(device=q.device) if directions is None else directions.to(q)
    if dirs.ndim != 2 or dirs.shape[-1] != 3 or not bool(torch.isfinite(dirs).all()):
        raise ValueError("directions must be finite [P,3]")
    if not torch.allclose(dirs.norm(dim=-1), torch.ones(len(dirs), device=q.device, dtype=q.dtype), atol=1e-10, rtol=0):
        raise ValueError("directions must be unit length")
    output = torch.zeros(targets.shape, dtype=torch.float64, device=q.device)
    for b, i in targets.nonzero().tolist():
        env = environment_xyz[b, visible[b]].double()
        radii2 = (atom_radii[b, visible[b]].double() + SOLVENT_PROBE).square()
        points = q[b, i] + (R_REF + SOLVENT_PROBE) * (dirs @ frame[b, i])
        accessible_count = output.new_zeros(())
        for p0 in range(0, len(points), point_chunk):
            subset = points[p0:p0 + point_chunk]
            blocked = torch.zeros(len(subset), device=q.device, dtype=torch.bool)
            for a0 in range(0, len(env), atom_chunk):
                squared = (subset[:, None] - env[None, a0:a0 + atom_chunk]).square().sum(-1)
                blocked |= (squared <= radii2[None, a0:a0 + atom_chunk]).any(dim=-1)
            accessible_count += (~blocked).sum()
        output[b, i] = accessible_count / len(dirs)
    return output


def site_accessibility_slow(backbone: Tensor, targets: Tensor, environment_xyz: Tensor,
                            atom_radii: Tensor, visible: Tensor, *, directions=None) -> Tensor:
    """Independent nested-loop FP64 reference for QA, deliberately unoptimized."""
    _validate_environment(environment_xyz, atom_radii, visible)
    q, frame = query_frames(backbone, targets)
    dirs = fibonacci_directions(device=q.device) if directions is None else directions.to(q)
    result = torch.zeros_like(targets, dtype=torch.float64)
    for b, i in targets.nonzero().tolist():
        open_points = 0
        for direction in dirs:
            point = q[b, i] + (R_REF + SOLVENT_PROBE) * torch.einsum("i,ij->j", direction, frame[b, i])
            occluded = False
            for a in visible[b].nonzero().flatten().tolist():
                distance2 = sum((point[d] - environment_xyz[b, a, d].double()) ** 2 for d in range(3))
                threshold = (atom_radii[b, a].double() + SOLVENT_PROBE) ** 2
                if bool(distance2 <= threshold):
                    occluded = True
                    break
            open_points += not occluded
        result[b, i] = open_points / len(dirs)
    return result
