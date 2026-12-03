"""Query-batched exact H30 exposure; no candidate side chains or approximations.

Each query masks only its own side-chain records. Point construction and the
ordered FP64 arithmetic are supplied by the frozen scientific implementation.
"""
import math


def require(value, message):
    if not value:
        raise ValueError(message)


def batched_exposure(torch, *, backbone, valid_targets, target_positions,
                     environment_xyz, atom_radii, environment_visible,
                     environment_residue, environment_sidechain,
                     frozen_directions, query_frames, bmm_points,
                     squared_sum, canonical_fraction, target_chunk=32,
                     point_chunk=120, atom_chunk=256, return_classes=False):
    """Return canonical fractions/counts for independently hidden targets.

    Inputs describe one protein. The allowed unmasked environment has been
    obtained from the owning adapter; unknown chemistry remains invisible.
    `environment_sidechain` distinguishes allowed backbone from side chains so
    each query removes precisely its own SC, retaining all allowed backbone.
    Padding is a numerical batching device and can never occlude a point.
    """
    require(backbone.ndim == 4 and backbone.shape[0] == 1,
            'One original structure required')
    require(valid_targets.shape == backbone.shape[:2] and valid_targets.dtype == torch.bool,
            'Boolean query validity [1,L] required')
    require(target_chunk > 0 and point_chunk > 0 and atom_chunk > 0, 'Positive chunks required')
    require(environment_xyz.ndim == 2 and environment_xyz.shape[1] == 3, 'Environment [A,3] required')
    n_atoms = len(environment_xyz)
    require(atom_radii.shape == environment_visible.shape == environment_residue.shape
            == environment_sidechain.shape == (n_atoms,), 'Environment fields differ')
    require(environment_visible.dtype == environment_sidechain.dtype == torch.bool,
            'Boolean environment masks required')
    positions = torch.as_tensor(target_positions, device=backbone.device, dtype=torch.long)
    require(positions.ndim == 1 and len(positions) == len(set(positions.tolist())), 'Unique target positions required')
    require(bool(valid_targets[0, positions].all()), 'Target outside declared valid frames')
    require(frozen_directions.device.type == 'cpu' and frozen_directions.dtype == torch.float64
            and frozen_directions.shape == (960, 3), 'Frozen CPU FP64 directions[960,3] required')
    require(bool(torch.isfinite(environment_xyz[environment_visible]).all())
            and bool(torch.isfinite(atom_radii[environment_visible]).all()), 'Visible environment is nonfinite')
    require(bool((atom_radii[environment_visible] > 0).all()), 'Visible environment radii invalid')
    q, frames = query_frames(backbone, valid_targets)
    directions = frozen_directions.to(q.device)
    xyz = environment_xyz.double()
    # Preserve owning float32 radius table before widening to float64.
    radii2 = (atom_radii.double() + 1.4) ** 2
    counts_all, fractions_all, classes_all = [], [], []
    audit = dict(schema='NecTo_query_batched_exact_H30_v1', target_chunk=target_chunk,
                 point_chunk=point_chunk, atom_chunk=atom_chunk, targets=len(positions),
                 directions=960, retained_pairs=0, visible_pairs=0, maximum_padded_atoms=0,
                 approximation=False, each_query_excludes_own_sidechain=True,
                 fraction_arithmetic='Python integer/960 copied to FP64',
                 distance_arithmetic='frozen squared_sum_in_slow_order(x^2+y^2+z^2)')
    for start in range(0, len(positions), target_chunk):
        current = positions[start:start + target_chunk]
        points = bmm_points(q[0, current], frames[0, current], directions)
        t = len(current)
        visible = environment_visible[None].expand(t, -1) & ~(
            environment_sidechain[None] & (environment_residue[None] == current[:, None]))
        audit['visible_pairs'] += int(visible.sum())
        lo, hi = points.min(dim=1).values, points.max(dim=1).values
        nearest = torch.where(xyz[None] < lo[:, None], lo[:, None],
                              torch.where(xyz[None] > hi[:, None], hi[:, None], xyz[None]))
        lower = squared_sum(nearest - xyz[None])
        keep = visible & ~(lower > radii2[None])
        sizes = keep.sum(-1)
        maximum = int(sizes.max()) if t else 0
        audit['retained_pairs'] += int(sizes.sum())
        audit['maximum_padded_atoms'] = max(audit['maximum_padded_atoms'], maximum)
        # nonzero returns the same ascending environment order as canonical
        # boolean selection, within each query. No truncation/topk is performed.
        row, column = keep.nonzero(as_tuple=True)
        local_rank = keep.long().cumsum(-1)[row, column] - 1
        selected_xyz = xyz.new_zeros((t, maximum, 3))
        selected_radii2 = radii2.new_zeros((t, maximum))
        selected_visible = torch.zeros((t, maximum), dtype=torch.bool, device=q.device)
        if len(row):
            selected_xyz[row, local_rank] = xyz[column]
            selected_radii2[row, local_rank] = radii2[column]
            selected_visible[row, local_rank] = True
        count = torch.zeros(t, dtype=torch.int64, device=q.device)
        saved_classes = torch.empty((t, 960), dtype=torch.bool, device=q.device) if return_classes else None
        for p0 in range(0, 960, point_chunk):
            subset = points[:, p0:p0 + point_chunk]
            blocked = torch.zeros(subset.shape[:2], dtype=torch.bool, device=q.device)
            for a0 in range(0, maximum, atom_chunk):
                delta = subset[:, :, None] - selected_xyz[:, None, a0:a0 + atom_chunk]
                distance2 = squared_sum(delta)
                occluded = ((distance2 <= selected_radii2[:, None, a0:a0 + atom_chunk])
                            & selected_visible[:, None, a0:a0 + atom_chunk])
                blocked |= occluded.any(-1)
            count += (~blocked).sum(-1)
            if return_classes:
                saved_classes[:, p0:p0 + subset.shape[1]] = blocked
        python_counts = [int(x) for x in count.tolist()]
        counts_all.extend(python_counts)
        fractions_all.extend(canonical_fraction(x) for x in python_counts)
        if return_classes:
            classes_all.append(saved_classes)
    fractions = torch.tensor(fractions_all, dtype=torch.float64, device=q.device)
    counts = torch.tensor(counts_all, dtype=torch.int64, device=q.device)
    classifications = (torch.cat(classes_all) if classes_all else
                       torch.empty((0, 960), dtype=torch.bool, device=q.device)) if return_classes else None
    return fractions, counts, classifications, audit


def apply_h30_exposure(torch, site, positions, fractions, *, r_ref=2.0, probe=1.4):
    """Owning h30_self_site channel arithmetic, filling independent query rows."""
    require(site.ndim == 3 and site.shape[0] == 1 and site.shape[-1] == 13,
            'Owning site descriptors [1,L,13] required')
    positions = torch.as_tensor(positions, device=site.device, dtype=torch.long)
    require(fractions.shape == positions.shape, 'Query fraction count differs')
    result = site.clone()
    area = fractions.float() * (4.0 * math.pi * (r_ref + probe) ** 2)
    result[0, positions, 3] = area / 60.0
    result[0, positions, 4] = area / 30.0
    return result
