"""PoseStack adapter for the nine frozen inter-residue TMol energy channels.

Read-only with respect to source/env and pose coordinates. Run inside Slurm.
Annotations installed by TMol on the in-memory PoseStack are normal setup.
"""
from __future__ import annotations

from types import SimpleNamespace
import hashlib
import math

from official_reference import (CANONICAL_PAIR_TERMS, PreparedAtom, pair_events,
                                hbond_event, lkball_direction_events,
                                scalar_parameters, check_pair_term_manifest)


ATOM_PARAM_NAMES = ("lj_radius", "lj_wdepth", "lk_dgfree", "lk_lambda", "lk_volume",
                    "is_donor", "is_acceptor", "is_hydroxyl", "is_polarh",
                    "is_carbon_lk", "is_hydrogen")
LJ_GLOBAL_NAMES = ("max_dis", "lj_dlin_sigma_factor", "lj_hbond_dis",
                   "lj_hbond_OH_donor_dis", "lj_hbond_hdis")


def _cpu(tensor):
    return tensor.detach().cpu()


def _tile_selection(annotation, bt, count_name, index_name, type_name=None):
    counts = _cpu(getattr(annotation, count_name))[bt]
    indices = _cpu(getattr(annotation, index_name))[bt]
    types = _cpu(getattr(annotation, type_name))[bt] if type_name else None
    result = []
    for tile in range(len(counts)):
        for k in range(int(counts[tile])):
            local = tile * 32 + int(indices[tile, k])
            result.append((local, int(types[tile, k])) if types is not None else local)
    return result


def _common(term_module, coords):
    return (coords.flatten(start_dim=0, end_dim=-2), *term_module.common_parameters)


def coordinate_sha256(coords):
    """Lossless device-independent coordinate identity at reference precision."""
    import numpy as np
    import torch
    data = coords.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy().copy()
    data[np.isnan(data)] = np.nan  # normalise unused NaN payload bits only
    digest = hashlib.sha256(str(tuple(data.shape)).encode())
    digest.update(data.tobytes())
    return digest.hexdigest()


def _normalise_pairs(pairset):
    pairset = sorted({(int(p), min(int(a), int(b)), max(int(a), int(b))) for p, a, b in pairset})
    if not pairset or any(a == b for _, a, b in pairset):
        raise ValueError("Nonempty strictly inter-residue pairset required")
    return pairset


def _pair_terms(score_function):
    from tmol.score._score_types import ScoreType
    needed = {"LJLK": "fa_ljatr", "Elec": "fa_elec", "HBond": "hbond", "LKBall": "lk_ball"}
    contained = score_function.all_terms()
    terms = {name: next((term for term in contained if getattr(ScoreType, st) in term.score_types()), None)
             for name, st in needed.items()}
    if any(term is None for term in terms.values()):
        raise ValueError("Frozen beta2016 does not expose all nine required interaction channels")
    return terms


def _official_reference_from_modules(pose_stack, coords, score_function, pairset, terms, term_modules):
    import torch
    reference, totals = {}, {}
    seen = set()
    with torch.no_grad():
        for name, scorer in term_modules.items():
            scores = _cpu(scorer(coords)).clone()
            names = [st.name for st in terms[name].score_types()]
            if scores.shape[0] != len(names):
                raise RuntimeError("Official term output/channel order differs")
            for channel, term_name in enumerate(names):
                seen.add(term_name)
                for p, a, b in pairset:
                    reference[p, term_name, a, b] = float(scores[channel, p, a, b])
                totals[term_name] = scores[channel].sum(dim=(-2, -1)).tolist()
    if seen != set(CANONICAL_PAIR_TERMS):
        raise RuntimeError(f"Official matrix term coverage differs: {seen}")
    weights = {st.name: float(score_function.get_weight(st)) for st in score_function.all_score_types()}
    nonzero = [name for name in CANONICAL_PAIR_TERMS if weights.get(name, 0) != 0]
    check_pair_term_manifest(nonzero, [name for name in seen if weights.get(name, 0) != 0])
    return {"schema": "NecToTMolOfficialPairReference/v1", "pair_unweighted": reference,
            "weights": weights, "official_full_matrix_term_totals": totals,
            "pairset": pairset, "reference_precision": str(coords.dtype),
            "coordinate_sha256": coordinate_sha256(coords), "device": str(pose_stack.device),
            "terms": list(CANONICAL_PAIR_TERMS)}


def compute_official_reference(pose_stack, score_function, pairset, *, reference_dtype=None):
    """Official nine-channel blockpair references on the pose's current device.

    This evaluates no custom extension and exports no atom energies. It is shared
    by CPU/GPU comparison and the dedicated single-GPU reference process.
    """
    import torch
    pairset = _normalise_pairs(pairset)
    coords = pose_stack.coords.detach().to(reference_dtype or torch.float64)
    score_function.pre_work_initialization(pose_stack)
    terms = _pair_terms(score_function)
    modules = {name: term.render_block_pair_scoring_module(pose_stack) for name, term in terms.items()}
    return _official_reference_from_modules(pose_stack, coords, score_function, pairset, terms, modules)


def export_pose_events(pose_stack, score_function, pairset, module, *, reference_dtype=None,
                       official_reference=None):
    """Return exact-author reference scores plus atom interaction events.

    Args:
        pose_stack: CPU PoseStack from the original WT heavy coordinates plus H.
        score_function: frozen unmodified beta2016 ScoreFunction on CPU.
        pairset: unique (pose_index, block_i, block_j), inter-residue only.
        module: build_official_reference(cache_root)[0].
        reference_dtype: torch.float64 by default; no coordinate optimisation.
        official_reference: optional complete dict from compute_official_reference.
            Replaces CPU matrix forward calls only. Coordinate/pair/term/weight
            identity must match; CPU native parameters and prepasses are retained.

    Returns events, selected pair_unweighted reference dict keyed by
    (pose,term,min_block,max_block), official per-term whole block-matrix sums,
    weights, and a complete inventory identifying unassigned total terms.

    Only requested blockpairs are atom-exported; official full matrices remain
    available for separate whole-pose accounting. No claim is made that these
    selected contact events alone sum to the whole-pose TMol score.
    """
    import torch

    if pose_stack.device.type != "cpu":
        raise ValueError("CPU reference adapter requires CPU PoseStack")
    pairset = _normalise_pairs(pairset)
    coords = pose_stack.coords.detach().to(reference_dtype or torch.float64)
    flat = coords.flatten(start_dim=0, end_dim=-2)
    score_function.pre_work_initialization(pose_stack)
    terms = _pair_terms(score_function)
    term_modules = {name: term.render_block_pair_scoring_module(pose_stack)
                    for name, term in terms.items()}
    weight_inventory = {st.name: float(score_function.get_weight(st))
                        for st in score_function.all_score_types()}
    if official_reference is None:
        official_reference = _official_reference_from_modules(
            pose_stack, coords, score_function, pairset, terms, term_modules)
    else:
        expected = {(p, term, a, b) for p, a, b in pairset for term in CANONICAL_PAIR_TERMS}
        if (official_reference.get("schema") != "NecToTMolOfficialPairReference/v1"
                or _normalise_pairs(official_reference["pairset"]) != pairset
                or set(official_reference["pair_unweighted"]) != expected
                or set(official_reference.get("terms", ())) != set(CANONICAL_PAIR_TERMS)):
            raise ValueError("Provided official reference pair/term universe differs")
        if official_reference["reference_precision"] != str(coords.dtype):
            raise ValueError("Provided official reference precision differs")
        if official_reference["coordinate_sha256"] != coordinate_sha256(coords):
            raise ValueError("Provided official reference coordinates differ")
        if official_reference["weights"] != weight_inventory:
            raise ValueError("Provided official reference weights differ")
        if any(not math.isfinite(float(v)) for v in official_reference["pair_unweighted"].values()):
            raise ValueError("Provided official reference contains nonfinite energy")
    reference = official_reference["pair_unweighted"]
    term_totals = official_reference["official_full_matrix_term_totals"]
    ljterm, electerm, hbterm, lkbterm = (terms[name] for name in ("LJLK", "Elec", "HBond", "LKBall"))
    ljattrs = ljterm.get_score_term_attributes(pose_stack)
    elattrs = electerm.get_score_term_attributes(pose_stack)
    hbattributes = hbterm.get_score_term_attributes(pose_stack)
    hbann = hbattributes[1]
    lkbattrs = lkbterm.get_score_term_attributes(pose_stack)
    lkbann = lkbattrs[2]
    with torch.no_grad():
        hbargs = hbterm._hbond_score_args(_common(term_modules["HBond"], coords),
                                         pose_stack, hbann, True)
        derived_coords = _cpu(hbargs[-3])
        derived_indices = _cpu(hbargs[-2])
        # Exact same prepass argument insertion as official pose_score_lk_ball.
        common = _common(term_modules["LKBall"], coords)
        waters = _cpu(lkbterm._gen_waters(
            (*common[:12], pose_stack._lk_ball_no_lockstep, *common[12:]),
            pose_stack, lkbattrs[1]))
    hb_pair, hb_poly, hb_global = [_cpu(t) for t in hbterm._param_tables(coords.dtype)]
    n_atoms = _cpu(pose_stack.packed_block_types.n_atoms)
    n_conn = _cpu(pose_stack.packed_block_types.n_conn)
    conn_atom = _cpu(pose_stack.packed_block_types.conn_atom)
    block_types = _cpu(pose_stack.block_type_ind)
    first_rot = _cpu(pose_stack.first_rot_for_block)
    offsets = _cpu(pose_stack.rot_coord_offset)
    near = _cpu(pose_stack.inter_block_bondsep.near_blocks)
    conn_seps = _cpu(pose_stack.inter_block_bondsep.bondsep)
    raw_paths = _cpu(pose_stack.packed_block_types.bond_separation)
    lj_paths, lj_all_ligand = _cpu(ljattrs[8]), _cpu(ljattrs[9])
    el_paths, el_ligand = _cpu(elattrs[6]), _cpu(elattrs[8])
    atom_types, charges = _cpu(ljattrs[5]), _cpu(elattrs[3])
    param_table = ljterm.type_params.to(torch.device("cpu"))
    native_ljlk = _cpu(ljattrs[10])
    params_by_type = {i: scalar_parameters(param_table, i, ATOM_PARAM_NAMES)
                      for i in set(int(v) for v in atom_types.flatten() if int(v) >= 0)}
    ljglobal = SimpleNamespace(**dict(zip(LJ_GLOBAL_NAMES, [float(v) for v in _cpu(ljattrs[-2])[0]])))
    ljglobal.prepared = _cpu(ljattrs[-2])[0].tolist()
    elecglobal = SimpleNamespace(**dict(zip(("elec_sigmoidal_die_D", "elec_sigmoidal_die_D0",
                                           "elec_sigmoidal_die_S", "elec_min_dis", "elec_max_dis"),
                                          [float(v) for v in _cpu(elattrs[9])[0, :5]])))
    elecglobal.prepared = _cpu(elattrs[9])[0].tolist()
    lkbglobal_tensor = _cpu(lkbterm._lk_ball_global_params)[0]
    lkbglobal = SimpleNamespace(**dict(zip(("lj_hbond_dis", "lj_hbond_OH_donor_dis", "lj_hbond_hdis",
                                           "lkb_water_dist", "distance_threshold"),
                                          [float(v) for v in lkbglobal_tensor])))
    lkbglobal.prepared = lkbglobal_tensor.tolist()
    native_lkb = _cpu(lkbann.tile_lk_ball_params)
    prepared = {}
    selections = {}
    xyz = {i: row.numpy() for i, row in enumerate(flat)}
    for p, a, b in pairset:
        for block in (a, b):
            if (p, block) in prepared:
                continue
            bt = int(block_types[p, block])
            if bt < 0:
                raise ValueError("Requested pair includes padding block")
            start = int(offsets[int(first_rot[p, block])])
            # LKBall native parameters follow each tile's polar-first sorted
            # occluder list rather than the original per-block atom order.
            lkparams = {}
            counts = _cpu(lkbann.tile_n_occluder_atoms)[bt]
            indices = _cpu(lkbann.tile_pol_occ_inds)[bt]
            for tile in range(len(counts)):
                for k in range(int(counts[tile])):
                    local = tile * 32 + int(indices[tile, k])
                    lkparams[local] = native_lkb[bt, tile, k].tolist()
            prepared[p, block] = [PreparedAtom(start + i, block, xyz[start + i],
                                                params_by_type[int(atom_types[bt, i])],
                                                float(charges[bt, i]),
                                                native_ljlk[int(atom_types[bt, i])].tolist(),
                                                lkparams.get(i)) for i in range(int(n_atoms[bt]))]
            selections[p, block] = dict(
                donors=_tile_selection(hbann, bt, "tile_n_donH", "tile_donH_inds", "tile_donorH_type"),
                acceptors=_tile_selection(hbann, bt, "tile_n_acc", "tile_acc_inds", "tile_acceptor_type"),
                polars=_tile_selection(lkbann, bt, "tile_n_polar_atoms", "tile_pol_occ_inds"),
                occluders=_tile_selection(lkbann, bt, "tile_n_occluder_atoms", "tile_pol_occ_inds"))
    events = []
    for p, a, b in pairset:
        bta, btb = int(block_types[p, a]), int(block_types[p, b])
        # Official lookup selects the matching near slot or the empty cap slot.
        slots = (near[p, a, :, 0] == b).nonzero().flatten()
        slot = int(slots[0]) if len(slots) else None
        minsep = int(near[p, a, slot, 1]) if slot is not None else 5
        ca = conn_atom[bta, :int(n_conn[bta])].tolist()
        cb = conn_atom[btb, :int(n_conn[btb])].tolist()
        seps = (conn_seps[p, a, slot, :len(ca), :len(cb)].to(torch.int32).flatten().tolist()
                if slot is not None else [5] * (len(ca) * len(cb)))
        def cp(paths, i, j, crossover=False):
            value = minsep
            if value <= 4:
                di = [int(paths[bta, conn, i]) for conn in ca]
                dj = [int(paths[btb, conn, j]) for conn in cb]
                value = int(module.count_pair_separation(di, dj, seps))
            return 5 if crossover and value in (3, 4) else value
        atoms_a, atoms_b = prepared[p, a], prepared[p, b]
        for i, ai in enumerate(atoms_a):
            for j, aj in enumerate(atoms_b):
                events.extend(pair_events(module, ai, aj, pose=p,
                                           cp_ljlk=cp(lj_paths, i, j, bool(lj_all_ligand[bta] and lj_all_ligand[btb])),
                                           cp_elec=cp(el_paths, i, j, bool(el_ligand[bta] and el_ligand[btb])),
                                           lj_global=ljglobal, elec_global=elecglobal))
        for donor_block, acceptor_block, reverse in ((a, b, False), (b, a, True)):
            donors, acceptors = prepared[p, donor_block], prepared[p, acceptor_block]
            for hi, dt in selections[p, donor_block]["donors"]:
                for aj, at in selections[p, acceptor_block]["acceptors"]:
                    H, A = donors[hi].index, acceptors[aj].index
                    D, B, B0 = int(derived_indices[H, 0]), int(derived_indices[A, 1]), int(derived_indices[A, 2])
                    cpi, cpj = (aj, hi) if reverse else (hi, aj)
                    events.append(hbond_event(module, pose=p, donor_block=donor_block,
                                               acceptor_block=acceptor_block, D=D, H=H, A=A, B=B, B0=B0,
                                               xyz=xyz, cp_hbond=cp(raw_paths, cpi, cpj),
                                               pair_params=hb_pair[dt, at].numpy(),
                                               pair_polynomials=hb_poly[dt, at].numpy(),
                                               global_params=hb_global[0].numpy(),
                                               derived_D=derived_coords[H, 0].numpy(),
                                               derived_B=derived_coords[A, 1].numpy(),
                                               derived_B0=derived_coords[A, 2].numpy()))
        for polar_block, occluder_block, reverse in ((a, b, False), (b, a, True)):
            for i in selections[p, polar_block]["polars"]:
                for j in selections[p, occluder_block]["occluders"]:
                    ai, aj = prepared[p, polar_block][i], prepared[p, occluder_block][j]
                    cpi, cpj = (j, i) if reverse else (i, j)
                    events.extend(lkball_direction_events(module, ai, aj, pose=p,
                                                          cp_lkball=cp(raw_paths, cpi, cpj),
                                                          waters_i=waters[ai.index].numpy(),
                                                          waters_j=waters[aj.index].numpy(),
                                                          global_params=lkbglobal))
    return {"events": events, "pair_unweighted": reference, "weights": weight_inventory,
            "official_full_matrix_term_totals": term_totals,
            "term_inventory": {"atom_exported": list(CANONICAL_PAIR_TERMS),
                               "total_terms_unassigned": {name: weight for name, weight in weight_inventory.items()
                                                          if name not in CANONICAL_PAIR_TERMS}},
            "pairset": pairset,
            "reference_precision": str(coords.dtype),
            "official_reference_device": official_reference.get("device"),
            "coordinate_sha256": official_reference["coordinate_sha256"]}
