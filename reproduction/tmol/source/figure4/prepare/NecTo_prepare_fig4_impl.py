"""Prepare frozen-chain WT TMol PoseStacks and auditable atom mappings.

Run with the frozen TMol interpreter inside the single allocated Slurm job.
Official physical geometry preparation is explicit: missing-atom construction,
same-identity Pro template completion/rigid anchor fitting, and proton-chi
hydrogen packing. No Cartesian minimization is part of the accepted profile.
No inference or source-environment edits occur.
Observed heavy coordinates are immutable. Missing H and terminal OXT use
official standard chemistry; --complete-missing-context additionally enables
the declared official geometry-builder extension for other missing heavy atoms.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

SCHEMA = "NecTo-TMol-Fig4-PoseCache-v1"
REMOTE_ROOT = Path("/cluster/data/hushantong/ProteinPotts/tmol_fig4_20261208")
AA3 = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
               "ARNDCQEGHILKMFPSTWYV"))
# Filled from the original backend ATOM_NAMES via --atom-names-json. No fallback
# ordering is inferred from TMol's PBT: a bitmask must retain its original axes.
BACKBONE = frozenset(("N", "CA", "C", "O", "OXT"))
COMPLETION_BOND_TOLERANCE_A = 0.15
COMPLETION_ANGLE_TOLERANCE_DEG = 15.0


class CompletionGeometryGateError(ValueError):
    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        super().__init__("Official modeled-heavy geometry gate failed: " +
                         json.dumps(diagnostic["geometry_failures"][:10]))


def final_completion_geometry_gate(pose, source, prior_report, torch):
    """Recompute every frozen geometry check after the final proton-chi OptH."""
    report = copy.deepcopy(prior_report)
    failures = []
    def points(block, names):
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, block])]
        offset = int(pose.block_coord_offset[0, block])
        return [pose.coords[0, offset + bt.atom_to_idx[name]].double() for name in names]
    for row in report["checked_bonds_including_ring_closures"]:
        a, b = points(row["block"], row["atoms"])
        row["length_A"] = float(torch.linalg.vector_norm(a - b))
        row["absolute_error_A"] = abs(row["length_A"] - row["official_ideal_A"])
        if row["absolute_error_A"] > COMPLETION_BOND_TOLERANCE_A:
            failures.append({"kind": "bond_or_ring_closure", **row})
    for row in report["checked_angles"]:
        a, b, c = points(row["block"], row["atoms"])
        u, v = a - b, c - b
        cosine = float(torch.dot(u, v) / (torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v)))
        row["angle_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
        row["absolute_error_deg"] = abs(row["angle_deg"] - row["official_ideal_deg"])
        if row["absolute_error_deg"] > COMPLETION_ANGLE_TOLERANCE_DEG:
            failures.append({"kind": "bond_angle", **row})
    for row in report["checked_tetrahedral_chirality"]:
        block = row["block"]
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, block])]
        center = bt.atom_to_idx[row["center"]]
        neighbors = sorted({j for i, j in bt.bond_indices.tolist() if i == center})
        i, j, k, l = points(block, [bt.atoms[x].name for x in neighbors])
        row["actual_signed_volume"] = float(torch.dot(torch.linalg.cross(i - l, j - l), k - l))
        if abs(row["ideal_signed_volume"]) > 1e-5 and row["actual_signed_volume"] * row["ideal_signed_volume"] <= 0:
            failures.append({"kind": "tetrahedral_chirality", **row})
    report["geometry_failures"] = failures
    report["geometry_gate_stage"] = "final coordinates after declared source completion, uniform Pro proper-rigid template anchor fitting, official H reconstruction and proton-chi OptH; no Cartesian minimization"
    report["final_physical_atoms_finite"] = bool(torch.isfinite(pose.coords).all())
    if not report["final_physical_atoms_finite"]:
        raise ValueError("Final prepared coordinates are not all finite")
    if failures:
        report["failed_block_coordinates"] = []
        for block in sorted({row["block"] for row in failures}):
            bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, block])]
            offset = int(pose.block_coord_offset[0, block])
            report["failed_block_coordinates"].append({
                "block": block, "number": source[block]["number"], "insertion_code": source[block]["insertion_code"],
                "block_type": bt.name, "bonds_local_indices": bt.bond_indices.tolist(),
                "atoms": [{"name": atom.name, "xyz": pose.coords[0, offset + i].detach().cpu().tolist(),
                           "official_ideal_xyz": bt.ideal_coords[bt.icoors_index[atom.name]].tolist(),
                           "source_xyz": source[block]["atoms"].get(
                               "SE" if source[block]["res3"] == "MSE" and atom.name == "SD" else atom.name, {}).get("xyz")}
                          for i, atom in enumerate(bt.atoms)]})
        raise CompletionGeometryGateError(report)
    return report




def optimize_hydrogens_only(pose, context, torch, *, seed=42):
    """Official proton-chi packing with NHQ flips and identity changes disabled.

    A single whole-structure physical preparation is shared by every contact.
    Contact labels and NecTo outputs never enter this operation. The frozen
    chemistry does not give LYS/ARG proton chis, so those H remain in official
    icoor positions; this is not advertised as all-proton continuous refinement.
    """
    import inspect
    from tmol.pack._packer_task import PackerTask, PackerPalette
    from tmol.pack._pack_rotamers import pack_rotamers
    from tmol.pack.rotamer._opth_sampler import OptHSampler
    from tmol.io import _build_context as context_module
    from tmol.pack.rotamer import _opth_sampler as sampler_module

    start = time.monotonic()
    sampler = OptHSampler(flip_NHQ=False)
    real = pose.block_type_ind >= 0
    eligible = real & sampler.defines_rotamers_for_bts(pose.packed_block_types, pose.block_type_ind64.clamp_min(0))
    eligible_records = []
    for block in torch.nonzero(eligible[0]).flatten().tolist():
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, block])]
        eligible_records.append({"block": block, "number": int(pose.pdb_info.residue_labels[0, block]),
                                 "insertion_code": str(pose.pdb_info.residue_insertion_codes[0, block]),
                                 "block_type": bt.name, "n_proton_samples": int(bt.opth_sampler_cache.n_proton_samples)})
    sfxn = context._opth_score_function
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    # Name3 alone could allow a histidine variant. Require the exact original
    # packed chemical type in addition to sampler.flip_NHQ=False.
    task.per_block_is_block_type_allowed.logical_and_(
        task.per_block_considered_block_types == pose.block_type_ind64.unsqueeze(-1))
    task.add_conformer_sampler_by_block_mask(sampler, eligible)
    task.disable_packing_by_block_mask(~eligible)
    if bool(eligible.any()):
        with torch.no_grad():
            packed = pack_rotamers(pose, sfxn, task, verbose=False, seed=seed)
    else:
        packed = pose
    if packed.block_type_ind.shape != pose.block_type_ind.shape:
        raise ValueError("H-only packing changed residue membership")
    elements = {a.name: a.element for a in context.parameter_database.chemical.atom_types}
    optimized = pose.coords.detach().clone()
    # The packer's inverse/forward kinematic float32 round trip can perturb an
    # unchanged heavy coordinate by a few ULPs. This INTERNAL audit bound is
    # fixed before examining energies; it does not relax the output contract.
    # Only H is ever copied into the original coordinate tensor below.
    float_eps = torch.finfo(pose.coords.dtype).eps
    maximum_input_coordinate = max(1.0, float(torch.max(torch.abs(pose.coords))))
    internal_heavy_roundtrip_bound_A = min(1e-4, 32 * float_eps * maximum_input_coordinate)
    internal_max_heavy_delta_A = 0.0
    n_internal_heavy_roundtrip_changes = 0
    heavy_indices = []
    moved_h = 0
    max_h_move = 0.0
    for block, old_type in enumerate(pose.block_type_ind[0].tolist()):
        old_bt = pose.packed_block_types.active_block_types[old_type]
        new_type = int(packed.block_type_ind[0, block])
        new_bt = packed.packed_block_types.active_block_types[new_type]
        old_signature = (old_bt.name, [(a.name, a.atom_type) for a in old_bt.atoms])
        new_signature = (new_bt.name, [(a.name, a.atom_type) for a in new_bt.atoms])
        if old_signature != new_signature:
            raise ValueError(f"H-only packing changed atom chemistry/type: block {block}")
        old_offset = int(pose.block_coord_offset[0, block])
        new_offset = int(packed.block_coord_offset[0, block])
        for local, atom in enumerate(old_bt.atoms):
            before = pose.coords[0, old_offset + local]
            after = packed.coords[0, new_offset + local]
            if not bool(torch.isfinite(after).all()):
                raise ValueError(f"H-only packing produced nonfinite coordinates: {block}/{atom.name}")
            if elements[atom.atom_type].upper() not in ("H", "D", "T"):
                delta = float(torch.max(torch.abs(before - after)))
                internal_max_heavy_delta_A = max(internal_max_heavy_delta_A, delta)
                n_internal_heavy_roundtrip_changes += not torch.equal(before, after)
                heavy_indices.append(old_offset + local)
                if delta > internal_heavy_roundtrip_bound_A:
                    raise ValueError(f"H-only packing heavy-coordinate change exceeds fixed numerical roundtrip bound: "
                                     f"{block}/{atom.name}; max delta {delta} A; bound "
                                     f"{internal_heavy_roundtrip_bound_A} A")
            else:
                optimized[0, old_offset + local] = after
                movement = float(torch.linalg.vector_norm(after - before))
                max_h_move = max(max_h_move, movement)
                moved_h += movement > 0.0
    result = copy.copy(pose)
    result.coords = optimized
    if not torch.equal(result.coords[0, heavy_indices], pose.coords[0, heavy_indices]):
        raise ValueError("Final H-only output changed a heavy coordinate; zero-drift output contract failed")
    report = {"method": "whole-structure official OptHSampler(flip_NHQ=False) physical proton-chi packing",
              "seed": seed, "contact_labels_used": False, "NecTo_scores_used": False,
              "heavy_optimization": False, "NHQ_flip": False,
              "exact_chemical_block_type_restriction": True,
              "heavy_coordinate_gate": "torch.equal for every heavy atom, including modeled heavy; fail on any change",
              "heavy_max_displacement_A": 0.0, "atom_chemical_identity_unchanged": True,
              "internal_packer_heavy_roundtrip": {
                  "maximum_absolute_component_difference_A": internal_max_heavy_delta_A,
                  "n_heavy_atoms_with_internal_bit_changes": n_internal_heavy_roundtrip_changes,
                  "fixed_bound_formula": "min(1e-4 A, 32 * finfo(input_dtype).eps * max(1 A, max(abs(input_coords))))",
                  "input_dtype": str(pose.coords.dtype), "machine_epsilon": float_eps,
                  "maximum_input_coordinate_A": maximum_input_coordinate,
                  "bound_A": internal_heavy_roundtrip_bound_A,
                  "accepted_as_numerical_roundtrip_only": True},
              "output_coordinate_mechanism": "Copy only optimized H into a clone of original PoseStack.coords; no packed heavy coordinates copied. Final all-heavy torch.equal must pass at zero tolerance.",
              "eligible_blocks": eligible_records, "n_eligible_blocks": len(eligible_records),
              "n_hydrogens_moved": moved_h, "maximum_H_displacement_A": max_h_move,
              "elapsed_seconds": time.monotonic() - start,
              "sampler_defaults": {"chi_sample_limit": sampler.chi_sample_limit,
                                   "chi_sample_expanded_limit": sampler.chi_sample_expanded_limit,
                                   "n_anneal_trajectories": inspect.signature(pack_rotamers).parameters["n_anneal_trajectories"].default},
              "score_function": "official PoseBuildContext._opth_score_function (beta2016 with invariant terms omitted)",
              "score_weights": {s.name: float(sfxn.get_weight(s)) for s in sfxn.all_score_types()},
              "source_files": [{"path": p, "sha256": sha(p)} for p in
                               (sampler_module.__file__, context_module.__file__, pack_rotamers.__code__.co_filename)],
              "scope_limit": "Only official proton-chi-enabled blocks are sampled (including SER/THR/TYR/CYS). LYS/ARG have no proton chi samples in frozen chemistry and retain standard icoor H. No His tautomer or Asn/Gln heavy flip."}
    return result, report


def proper_rigid_template_fit(candidate, observed, anchor_names, torch):
    """Equal-weight proper Kabsch fit; no scaling and no energy-based choice.

    Coordinates are row vectors. The SVD calculation is float64; accepted
    missing coordinates are cast once to the original PoseStack dtype.
    """
    x = torch.stack([candidate[name].double() for name in anchor_names])
    y = torch.stack([observed[name].double() for name in anchor_names])
    if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Pro template fit has a nonfinite anchor")
    xc, yc = x.mean(0), y.mean(0)
    # Three centered, noncollinear anchors have rank two, not three.
    for label, centered in (("candidate", x - xc), ("observed", y - yc)):
        singular = torch.linalg.svdvals(centered)
        threshold = max(centered.shape) * torch.finfo(torch.float64).eps * float(singular[0])
        if int((singular > threshold).sum()) < 2:
            raise ValueError("Pro template fit has collinear " + label + " anchors")
    u, singular, vh = torch.linalg.svd((x - xc).T @ (y - yc))
    correction = torch.eye(3, dtype=torch.float64, device=x.device)
    correction[2, 2] = -1.0 if float(torch.linalg.det(u @ vh)) < 0 else 1.0
    rotation = u @ correction @ vh
    translation = yc - xc @ rotation
    determinant = float(torch.linalg.det(rotation))
    orthogonality_error = float((rotation.T @ rotation - torch.eye(3, dtype=torch.float64, device=x.device)).abs().max())
    if abs(determinant - 1.0) > 1e-10 or orthogonality_error > 1e-10:
        raise ValueError("Pro template fit is not a proper rigid rotation")
    transformed = {name: xyz.double() @ rotation + translation for name, xyz in candidate.items()}
    if not all(bool(torch.isfinite(xyz).all()) for xyz in transformed.values()):
        raise ValueError("Pro rigid template transform produced nonfinite coordinates")
    report = {"method": "equal-weight proper Kabsch, row-vector coordinates, no scaling or reflection",
              "citation": "Kabsch W. Acta Crystallographica A32, 922-923 (1976), doi:10.1107/S0567739476001873",
              "anchor_rule": "all source-observed ring heavy atoms in fixed N,CA,CB,CG,CD order; N/CA/CB required and noncollinear",
              "anchor_names": list(anchor_names), "candidate_anchor_xyz": x.detach().cpu().tolist(),
              "original_float32_anchor_xyz": y.detach().cpu().tolist(),
              "rotation": rotation.detach().cpu().tolist(), "translation": translation.detach().cpu().tolist(),
              "singular_values": singular.detach().cpu().tolist(),
              "proper_rotation_determinant": determinant, "rotation_orthogonality_max_error": orthogonality_error,
              "anchor_fit_residuals_A": {name: float(torch.linalg.vector_norm(transformed[name] - observed[name].double()))
                                         for name in anchor_names},
              "source_anchor_output_max_displacement_A": 0.0,
              "scale": 1.0, "energy_or_contact_labels_used": False,
              "interpretation": "Additional deterministic geometric template anchoring outside the official TMol builder; modeled missing coordinates, not experimental recovery"}
    return transformed, report


def complete_proline_sidechains(pose, source, source_missing_heavy, context, torch):
    """Official Pro candidate, rigidly anchored; copy only absent heavy atoms."""
    from tmol.pack._build_missing_sidechains import _build_missing_sidechains
    from tmol.pack import _build_missing_sidechains as completion_module
    sampler = context._dunbrack_sampler
    mask = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
    missing_names = {}
    for block, t in enumerate(pose.block_type_ind[0].tolist()):
        bt = pose.packed_block_types.active_block_types[t]
        if source[block]["aa"] != "P":
            continue
        offset = int(pose.block_coord_offset[0, block])
        names = [atom.name for i, atom in enumerate(bt.atoms)
                 if atom.name not in BACKBONE and bool(source_missing_heavy[0, offset + i])]
        if names:
            if not sampler.defines_rotamers_for_rt(bt):
                raise ValueError("Official Dunbrack sampler does not support source-incomplete Pro type: " + bt.name)
            mask[0, block] = True
            missing_names[block] = names
    if not bool(mask.any()):
        return pose, {"skipped": True, "reason": "no source-incomplete Pro sidechain"}
    before = pose.coords.detach().clone()
    begin = time.monotonic()
    with torch.no_grad():
        candidate = _build_missing_sidechains(
            pose, context._packing_score_function, sampler, block_has_missing_atoms=mask,
            no_optH=True, has_missing_atoms=True, seed=42)
    if candidate.block_type_ind.shape != pose.block_type_ind.shape:
        raise ValueError("Official Pro completion changed residue membership")
    projected = before.clone()
    blocks = []
    def ring_geometry(bt, coords):
        ring = {"N", "CA", "CB", "CG", "CD"}
        ideal = {a.name: torch.as_tensor(bt.ideal_coords[bt.icoors_index[a.name]], dtype=torch.float64)
                 for a in bt.atoms if a.name in ring}
        adjacency = defaultdict(set)
        lengths, angles = [], []
        for i, j in bt.bond_indices.tolist():
            a, b = bt.atoms[i].name, bt.atoms[j].name
            if a not in ring or b not in ring:
                continue
            adjacency[a].add(b)
            if i < j:
                length = float(torch.linalg.vector_norm(coords[a].double() - coords[b].double()))
                expected = float(torch.linalg.vector_norm(ideal[a] - ideal[b]))
                lengths.append({"atoms": [a, b], "length_A": length, "official_ideal_A": expected,
                                "absolute_error_A": abs(length - expected)})
        for center, neighbors in adjacency.items():
            for n, a in enumerate(sorted(neighbors)):
                for b in sorted(neighbors)[n + 1:]:
                    def angle(data):
                        u, v = data[a].double() - data[center].double(), data[b].double() - data[center].double()
                        cosine = float(torch.dot(u, v) / (torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v)))
                        return math.degrees(math.acos(max(-1., min(1., cosine))))
                    actual, expected = angle(coords), angle(ideal)
                    angles.append({"atoms": [a, center, b], "angle_deg": actual,
                                   "official_ideal_deg": expected, "absolute_error_deg": abs(actual - expected)})
        return {"ring_bonds": lengths, "ring_angles": angles}
    for block, t in enumerate(pose.block_type_ind[0].tolist()):
        old_bt = pose.packed_block_types.active_block_types[t]
        new_bt = candidate.packed_block_types.active_block_types[int(candidate.block_type_ind[0, block])]
        if (old_bt.name, [(a.name, a.atom_type) for a in old_bt.atoms]) != (
                new_bt.name, [(a.name, a.atom_type) for a in new_bt.atoms]):
            raise ValueError("Official Pro completion changed original chemical identity")
        if block not in missing_names:
            continue
        old_offset, new_offset = int(pose.block_coord_offset[0, block]), int(candidate.block_coord_offset[0, block])
        ring_names = ("N", "CA", "CB", "CG", "CD")
        anchor_names = [name for name in ring_names if name in source[block]["atoms"]]
        if any(name not in anchor_names for name in ("N", "CA", "CB")):
            raise ValueError("Pro template anchoring requires source-observed N/CA/CB")
        candidate_points = {a.name: candidate.coords[0, new_offset + i] for i, a in enumerate(new_bt.atoms)}
        original_points = {a.name: before[0, old_offset + i] for i, a in enumerate(old_bt.atoms)}
        transformed, alignment = proper_rigid_template_fit(candidate_points, original_points, anchor_names, torch)
        unaligned_points = {name: xyz for name, xyz in original_points.items()}
        for name in missing_names[block]:
            if not bool(source_missing_heavy[0, old_offset + old_bt.atom_to_idx[name]]):
                raise ValueError("Pro template projection attempted to overwrite an observed heavy atom")
            unaligned_points[name] = candidate_points[name]
            projected[0, old_offset + old_bt.atom_to_idx[name]] = transformed[name].to(projected.dtype)
        known = [i for i, atom in enumerate(old_bt.atoms)
                 if atom.name in source[block]["atoms"]]
        original_known = before[0, [old_offset + i for i in known]]
        candidate_known = candidate.coords[0, [new_offset + new_bt.atom_to_idx[old_bt.atoms[i].name] for i in known]]
        projected_points = {a.name: projected[0, old_offset + i] for i, a in enumerate(old_bt.atoms)}
        blocks.append({"block": block, "number": source[block]["number"], "insertion_code": source[block]["insertion_code"],
                       "block_type": old_bt.name, "source_missing_sc_atoms_copied": missing_names[block],
                       "candidate_observed_heavy_max_component_delta_A": float((candidate_known-original_known).abs().max()) if known else 0.,
                       "original_observed_heavy_not_copied_from_candidate": True,
                       "ring_source_observed_anchor_xyz": {name: atom["xyz"] for name, atom in source[block]["atoms"].items()
                                                           if name in ("N", "CA", "CB", "CG", "CD")},
                       "ring_official_candidate_xyz": {name: candidate_points[name].detach().cpu().tolist()
                                                       for name in ("N", "CA", "CB", "CG", "CD")},
                       "proper_rigid_anchor_fit": alignment,
                       "official_candidate_all_atom_xyz": {name: xyz.detach().cpu().tolist() for name, xyz in candidate_points.items()},
                       "rigid_transformed_candidate_all_atom_xyz": {name: xyz.detach().cpu().tolist() for name, xyz in transformed.items()},
                       "projected_all_atom_xyz_before_H_reconstruction": {name: xyz.detach().cpu().tolist() for name, xyz in projected_points.items()},
                       "ring_unaligned_copy_only_projected_xyz": {name: unaligned_points[name].detach().cpu().tolist() for name in ring_names},
                       "ring_rigid_transformed_candidate_xyz": {name: transformed[name].detach().cpu().tolist() for name in ring_names},
                       "ring_copy_only_projected_xyz": {name: projected_points[name].detach().cpu().tolist()
                                                        for name in ("N", "CA", "CB", "CG", "CD")},
                       "official_candidate_before_projection": ring_geometry(new_bt, candidate_points),
                       "unaligned_missing_only_projection_diagnostic": ring_geometry(old_bt, unaligned_points),
                       "rigid_transformed_candidate_before_projection": ring_geometry(old_bt, transformed),
                       "projected_missing_only_after_rigid_anchor_fit": ring_geometry(old_bt, projected_points),
                       "diagnostic_only_no_candidate_filtering": True})
    # Every coordinate outside explicitly missing heavy remains original bitwise.
    if not torch.equal(projected[~source_missing_heavy], before[~source_missing_heavy]):
        raise ValueError("Missing-only Pro projection moved an original coordinate")
    result = copy.copy(pose)
    result.coords = projected
    return result, {"skipped": False, "method": "official _build_missing_sidechains with Dunbrack/FixedAA, no_optH=True; additional equal-weight proper Kabsch anchor fit; copy only source-missing heavy atoms",
                    "seed": 42, "no_include_current_broken_conformer": True,
                    "scope": "all source-incomplete Pro sidechains, independent of contact labels or earlier gate outcomes",
                    "accepted_coordinates": "only source-missing Pro sidechain heavy atoms; all observed N/CA/C/O/CB and other atoms retained from original tensor",
                    "blocks": blocks, "elapsed_seconds": time.monotonic()-begin,
                    "source_file": {"path": completion_module.__file__, "sha256": sha(completion_module.__file__)},
                    "Cartesian_minimization_performed": False,
                    "interpretation": "Official rotamer candidate plus separately declared rigid geometric anchoring; modeled coordinates, not recovered experimental conformation; unchanged final geometry gates mandatory"}




def complete_missing_context(pose, source, chemdb, torch, *, completion_score_function=None, pro_context=None):
    """Use official geometry code on missing canonical heavy atoms only.

    This explicit extension calls the official general context builder, which
    the default I/O path reserves for noncanonical/conformer blocks. It chooses
    its default internal-geometry/clash-minimizing starting conformer. It does
    not recover an experimental conformation or choose against Fig4 results.
    """
    from tmol.io.details._build_missing_context import _build_missing_by_context
    from tmol.io.details import _build_missing_context as context_module
    from tmol.io.details._build_missing_leaf_atoms import (
        _build_coords_from_icoors, _apply_h_geometric_completion)

    pbt = pose.packed_block_types
    elements = {a.name: a.element for a in chemdb.atom_types}
    coords = pose.coords.detach().clone()
    heavy = torch.zeros(coords.shape[:2], dtype=torch.bool, device=coords.device)
    hydrogen = torch.zeros_like(heavy)
    real = torch.zeros_like(heavy)
    source_missing_heavy = torch.zeros_like(heavy)
    source_missing_nonterminal_heavy = torch.zeros_like(heavy)
    hydrogen_targets = torch.zeros((1, pose.block_type_ind.shape[1], pbt.max_n_atoms),
                                  dtype=torch.bool, device=coords.device)
    labels, bts = {}, []
    for block, type_index in enumerate(pose.block_type_ind[0].tolist()):
        bt = pbt.active_block_types[type_index]
        bts.append(bt)
        offset = int(pose.block_coord_offset[0, block])
        virtual = set(bt.properties.virtual or ())
        for local, atom in enumerate(bt.atoms):
            index = offset + local
            is_h = elements[atom.atom_type].upper() in ("H", "D", "T")
            is_real = atom.name not in virtual
            real[0, index] = is_real
            heavy[0, index] = is_real and not is_h
            hydrogen[0, index] = is_real and is_h
            hydrogen_targets[0, block, local] = is_real and is_h
            source_name = "SE" if source[block]["res3"] == "MSE" and atom.name == "SD" else atom.name
            source_missing_heavy[0, index] = is_real and not is_h and source_name not in source[block]["atoms"]
            source_missing_nonterminal_heavy[0, index] = bool(source_missing_heavy[0, index]) and atom.name != "OXT"
            labels[index] = {"block": block, "number": source[block]["number"],
                             "insertion_code": source[block]["insertion_code"], "atom": atom.name}
    input_finite = torch.isfinite(coords).all(-1)
    initially_finite_heavy = heavy & input_finite
    known_heavy = heavy & input_finite & ~source_missing_heavy
    targets = heavy & ~input_finite
    modeled_labels = [labels[i] for i in torch.nonzero(targets[0]).flatten().tolist()]
    if bool(targets.any()):
        coords, built = _build_missing_by_context(
            pbt, coords, ~input_finite, targets, pose.block_coord_offset,
            pose.block_type_ind, pose.inter_residue_connections, heavy_only=True)
        unresolved = targets & ~torch.isfinite(coords).all(-1)
        if bool(unresolved.any()):
            raise ValueError("Official context builder cannot resolve heavy atoms: " +
                             json.dumps([labels[i] for i in torch.nonzero(unresolved[0]).flatten().tolist()]))
    if not torch.equal(coords[initially_finite_heavy], pose.coords[initially_finite_heavy]):
        raise ValueError("Official context completion moved a previously finite heavy atom")
    # No input H was retained. Rebuild all H after heavy completion, including
    # H whose initial fallback geometry was finite before its missing branch.
    coords[hydrogen] = math.nan
    missing = ~torch.isfinite(coords).all(-1)
    coords = _build_coords_from_icoors(
        pbt, coords, hydrogen_targets, missing, pose.block_coord_offset,
        pose.block_type_ind, pose.inter_residue_connections)
    coords = _apply_h_geometric_completion(
        pbt, coords, hydrogen_targets, pose.block_coord_offset,
        pose.block_type_ind, pose.inter_residue_connections)
    if not torch.equal(coords[initially_finite_heavy], pose.coords[initially_finite_heavy]):
        raise ValueError("Official H rebuild moved a previously finite heavy atom")
    unresolved = real & ~torch.isfinite(coords).all(-1)
    if bool(unresolved.any()):
        raise ValueError("Nonfinite atoms after official completion/H rebuild: " +
                         json.dumps([labels[i] for i in torch.nonzero(unresolved[0]).flatten().tolist()]))
    proline_report = None
    proline_local_report = None
    if pro_context is not None:
        constructed = copy.copy(pose)
        constructed.coords = coords
        constructed, proline_report = complete_proline_sidechains(
            constructed, source, source_missing_heavy, pro_context, torch)
        coords = constructed.coords
        # The official packer samples whole Pro sidechains internally, but
        # only missing heavy atoms were projected. H follows our one protocol.
        coords = coords.detach().clone()
        coords[hydrogen] = math.nan
        coords = _build_coords_from_icoors(
            pbt, coords, hydrogen_targets, ~torch.isfinite(coords).all(-1),
            pose.block_coord_offset, pose.block_type_ind, pose.inter_residue_connections)
        coords = _apply_h_geometric_completion(
            pbt, coords, hydrogen_targets, pose.block_coord_offset,
            pose.block_type_ind, pose.inter_residue_connections)
        if not bool(torch.isfinite(coords[real]).all()):
            raise ValueError("Nonfinite coordinate after missing-only Pro projection/H reconstruction")
        if not torch.equal(coords[known_heavy], pose.coords[known_heavy]):
            raise ValueError("Official Pro completion projection moved an observed heavy atom")
    minimization_report = {"skipped": True, "reason": "Cartesian minimization excluded from accepted template-completion profile"}
    proline_local_report = {"skipped": True, "reason": "Cartesian local adaptation rejected; uniform proper-rigid template anchor fitting is recorded in official_missing_sidechain_Pro_preparation"}
    if completion_score_function is not None:
        raise ValueError("Cartesian minimization is not permitted by the accepted preparation profile")

    def angle(x, y, z):
        a, b = x - y, z - y
        value = torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
        return math.degrees(math.acos(max(-1.0, min(1.0, float(value)))))

    geometry_failures, bond_rows, angle_rows, chirality_rows = [], [], [], []
    for block, bt in enumerate(bts):
        offset = int(pose.block_coord_offset[0, block])
        ideal = torch.tensor([bt.ideal_coords[bt.icoors_index[a.name]].tolist() for a in bt.atoms],
                             dtype=torch.float64)
        actual = coords[0, offset:offset + bt.n_atoms].double()
        modeled = source_missing_heavy[0, offset:offset + bt.n_atoms]
        adjacency = defaultdict(set)
        for i, j in bt.bond_indices.tolist():
            adjacency[i].add(j)
            if i >= j or not (modeled[i] or modeled[j]):
                continue
            expected = float(torch.linalg.vector_norm(ideal[i] - ideal[j]))
            observed = float(torch.linalg.vector_norm(actual[i] - actual[j]))
            row = {"block": block, "atoms": [bt.atoms[i].name, bt.atoms[j].name],
                   "length_A": observed, "official_ideal_A": expected, "absolute_error_A": abs(observed - expected)}
            bond_rows.append(row)
            if abs(observed - expected) > COMPLETION_BOND_TOLERANCE_A:
                geometry_failures.append({"kind": "bond_or_ring_closure", **row})
        for center, neighbors in adjacency.items():
            ordered = sorted(neighbors)
            for ai, i in enumerate(ordered):
                for j in ordered[ai + 1:]:
                    if not (modeled[i] or modeled[center] or modeled[j]):
                        continue
                    expected, observed = angle(ideal[i], ideal[center], ideal[j]), angle(actual[i], actual[center], actual[j])
                    row = {"block": block, "atoms": [bt.atoms[i].name, bt.atoms[center].name, bt.atoms[j].name],
                           "angle_deg": observed, "official_ideal_deg": expected,
                           "absolute_error_deg": abs(observed - expected)}
                    angle_rows.append(row)
                    if abs(observed - expected) > COMPLETION_ANGLE_TOLERANCE_DEG:
                        geometry_failures.append({"kind": "bond_angle", **row})
            heavy_neighbors = [i for i in ordered if elements[bt.atoms[i].atom_type].upper() not in ("H", "D", "T")]
            if len(ordered) != 4 or len(heavy_neighbors) < 3 or not any(modeled[i] for i in [center, *ordered]):
                continue
            i, j, k, l = ordered
            def volume(x):
                return float(torch.dot(torch.linalg.cross(x[i] - x[l], x[j] - x[l]), x[k] - x[l]))
            actual_volume, ideal_volume = volume(actual), volume(ideal)
            row = {"block": block, "center": bt.atoms[center].name,
                   "actual_signed_volume": actual_volume, "ideal_signed_volume": ideal_volume}
            chirality_rows.append(row)
            if abs(ideal_volume) > 1e-5 and actual_volume * ideal_volume <= 0:
                geometry_failures.append({"kind": "tetrahedral_chirality", **row})
    report = {"mode": "official_context_missing_heavy_then_official_icoor_all_H",
              "interpretation": "Official modeled starting conformation, not recovered experimental geometry",
              "official_builder_default_parameters": True, "outcome_based_conformer_selection": False,
              "official_context_builder_source": {"path": context_module.__file__, "sha256": sha(context_module.__file__)},
              "official_leaf_builder_source": {"path": _build_coords_from_icoors.__code__.co_filename,
                                               "sha256": sha(_build_coords_from_icoors.__code__.co_filename)},
              "official_default_geometry_parameters": {name: getattr(context_module, name)
                  for name in ("CONTACT", "POLAR_CONTACT", "EXCLUDED_BONDS", "SP3_STAGGERED", "SP3_EXPANSION", "SP2_PLANAR", "FREE_SPINS")},
              "n_context_built_heavy": len(modeled_labels), "context_built_heavy": modeled_labels,
              "n_source_missing_heavy_including_standard_leaf": int(source_missing_heavy.sum()),
              "finite_gate": True, "known_heavy_max_displacement_A": 0.0,
              "modeled_atom_Cartesian_minimization": minimization_report,
              "official_missing_sidechain_Pro_preparation": proline_report,
              "Pro_local_missing_atom_Cartesian_adaptation": proline_local_report,
              "bond_tolerance_A": COMPLETION_BOND_TOLERANCE_A,
              "angle_tolerance_deg": COMPLETION_ANGLE_TOLERANCE_DEG,
              "checked_bonds_including_ring_closures": bond_rows, "checked_angles": angle_rows,
              "checked_tetrahedral_chirality": chirality_rows, "geometry_failures": geometry_failures}
    report["geometry_gate_stage"] = "after declared source completion and uniform Pro proper-rigid template anchor fitting plus official H reconstruction, before proton-chi OptH; no Cartesian minimization"
    if geometry_failures:
        failed_blocks = sorted({row["block"] for row in geometry_failures})
        report["failed_block_coordinates"] = []
        for block in failed_blocks:
            bt = bts[block]
            offset = int(pose.block_coord_offset[0, block])
            report["failed_block_coordinates"].append({
                "block": block, "number": source[block]["number"], "insertion_code": source[block]["insertion_code"],
                "block_type": bt.name, "bonds_local_indices": bt.bond_indices.tolist(),
                "atoms": [{"name": atom.name, "modeled_heavy": bool(source_missing_heavy[0, offset + i]),
                           "xyz": coords[0, offset + i].detach().cpu().tolist(),
                           "official_ideal_xyz": bt.ideal_coords[bt.icoors_index[atom.name]].tolist(),
                           "source_xyz": source[block]["atoms"].get(
                               "SE" if source[block]["res3"] == "MSE" and atom.name == "SD" else atom.name, {}).get("xyz")}
                          for i, atom in enumerate(bt.atoms)]})
        raise CompletionGeometryGateError(report)
    result = copy.copy(pose)
    result.coords = coords
    return result, report


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def strip_runtime_annotation_caches(poses):
    """Drop only explicit official runtime indexes, never chemical/scoring tensors.

    TMol attaches _AnnotationLRU instances containing weakrefs and RLocks to
    in-memory owners after term setup. They cannot be pickled. The official
    cache lookup treats an absent attribute as a cache miss and rebuilds it;
    deleting that index preserves the actual chemical/score annotation fields.
    """
    from tmol.score._annotation_cache import _AnnotationLRU, AnnotationKey
    import numpy as np
    import torch
    owners = {}
    for pdb, pose in poses.items():
        owners.setdefault(id(pose), (f"pose:{pdb}", pose))
        pbt = pose.packed_block_types
        owners.setdefault(id(pbt), ("PackedBlockTypes", pbt))
        for bt in pbt.active_block_types:
            owners.setdefault(id(bt), ("RefinedResidueType:" + bt.name, bt))
    def is_runtime_index(name, value):
        if isinstance(value, _AnnotationLRU):
            return True
        if name != "_mc_fingerprint_annotations":
            return False
        # Official _annotate_residue_type_with_sampler_fingerprints() reads
        # this as optional previous records and recreates it on every setup.
        # Its AnnotationKey carries DB weakrefs; the derived physical fields
        # mc_fingerprints, _mc_sampler_labels and aliases remain untouched.
        if not isinstance(value, dict) or any(
            not isinstance(record, tuple) or len(record) != 2 or not isinstance(record[0], AnnotationKey)
            for record in value.values()
        ):
            raise ValueError("Unexpected _mc_fingerprint_annotations schema; refusing unknown cache deletion")
        return True
    def fingerprint():
        digest = hashlib.sha256()
        for label, owner in owners.values():
            digest.update(label.encode())
            for name, value in sorted(getattr(owner, "__dict__", {}).items()):
                if is_runtime_index(name, value):
                    continue
                if torch.is_tensor(value):
                    data = value.detach().cpu().contiguous().numpy()
                elif isinstance(value, np.ndarray):
                    data = np.ascontiguousarray(value)
                else:
                    continue
                digest.update(name.encode())
                digest.update(str((data.shape, data.dtype)).encode())
                digest.update(data.tobytes())
            if hasattr(owner, "atoms") and hasattr(owner, "bonds"):
                digest.update(repr((owner.name, [(a.name, a.atom_type) for a in owner.atoms], owner.bonds)).encode())
        return digest.hexdigest()
    before_hash = fingerprint()
    preserved_objects = {(key, name): value for key, (_, owner) in owners.items()
                         for name, value in getattr(owner, "__dict__", {}).items()
                         if not is_runtime_index(name, value)}
    removed = []
    for label, owner in owners.values():
        for name, value in list(getattr(owner, "__dict__", {}).items()):
            if is_runtime_index(name, value):
                removed.append({"owner": label, "attribute": name, "kind": type(value).__name__})
                delattr(owner, name)
    if any(getattr(owners[key][1], name) is not value for (key, name), value in preserved_objects.items()):
        raise ValueError("Cache sanitization changed a non-cache owner attribute")
    after_hash = fingerprint()
    if before_hash != after_hash:
        raise ValueError("Cache sanitization changed coordinates/topology/physical tensor fields")
    fingerprint_source = Path(sys.modules["tmol"].__file__).parent / "pack/rotamer/_mainchain_fingerprint.py"
    return {"explicit_runtime_index_whitelist": ["tmol.score._annotation_cache._AnnotationLRU instances",
                                                "_mc_fingerprint_annotations dict[slot, tuple[AnnotationKey, MCFingerprint]]"],
            "n_removed_runtime_indexes": len(removed), "removed": removed,
            "fingerprint_cache_rebuild_source": {"path": str(fingerprint_source), "sha256": sha(fingerprint_source),
                                                  "function": "_annotate_residue_type_with_sampler_fingerprints; getattr(...,{}) miss recreates index"},
            "primary_tensor_and_chemical_field_sha256_before": before_hash,
            "primary_tensor_and_chemical_field_sha256_after": after_hash,
            "all_noncache_attributes_preserved_as_identical_objects": True,
            "preserved": "All coordinates, topology, chemical types, bonds and score parameter tensor attributes retained unchanged; indexes rebuild on official cache miss"}


def source_atoms(path, chain):
    """First model and one selected chain, retaining insertion-code context.

    Match the native forward reader: blank alternate wins, repeated blanks
    overwrite, repeated A keeps the first. HETATM is accepted only for MSE.
    Noncanonical ATOM context is retained here and explicitly rejected later.
    After preserving this selection, recover an absent atom only when the same
    frozen file has exactly one valid nonblank/non-A coordinate for that atom.
    """
    residues, priority = {}, {}
    segment = 0
    skipped = Counter()
    for line in Path(path).read_text(encoding="ascii", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("TER"):
            segment += 1
            continue
        if not line.startswith(("ATOM", "HETATM")):
            continue
        line = line.ljust(80)
        if line.startswith("HETATM") and line[17:20] != "MSE":
            continue
        if line[21] != chain:
            skipped["other_chain"] += 1
            continue
        if line[16] not in " A":
            skipped["unsupported_alternate"] += 1
            continue
        if not line[22:26].strip().lstrip("-").isdigit():
            skipped["invalid_residue_number"] += 1
            continue
        name = line[12:16].strip()
        element = line[76:78].strip().upper()
        # PDB atom element columns can be blank. This check only filters H;
        # final chemistry/element and H ownership come from TMol topology.
        if element in ("H", "D", "T") or (not element and name.lstrip("0123456789").startswith(("H", "D"))):
            skipped["input_hydrogen_rebuilt"] += 1
            continue
        num = int(line[22:26])
        res3 = line[17:20]
        key = (num, line[26].strip())
        alt = line[16]
        old_alt = priority.get((key, name))
        if alt == "A" and old_alt is not None:
            continue
        xyz = [float(line[j:j + 8]) for j in (30, 38, 46)]
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"Nonfinite source heavy coordinate: {num}/{name}")
        priority[key, name] = alt
        residue = residues.setdefault(key, {"number": num, "chain": chain, "insertion_code": key[1],
                                           "res3": res3, "aa": "M" if res3 == "MSE" else AA3.get(res3, "X"),
                                           "segment": segment, "atoms": {}})
        if residue["res3"] != res3:
            raise ValueError(f"Ambiguous canonical residue identity at {chain}{num}")
        residue["atoms"][name] = {"xyz": xyz, "line": line, "altloc": alt,
                                   "occupancy": float(line[54:60]) if line[54:60].strip() else 1.0}
    if not residues:
        raise ValueError("No selected canonical20 residues")
    recovered = recover_unique_original_atoms(path, chain, residues)
    skipped["unique_original_atoms_recovered_outside_blank_A_selection"] = len(recovered)
    return list(residues.values()), dict(skipped)


def recover_unique_original_atoms(path, chain, residues):
    """Recover only unique measured source coordinates; never replace selected atoms."""
    candidates = defaultdict(list)
    for lineno, line in enumerate(Path(path).read_text(encoding="ascii", errors="replace").splitlines(), 1):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        line = line.ljust(80)
        if line[21] != chain or line[16] in " A":
            continue
        if line.startswith("HETATM") and line[17:20] != "MSE":
            continue
        if not line[22:26].strip().lstrip("-").isdigit():
            continue
        key, name = (int(line[22:26]), line[26].strip()), line[12:16].strip()
        residue = residues.get(key)
        if residue is None or residue["res3"] != line[17:20] or name in residue["atoms"]:
            continue
        element = line[76:78].strip().upper()
        if element in ("H", "D", "T") or (not element and name.lstrip("0123456789").startswith(("H", "D"))):
            continue
        xyz = [float(line[j:j + 8]) for j in (30, 38, 46)]
        occupancy = float(line[54:60]) if line[54:60].strip() else 1.0
        if not all(math.isfinite(v) for v in xyz) or not math.isfinite(occupancy) or occupancy <= 0:
            continue
        candidates[key, name].append({"xyz": xyz, "line": line, "altloc": line[16], "occupancy": occupancy,
                                      "source_line_number": lineno, "source_atom_serial": line[6:11].strip()})
    recovered = []
    for (key, name), entries in candidates.items():
        if len(entries) != 1:
            continue
        atom = entries[0]
        residues[key]["atoms"][name] = atom
        record = {"chain": chain, "number": key[0], "insertion_code": key[1], "res3": residues[key]["res3"],
                  "atom": name, "altloc": atom["altloc"], "occupancy": atom["occupancy"], "xyz": atom["xyz"],
                  "source_line_number": atom["source_line_number"], "source_atom_serial": atom["source_atom_serial"],
                  "source_line": atom["line"].rstrip(), "origin": "unique measured atom in the same frozen original PDB; no modeling"}
        residues[key].setdefault("restored_original_atoms", []).append(record)
        recovered.append(record)
    return recovered


def canonical_text(residues):
    result = []
    previous = None
    for residue in residues:
        if previous is not None and previous != residue["segment"]:
            result.append("TER")
        for atom in residue["atoms"].values():
            line = atom["line"]
            result.append("ATOM  " + line[6:16] + " " + line[17:])
        previous = residue["segment"]
    return "\n".join(result) + "\nTER\nEND\n"


def prepare_one(row, contacts, atom_names, output, co, pbt, chemdb, torch, *, allow_mse_as_met=False,
                complete_missing_heavy=False, h_only_context=None, h_only_seed=42, completion_score_function=None):
    import numpy as np
    from tmol.io._canonical_ordering import _canonical_form_from_pdb
    from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form

    pdb, chain = row["pdb"], row["chain"]
    path = Path(row["remote_path"])
    actual_sha = sha(path)
    if actual_sha != row["coordinate_sha256"]:
        raise ValueError(f"Frozen source SHA mismatch: {pdb}")
    source, skipped = source_atoms(path, chain)
    unsupported = [{"number": r["number"], "insertion_code": r["insertion_code"], "res3": r["res3"]}
                   for r in source if r["aa"] == "X"]
    mse = [{"number": r["number"], "insertion_code": r["insertion_code"]} for r in source if r["res3"] == "MSE"]
    if unsupported or (mse and not allow_mse_as_met):
        reason = {"unsupported_context": unsupported, "MSE_requires_explicit_Se_to_S_approximation": mse}
        write_json(output / "source_audit" / (pdb + ".json"), reason)
        raise ValueError(json.dumps(reason))
    form = _canonical_form_from_pdb(co, canonical_text(source), torch.device("cpu"))
    if form.res_types.shape != (1, len(source)):
        raise ValueError("Canonical parser changed selected residue membership")
    # Keep sequence gaps chemically disconnected if the source contains TER or
    # the actual adjacent backbone C--N distance exceeds the frozen 2 A gate.
    not_connected = torch.zeros((1, len(source), 2), dtype=torch.bool)
    breaks = []
    for i in range(len(source) - 1):
        a, b = source[i:i + 2]
        distance = None
        if "C" in a["atoms"] and "N" in b["atoms"]:
            distance = math.dist(a["atoms"]["C"]["xyz"], b["atoms"]["N"]["xyz"])
        reasons = []
        if a["segment"] != b["segment"]:
            reasons.append("source_TER")
        if distance is None:
            reasons.append("missing_backbone_connection_atom")
        elif distance > 2.0:
            reasons.append("C_N_distance_gt_2A")
        if reasons:
            not_connected[0, i, 1] = not_connected[0, i + 1, 0] = True
            breaks.append({"left": [a["number"], a["insertion_code"]], "right": [b["number"], b["insertion_code"]],
                           "distance_A": distance, "reasons": reasons})
    form.res_not_connected = not_connected
    pose, build_meta = _pose_stack_from_canonical_form(
        co, pbt, **form.as_dict(), return_atom_mapping=True,
        return_block_has_missing_atoms=True, find_additional_cyclic_closures=False,
        find_additional_metal_coordination=False)
    completion_report = None
    if complete_missing_heavy:
        pose, completion_report = complete_missing_context(
            pose, source, chemdb, torch, completion_score_function=completion_score_function,
            pro_context=h_only_context)
    hydrogen_report = None
    if h_only_context is not None:
        pose, hydrogen_report = optimize_hydrogens_only(pose, h_only_context, torch, seed=h_only_seed)
    if completion_report is not None:
        completion_report = final_completion_geometry_gate(pose, source, completion_report, torch)
    types = pose.block_type_ind[0].tolist()
    offsets = pose.block_coord_offset[0].tolist()
    xyz = pose.coords[0].detach().cpu()
    if len(types) != len(source) or any(t < 0 for t in types):
        raise ValueError("TMol changed canonical residue membership or contains padding")
    elements = {a.name: a.element for a in chemdb.atom_types}
    records, residue_records, bonds, generated, coordinate_failures = [], [], set(), [], []
    per_block = {}
    for block, (source_residue, type_index, offset) in enumerate(zip(source, types, offsets)):
        bt = pose.packed_block_types.active_block_types[type_index]
        rot_offset = int(pose.rot_coord_offset[int(pose.first_rot_for_block[0, block])])
        if rot_offset != offset:
            raise ValueError("Pose block_coord_offset differs from flattened rotamer coordinates")
        number = int(pose.pdb_info.residue_labels[0, block])
        label_chain = str(pose.pdb_info.chain_labels[0, block])
        ins = str(pose.pdb_info.residue_insertion_codes[0, block])
        if (number, label_chain, ins) != (source_residue["number"], chain, source_residue["insertion_code"]):
            raise ValueError("Residue-label mapping changed")
        if AA3.get(bt.io_equiv_class, AA3.get(bt.name3)) != source_residue["aa"]:
            raise ValueError(f"TMol residue chemical identity changed: {chain}{number} {bt.name}")
        adjacency = defaultdict(set)
        for i, j in bt.bond_indices.tolist():
            adjacency[i].add(j)
            bonds.add(tuple(sorted((offset + int(i), offset + int(j)))))
        virtual = set(bt.properties.virtual or ())
        atom_by_name, generated_bad, nonfinite = {}, [], []
        n_generated_h = 0
        for local, atom in enumerate(bt.atoms):
            index = offset + local
            element = elements[atom.atom_type]
            is_h = element.upper() in ("H", "D", "T")
            is_virtual = atom.name in virtual
            owner = local
            if is_h:
                owners = [j for j in adjacency[local] if elements[bt.atoms[j].atom_type].upper() not in ("H", "D", "T")
                          and bt.atoms[j].name not in virtual]
                if len(owners) != 1:
                    raise ValueError(f"Hydrogen has no unique bonded heavy owner: {pdb}/{number}/{atom.name}")
                owner = owners[0]
            coord = xyz[index].tolist()
            finite = all(math.isfinite(v) for v in coord)
            if not finite:
                nonfinite.append(atom.name)
            source_name = "SE" if source_residue["res3"] == "MSE" and atom.name == "SD" else atom.name
            observed = None if is_h else source_residue["atoms"].get(source_name)
            added_oxt = not is_h and not is_virtual and atom.name == "OXT" and observed is None
            if observed is not None and finite:
                # Compare to the exact dtype conversion supplied to the official
                # constructor, not decimal PDB coordinates before float32 I/O.
                expected_xyz = torch.tensor(observed["xyz"], dtype=xyz.dtype).tolist()
                error = max(abs(float(a) - float(b)) for a, b in zip(coord, expected_xyz))
                if error > 5e-6:
                    coordinate_failures.append({"block": block, "number": number, "atom": atom.name,
                                                "max_coordinate_error_A": error})
            if not is_h and not is_virtual and observed is None:
                event = {"block": block, "number": number, "atom": atom.name, "element": element,
                         "xyz": coord if finite else None, "block_type": bt.name, "atom_type": atom.atom_type,
                         "generated_terminal_OXT": added_oxt,
                         "source_selected_chain_first": block == 0,
                         "source_selected_chain_last": block == len(source) - 1,
                         "source_TER_segment_end": block == len(source) - 1 or source[block + 1]["segment"] != source_residue["segment"],
                         "up_connection_absent": int(pose.inter_residue_connections[0, block, bt.up_connection_ind, 0]) < 0
                         if bt.up_connection_ind >= 0 else True}
                generated.append(event)
                if not added_oxt:
                    generated_bad.append(atom.name)
            if is_h:
                n_generated_h += 1
            owner_name = bt.atoms[owner].name
            records.append({"index": index, "global_index": index, "local_index": local, "block": block,
                            "pose": 0, "name": atom.name, "source_name": source_name, "element": element,
                            "atom_type": atom.atom_type, "source_MSE_Se_to_S": source_residue["res3"] == "MSE" and atom.name == "SD",
                            "heavy_owner": offset + owner, "is_sidechain": owner_name not in BACKBONE,
                            "is_virtual": is_virtual, "xyz": coord if finite else None,
                            "observed_xyz": observed["xyz"] if observed else None,
                            "restored_unique_original_coordinate": any(r["atom"] == source_name for r in source_residue.get("restored_original_atoms", ())),
                            "generated_hydrogen": is_h, "generated_terminal_OXT": added_oxt})
            atom_by_name[atom.name] = index
        # Every accepted source heavy atom used by native chemistry must survive.
        used_source = {"SE" if source_residue["res3"] == "MSE" and a == "SD" else a for a in atom_by_name}
        omitted = sorted(set(source_residue["atoms"]) - used_source)
        residue_record = {"block": block, "chain": chain, "number": number, "insertion_code": ins,
                          "aa": source_residue["aa"], "res3": source_residue["res3"], "block_type": bt.name,
                          "block_type_index": type_index, "coord_offset": offset,
                          "atom_by_name": atom_by_name, "generated_nonterminal_heavy": generated_bad,
                          "nonfinite_atoms": nonfinite, "source_heavy_omitted_by_TMol": omitted,
                          "generated_hydrogens": n_generated_h}
        residue_records.append(residue_record)
        per_block[number, ins] = residue_record
    if coordinate_failures:
        raise ValueError(f"Observed heavy coordinates changed: {coordinate_failures[:5]}")
    # Record real inter-block covalent bonds, so the serialized topology can be
    # checked independently of names and includes peptide/disulfide connections.
    for block, type_index in enumerate(types):
        bt = pose.packed_block_types.active_block_types[type_index]
        for conn, target in enumerate(pose.inter_residue_connections[0, block].tolist()):
            other_block, other_conn = target
            if other_block < 0:
                continue
            other_type = pose.packed_block_types.active_block_types[types[other_block]]
            i = offsets[block] + bt.atom_to_idx[bt.connections[conn].atom]
            j = offsets[other_block] + other_type.atom_to_idx[other_type.connections[other_conn].atom]
            bonds.add(tuple(sorted((int(i), int(j)))))
    mapped_contacts = []
    for contact in contacts:
        target, partner = per_block.get((int(contact["target"]), "")), per_block.get((int(contact["partner"]), ""))
        entry = {"contact_index": int(contact["contact_index"]), "contact_id": contact["contact_id"],
                 "native_query": int(contact["native_query"]), "class_id": contact["class_id"],
                 "pose": 0, "status": "ready", "reasons": []}
        if target is None or partner is None:
            entry["reasons"].append("missing_target_or_partner_residue")
        else:
            entry.update(target_block=target["block"], partner_block=partner["block"])
            if target["aa"] != contact["target_aa"] or partner["aa"] != contact["partner_aa"]:
                entry["reasons"].append("residue_identity_mismatch")
            mask = int(contact["partner_mask"])
            names = atom_names[contact["partner_aa"]]
            visible_names = [name for k, name in enumerate(names) if mask & (1 << (k + 10 if k < 4 else k - 4))]
            key_names = contact["partner_atoms"].replace(",", " ").replace(";", " ").split()
            if len(visible_names) != int(contact["n_partner_atoms"]) or mask.bit_count() != len(visible_names):
                entry["reasons"].append("visible_mask_axis_mismatch")
            if len(key_names) != int(contact["n_expected"]) or not set(key_names) <= set(visible_names):
                entry["reasons"].append("key_atom_membership_mismatch")
            if any(name not in partner["atom_by_name"] for name in visible_names):
                entry["reasons"].append("visible_partner_atom_missing")
            for label, residue in (("target", target), ("partner", partner)):
                if residue["generated_nonterminal_heavy"]:
                    if not complete_missing_heavy:
                        entry["reasons"].append(label + "_nonterminal_heavy_rebuilt")
                if residue["nonfinite_atoms"]:
                    entry["reasons"].append(label + "_nonfinite_coordinate")
                if residue["source_heavy_omitted_by_TMol"]:
                    entry["reasons"].append(label + "_observed_heavy_dropped")
            entry.update(visible_partner_atom_names=visible_names, key_atom_names=key_names,
                         visible_partner_atoms=[partner["atom_by_name"][a] for a in visible_names if a in partner["atom_by_name"]],
                         key_atoms=[partner["atom_by_name"][a] for a in key_names if a in partner["atom_by_name"]],
                         partner_mask=mask,
                         full_target_has_generated_OXT=any(g["block"] == target["block"] and g["generated_terminal_OXT"] for g in generated),
                         partner_has_generated_OXT=any(g["block"] == partner["block"] and g["generated_terminal_OXT"] for g in generated))
            entry["modeled_contact"] = bool(target["generated_nonterminal_heavy"] or partner["generated_nonterminal_heavy"])
            entry["target_source_missing_heavy"] = target["generated_nonterminal_heavy"]
            entry["partner_source_missing_heavy"] = partner["generated_nonterminal_heavy"]
            entry["source_geometry_stratum"] = "modeled_contact" if entry["modeled_contact"] else "observed_complete_target_and_partner"
        if entry["reasons"]:
            entry["status"] = "blocked"
        mapped_contacts.append(entry)
    metadata = {"schema": SCHEMA, "pdb": pdb, "chain": chain, "source_path": str(path),
                "source_sha256": actual_sha, "source_selection_skipped": skipped,
                "n_residues": len(source), "n_atoms": len(records), "pose_index": 0,
                "residue_number_to_block": {str(r["number"]): r["block"] for r in residue_records if not r["insertion_code"]},
                "residue_map": {f"{r['chain']}:{r['number']}:{r['insertion_code']}": r["block"] for r in residue_records},
                "residues": residue_records, "atoms": records, "bonds": sorted(bonds),
                "generated_heavy": generated, "chain_breaks": breaks,
                "restored_unique_original_atoms": [r for residue in source for r in residue.get("restored_original_atoms", ())],
                "missing_heavy_completion": completion_report,
                "hydrogen_preparation": hydrogen_report,
                "source_context_insertion_residues": [{"number": r["number"], "insertion_code": r["insertion_code"]}
                                                       for r in source if r["insertion_code"]],
                "source_MSE_residues": mse,
                "observed_heavy_coordinates_unchanged": True, "coordinate_tolerance_A": 5e-6,
                "coordinate_comparison": "Output versus the identical observed PDB coordinates cast once to official float32 input dtype; raw observed decimal coordinates retained per atom.",
                "audit": {"source_residue_count": len(source), "pose_residue_count": len(types),
                          "observed_heavy_coordinate_changes": 0,
                          "n_generated_terminal_OXT": sum(g["generated_terminal_OXT"] for g in generated),
                          "n_generated_other_heavy": sum(not g["generated_terminal_OXT"] for g in generated),
                          "n_nonfinite_atoms": sum(len(r["nonfinite_atoms"]) for r in residue_records),
                          "n_source_observed_heavy_omitted": sum(len(r["source_heavy_omitted_by_TMol"]) for r in residue_records)},
                "contacts": mapped_contacts,
                "n_contacts_ready": sum(c["status"] == "ready" for c in mapped_contacts),
                "n_contacts_blocked": sum(c["status"] != "ready" for c in mapped_contacts),
                "builder_missing_blocks": build_meta.get("block_has_missing_atoms", torch.empty(0)).tolist()}
    write_json(output / "metadata" / (pdb + ".json"), metadata)
    return pose, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-root", type=Path, default=REMOTE_ROOT)
    parser.add_argument("--atom-names-json", type=Path, required=True,
                        help="Frozen original backend AA1 -> ordered ATOM_NAMES list/string")
    parser.add_argument("--pdb", action="append", help="Preflight only; omit for the complete 198-input run")
    parser.add_argument("--allow-mse-as-met", action="store_true",
                        help="Explicitly allow official TMol's documented MSE Se-to-S approximation; never automatic")
    parser.add_argument("--complete-missing-context", action="store_true",
                        help="Declared official context-builder extension for missing heavy atoms; retain all known heavy coordinates")
    parser.add_argument("--optimize-h-only", action="store_true",
                        help="Official whole-structure proton-chi OptHSampler with NHQ flips disabled and exact heavy/chemistry gates")
    parser.add_argument("--h-only-seed", type=int, default=42)
    parser.add_argument("--minimize-modeled-atoms", action="store_true",
                        help="Deprecated and rejected: Cartesian minimization is excluded from accepted preparation")
    args = parser.parse_args()
    root = args.task_root.resolve()
    if root != REMOTE_ROOT and REMOTE_ROOT not in root.parents:
        raise ValueError("All new files must remain in the new remote Figure4 task")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("TMol construction is authorized only inside the allocated Slurm job")
    if args.minimize_modeled_atoms:
        raise ValueError("Cartesian minimization is excluded from the frozen accepted preparation profile")
    import ctypes
    ctypes.CDLL(None).prctl(15, b"NecToTMolPrep", 0, 0, 0)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(root / "compile_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(root / "cache_home"))
    import torch
    import tmol
    from tmol.database import ParameterDatabase
    from tmol.io._canonical_ordering import _default_canonical_ordering, _default_packed_block_types
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    manifest, contacts = rows(root / "inputs/structures.csv"), rows(root / "inputs/contacts.csv")
    if len(manifest) != 198 or len(contacts) != 12906:
        raise ValueError("Frozen input cardinalities changed")
    atom_names = json.loads(args.atom_names_json.read_text())
    atom_names = atom_names.get("ATOM_NAMES", atom_names)
    atom_names = {aa: value.split() if isinstance(value, str) else value for aa, value in atom_names.items()}
    if set(atom_names) != set(AA3.values()) or any(v[:4] != ["N", "CA", "C", "O"] for v in atom_names.values()):
        raise ValueError("Original backend ATOM_NAMES axis is incomplete or malformed")
    by_pdb = defaultdict(list)
    for contact in contacts:
        by_pdb[contact["pdb"]].append(contact)
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch.device("cpu"))
    chemdb = ParameterDatabase.get_default().chemical
    completion_score_function = None
    h_only_context = None
    if args.optimize_h_only:
        from tmol.io._build_context import PoseBuildContext
        h_only_context = PoseBuildContext(canonical_ordering=co, packed_block_types=pbt,
                                         parameter_database=ParameterDatabase.get_default(),
                                         restype_set=pbt.restype_set)
    output = root / "cache"
    output.mkdir(parents=True, exist_ok=True)
    poses, index, failures = {}, {}, []
    begin = time.time()
    for row in manifest:
        pdb = row["pdb"]
        if args.pdb and pdb not in args.pdb:
            continue
        try:
            pose, meta = prepare_one(row, by_pdb[pdb], atom_names, output, co, pbt, chemdb, torch,
                                     allow_mse_as_met=args.allow_mse_as_met,
                                     complete_missing_heavy=args.complete_missing_context,
                                     h_only_context=h_only_context, h_only_seed=args.h_only_seed,
                                     completion_score_function=completion_score_function)
            poses[pdb] = pose
            index[pdb] = {k: meta[k] for k in ("pdb", "chain", "source_sha256", "n_residues", "n_atoms", "n_contacts_ready", "n_contacts_blocked")}
            index[pdb]["metadata_path"] = str(output / "metadata" / (pdb + ".json"))
            print(json.dumps({"pdb": pdb, "status": "prepared", **index[pdb]}), flush=True)
        except Exception as error:
            failure = {"pdb": pdb, "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
            if isinstance(error, CompletionGeometryGateError):
                diagnostic_path = output / "geometry_diagnostics" / (pdb + ".json")
                write_json(diagnostic_path, error.diagnostic)
                failure["geometry_diagnostic_path"] = str(diagnostic_path)
            failures.append(failure)
            write_json(output / "failures" / (pdb + ".json"), failure)
            print(json.dumps({"pdb": pdb, "status": "failed", "error": str(error)}), flush=True)
    name = "poses.pt" if not args.pdb else "preflight_poses.pt"
    temporary = output / (name + ".part")
    serialization_sanitization = strip_runtime_annotation_caches(poses)
    torch.save({"schema": SCHEMA, "poses": poses}, temporary)
    temporary.replace(output / name)
    write_json(output / ("index.json" if not args.pdb else "preflight_index.json"), index)
    receipt = {"schema": SCHEMA, "slurm_job_id": os.environ["SLURM_JOB_ID"], "pid": os.getpid(),
               "proc_start_ticks": Path("/proc/self/stat").read_text().split()[21],
               "argv": sys.argv, "comm": Path("/proc/self/comm").read_text().strip(),
               "tmol_version": tmol.__version__, "tmol_path": tmol.__file__, "python_prefix": sys.prefix,
               "preparation_source_sha256": sha(__file__),
               "cache_serialization_sanitization": serialization_sanitization,
               "chemical_database_path": str(Path(tmol.__file__).parent / "database/default/chemical/chemical.yaml"),
               "chemical_database_sha256": sha(Path(tmol.__file__).parent / "database/default/chemical/chemical.yaml"),
               "wall_seconds": time.time() - begin, "preflight_only": bool(args.pdb),
               "inputs": {p.name: sha(p) for p in (root / "inputs/structures.csv", root / "inputs/contacts.csv", args.atom_names_json)},
               "terminal_rule": "Official TMol standard termini; added OXT explicitly recorded, excluded from frozen partner mask, absent from SC primary, included in full-residue sensitivity; source TER/chain endpoints and geometry break recorded.",
               "missing_rule": ("All missing heavy atoms completed with official _build_missing_by_context defaults, preserving known heavy; all H rebuilt by official icoors. New geometry explicitly modeled and stratified; finite, bond/angle, ring-closure, chirality and zero-known-heavy-displacement gates required."
                                if args.complete_missing_context else
                                "Other rebuilt heavy atoms recorded; every affected target/partner contact blocked; no silent repair or dropping."),
               "complete_missing_context_explicitly_enabled": args.complete_missing_context,
               "H_only_optHSampler_explicitly_enabled": args.optimize_h_only,
               "H_only_packer_seed": args.h_only_seed if args.optimize_h_only else None,
               "modeled_atom_Cartesian_minimization_explicitly_enabled": args.minimize_modeled_atoms,
               "global_modeled_atom_Cartesian_minimization_enabled": args.minimize_modeled_atoms,
               "source_incomplete_Pro_local_only_Cartesian_adaptation_enabled": False,
               "source_incomplete_Pro_proper_rigid_template_anchoring_enabled": bool(args.complete_missing_context and args.optimize_h_only),
               "Pro_template_anchor_rule": "All source-observed Pro ring heavy atoms in fixed N/CA/CB/CG/CD order, equal weights; require observed noncollinear N/CA/CB; no scale or reflection; only source-missing heavy copied",
               "hydrogen_rule": "Rebuild all H once using official TMol; heavy ownership from unique real-heavy topology neighbor.",
               "MSE_approximation_explicitly_allowed": args.allow_mse_as_met,
               "source_selection": "Selected original chain, first model, ATOM plus only HETATM MSE; retain insertion residues and unknown context. Preserve old blank/A choices exactly; recover an absent atom only from its unique valid nonblank/non-A original-file record, with positive occupancy, explicit altloc/serial/source line provenance. Contact lookup and frozen partner masks unchanged.",
               "chain_break_rule": "Source TER or absent adjacent C/N or C-N > 2.0 A; no break inferred merely from PDB numbering gap.",
               "n_structures_expected": len(args.pdb) if args.pdb else 198, "n_structures_prepared": len(poses),
               "n_structures_failed": len(failures), "failures": failures,
               "n_contacts_ready": sum(v["n_contacts_ready"] for v in index.values()),
               "n_contacts_blocked": sum(v["n_contacts_blocked"] for v in index.values()),
               "pose_cache": str(output / name), "pose_cache_sha256": sha(output / name),
               "index": index}
    receipt["complete"] = not args.pdb and len(poses) == 198 and not failures and receipt["n_contacts_ready"] == 12906 and receipt["n_contacts_blocked"] == 0
    write_json(output / ("prepare_receipt.json" if not args.pdb else "preflight_prepare_receipt.json"), receipt)
    print(json.dumps({"complete": receipt["complete"], "n_structures_prepared": len(poses),
                      "n_structures_failed": len(failures), "n_contacts_ready": receipt["n_contacts_ready"],
                      "n_contacts_blocked": receipt["n_contacts_blocked"]}), flush=True)
    return 0 if receipt["complete"] or (args.pdb and not failures) else 2


if __name__ == "__main__":
    raise SystemExit(main())
