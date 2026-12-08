#!/usr/bin/env python3
"""Frozen, label-free TMol 1.0 local FastRelax mutation scoring.

This implements a declared TMol-based protocol. It is not Rosetta flex-ddG,
and score units are not calibrated kcal/mol. All failed units remain visible.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback


ONE_TO_THREE = dict(zip(
    "ACDEFGHIKLMNPQRSTVWY",
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
))
THREE_TO_ONE = {v: k for k, v in ONE_TO_THREE.items()}
BACKBONE_ATOM_NAMES = frozenset((
    "N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA", "HA2", "HA3",
    "1H", "2H", "3H", "1HA", "2HA", "HXT",
))
PROTOCOL = {
    "name": "TMol-1.0-local-FastRelax-ddG-v1",
    "source_tag": "v1.0.0",
    "source_commit": "17d2bc28066834bb970ab4fa1c74981e07d74445",
    "tmol_version": "1.0.0",
    "score_function": "beta2016_score_function, unmodified default weights",
    "shell": "all prepared native residues with a heavy atom within 10 A of a mutated residue heavy atom",
    "shell_angstrom": 10.0,
    "sampling": "initial identity-restricted local packing followed by Cartesian FastRelax",
    "fast_relax_schedule": "TMol default MonomerRelax2019 four-stage schedule",
    "fast_relax_num_repeats": 1,
    "independent_trajectories": 3,
    "trajectory_seeds": [20261205, 20261206, 20261207],
    "packing": "Dunbrack + FixedAAChi + IncludeCurrent, outside native shell disabled",
    "minimization": "Cartesian, side-chain atoms of shell residues movable; backbone and all other atoms fixed",
    "endpoint_aggregation": "arithmetic mean of independently sampled endpoint energy differences",
    "binding_score": "-(E_C_mut-E_A_mut-E_B_mut-E_C_wt+E_A_wt+E_B_wt)",
    "stability_score": "-(E_mut-E_wt)",
    "score_units": "TMol score units",
    "score_direction": "higher_is_more_favourable",
    "unbound_state": "partners extracted from original complex, independently locally packed and relaxed",
    "mutant_construction": "all substitutions imposed together in one identity-restricted pack",
    "batching": "stable context/id ordering, endpoint count and padded residue budget",
    "input_pose_construction": "TMol file reader with the scoring parameter database; N/CA/C must be resolved; missing sidechains and leaf atoms use official TMol construction",
    "input_packer_seed": "(20261205 + int(prepared_PDB_SHA256[:8],16)) modulo (2**31-1), fixed per endpoint file",
    "labels_used": False,
}


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def object_hash(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def parse_prepared_pdb(path):
    """Read prepared protein heavy atoms in first-occurrence residue order."""
    residues = OrderedDict()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            residue_name = line[17:20].strip()
            if residue_name not in THREE_TO_ONE:
                raise ValueError(f"Nonstandard residue in prepared protein PDB: {residue_name}")
            element = line[76:78].strip() if len(line) >= 78 else ""
            atom = line[12:16].strip()
            if element in ("H", "D") or (not element and atom.lstrip("0123456789").startswith(("H", "D"))):
                continue
            key = (line[21:22], line[22:26].strip(), line[26:27].strip())
            record = residues.setdefault(key, {"name": residue_name, "coords": [], "atom_names": set()})
            if record["name"] != residue_name:
                raise ValueError(f"Residue identity changed inside {key}")
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if not all(math.isfinite(value) for value in xyz):
                raise ValueError(f"Nonfinite input coordinate in {path}")
            record["coords"].append(xyz)
            record["atom_names"].add(atom)
    if not residues:
        raise ValueError(f"No protein residues in {path}")
    return list(residues.values())


@dataclass
class Endpoint:
    unit: dict
    role: str
    state: str
    path: str
    original_indices: list[int]
    expected_sequence: str
    substitutions: dict[int, str]
    shell: list[int]


class Scorer:
    def __init__(self, device, threads, cuda_graph=False):
        import numpy as np
        import torch
        import tmol
        from tmol import ParameterDatabase
        from tmol.pack import FixedAAChiSampler, IncludeCurrentSampler, create_dunbrack_sampler_from_database

        if importlib.metadata.version("tmol") != PROTOCOL["tmol_version"]:
            raise RuntimeError(f"Expected TMol 1.0.0, got {tmol.__version__}")
        self.torch, self.np, self.tmol = torch, np, tmol
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available() or not tmol.has_cuda():
            raise RuntimeError("This protocol requires an allocated CUDA device and TMol CUDA operators")
        torch.set_num_threads(threads)
        self.sfxn = tmol.beta2016_score_function(self.device)
        self.param_db = getattr(self.sfxn, "_param_db", None) or ParameterDatabase.get_default()
        self.samplers = (
            create_dunbrack_sampler_from_database(self.param_db, self.device),
            FixedAAChiSampler(), IncludeCurrentSampler(),
        )
        self.cuda_graph = cuda_graph
        self.native_cache = OrderedDict()
        self.pdb_cache = OrderedDict()
        self.atom_selection_cache = {}

    def pdb_residues(self, path):
        if path not in self.pdb_cache:
            self.pdb_cache[path] = parse_prepared_pdb(path)
        self.pdb_cache.move_to_end(path)
        if len(self.pdb_cache) > 12:
            self.pdb_cache.popitem(last=False)
        return self.pdb_cache[path]

    def pose(self, endpoint):
        if endpoint.path not in self.native_cache:
            # TMol's file reader silently filters residues lacking mainchain
            # anchors. Preserve the frozen identity contract by rejecting them
            # explicitly; only TMol-supported sidechain/leaf reconstruction is
            # allowed here, never an invented mainchain coordinate.
            missing = [
                {"index": index, "atoms": sorted({"N", "CA", "C"} - residue["atom_names"])}
                for index, residue in enumerate(self.pdb_residues(endpoint.path))
                if not {"N", "CA", "C"}.issubset(residue["atom_names"])
            ]
            if missing:
                raise ValueError(f"Unresolved mainchain anchors in {endpoint.path}: {missing}")
            preparation_seed = (20261205 + int(file_hash(endpoint.path)[:8], 16)) % (2**31 - 1)
            self.native_cache[endpoint.path] = self.tmol.pose_stack_from_file(
                endpoint.path, self.device, param_db=self.param_db,
                packer_seed=preparation_seed,
            )
        self.native_cache.move_to_end(endpoint.path)
        pose = self.native_cache[endpoint.path]
        observed = self.tmol.get_sequence(pose)
        if observed != endpoint.expected_sequence:
            raise ValueError(f"TMol sequence mismatch at {endpoint.path}: expected {endpoint.expected_sequence}, got {observed}")
        if len(self.native_cache) > 6:
            self.native_cache.popitem(last=False)
        return pose

    def shell(self, unit):
        residues = self.pdb_residues(unit["pdb_path"])
        expected = unit["sequence"]
        observed = "".join(THREE_TO_ONE[record["name"]] for record in residues)
        if expected != observed:
            raise ValueError(f"Prepared native sequence mismatch for {unit['id']}")
        targets = [int(mutation[0]) for mutation in unit["mutations"]]
        if any(index < 0 or index >= len(residues) for index in targets):
            raise ValueError(f"Mutation outside prepared protein for {unit['id']}")
        if not targets:
            return []
        query = self.np.asarray([xyz for index in targets for xyz in residues[index]["coords"]], dtype=float)
        shell = []
        for index, residue in enumerate(residues):
            xyz = self.np.asarray(residue["coords"], dtype=float)
            minimum = ((xyz[:, None] - query[None, :]) ** 2).sum(-1).min()
            if minimum <= PROTOCOL["shell_angstrom"] ** 2:
                shell.append(index)
        if not set(targets).issubset(shell):
            raise ValueError("Target absent from its own packing shell")
        return shell

    def endpoints(self, unit):
        shell = set(self.shell(unit))
        n_residues = len(unit["sequence"])
        roles = {"C": (unit["pdb_path"], list(range(n_residues)))}
        if unit["task"] == "binding":
            partners = unit["partner_indices"]
            if set(partners["left"]) & set(partners["right"]):
                raise ValueError("Binding partners overlap")
            if set(partners["left"]) | set(partners["right"]) != set(range(n_residues)):
                raise ValueError("Binding partners do not cover the prepared complex")
            paths = unit["partner_pdb_paths"]
            roles.update({"A": (paths["left"], sorted(partners["left"])), "B": (paths["right"], sorted(partners["right"]))})
        endpoints = []
        for role, (path, indices) in roles.items():
            mapping = {global_index: local for local, global_index in enumerate(indices)}
            sequence = "".join(unit["sequence"][i] for i in indices)
            for state in ("WT", "Mut"):
                changes = {mapping[int(i)]: amino_acid for i, amino_acid in unit["mutations"] if int(i) in mapping} if state == "Mut" else {}
                endpoints.append(Endpoint(unit, role, state, path, indices, sequence, changes,
                                          [mapping[i] for i in sorted(shell) if i in mapping]))
        return endpoints

    def add_samplers(self, task):
        for sampler in self.samplers:
            task.add_conformer_sampler(sampler)

    def block_mask(self, pose, endpoints):
        mask = self.torch.zeros_like(pose.block_type_ind, dtype=self.torch.bool)
        for row, endpoint in enumerate(endpoints):
            mask[row, endpoint.shell] = True
        return mask

    def pack_endpoint_identities(self, batch, endpoints, seed):
        torch, tmol = self.torch, self.tmol
        task = tmol.PackerTask(batch, tmol.PackerPalette())
        target_mask = torch.zeros_like(batch.block_type_ind, dtype=torch.bool)
        for row, endpoint in enumerate(endpoints):
            for index in endpoint.substitutions:
                target_mask[row, index] = True
        task.restrict_to_repacking(~target_mask)
        for row, endpoint in enumerate(endpoints):
            for index, amino_acid in endpoint.substitutions.items():
                mask = torch.zeros_like(target_mask)
                mask[row, index] = True
                task.restrict_absent_name3s({ONE_TO_THREE[amino_acid]}, mask)
        task.disable_packing_by_block_mask(~self.block_mask(batch, endpoints))
        self.add_samplers(task)
        return tmol.pack_rotamers(batch, self.sfxn, task, seed=seed)

    def metadata_cpu(self, batch):
        # One small device-to-host transfer replaces per-residue CUDA scalar
        # reads; both tensors have the same [pose, block] shape and int64 dtype.
        metadata = self.torch.stack((batch.block_coord_offset64, batch.block_type_ind64))
        return metadata.detach().cpu().numpy()

    def atom_groups(self, residue_type):
        key = id(residue_type)
        if key not in self.atom_selection_cache:
            backbone = tuple((index, atom.name) for index, atom in enumerate(residue_type.atoms)
                             if atom.name in ("N", "CA", "C", "O", "OXT"))
            sidechain = self.np.asarray([index for index, atom in enumerate(residue_type.atoms)
                                        if atom.name not in BACKBONE_ATOM_NAMES], dtype=self.np.int64)
            # Retain the type as well so Python cannot reuse its identity while
            # the cached local atom indices are still present.
            self.atom_selection_cache[key] = (residue_type, backbone, sidechain)
        return self.atom_selection_cache[key][1:]

    def coordinate_mask(self, batch, endpoints):
        offsets, types = self.metadata_cpu(batch)
        mask = self.np.zeros(tuple(batch.coords.shape[:-1]), dtype=self.np.bool_)
        for row, endpoint in enumerate(endpoints):
            for index in endpoint.shell:
                offset = int(offsets[row, index])
                block_type = int(types[row, index])
                residue_type = batch.packed_block_types.active_block_types[block_type]
                _, sidechain = self.atom_groups(residue_type)
                mask[row, offset + sidechain] = True
        return self.torch.from_numpy(mask).to(self.device)

    def verify_sequences(self, batch, endpoints):
        for row, endpoint in enumerate(endpoints):
            sequence = list(endpoint.expected_sequence)
            for index, identity in endpoint.substitutions.items():
                sequence[index] = identity
            if self.tmol.get_sequence(batch, row) != "".join(sequence):
                raise RuntimeError(f"Packed sequence mismatch for {endpoint.unit['id']}, {endpoint.role}, {endpoint.state}")

    def backbone_snapshot(self, batch):
        offsets, types = self.metadata_cpu(batch)
        # Transfer the coordinate array once, then gather every checked atom
        # on the CPU instead of synchronizing CUDA for each individual atom.
        coordinates = batch.coords.detach().cpu().numpy()
        snapshots = []
        for row in range(batch.n_poses):
            keys, indices = [], []
            for index in range(batch.max_n_blocks):
                type_index = int(types[row, index])
                if type_index < 0:
                    continue
                offset = int(offsets[row, index])
                block_type = batch.packed_block_types.active_block_types[type_index]
                backbone, _ = self.atom_groups(block_type)
                for atom_index, atom_name in backbone:
                    keys.append((index, atom_name))
                    indices.append(offset + atom_index)
            snapshots.append((tuple(keys), coordinates[row, self.np.asarray(indices, dtype=self.np.int64)].copy()))
        return snapshots

    def verify_backbone(self, batch, original):
        current = self.backbone_snapshot(batch)
        maximum = 0.0
        for row, (expected, actual) in enumerate(zip(original, current)):
            expected_keys, expected_coordinates = expected
            actual_keys, actual_coordinates = actual
            if set(expected_keys) != set(actual_keys):
                raise RuntimeError(f"Backbone atom membership changed in pose {row}")
            if expected_keys != actual_keys:
                locations = {key: index for index, key in enumerate(actual_keys)}
                actual_coordinates = actual_coordinates[[locations[key] for key in expected_keys]]
            if not len(expected_keys):
                continue
            delta = self.np.abs(expected_coordinates - actual_coordinates)
            maximum = max(maximum, float(delta.max()))
            close = self.np.isclose(expected_coordinates, actual_coordinates, atol=1e-4, rtol=0,
                                    equal_nan=False)
            if not bool(close.all()):
                atom_index = int(self.np.argwhere(~close)[0, 0])
                raise RuntimeError(f"Backbone atom moved in pose {row}, {expected_keys[atom_index]}")
        return maximum

    def minimizer_diagnostics(self, minimizer, active_rows, endpoint_count):
        """Read the official optimizer's termination state without changing it."""
        active_set = set(active_rows)
        records = [{"termination": "unknown" if row in active_set else "no_movable_dofs"}
                   for row in range(endpoint_count)]
        if not active_rows:
            return records
        try:
            optimizer = minimizer.minimizer.optimizer
            group = optimizer.param_groups[0]
            state = optimizer.state[group["params"][0]]
            fields = ("converged", "stalled", "needs_reset", "was_reset", "small_steps")
            available, tensors, missing = [], [], []
            for field in fields:
                value = state.get(field)
                if self.torch.is_tensor(value) and value.numel() == len(active_rows):
                    available.append(field)
                    tensors.append(value.detach().reshape(-1).to(dtype=self.torch.int64))
                else:
                    missing.append(field)
            # One small transfer for all per-endpoint flags/counters.
            values = self.torch.stack(tensors).cpu().tolist() if tensors else []
            shared = {}
            for field, output_name in (("n_iter", "shared_stage_iterations"),
                                       ("func_evals", "shared_stage_function_evaluations")):
                value = state.get(field)
                if value is None:
                    missing.append(field)
                    shared[output_name] = None
                else:
                    shared[output_name] = int(value.detach().cpu().item()) if self.torch.is_tensor(value) else int(value)
            shared["configured_max_iter"] = int(group["max_iter"]) if group.get("max_iter") is not None else None
            if shared["configured_max_iter"] is None:
                missing.append("max_iter")
            for local, original in enumerate(active_rows):
                row = records[original]
                row.update(shared)
                for field, entries in zip(available, values):
                    row[field] = int(entries[local]) if field == "small_steps" else bool(entries[local])
                if missing:
                    row["missing_fields"] = list(missing)
                iterations, maximum = shared["shared_stage_iterations"], shared["configured_max_iter"]
                known_flags = "converged" in row and "stalled" in row
                row["max_iter_reached"] = (bool(iterations >= maximum and not row["converged"] and not row["stalled"])
                                           if known_flags and iterations is not None and maximum is not None else None)
                if row.get("converged"):
                    row["termination"] = "converged"
                elif row.get("stalled"):
                    row["termination"] = "stalled"
                elif row["max_iter_reached"]:
                    row["termination"] = "max_iter_reached"
        except Exception as error:
            for original in active_rows:
                records[original].update(diagnostic_error=repr(error),
                                         missing_fields=["optimizer_state_unavailable"])
        return records

    def score(self, units, seed):
        torch, tmol = self.torch, self.tmol
        endpoints = [endpoint for unit in units for endpoint in self.endpoints(unit)]
        poses = [self.pose(endpoint) for endpoint in endpoints]
        batch = tmol.PoseStackBuilder.from_poses(poses, self.device)
        backbone = self.backbone_snapshot(batch)
        # Both WT and mutant start from independent copies of the same deposited coordinates.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        batch = self.pack_endpoint_identities(batch, endpoints, seed)
        self.verify_sequences(batch, endpoints)
        initial_backbone_change = self.verify_backbone(batch, backbone)

        def restrict_task(task):
            task.restrict_to_repacking()
            task.disable_packing_by_block_mask(~self.block_mask(batch, endpoints))
            self.add_samplers(task)

        owner = self

        class ShellSidechainMinimizer(tmol.CartesianRelaxMinimizer):
            # Repacking can exchange same-name3 residue variants (for example
            # histidine protonation states) with different atom layouts. Rebuild
            # the fixed-backbone mask from the *current* packed topology at each
            # official FastRelax stage rather than reusing stale atom offsets.
            maximum_backbone_change = initial_backbone_change

            def __call__(self, current, score_function, *, verbose=False, rtol=None):
                self.maximum_backbone_change = max(
                    self.maximum_backbone_change,
                    owner.verify_backbone(current, backbone),
                )
                current_mask = owner.coordinate_mask(current, endpoints)
                active_rows = current_mask.any(dim=1).nonzero(as_tuple=False).flatten().tolist()
                if not active_rows:
                    # A separated partner can have no atom in the native shell.
                    # It has no optimization variables and stays exactly fixed.
                    minimized = current.clone_sharing_topology()
                elif len(active_rows) == current.n_poses:
                    self.move_map.coord_mask = current_mask
                    minimized = super().__call__(current, score_function, verbose=verbose, rtol=rtol)
                else:
                    # TMol's segmented L-BFGS requires every pose to own at
                    # least one variable. Compact only the active endpoints;
                    # otherwise missing segments either assert or make its
                    # line-search energy vector inconsistent with segment IDs.
                    active = tmol.PoseStackBuilder.from_poses(
                        [current.split(row) for row in active_rows], owner.device,
                    )
                    self.move_map.coord_mask = owner.coordinate_mask(
                        active, [endpoints[row] for row in active_rows],
                    )
                    optimized_active = super().__call__(
                        active, score_function, verbose=verbose, rtol=rtol,
                    )
                    minimized = current.clone_sharing_topology()
                    original_offsets, original_types = owner.metadata_cpu(current)
                    active_offsets, active_types = owner.metadata_cpu(optimized_active)
                    if (optimized_active.packed_block_types is not current.packed_block_types
                            or not owner.np.array_equal(original_types[active_rows], active_types)
                            or not owner.np.array_equal(original_offsets[active_rows], active_offsets)):
                        raise RuntimeError("Cartesian minimization changed endpoint topology or atom offsets")
                    width = optimized_active.coords.shape[1]
                    if width > minimized.coords.shape[1]:
                        raise RuntimeError("Active endpoint coordinates exceed original padded layout")
                    with torch.no_grad():
                        rows = torch.as_tensor(active_rows, dtype=torch.long, device=owner.device)
                        destination = minimized.coords[rows, :width]
                        # Copy exactly the same physical atoms as the former
                        # per-block loop and retain original padding unchanged.
                        destination = torch.where(optimized_active.real_atoms.unsqueeze(-1),
                                                  optimized_active.coords, destination)
                        minimized.coords[rows, :width] = destination
                self.stage_diagnostics.append(owner.minimizer_diagnostics(
                    self, active_rows, current.n_poses,
                ))
                self.maximum_backbone_change = max(
                    self.maximum_backbone_change,
                    owner.verify_backbone(minimized, backbone),
                )
                return minimized

        minimizer = ShellSidechainMinimizer(tmol.CartesianMoveMap(), cuda_graph=self.cuda_graph)
        minimizer.stage_diagnostics = []
        from tmol.score._score_types import ScoreType
        original_weights = {term: self.sfxn.get_weight(term)
                            for term in (ScoreType.fa_ljrep, ScoreType.constraint)}
        try:
            optimized = tmol.fast_relax(batch, self.sfxn, minimizer=minimizer,
                                       task_operations=[restrict_task], num_repeats=1)
        finally:
            # The official ramp mutates the score function in place and does
            # not restore weights on an exception. Batch splitting/retries must
            # always start from the unmodified declared beta2016 weights.
            for term, weight in original_weights.items():
                self.sfxn.set_weight(term, weight)
        self.verify_sequences(optimized, endpoints)
        backbone_maximum = max(self.verify_backbone(optimized, backbone),
                               minimizer.maximum_backbone_change)
        scorer = self.sfxn.render_whole_pose_scoring_module(optimized)
        with torch.no_grad():
            values = scorer(optimized.coords).detach().cpu().tolist()
        if len(values) != len(endpoints) or not all(math.isfinite(x) for x in values):
            raise RuntimeError("Nonfinite or incomplete endpoint energy")
        torch.cuda.synchronize(self.device)
        output = {}
        for endpoint_index, (endpoint, value) in enumerate(zip(endpoints, values)):
            row = output.setdefault(endpoint.unit["id"], {"endpoint_energies": {}, "shell_residue_counts": {},
                                                          "optimization_diagnostics": {}})
            row["endpoint_energies"][endpoint.role + "_" + endpoint.state] = value
            row["shell_residue_counts"][endpoint.role] = len(endpoint.shell)
            row["optimization_diagnostics"][endpoint.role + "_" + endpoint.state] = [
                dict(stage=stage + 1, **records[endpoint_index])
                for stage, records in enumerate(minimizer.stage_diagnostics)
            ]
        for unit in units:
            energies = output[unit["id"]]["endpoint_energies"]
            change = energies["C_Mut"] - energies["C_WT"]
            if unit["task"] == "binding":
                change -= energies["A_Mut"] - energies["A_WT"]
                change -= energies["B_Mut"] - energies["B_WT"]
            output[unit["id"]].update(ddg=change, score=-change, seed=seed,
                                      maximum_backbone_coordinate_change=backbone_maximum)
        del scorer, optimized, batch, poses, endpoints
        gc.collect()
        return output


def request_batches(units, max_variants, residue_budget):
    current = []
    maximum_length = 0
    for unit in sorted(units, key=lambda item: (len(item["sequence"]), item["context_id"], item["id"])):
        endpoints = 6 if unit["task"] == "binding" else 2
        proposed = max(maximum_length, len(unit["sequence"])) * endpoints * (len(current) + 1)
        if current and (len(current) >= max_variants or proposed > residue_budget):
            yield current
            current = []
            maximum_length = 0
        current.append(unit)
        maximum_length = max(maximum_length, len(unit["sequence"]))
    if current:
        yield current


def execution_indices(batch_count):
    """Visit large, middle and small existing batches, then the remainder."""
    candidates = [*range(max(0, batch_count - 2), batch_count),
                  *range(max(0, batch_count // 2 - 1), min(batch_count, batch_count // 2 + 1)),
                  *range(min(2, batch_count)), *range(batch_count)]
    return list(dict.fromkeys(candidates))


def result_path(out, unit):
    return out / "predictions" / (object_hash({"id": unit["id"], "context": unit["context_id"]}) + ".json")


def assert_completed(path, unit, protocol_hash):
    if not path.exists():
        return False
    row = read_json(path)
    if row.get("protocol_sha256") != protocol_hash or row.get("id") != unit["id"]:
        raise RuntimeError(f"Conflicting prior prediction in {path}")
    return row.get("status") == "complete"


def evaluate_batch(scorer, units, out, protocol_hash, split_path=""):
    paths = [result_path(out, unit) for unit in units]
    if all(assert_completed(path, unit, protocol_hash) for path, unit in zip(paths, units)):
        return {"complete": len(units), "reused": len(units), "failed": 0}
    batch_key = object_hash({"unit_ids": [unit["id"] for unit in units], "split_path": split_path})
    start = time.perf_counter()
    try:
        trajectory_data = {unit["id"]: [] for unit in units}
        seeds = [(seed + int(batch_key[:8], 16)) % (2**31 - 1) for seed in PROTOCOL["trajectory_seeds"]]
        for seed in seeds:
            values = scorer.score(units, seed)
            for unit in units:
                trajectory_data[unit["id"]].append(values[unit["id"]])
        elapsed = time.perf_counter() - start
        for path, unit in zip(paths, units):
            records = trajectory_data[unit["id"]]
            result = {"status": "complete", "id": unit["id"], "context_id": unit["context_id"],
                      "task": unit["task"], "protocol_sha256": protocol_hash, "batch_key": batch_key,
                      "batch_size": len(units), "trajectories": records,
                      "score": math.fsum(record["score"] for record in records) / len(records),
                      "ddg": math.fsum(record["ddg"] for record in records) / len(records),
                      "elapsed_batch_seconds": elapsed, "completed_utc": utcnow()}
            write_json(path, result)
        return {"complete": len(units), "reused": 0, "failed": 0}
    except Exception as error:
        issue = {"utc": utcnow(), "ids": [unit["id"] for unit in units], "batch_key": batch_key,
                 "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
        write_json(out / "attempt_errors" / (batch_key + ".json"), issue)
        # The traceback owns failed score/minimizer frames and their CUDA
        # tensors. Release those references before recursively trying smaller
        # batches; empty_cache alone cannot release reachable tensor storage.
        error.__traceback__ = None
        error.__context__ = None
        error.__cause__ = None
        gc.collect()
        scorer.native_cache.clear()
        scorer.torch.cuda.empty_cache()
        if len(units) > 1:
            cut = len(units) // 2
            left = evaluate_batch(scorer, units[:cut], out, protocol_hash, split_path + "L")
            right = evaluate_batch(scorer, units[cut:], out, protocol_hash, split_path + "R")
            return {key: left[key] + right[key] for key in left}
        unit = units[0]
        write_json(paths[0], dict(issue, status="failed", id=unit["id"], context_id=unit["context_id"],
                                 protocol_sha256=protocol_hash))
        return {"complete": 0, "reused": 0, "failed": 1}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--units", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--task", choices=("binding", "stability"), required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--max-variants", type=int, default=4)
    cli.add_argument("--residue-budget", type=int, default=8000)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--limit-batches", type=int)
    cli.add_argument("--cuda-graph", action="store_true")
    args = cli.parse_args()
    if args.threads < 1 or args.max_variants < 1 or args.residue_budget < 1 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid resource or sharding arguments")
    units = [json.loads(line) for line in args.units.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    units = [unit for unit in units if unit["task"] == args.task]
    if not units:
        raise ValueError("No requested task units")
    if len({unit["id"] for unit in units}) != len(units):
        raise ValueError("Duplicate prediction identifiers in task manifest")
    args.out.mkdir(parents=True, exist_ok=True)
    invalid = [{"id": unit["id"], "context_id": unit["context_id"], "error": unit.get("error")}
               for unit in units if unit.get("status") != "ready"]
    if invalid:
        write_json(args.out / "blocked_preparation.json", {
            "status": "blocked", "task": args.task, "units": len(units),
            "unready_count": len(invalid), "unready_units": invalid,
        })
        raise RuntimeError(f"Full-panel preparation has {len(invalid)} unready units; no subset inference started")
    contract = dict(PROTOCOL, input_manifest_sha256=file_hash(args.units),
                    max_variants=args.max_variants, residue_budget=args.residue_budget,
                    cuda_graph=args.cuda_graph, worker_sha256=file_hash(Path(__file__)))
    protocol_hash = object_hash(contract)
    contract_path = args.out / "protocol.json"
    if contract_path.exists() and read_json(contract_path) != contract:
        raise RuntimeError("Output directory is bound to a different frozen protocol")
    write_json(contract_path, contract)
    scorer = Scorer(args.device, args.threads, args.cuda_graph)
    totals = {"complete": 0, "reused": 0, "failed": 0}
    started = utcnow()
    batches = list(request_batches(units, args.max_variants, args.residue_budget))
    layout = [{"index": i, "unit_ids": [unit["id"] for unit in batch]} for i, batch in enumerate(batches)]
    write_json(args.out / "batch_layout.json", layout)
    order = execution_indices(len(batches))
    write_json(args.out / "execution_order.json", [
        {"schedule_index": position, "batch_index": number, "shard": number % args.shards}
        for position, number in enumerate(order)
    ])
    processed_batches = 0
    scheduled_batches = sum(number % args.shards == args.shard for number in order)
    for schedule_index, number in enumerate(order):
        if number % args.shards != args.shard:
            continue
        if args.limit_batches is not None and processed_batches >= args.limit_batches:
            break
        batch = batches[number]
        result = evaluate_batch(scorer, batch, args.out, protocol_hash)
        processed_batches += 1
        for key in totals:
            totals[key] += result[key]
        status = {"task": args.task, "started_utc": started, "updated_utc": utcnow(),
                  "batch_index": number, "batches": len(batches), "units": len(units),
                  "processed_batches": processed_batches, "scheduled_batches": scheduled_batches,
                  "schedule_index": schedule_index,
                  "shard": args.shard, "shards": args.shards, **totals}
        write_json(args.out / f"status_shard{args.shard}.json", status)
        print(json.dumps(status), flush=True)
    if totals["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
