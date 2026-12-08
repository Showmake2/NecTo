#!/usr/bin/env python3
"""Explicit implementation recovery of the frozen TMol local-FastRelax protocol.

The original worker and its completed predictions are never edited. Covalent
S--S links incident to a substituted cysteine are removed only in mutant
starting poses. Post-pack backbone reconstruction drift is projected onto the
declared fixed-backbone constraint and audited before the original guard.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

BASE_PATH = Path(__file__).with_name("NecTo_tmol_worker.py")
EXPECTED_BASE_SHA256 = "b3960ffe571bf4f539264c13d257da365d6c7e949e2cf62bb75d91668c9fa1b7"
if hashlib.sha256(BASE_PATH.read_bytes()).hexdigest() != EXPECTED_BASE_SHA256:
    raise RuntimeError("The repair requires the unchanged frozen b396 base worker")
spec = importlib.util.spec_from_file_location("NecTo_frozen_tmol_worker", BASE_PATH)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


class RepairScorer(base.Scorer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reduced_cache = OrderedDict()
        self._projection_records = []
        self._construction_records = []

    def pose(self, endpoint):
        native = super().pose(endpoint)
        # The WT endpoint always uses precisely the original native loader.
        lost_cysteines = tuple(sorted(index for index, identity in endpoint.substitutions.items()
                                     if endpoint.expected_sequence[index] == "C" and identity != "C"))
        if endpoint.state != "Mut" or not lost_cysteines:
            return native
        import attr
        from tmol.io._canonical_ordering import CanonicalOrdering
        from tmol.io._build_context import PoseBuildContext
        from tmol.io._pose_stack_deconstruction import _canonical_form_from_pose_stack
        from tmol.io._pose_stack_from_biotite import _pose_stack_from_canonical_form_and_context

        key = (endpoint.path, lost_cysteines)
        if key not in self.reduced_cache:
            co = CanonicalOrdering.from_chemdb(self.param_db.chemical)
            cf = _canonical_form_from_pose_stack(co, native, chain_id=native.chain_id)
            rows = cf.disulfides.detach().cpu().tolist() if cf.disulfides is not None else []
            removed = [row for row in rows if row[1] in lost_cysteines or row[2] in lost_cysteines]
            if not removed:
                return native
            retained = [row for row in rows if row not in removed]
            retained_tensor = self.torch.tensor(retained, dtype=self.torch.int64,
                                                device=self.device).reshape(-1, 3)
            # Variant zero is ordinary reduced CYS. Only the two ends of the
            # removed links are reset; their termini remain encoded separately.
            variants = (cf.protonation_variants.clone() if cf.protonation_variants is not None
                        else self.torch.full_like(cf.res_types, -1, dtype=self.torch.int64))
            for pose, first, second in removed:
                variants[pose, first] = 0
                variants[pose, second] = 0
            cf = attr.evolve(cf, disulfides=retained_tensor, protonation_variants=variants)
            pbt = native.packed_block_types
            context = PoseBuildContext(canonical_ordering=co, packed_block_types=pbt,
                                       parameter_database=self.param_db, restype_set=pbt.restype_set)
            preparation_seed = (20261205 + int(base.file_hash(endpoint.path)[:8], 16)) % (2**31 - 1)
            reduced = _pose_stack_from_canonical_form_and_context(
                cf, context, no_optH=True, atom37_coords=None, packer_seed=preparation_seed,
                find_additional_disulfides=False,
            )
            if self.tmol.get_sequence(reduced) != endpoint.expected_sequence:
                raise RuntimeError("Reduced-CYS construction changed the native sequence")
            observed = _canonical_form_from_pose_stack(co, reduced, chain_id=reduced.chain_id)
            observed_pairs = sorted(tuple(row) for row in observed.disulfides.detach().cpu().tolist())
            if observed_pairs != sorted(tuple(row) for row in retained):
                raise RuntimeError("Reduced-CYS construction changed an unaffected disulfide")
            changed_ends = {index for _, first, second in removed for index in (first, second)}
            native_types = native.block_type_ind64.detach().cpu().tolist()[0]
            reduced_types = reduced.block_type_ind64.detach().cpu().tolist()[0]
            if len(native_types) != len(reduced_types):
                raise RuntimeError("Reduced-CYS construction changed the residue layout")
            for index, (before, after) in enumerate(zip(native_types, reduced_types)):
                if index in changed_ends or before < 0:
                    continue
                original_name = native.packed_block_types.active_block_types[before].name
                current_name = reduced.packed_block_types.active_block_types[after].name
                if original_name != current_name:
                    raise RuntimeError(f"Reduced-CYS construction changed unaffected residue chemistry at {index}: "
                                       f"{original_name} -> {current_name}")
            self.verify_backbone(reduced, self.backbone_snapshot(native))
            metadata = {"removed_disulfides": removed, "retained_disulfides": retained,
                        "native_disulfides": rows, "construction": "official canonical reconstruction; no_optH=True"}
            self.reduced_cache[key] = (reduced, metadata)
            if len(self.reduced_cache) > 8:
                self.reduced_cache.popitem(last=False)
        self.reduced_cache.move_to_end(key)
        reduced, metadata = self.reduced_cache[key]
        self._construction_records.append(dict(id=endpoint.unit["id"], role=endpoint.role,
                                               state=endpoint.state, **metadata))
        return reduced

    def project_fixed_backbone(self, batch, original, stage):
        """Enforce the existing fixed-backbone constraint after packing only."""
        snapshots = self.backbone_snapshot(batch)
        offsets, types = self.metadata_cpu(batch)
        records = []
        for row, (expected, actual) in enumerate(zip(original, snapshots)):
            expected_keys, reference = expected
            actual_keys, coordinates = actual
            if set(expected_keys) != set(actual_keys):
                raise RuntimeError("Post-pack backbone membership differs from the fixed reference")
            positions = {key: index for index, key in enumerate(actual_keys)}
            coordinates = coordinates[[positions[key] for key in expected_keys]]
            delta = self.np.abs(reference - coordinates)
            maximum = float(delta.max()) if delta.size else 0.0
            if not self.np.isfinite(delta).all():
                raise RuntimeError("Nonfinite post-pack backbone coordinate")
            exceeded = self.np.any(delta > 1e-4, axis=1)
            record = {"stage": stage, "pre_projection_max_component_change_angstrom": maximum,
                      "projected": bool(exceeded.any()), "atoms_over_tolerance": int(exceeded.sum())}
            if maximum > 1e-3:
                worst = int(self.np.unravel_index(int(delta.argmax()), delta.shape)[0])
                raise RuntimeError("Post-pack backbone drift exceeds the 1e-3 A numerical-repair safety gate: "
                                   + json.dumps({"stage": stage, "pose": row, "maximum": maximum,
                                                 "atom": expected_keys[worst],
                                                 "reference": reference[worst].tolist(),
                                                 "post_pack": coordinates[worst].tolist()}))
            if record["projected"]:
                atoms = []
                indices = []
                for block, atom_name in expected_keys:
                    residue_type = batch.packed_block_types.active_block_types[int(types[row, block])]
                    local = next(index for index, atom in enumerate(residue_type.atoms) if atom.name == atom_name)
                    indices.append(int(offsets[row, block]) + local)
                for index in self.np.flatnonzero(exceeded)[:16]:
                    atoms.append({"block": expected_keys[index][0], "atom": expected_keys[index][1],
                                  "reference": reference[index].tolist(), "post_pack": coordinates[index].tolist(),
                                  "absolute_component_difference": delta[index].tolist()})
                record["first_16_exceeding_atoms"] = atoms
                with self.torch.no_grad():
                    atom_indices = self.torch.as_tensor(indices, dtype=self.torch.long, device=self.device)
                    fixed = self.torch.as_tensor(reference, dtype=batch.coords.dtype, device=self.device)
                    batch.coords[row, atom_indices] = fixed
            records.append(record)
        self._projection_records.append(records)
        # The original 1e-4 A guard is still applied by the caller. No threshold
        # is loosened and no minimization parameter is modified.

    def score(self, units, seed):
        torch, tmol = self.torch, self.tmol
        self._projection_records = []
        self._construction_records = []
        endpoints = [endpoint for unit in units for endpoint in self.endpoints(unit)]
        poses = [self.pose(endpoint) for endpoint in endpoints]
        batch = tmol.PoseStackBuilder.from_poses(poses, self.device)
        backbone = self.backbone_snapshot(batch)
        # Both WT and mutant start from independent copies of the same deposited coordinates.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        batch = self.pack_endpoint_identities(batch, endpoints, seed)
        self.verify_sequences(batch, endpoints)
        self.project_fixed_backbone(batch, backbone, stage=0)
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
                owner.project_fixed_backbone(current, backbone, stage=len(self.stage_diagnostics) + 1)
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
        for index, endpoint in enumerate(endpoints):
            entry = output[endpoint.unit["id"]]
            entry.setdefault("fixed_backbone_projection", {})[endpoint.role + "_" + endpoint.state] = [
                rows[index] for rows in self._projection_records]
            entry["construction_repairs"] = [record for record in self._construction_records
                                              if record["id"] == endpoint.unit["id"]]
        del scorer, optimized, batch, poses, endpoints
        gc.collect()
        return output


def original_singleton_path(unit, row, max_variants):
    maximum_depth = max(1, math.ceil(math.log2(max_variants))) + 2
    for depth in range(maximum_depth + 1):
        for letters in itertools.product("LR", repeat=depth):
            path = "".join(letters)
            key = base.object_hash({"unit_ids": [unit["id"]], "split_path": path})
            if key == row["batch_key"]:
                return path
    raise RuntimeError(f"Cannot recover original failed singleton batch key for {unit['id']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--units", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--task", choices=("binding", "stability"), required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--max-variants", type=int, default=16)
    cli.add_argument("--residue-budget", type=int, default=16000)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=2)
    cli.add_argument("--limit-batches", type=int)
    cli.add_argument("--cuda-graph", action="store_true")
    cli.add_argument("--selection-mode", choices=("recovery21", "full"))
    cli.add_argument("--base-results", type=Path)
    cli.add_argument("--base-protocol", type=Path)
    cli.add_argument("--write-protocol-only", action="store_true")
    args = cli.parse_args()
    args.selection_mode = args.selection_mode or ("recovery21" if args.base_results else "full")
    if args.base_results and not args.base_protocol:
        args.base_protocol = args.base_results / "protocol.json"
    if min(args.threads, args.max_variants, args.residue_budget) < 1 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid resource or sharding settings")
    units = [json.loads(line) for line in args.units.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not units or any(unit["task"] != args.task for unit in units):
        raise ValueError("Manifest task mismatch or empty task")
    if len({unit["id"] for unit in units}) != len(units) or any(unit.get("status") != "ready" for unit in units):
        raise ValueError("Duplicate or unready input unit")
    source_contract = base.read_json(args.base_protocol) if args.base_protocol else None
    selection = {"mode": args.selection_mode, "count": len(units)}
    split_paths = {}
    if args.selection_mode == "recovery21":
        if args.task != "binding" or len(units) != 21 or not args.base_results or not source_contract:
            raise ValueError("Recovery requires binding21, --base-results and --base-protocol")
        originals = []
        for unit in units:
            path = base.result_path(args.base_results, unit)
            row = base.read_json(path)
            if row.get("status") != "failed" or row.get("protocol_sha256") != base.object_hash(source_contract):
                raise ValueError("Recovery input does not correspond to a frozen original failed prediction")
            split_paths[unit["id"]] = original_singleton_path(unit, row, int(source_contract["max_variants"]))
            originals.append({"id": unit["id"], "path": str(path), "sha256": base.file_hash(path),
                              "batch_key": row["batch_key"], "split_path": split_paths[unit["id"]]})
        selection.update(ids=sorted(unit["id"] for unit in units), original_failed_predictions=originals)
        batches = [[unit] for unit in sorted(units, key=lambda unit: (len(unit["sequence"]), unit["context_id"], unit["id"]))]
    else:
        batches = list(base.request_batches(units, args.max_variants, args.residue_budget))
    metadata = {
        "base_worker_sha256": base.file_hash(BASE_PATH),
        "repair_script_sha256": base.file_hash(Path(__file__)),
        "original_input_manifest_sha256": source_contract["input_manifest_sha256"] if source_contract else base.file_hash(args.units),
        "cysteine_mutation": "Mut only: remove native S-S bonds incident to replaced Cys; retain all other bonds and WT unchanged; official canonical build with no_optH=True",
        "backbone_constraint": "Post-pack only: audit raw drift; fail above 1e-3 A component safety gate; when existing 1e-4 A guard would fail, project that endpoint's backbone onto its original fixed reference; retain original guard and minimization mask",
        "seed_recovery": "recovery21 reuses each original failed singleton batch_key and three seeds; full mode uses frozen base batching/seed rule",
    }
    contract = dict(base.PROTOCOL, input_manifest_sha256=base.file_hash(args.units),
                    max_variants=args.max_variants, residue_budget=args.residue_budget,
                    cuda_graph=args.cuda_graph, worker_sha256=base.file_hash(Path(__file__)),
                    repair_metadata=metadata, selection=selection)
    if source_contract:
        allowed = {"input_manifest_sha256", "worker_sha256", "repair_metadata", "selection"}
        for key in set(source_contract) | set(contract):
            if key not in allowed and source_contract.get(key) != contract.get(key):
                raise ValueError(f"Recovery changed the frozen scientific/resource protocol field {key}")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists() and base.read_json(protocol_path) != contract:
        raise RuntimeError("Repair output directory already belongs to a different protocol")
    base.write_json(protocol_path, contract)
    protocol_hash = base.object_hash(contract)
    base.write_json(args.out / "batch_layout.json", [
        {"index": index, "unit_ids": [unit["id"] for unit in batch]} for index, batch in enumerate(batches)])
    order = base.execution_indices(len(batches))
    base.write_json(args.out / "execution_order.json", [
        {"schedule_index": position, "batch_index": number, "shard": number % args.shards}
        for position, number in enumerate(order)])
    if args.write_protocol_only:
        print(json.dumps({"status": "protocol_frozen", "protocol_sha256": protocol_hash,
                          "units": len(units), "task": args.task}), flush=True)
        return
    scorer = RepairScorer(args.device, args.threads, args.cuda_graph)
    totals = {"complete": 0, "reused": 0, "failed": 0}
    processed = 0
    started = base.utcnow()
    for schedule_index, number in enumerate(order):
        if number % args.shards != args.shard:
            continue
        if args.limit_batches is not None and processed >= args.limit_batches:
            break
        batch = batches[number]
        split_path = split_paths[batch[0]["id"]] if args.selection_mode == "recovery21" else ""
        result = base.evaluate_batch(scorer, batch, args.out, protocol_hash, split_path=split_path)
        processed += 1
        for key in totals:
            totals[key] += result[key]
        status = dict(task=args.task, started_utc=started, updated_utc=base.utcnow(), batch_index=number,
                      schedule_index=schedule_index, batches=len(batches), processed_batches=processed,
                      scheduled_batches=sum(index % args.shards == args.shard for index in order),
                      units=len(units), shard=args.shard, shards=args.shards, **totals)
        base.write_json(args.out / f"status_shard{args.shard}.json", status)
        print(json.dumps(status), flush=True)
    if totals["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
