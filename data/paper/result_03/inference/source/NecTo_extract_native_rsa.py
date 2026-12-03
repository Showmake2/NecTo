#!/usr/bin/env python3
"""Independently measure native heavy-atom solvent accessibility for the frozen BB150k panel."""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree

AA = "ACDEFGHIKLMNPQRSTVWY"
CHECKPOINT_SHA = "a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890"
PROBE_A = 1.4
RADII_A = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
# Tien et al. 2013, theoretical ALLOWED-region maximum ASA (Å²), Table 1.
MAX_ASA = dict(zip(AA, (129, 167, 193, 223, 240, 104, 224, 197, 236, 201,
                       224, 195, 159, 225, 274, 155, 172, 174, 285, 263)))
HEADER = (
    "protein_id", "sample_id", "source", "position", "chain_index", "chain_id",
    "residue_index", "insertion_code", "native_aa", "sasa_A2", "rsa",
    "expected_atoms", "observed_atoms", "native_complete", "model_eligible",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(reference):
    path = Path(reference["path"])
    require(path.is_absolute() and digest(path) == reference["sha256"], f"Source pin differs: {path}")
    return path


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def source_module(path):
    name = "NecToRsaD0Adapter"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def process_identity():
    identity = dict(host=socket.gethostname(), pid=os.getpid(), argv=sys.argv)
    if sys.platform == "linux":
        comm_path = Path("/proc/self/comm")
        if not comm_path.read_text().strip().startswith("NecTo"):
            libc = ctypes.CDLL(None)
            require(libc.prctl(15, b"NecToRsa", 0, 0, 0) == 0, "Failed to set NecToRsa comm")
        identity.update(
            comm=comm_path.read_text().strip(),
            start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
            argv=[arg.decode() for arg in Path("/proc/self/cmdline").read_bytes().split(b"\0") if arg],
            session=os.environ.get("NECTO_TMUX_SESSION"),
        )
        require(identity["comm"].startswith("NecTo"), "Operating-system process name lacks NecTo")
    return identity


def unit_sphere(points):
    theta = np.arange(points) * (np.pi * (3.0 - np.sqrt(5.0)))
    z = 1.0 - (2 * np.arange(points) + 1) / points
    xy = np.sqrt(1.0 - z * z)
    return np.stack((xy * np.cos(theta), xy * np.sin(theta), z), axis=-1)


def visible_counts_numpy(points, ends, delta, cut):
    result = np.full(len(ends) - 1, len(points), dtype=np.int64)
    for i, (left, right) in enumerate(zip(ends[:-1], ends[1:])):
        if left != right:
            hidden = np.any(points @ delta[left:right].T > cut[left:right], axis=1)
            result[i] -= np.count_nonzero(hidden)
    return result


def visible_counts_loop(points, ends, delta, cut):
    result = np.empty(len(ends) - 1, dtype=np.int64)
    for i in range(len(result)):
        visible = 0
        for p in range(len(points)):
            for j in range(ends[i], ends[i + 1]):
                dot = (points[p, 0] * delta[j, 0] + points[p, 1] * delta[j, 1]
                       + points[p, 2] * delta[j, 2])
                if dot > cut[j]:
                    break
            else:
                visible += 1
        result[i] = visible
    return result


def surface_area(xyz, inflated, points, count_kernel=visible_counts_numpy):
    if not len(xyz):
        return np.empty(0, dtype=np.float64), 0
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(2 * inflated.max(), output_type="ndarray")
    centers = np.concatenate((pairs[:, 0], pairs[:, 1]))
    neighbors = np.concatenate((pairs[:, 1], pairs[:, 0]))
    delta = xyz[neighbors] - xyz[centers]
    distances2 = np.einsum("ij,ij->i", delta, delta)
    # Open ball occlusion. For exact co-located equal spheres keep one owner.
    equal_spheres = (distances2 == 0) & (inflated[centers] == inflated[neighbors])
    overlaps = (distances2 < (inflated[centers] + inflated[neighbors]) ** 2) & (
        ~equal_spheres | (neighbors < centers))
    cut = (inflated[centers] ** 2 + distances2 - inflated[neighbors] ** 2) / (2 * inflated[centers])
    cut[equal_spheres] = -1.0
    selected = np.flatnonzero(overlaps)
    order = np.lexsort((neighbors[selected], distances2[selected], centers[selected]))
    selected = selected[order]
    ends = np.r_[0, np.cumsum(np.bincount(centers[selected], minlength=len(xyz)))]
    counts = count_kernel(points, ends, delta[selected], cut[selected])
    area = counts * (4 * np.pi * inflated ** 2 / len(points))
    return area, int(np.count_nonzero(distances2 < 0.35 ** 2) // 2)


def atom_table(atom_names):
    lookup = np.zeros((len(AA) + 1, 14), dtype=np.float64)
    for i, aa in enumerate(AA + "X"):
        names = atom_names[aa].split()
        require(4 <= len(names) <= 14 and names[:4] == ["N", "CA", "C", "O"],
                f"Unexpected atom14 order for {aa}")
        lookup[i, :len(names)] = [RADII_A[name[0]] for name in names]
    require(atom_names["W"].split()[10] == "NE1", "Unexpected Trp atom14 order")
    return lookup


def site_areas(raw, lookup, points, count_kernel):
    seq = raw["seq"]
    xyz = np.asarray(raw["xyz"], dtype=np.float64)
    mask = np.asarray(raw["mask"], dtype=bool)
    require(xyz.shape == (len(seq), 14, 3) and mask.shape == (len(seq), 14), "Atom14 shape differs")
    amino_counts = np.fromiter((AA.index(aa) if aa in AA else len(AA) for aa in seq), dtype=int)
    radii = lookup[amino_counts]
    expected_mask = radii > 0
    valid = np.isfinite(xyz).all(axis=2)
    observed = mask & valid & expected_mask
    rows, _ = np.nonzero(observed)
    area, clashes = surface_area(xyz[observed], radii[observed] + PROBE_A, points, count_kernel)
    expected = expected_mask.sum(axis=1)
    found = observed.sum(axis=1)
    complete = (expected == found) & (amino_counts < len(AA))
    sasa = np.bincount(rows, weights=area, minlength=len(seq))
    qc = dict(
        modeled_atoms=int(found.sum()), native_complete_positions=int(complete.sum()),
        observed_untyped_slots=int((mask & valid & ~expected_mask).sum()),
        observed_nonfinite_slots=int((mask & ~valid).sum()), center_pairs_under_0p35_A=clashes,
        maximum_complete_rsa=max((sasa[i] / MAX_ASA[seq[i]] for i in np.flatnonzero(complete)), default=0.0),
    )
    return sasa, expected, found, complete, qc


def panel_sources(path, expected_sha):
    require(digest(path) == expected_sha, "Collection receipt SHA differs")
    receipt = load_json(path)
    require(receipt["state"] == "complete" and receipt["checkpoint_sha256"] == CHECKPOINT_SHA,
            "Require the frozen BB150k complete self panel")
    monitor = pinned(receipt["original_monitor"])
    native = load_json(pinned(receipt["nll_contract"]))
    panel_root = Path(native["panel_root"])
    original = load_json(pinned(native["original_contract"]))
    path = panel_root / "inputs.pack"
    pack_sha = digest(path)
    require(pack_sha == original["files_sha256"]["inputs.pack"], "Original pack SHA differs")
    require(digest(monitor) == original["files_sha256"]["monitor.jsonl"], "Original monitor identities differ")
    source = load_json(pinned(native["source_config"]))
    adapter_path = pinned(native["adapter"])
    adapter = source_module(adapter_path)
    legacy, atoms = adapter.dependencies(source["legacy"], source["atoms"])
    records = [json.loads(line) for line in monitor.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(records) == len({row["input_id"] for row in records}) == 763, "Expected all 763 inputs")
    require(sum(row["length"] for row in records) == 246158, "Original residues differ")
    provenance = dict(pack=str(path), pack_sha256=pack_sha, monitor=str(monitor),
                      source_config=native["source_config"], adapter=native["adapter"])
    return path, sorted(records, key=lambda row: row["offset"]), adapter, legacy, atoms, provenance


def packed_structure(pack, record, torch, legacy, pack_size):
    offset, size = record["offset"], record["nbytes"]
    require(0 <= offset and 0 < size and offset + size <= pack_size, "Invalid frozen blob location")
    pack.seek(offset)
    blob = pack.read(size)
    require(len(blob) == size and hashlib.sha256(blob).hexdigest() == record["blob_sha"],
            f"Raw blob mismatch: {record['input_id']}")
    raw = legacy.normalize(torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False))
    require(legacy.content_hash(raw) == record["content_sha"] and len(raw["seq"]) == record["length"],
            f"Normalized coordinate mismatch: {record['input_id']}")
    return raw


def write_sites(writer, raw, record, eligible, areas):
    sasa, expected, observed, complete, qc = areas
    for i, aa in enumerate(raw["seq"]):
        index = int(raw["chain_idx"][i])
        mapping = raw["chain_id_map"]
        chain = mapping[str(index)] if str(index) in mapping else mapping[index]
        rsa = format(sasa[i] / MAX_ASA[aa], ".12g") if complete[i] else ""
        writer.writerow((
            record["input_id"], record["sample_id"], record["source"], i, index, chain,
            int(raw["residue_idx"][i]), str(raw["insertion_code"][i]), aa,
            format(sasa[i], ".12g") if observed[i] else "", rsa, expected[i], observed[i],
            int(complete[i]), int(eligible[i]),
        ))
    return dict(protein_id=record["input_id"], raw_positions=len(eligible),
                model_eligible_positions=sum(eligible), **qc)


def run(args):
    import torch

    started = time.monotonic()
    process = process_identity()
    require(0 <= args.shard_index < args.shards, "Shard index is outside shard count")
    torch.set_num_threads(1)
    points = unit_sphere(args.points)
    count_kernel = visible_counts_numpy
    if args.kernel == "numba":
        from numba import njit

        count_kernel = njit(visible_counts_loop)
    analytic_checks(count_kernel)
    path, records, adapter, legacy, atoms, provenance = panel_sources(
        args.collection_receipt, args.collection_receipt_sha256)
    selected = records[args.shard_index::args.shards]
    if args.limit_structures is not None:
        selected = selected[:args.limit_structures]
    require(selected, "No structures in selected shard")
    lookup = atom_table(atoms.ATOM_NAMES)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "native_rsa.csv.gz"
    summaries = []
    with path.open("rb") as pack, gzip.open(output, "xt", encoding="utf-8", newline="") as stream:
        initial_stat = os.fstat(pack.fileno())
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for record in selected:
            raw = packed_structure(pack, record, torch, legacy, initial_stat.st_size)
            eligible, _ = adapter.eligible_mask(raw)
            summary = write_sites(writer, raw, record, eligible.tolist(), site_areas(raw, lookup, points, count_kernel))
            summaries.append(summary)
            if len(summaries) % 20 == 0:
                print(f"{len(summaries)}/{len(selected)} structures completed", flush=True)
        final_stat = os.fstat(pack.fileno())
    require((initial_stat.st_ino, initial_stat.st_size, initial_stat.st_mtime_ns)
            == (final_stat.st_ino, final_stat.st_size, final_stat.st_mtime_ns), "Pack changed during read")
    structures = args.output / "structure_qc.csv"
    with structures.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    totals = {key: sum(row[key] for row in summaries) for key in summaries[0]
              if key not in ("protein_id", "maximum_complete_rsa")}
    if args.shards == 1 and args.limit_structures is None:
        require(totals["model_eligible_positions"] == 246095, "BB150k modeled residues differ")
    dump_json(args.output / "receipt.json", dict(
        schema="NecTo_original_native_heavy_atom_rsa_v1", state="complete", process=process,
        structure_count=len(summaries), shard_count=args.shards, shard_index=args.shard_index,
        structure_limit=args.limit_structures, totals=totals,
        maximum_complete_rsa=max(row["maximum_complete_rsa"] for row in summaries),
        probe_A=PROBE_A, sphere_points=args.points, sphere="Fibonacci, midpoint at each latitude",
        algorithm="Shrake–Rupley", kernel=args.kernel, atomic_radii_A=RADII_A,
        max_sasa_A2=MAX_ASA, normalization_doi="10.1371/journal.pone.0080635",
        normalization_column="Table 1, theoretical ALLOWED region",
        coordinates="all attributable archived native protein heavy atoms within each original input",
        mask="original observation mask; native_complete targets have all expected heavy atoms",
        no_structure_completion=True, no_modification_or_model_execution=True,
        receipt_sha256=args.collection_receipt_sha256, **provenance,
        numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
        files={p.name: dict(sha256=digest(p), bytes=p.stat().st_size) for p in (output, structures)},
        code_sha256=digest(Path(__file__)), elapsed_seconds=time.monotonic() - started,
    ))
    print(json.dumps(dict(structures=len(summaries), **totals)), flush=True)


def analytic_checks(kernel):
    points = unit_sphere(4096)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0, atol=1e-14)
    xyz = np.array([[0., 0, 0], [1.3, 0.7, -0.17], [6., -2., 1.5], [6.12, -2., 1.5]])
    inflated = np.array([2.92, 3.10, 3.20, 2.95])
    numerical, clashes = surface_area(xyz, inflated, points, kernel)
    explicit = []
    for i in range(len(xyz)):
        sample = xyz[i] + points * inflated[i]
        squared = ((sample[:, None, :] - xyz) ** 2).sum(axis=-1)
        occluded = squared < inflated ** 2
        occluded[:, i] = False
        explicit.append((~occluded.any(axis=1)).mean() * 4 * np.pi * inflated[i] ** 2)
    np.testing.assert_allclose(numerical, explicit, atol=2e-12)
    assert clashes == 1 and numerical[3] == 0
    lone, _ = surface_area(xyz[:1], inflated[:1], points, kernel)
    np.testing.assert_allclose(lone[0], 4 * np.pi * inflated[0] ** 2)
    overlap, _ = surface_area(xyz[:2], inflated[:2], points, kernel)
    distance = np.linalg.norm(xyz[1] - xyz[0])
    cap_plane = (inflated[:2] ** 2 + distance ** 2 - inflated[1::-1] ** 2) / (2 * distance)
    expected = 2 * np.pi * inflated[:2] * (inflated[:2] + cap_plane)
    np.testing.assert_allclose(overlap, expected, atol=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--collection-receipt", type=Path)
    parser.add_argument("--collection-receipt-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard-index", default=0, type=int)
    parser.add_argument("--shards", default=1, type=int)
    parser.add_argument("--points", default=960, type=int)
    parser.add_argument("--kernel", default="numpy", choices=("numpy", "numba"))
    parser.add_argument("--limit-structures", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        analytic_checks(visible_counts_numpy)
        if args.kernel == "numba":
            from numba import njit

            analytic_checks(njit(visible_counts_loop))
        print("Solvent-exposure analytic and explicit-sampling checks passed.")
        return
    if not args.collection_receipt or not args.collection_receipt_sha256 or not args.output:
        parser.error("Production requires --collection-receipt, --collection-receipt-sha256 and --output")
    if args.points <= 0 or (args.limit_structures is not None and args.limit_structures <= 0):
        parser.error("Point count and optional structure limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
