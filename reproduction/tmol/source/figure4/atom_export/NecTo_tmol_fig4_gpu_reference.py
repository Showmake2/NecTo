"""One Slurm-visible GPU computes official TMol pair references, no atom export."""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback


def _dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(path)


def _name_process():
    try:
        import setproctitle
    except ImportError as error:
        raise RuntimeError("setproctitle is required for the allocated GPU entry; install only in task-isolated tools") from error
    setproctitle.setproctitle("NecToF4GPURef " + " ".join(sys.argv[1:]))
    ctypes.CDLL(None).prctl(15, b"NecToF4GPURef", 0, 0, 0)


def _pairs(metadata):
    contacts = metadata["contacts"]
    blocked = [c for c in contacts if c["status"] != "ready"]
    if blocked:
        raise ValueError(f"Unready contact mapping in GPU reference input: {metadata['pdb']}")
    return sorted({(int(c.get("pose", 0)), min(int(c["target_block"]), int(c["partner_block"])),
                    max(int(c["target_block"]), int(c["partner_block"]))) for c in contacts})


def _compare(cpu, gpu):
    """Internal implementation comparison under the unchanged closure tolerance."""
    atol, rtol = 1e-5, 2e-5
    if (cpu["weights"] != gpu["weights"] or cpu["pairset"] != gpu["pairset"]
            or cpu["coordinate_sha256"] != gpu["coordinate_sha256"]
            or set(cpu["pair_unweighted"]) != set(gpu["pair_unweighted"])):
        raise ValueError("CPU/GPU official reference identity differs")
    failures = []
    maximum = 0.0
    per_term = {}
    for key, expected in cpu["pair_unweighted"].items():
        got = gpu["pair_unweighted"][key]
        error = abs(got - expected)
        maximum = max(maximum, error)
        per_term[key[1]] = max(per_term.get(key[1], 0.0), error)
        if not math.isfinite(got) or not math.isfinite(expected) or error > atol + rtol * abs(expected):
            failures.append({"key": list(key), "cpu": expected, "gpu": got, "absolute_error": error})
    return {"passed": not failures, "atol": atol, "rtol": rtol,
            "n_pair_term_values": len(cpu["pair_unweighted"]),
            "maximum_absolute_difference": maximum, "per_term_maximum_absolute_difference": per_term,
            "failures": failures,
            "scope": "internal official-kernel implementation reconciliation; no contact-performance metrics"}


def _serialise(reference):
    # JSON is reviewable and only contains small scalar reference tables. The
    # loader below restores tuple keys for export_pose_events.
    return {**{k: v for k, v in reference.items() if k != "pair_unweighted"},
            "pair_unweighted": [{"pose": p, "term": term, "block_i": a, "block_j": b,
                                  "energy": value}
                                 for (p, term, a, b), value in sorted(reference["pair_unweighted"].items())]}


def load_official_reference(path):
    """Read a per-PDB JSON reference for CPU export_pose_events(...)."""
    data = json.loads(Path(path).read_text())
    rows = data["pair_unweighted"]
    keys = [(int(row["pose"]), row["term"], int(row["block_i"]), int(row["block_j"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate official reference JSON row")
    data["pair_unweighted"] = {key: float(row["energy"]) for key, row in zip(keys, rows)}
    data["pairset"] = [tuple(map(int, row)) for row in data["pairset"]]
    return data


# Short integration alias; importing this module does not initialise CUDA.
load_reference = load_official_reference


def _pose_on_device(original, device, packed_cache):
    """Frozen PoseStack has no .to(): use its documented attr.evolve route."""
    import attr
    import torch
    from tmol.pose._packed_block_types import PackedBlockTypes

    if original.constraint_set is not None:
        raise ValueError("Unexpected constraint set in unmodified WT contact reference input")
    old = original.packed_block_types
    if id(old) not in packed_cache:
        new = PackedBlockTypes.from_restype_list(old.chem_db, old.restype_set,
                                                 old.active_block_types, device)
        if ([bt.name for bt in new.active_block_types] != [bt.name for bt in old.active_block_types]
                or not torch.equal(new.n_atoms.cpu(), old.n_atoms.cpu())):
            raise RuntimeError("Device-specific PackedBlockTypes changed chemical identity or atom order")
        packed_cache[id(old)] = new
    fields = ("coords", "block_coord_offset", "block_coord_offset64",
              "inter_residue_connections", "inter_residue_connections64", "block_type_ind",
              "block_type_ind64", "chain_id", "chain_id64")
    changed = {name: getattr(original, name).to(device) for name in fields}
    return attr.evolve(original, packed_block_types=packed_cache[id(old)],
                       inter_block_bondsep=original.inter_block_bondsep.to(device),
                       device=device, **changed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="attempt directory containing cache/poses.pt and metadata")
    parser.add_argument("--pdb", action="append", help="internal restricted probe only; omit for full requested cohort")
    parser.add_argument("--verify-pdb", default="1UBQ", help="fixed CPU/GPU reconciliation structure before the full pass")
    parser.add_argument("--output-dir", type=Path, help="default: root/cache/gpu_references")
    parser.add_argument("--tool-pythonpath", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output_dir or root / "cache/gpu_references"
    for path in reversed(args.tool_pythonpath):
        sys.path.insert(0, str(path.resolve()))
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU reference must execute in the authorised Slurm allocation")
    _name_process()  # before importing CUDA consumers or constructing CUDA tensors
    import torch
    import tmol
    from pose_adapter import compute_official_reference, coordinate_sha256

    torch.set_num_threads(1)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.strip() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one Slurm-set visible CUDA device is required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    marker = torch.empty(1, device=device)
    torch.cuda.synchronize()
    gpu_processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True)
    own = [line for line in gpu_processes.splitlines() if line.split(",", 1)[0].strip() == str(os.getpid())]
    if len(own) != 1 or "NecTo" not in own[0]:
        raise RuntimeError("Actual nvidia-smi GPU process name does not clearly identify NecTo")
    launch = {"job_id": os.environ["SLURM_JOB_ID"], "pid": os.getpid(), "host": socket.gethostname(),
              "start_ticks": Path("/proc/self/stat").read_text().split()[21],
              "comm": Path("/proc/self/comm").read_text().strip(),
              "argv": Path("/proc/self/cmdline").read_bytes().decode().split("\0"),
              "CUDA_VISIBLE_DEVICES": visible, "SLURM_STEP_GPUS": os.environ.get("SLURM_STEP_GPUS"),
              "actual_nvidia_smi_own_process": own[0], "visible_device_name": torch.cuda.get_device_name(0),
              "python": sys.executable, "prefix": sys.prefix, "time_epoch": time.time()}
    _dump(root / "receipts/gpu_reference_launch.json", launch)
    output.mkdir(parents=True, exist_ok=True)
    cache = torch.load(root / "cache/poses.pt", map_location="cpu", weights_only=False)
    metadata = {p.stem: json.loads(p.read_text()) for p in (root / "cache/metadata").glob("*.json")}
    cohort = sorted(args.pdb or [pdb for pdb, m in metadata.items() if m["contacts"]])
    if args.verify_pdb not in cache["poses"] or args.verify_pdb not in metadata:
        raise ValueError("Predeclared CPU/GPU reference verification structure is absent")
    gpu_sfxn = tmol.beta2016_score_function(device)
    cpu_sfxn = tmol.beta2016_score_function(torch.device("cpu"))
    packed_cache = {}

    def gpu_reference(pdb):
        original = cache["poses"][pdb]
        cuda_pose = _pose_on_device(original, device, packed_cache)
        torch.testing.assert_close(cuda_pose.coords.detach().cpu(), original.coords.detach(),
                                   rtol=0, atol=0, equal_nan=True)
        reference = compute_official_reference(cuda_pose, gpu_sfxn, _pairs(metadata[pdb]))
        if reference["coordinate_sha256"] != coordinate_sha256(original.coords):
            raise RuntimeError("Moving a pose to CUDA changed its coordinates")
        torch.cuda.synchronize()
        return reference

    verify = args.verify_pdb
    verified_gpu = gpu_reference(verify)
    verified_cpu = compute_official_reference(cache["poses"][verify], cpu_sfxn, _pairs(metadata[verify]))
    comparison = {"pdb": verify, **_compare(verified_cpu, verified_gpu)}
    _dump(root / "receipts/gpu_cpu_reference_check.json", comparison)
    if not comparison["passed"]:
        raise RuntimeError("Official CPU/GPU reference reconciliation failed; full GPU pass not authorised by gate")
    started = time.monotonic()
    index = {}
    for pdb in cohort:
        before = time.monotonic()
        reference = verified_gpu if pdb == verify else gpu_reference(pdb)
        target = output / f"{pdb}.json"
        _dump(target, {**_serialise(reference), "pdb": pdb, "slurm_job_id": os.environ["SLURM_JOB_ID"]})
        index[pdb] = {"path": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                      "pair_count": len(reference["pairset"]), "reference_values": len(reference["pair_unweighted"]),
                      "elapsed_seconds": time.monotonic() - before}
        print(json.dumps({"pdb": pdb, "status": "official_reference_complete", "completed": len(index),
                          "total": len(cohort), "elapsed_seconds": time.monotonic() - started}), flush=True)
        _dump(output / "index.json", {"schema": "NecToTMolGPUReferenceIndex/v1", "complete": False,
                                       "structures": index, "verification": comparison})
    receipt = {"schema": "NecToTMolGPUReferenceIndex/v1", "complete": not args.pdb,
               "internal_probe": bool(args.pdb), "structures": index, "verification": comparison,
               "elapsed_seconds": time.monotonic() - started, "launch": launch}
    _dump(output / "index.json", receipt)
    _dump(root / "receipts/gpu_reference_complete.json", receipt)


if __name__ == "__main__":
    main()
