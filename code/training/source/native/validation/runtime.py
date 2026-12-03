"""Pinned validation/resource configuration and live GPU checks."""
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from training.factory import BuildSpec, code_pins, sha, verify_code_pins

CODE_ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify_config(path, expected_sha, schema, *, sources, monitor=False):
    if sha(path) != expected_sha:
        raise ValueError("configuration SHA changed")
    config = read(path)
    if config.get("schema") != schema:
        raise ValueError("unexpected independent controller configuration schema")
    for field in ("build_spec", "scientific_contract", "data_manifest", "draws", "schedule", "legacy", "atoms") + (("monitor_masks",) if monitor else ()):
        if not config.get(field + "_sha256") or sha(config[field]) != config[field + "_sha256"]:
            raise ValueError("pinned asset changed: " + field)
    source_pins = config.get("source_sha256", {})
    if any(source not in source_pins for source in sources):
        raise ValueError("new controller/worker source pins incomplete")
    verify_code_pins(CODE_ROOT, source_pins)
    if not config.get("model_code_sha256") or code_pins(CODE_ROOT) != config["model_code_sha256"]:
        raise ValueError("already passed model/training code identity changed")
    contract = read(config["scientific_contract"])
    spec = BuildSpec.from_json(config["build_spec"])
    if sha(spec.initial) != contract["bridge"]["initial_sha256"]:
        raise ValueError("auxiliary builder initial differs from scientific contract")
    if config["draws_sha256"] != contract["data"]["draw_sha256"] or config["schedule_sha256"] != contract["data"]["schedule_sha256"]:
        raise ValueError("auxiliary draw/schedule differs from scientific contract")
    if sha(Path(spec.monomer_root) / "READY.json") != spec.monomer_ready_sha256:
        raise ValueError("auxiliary monomer READY differs from build spec")
    return config


def build_spec(config):
    return BuildSpec.from_json(config["build_spec"])


def data_arguments(config, **extra):
    fields = ("pool", "draw_index", "draws", "schedule", "legacy", "atoms", "data_manifest")
    return SimpleNamespace(**{k: Path(config[k]) for k in fields}, **extra)


def gpu_candidates(config):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,uuid", "--format=csv,noheader,nounits"], text=True, timeout=20)
    allowed = {str(x) for x in config["gpu_indices"]}
    required = int(config["required_free_memory_mib"])
    candidates = []
    for line in output.splitlines():
        index, free, uuid = [x.strip() for x in line.split(",")]
        if index in allowed and int(free) >= required:
            candidates.append(dict(index=index, free_mib=int(free), uuid=uuid))
    return sorted(candidates, key=lambda x: (-x["free_mib"], x["index"]))


def current_gpu_memory(minimum_free_mib):
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,gpu_uuid", "--format=csv,noheader,nounits"], text=True, timeout=20)
    uuids = set()
    for line in processes.splitlines():
        pid, name, uuid = [x.strip() for x in line.split(",", 2)]
        if pid == str(os.getpid()):
            if not Path(name).name.startswith("NecTo"):
                raise ValueError("actual GPU process identity lacks NecTo")
            uuids.add(uuid)
    if len(uuids) != 1:
        raise ValueError("independent worker requires one verified visible GPU")
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=20)
    for line in output.splitlines():
        index, uuid, free, total = [x.strip() for x in line.split(",")]
        if uuid in uuids:
            result = dict(index=index, uuid=uuid, free_mib=int(free), total_mib=int(total))
            if result["free_mib"] < int(minimum_free_mib):
                raise ValueError("insufficient current free GPU memory; no batch/crop adjustment authorized")
            return result
    raise ValueError("verified GPU UUID absent from live memory inventory")


def child_environment(gpu):
    permitted = ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CONDA_PREFIX", "CUDA_DEVICE_ORDER",
                 "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "NECTO_TMUX_SESSION")
    result = {key: os.environ[key] for key in permitted if key in os.environ}
    result.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(CODE_ROOT), OMP_NUM_THREADS="2",
                  MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return result
