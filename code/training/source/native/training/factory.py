"""One canonical builder for training, validation and new PPI providers."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch

CHECKPOINT_SCHEMA = "NecTo_R1_checkpoint_v1"
IDENTITY_SCHEMA = "NecTo_R1_training_identity_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class BuildSpec:
    base_worker: str
    experiment: str
    initial: str
    monomer_root: str
    monomer_ready_sha256: str
    code_paths: tuple = ()

    @classmethod
    def from_json(cls, path):
        value = json.loads(Path(path).read_text())
        value["code_paths"] = tuple(value.get("code_paths", ()))
        return cls(**value)


def owning_paths(spec):
    """Configure only owning imports; no model construction or CUDA context."""
    sys.path.insert(0, str(Path(spec.base_worker).resolve().parent))
    for path in spec.code_paths:
        sys.path.insert(0, str(path))
    experiment = json.loads(Path(spec.experiment).read_text())
    launch = experiment.get("launch_experiment", experiment)
    for field in ("candidate_dir", "proteinpotts_src"):
        if field in launch:
            sys.path.insert(0, str(launch[field]))
    if "pottsenergy_root" in launch:
        os.environ["PROTEINPOTTS_POTTSENERGY_ROOT"] = str(launch["pottsenergy_root"])
    return launch


def build_model(spec, variant, seed, device="cpu"):
    from models import R1Bridge
    from monomers.monomer_interface import load_library, tensorize_library
    launch = owning_paths(spec)
    source = importlib.util.spec_from_file_location("NecTo_R1_owning_base_worker", spec.base_worker)
    worker = importlib.util.module_from_spec(source)
    sys.modules[source.name] = worker
    source.loader.exec_module(worker)
    initial, arch, config, dependencies = worker.setup(launch, 320, seed, torch.device(device))
    payload = torch.load(spec.initial, map_location=device, weights_only=False)
    state = payload["model"]
    current = initial.state_dict()
    if set(state) != set(current) or any(not torch.equal(value, state[key].to(value)) for key, value in current.items()):
        raise ValueError("owning canonical seed does not exactly reproduce selected initial.pt")
    initial.load_state_dict(state)
    graphs = tensorize_library(load_library(spec.monomer_root, spec.monomer_ready_sha256))
    model = R1Bridge(initial, variant, monomer_graphs=graphs, seed=seed).to(device)
    return model, config, dependencies


def code_pins(root):
    root = Path(root).resolve()
    selected = []
    for folder in ("models", "training"):
        selected.extend(p for p in (root / folder).glob("*.py") if not p.name.startswith("test_") and p.name != "NecTo_real_r1_QA.py")
    selected.extend(root / p for p in ("adapter/d0_adapter.py", "monomers/monomer_interface.py"))
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(selected)}


def verify_code_pins(root, expected):
    root = Path(root).resolve()
    for relative, pin in expected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != pin:
            raise ValueError("checkpoint owning code pin mismatch: " + relative)


def validate_payload(payload):
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported R1 checkpoint schema")
    identity = payload.get("identity", {})
    if identity.get("schema") != IDENTITY_SCHEMA:
        raise ValueError("unsupported R1 identity schema")
    for key in ("variant", "seed"):
        if payload.get(key) != identity.get(key):
            raise ValueError("checkpoint/identity " + key + " differs")
    required = ("scientific_contract_sha256", "monomer_ready_sha256", "initial_sha256", "code_sha256", "data_manifest_sha256", "draws_sha256", "schedule_sha256")
    if any(not identity.get(key) for key in required):
        raise ValueError("incomplete checkpoint identity")
    if not isinstance(payload.get("step"), int) or payload["step"] < 0:
        raise ValueError("invalid checkpoint step")
    return identity


def load_checkpoint(path, spec, scientific_contract, code_root, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    identity = validate_payload(payload)
    if sha(scientific_contract) != identity["scientific_contract_sha256"]:
        raise ValueError("scientific contract pin mismatch")
    if sha(spec.initial) != identity["initial_sha256"] or spec.monomer_ready_sha256 != identity["monomer_ready_sha256"]:
        raise ValueError("initial/monomer pin mismatch")
    verify_code_pins(code_root, identity["code_sha256"])
    model, config, dependencies = build_model(spec, identity["variant"], identity["seed"], device)
    if config != payload["base_config"]:
        raise ValueError("checkpoint base_config differs from owning builder")
    model.load_state_dict(payload["model"], strict=True)
    return model, payload
