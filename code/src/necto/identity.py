"""Exact checkpoint and inference-source identity, checked before unpickling."""
import hashlib
import json
import os
from pathlib import Path

MODEL_ID = "NecTo_BB150k_seed42_20261115_v1"
CHECKPOINT_SHA256 = "a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def default_checkpoint():
    if os.environ.get("NECTO_CHECKPOINT"):
        return Path(os.environ["NECTO_CHECKPOINT"]).expanduser().resolve()
    # Editable checkout; an installed wheel needs NECTO_CHECKPOINT or an explicit path.
    return Path(__file__).resolve().parents[2] / "weights/necto_BB150k.pt"

def check_checkpoint(path=None):
    path = Path(path or default_checkpoint()).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen BB150k checkpoint absent: {path}. Set NECTO_CHECKPOINT.")
    if sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("The checkpoint is not the frozen manuscript BB150k model.")
    manifest = Path(__file__).resolve().parent / "source_seals.json"
    for relative, expected in json.loads(manifest.read_text()).items():
        if sha256(Path(__file__).resolve().parents[1] / relative) != expected:
            raise ValueError("Frozen architecture source differs: " + relative)
    return path
