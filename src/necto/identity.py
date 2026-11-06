"""Release identity; a different checkpoint is never accepted implicitly."""
import hashlib
import os
from pathlib import Path

CHECKPOINT_SHA256 = "459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434"
VENDORED_MPNN = Path(__file__).resolve().parent / "_vendor" / "proteinmpnn"
SOURCE_SHA256 = {
    "proteinpotts/data.py": "367770c8fd07d20f90c081f812e7deeda7880024e6cd74277a6eaf852f5107cf",
    "proteinpotts/features.py": "37deb37fb1517ee850a33d9a231e70b66b5a434d62eb02baf9957bcdc26dfe3c",
    "pottsenergy/arch.py": "ca5896a573c8f55dbefe92503aaea37548c2d0952d6735fa8668493df2802ee6",
}

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def load_checkpoint(checkpoint=None):
    import torch
    path = Path(checkpoint or os.environ.get("NECTO_CHECKPOINT") or
                Path(__file__).resolve().parents[2] / "weights" / "necto.pt").expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"NecTo checkpoint missing: {path}. Supply --checkpoint or NECTO_CHECKPOINT.")
    if sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 does not match the frozen merged A1 seed42 step150000 release.")
    source = Path(__file__).resolve().parents[1]
    for relative, expected in SOURCE_SHA256.items():
        if sha256(source / relative) != expected:
            raise ValueError(f"Frozen inference source hash mismatch: {relative}")
    # The complete original training checkpoint contains Python metadata.
    # Deserialize only after verifying the exact trusted release SHA above.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("step") != 150000 or payload.get("identity", {}).get("version") != "A1_seed42":
        raise ValueError("Unexpected checkpoint step or training identity.")
    return payload, dict(inference_checkpoint_sha256=CHECKPOINT_SHA256,
                        source_checkpoint_sha256=CHECKPOINT_SHA256,
                        checkpoint=str(path), version="A1_seed42", step=150000,
                        parameters=8150790, source_modules=SOURCE_SHA256)
