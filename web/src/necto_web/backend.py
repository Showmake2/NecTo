"""Small, explicit adapter to code/src/necto/api.py; no legacy A1 fallback."""
import hashlib
import json
from pathlib import Path
import tempfile
import threading

CHECKPOINT_SHA = "a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890"


class Backend:
    def __init__(self, checkpoint=None, device="cpu", data_root=None):
        self.checkpoint = Path(checkpoint).resolve() if checkpoint else None
        if self.checkpoint is None and data_root:
            candidate = Path(data_root).resolve() / "weights" / "BB150k.pt"
            if candidate.is_file():
                self.checkpoint = candidate
        self.device = device
        self.engine = None
        self.error = None
        self.attempted = False
        self.lock = threading.Lock()

    def initialize(self):
        with self.lock:
            if self.attempted:
                return
            self.attempted = True
            try:
                if self.checkpoint is not None:
                    if not self.checkpoint.is_file():
                        raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}. Extract the matching model package or supply --checkpoint.")
                    digest = hashlib.sha256()
                    with self.checkpoint.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(block)
                    if digest.hexdigest() != CHECKPOINT_SHA:
                        raise RuntimeError("The supplied checkpoint is not the frozen BB150k manuscript checkpoint (SHA256 mismatch).")
                from necto.api import Engine
                self.engine = Engine(checkpoint=self.checkpoint, device=self.device)
                identity = dict(self.engine.identity)
                actual = identity.get("checkpoint_sha256") or identity.get("inference_checkpoint_sha256")
                if actual != CHECKPOINT_SHA:
                    self.engine = None
                    raise RuntimeError("The core returned a different checkpoint identity. The old A1 model cannot substitute for BB150k.")
            except Exception as error:
                self.error = f"{type(error).__name__}: {error} Install the code package and matching model assets, then restart NecTo-web."

    def health(self):
        self.initialize()
        return dict(ready=self.engine is not None, reason=self.error, device=self.device,
            model=dict(self.engine.identity) if self.engine is not None else dict(checkpoint_sha256=CHECKPOINT_SHA),
            capabilities=["stability", "binding"] if self.engine is not None else [],
            atom_explanations=dict(enabled=self.engine is not None, reason=self.error),
            inference_source="frozen_model_forward_pass", reference_replay=False)

    def require_engine(self):
        self.initialize()
        if self.engine is None:
            raise RuntimeError(self.error or "The frozen BB150k core is unavailable.")
        return self.engine

    def search(self, structure, request, progress, cancel):
        from .studio import search
        return search(self.require_engine(), structure, request, progress, cancel)

    def explain(self, structure, request, candidate):
        from .studio import explain
        return explain(self.require_engine(), structure, request, candidate)

    def atom_explanation(self, structure, request):
        from .studio import Session
        context = dict(request, task="ppi")
        session = Session(self.require_engine(), structure, context)
        return session.atom_report(request["residue_id"], request["mutant"])

    def score(self, pdb_text, request):
        self.initialize()
        if self.engine is None:
            raise RuntimeError(self.error or "The frozen BB150k core is unavailable.")
        with tempfile.TemporaryDirectory(prefix="NecTo-Web-") as directory:
            pdb = Path(directory) / "WT.pdb"
            pdb.write_text(pdb_text, encoding="utf-8", newline="\n")
            result = self.engine.score(pdb, mutations=request["mutations"], task=request["task"],
                left=request["left"], right=request["right"])
        if result.get("checkpoint_sha256") != CHECKPOINT_SHA:
            raise RuntimeError("The inference checkpoint identity differs from the verified model.")
        json.dumps(result, allow_nan=False)
        return result
