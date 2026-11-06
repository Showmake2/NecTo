"""Fixed-common-graph C-A-B readout for explicitly prepared research inputs.

The caller supplies the frozen batch, graph and provenance. No PDB parser,
neighbor reconstruction, structure preprocessing or benchmark selection occurs.
Use an exclusive model instance: the historical algorithm temporarily replaces
the encoder's distance/neighbor accessor and restores it in a finally block.
"""
from contextlib import contextmanager
import hashlib
import json
import threading

import torch

from proteinpotts.data import make_context
from pottsenergy.arch import site_descriptors
from .canonical import component_scores
from .identity import CHECKPOINT_SHA256, sha256

COMPONENTS = ("complex", "field", "interface", "intra", "epistasis", "interface_epistasis", "additive")
_LOCK = threading.RLock()
PROTOCOL_FIELDS = ("protocol_id", "structural_view", "graph_source", "graph_source_sha256", "input_source", "input_source_sha256")


def tensor_digest(values):
    """Canonical tensor-content seal, distinct from the original asset-file SHA."""
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        if not isinstance(value, torch.Tensor):
            continue
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps(dict(name=name, shape=list(value.shape), dtype=str(value.dtype)), sort_keys=True).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _saved_graph(model, distances, neighbors):
    original = model.base.features._dist
    try:
        model.base.features._dist = lambda x, mask: (
            distances.expand(x.shape[0], -1, -1), neighbors.expand(x.shape[0], -1, -1))
        yield
    finally:
        model.base.features._dist = original


def _copy_batch(batch, device):
    return {key: value.detach().clone().to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


@torch.inference_mode()
def score_fixed_graph(model, item, changes, *, frozen_batch, distances, neighbors,
                      model_identity, protocol):
    """Return JSON-compatible D/I/F/G and C/A/B components for supplied genotypes.

    ``item`` is a single structure's original atom14 input and global genotype
    map, including ``partner`` (0/1). ``frozen_batch`` is its *explicit* [1,L,...]
    historical batch. Its residue/chain index tensors are used without remapping.
    ``distances`` and ``neighbors`` are saved [1,L,K] encoder graph tensors.
    Their exact relation to the declared structural view is the asset contract;
    this function never substitutes a freshly constructed graph.
    """
    expected = dict(inference_checkpoint_sha256=CHECKPOINT_SHA256, version="A1_seed42", step=150000, parameters=8150790)
    if any(model_identity.get(key) != value for key, value in expected.items()):
        raise ValueError("The paper API requires the released merged A1 seed42 step150000 identity.")
    parameters = list(model.parameters())
    if sum(value.numel() for value in parameters) != 8150790:
        raise ValueError("Unexpected model parameter count.")
    if model.training or any(value.dtype != torch.float32 for value in parameters):
        raise ValueError("Fixed-graph scoring requires an eval-mode FP32 model.")
    if any(not isinstance(protocol.get(key), str) or not protocol[key] for key in PROTOCOL_FIELDS):
        raise ValueError("Explicit protocol/structural-view/graph/input source identifiers and SHA256 values are required.")
    for key in ("graph_source_sha256", "input_source_sha256"):
        if len(protocol[key]) != 64 or any(c not in "0123456789abcdef" for c in protocol[key]):
            raise ValueError(f"Invalid SHA256 in {key}.")
    device = parameters[0].device
    n = len(item["S"])
    if frozen_batch["S"].shape != (1, n):
        raise ValueError("frozen_batch must contain exactly one complete global-index item.")
    for key in ("S", "X", "X14", "mask", "atom_mask"):
        if not torch.equal(frozen_batch[key][0].cpu(), item[key].cpu()):
            raise ValueError(f"frozen_batch/item mismatch: {key}")
    for key in ("residue_idx", "chain_idx"):
        if frozen_batch[key].shape != (1, n):
            raise ValueError(f"Explicit frozen {key} is required.")
    if distances.ndim != 3 or distances.shape[0:2] != (1, n) or distances.shape != neighbors.shape:
        raise ValueError("Saved distances/E_idx must have matching [1,L,K] shapes.")
    if not distances.is_floating_point() or not torch.isfinite(distances).all() or neighbors.dtype != torch.long:
        raise ValueError("Saved distances must be finite floating point and E_idx must be int64.")
    if not 0 < neighbors.shape[-1] <= n or (neighbors < 0).any() or (neighbors >= n).any():
        raise ValueError("Saved graph contains invalid neighbor indices.")
    partner = item["partner"].to(device)
    if partner.shape != (n,) or set(partner.cpu().tolist()) != {0, 1}:
        raise ValueError("Explicit nonempty partner labels 0 and 1 are required.")
    normalized = []
    for change in changes:
        for position, state in change.items():
            if type(position) is not int or type(state) is not int or not 0 <= position < n or not 0 <= state < 20 or not bool(item["mask"][position]):
                raise ValueError("Invalid or unobserved mutation in the supplied global genotype map.")
        normalized.append({p: a for p, a in change.items() if a != int(item["S"][p])})
    graph_seal = tensor_digest(dict(distances=distances, E_idx=neighbors))
    if protocol.get("graph_tensor_sha256", graph_seal) != graph_seal:
        raise ValueError("Saved graph tensor SHA256 mismatch.")
    batch_seal = tensor_digest(frozen_batch)
    if protocol.get("batch_tensor_sha256", batch_seal) != batch_seal:
        raise ValueError("Frozen batch tensor SHA256 mismatch.")
    distance = distances.to(device)
    neighbor = neighbors.to(device)
    native = item["S"].to(device)
    results = {}
    with _LOCK, torch.autocast(device_type=device.type, enabled=False):
        for label, part in (("C", None), ("A", 0), ("B", 1)):
            batch = _copy_batch(frozen_batch, device)
            if part is None:
                if "site" not in batch:
                    batch["site"] = site_descriptors(batch["X"], batch["mask"].float())
                local = normalized
            else:
                present = partner == part
                batch["mask"] &= present[None]
                batch["atom_mask"] &= batch["mask"][..., None]
                ids = present.nonzero().flatten()
                isolated = site_descriptors(batch["X"][:, ids], batch["mask"][:, ids].float())
                batch["site"] = isolated.new_zeros((1, n, isolated.shape[-1]))
                batch["site"][:, ids] = isolated
                local = [{p: a for p, a in change.items() if bool(present[p])} for change in normalized]
            values = {key: torch.zeros(len(local), dtype=torch.float64) for key in COMPONENTS}
            groups = {}
            for index, change in enumerate(local):
                if change:
                    groups.setdefault(tuple(sorted(change)), []).append((index, change))
            for sites, group in groups.items():
                target = torch.zeros_like(batch["mask"], dtype=torch.bool)
                target[0, list(sites)] = True
                context = make_context(batch, target)
                with _saved_graph(model, distance, neighbor):
                    full = model(context, return_full=True)["full"]
                if not torch.equal(full["E_idx"], neighbor):
                    raise ValueError("The encoder replaced the supplied common graph.")
                if bool(full["field"][~context["valid"]].abs().any()):
                    raise ValueError("Absent-residue field is nonzero.")
                if part is not None:
                    cross = partner[None, :, None] != partner[neighbor]
                    if bool((full["edge_keep"] & cross).any()):
                        raise ValueError("An isolated partner retained a cross-partner edge.")
                states = native[None].repeat(len(group), 1)
                for index, (_, change) in enumerate(group):
                    for position, state in change.items(): states[index, position] = state
                components = component_scores(full, 0, states, native, partner)
                indices = [index for index, _ in group]
                for key in COMPONENTS:
                    values[key][indices] = components[key].double().cpu()
            if any(not torch.isfinite(value).all() for value in values.values()):
                raise FloatingPointError("Nonfinite fixed-graph component.")
            results[label] = values
    c, a, b = results["C"], results["A"], results["B"]
    d = c["complex"] - a["complex"] - b["complex"]
    i = c["interface"]
    f = c["field"] - a["field"] - b["field"]
    g = c["intra"] - a["intra"] - b["intra"]
    if not torch.allclose(d, i + f + g, atol=1e-9, rtol=1e-10):
        raise ValueError("D=C-A-B did not reconstruct as I+F+G.")
    return dict(scoring_mode="ppi_explicit_common_graph_fp64", protocol=dict(protocol),
                implementation_sha256=sha256(__file__),
                identity=dict(model_identity), graph_tensor_sha256=graph_seal, batch_tensor_sha256=batch_seal,
                D=d.tolist(), I=i.tolist(), F=f.tolist(), G=g.tolist(),
                state_components={label: {key: value.tolist() for key, value in values.items()} for label, values in results.items()},
                reconstruction_max_abs_error=float((d - i - f - g).abs().max()) if len(d) else 0.,
                paper_benchmark_reproduced=False)
