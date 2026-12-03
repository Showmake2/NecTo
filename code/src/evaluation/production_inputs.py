"""Read-only reuse of frozen PPI structures, independent of old model patches.

The caller supplies an independently initialized parser backend, never calls
pc2.sf.initialize() here, and never installs an old field intervention.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

FROZEN_SHA = {
    "labels": "87dab1b6bf699c028d2acbeab05ce3c047491be100ab5184744c053c11fb31fc",
    "all_job_index": "7268242392fea4ee328a72ab326002544d004c2a61643b1bcc2ec2b05f5cc968",
    "struct_index": "6a5e786328a96c3e5590c1936cdca1020433a85e780ffb90bff451511b989d62",
    "pc2": "fb02b55a2e2257cf311c532e7a21d57595a111acfbcdfdd5d212016ce4784ad4",
    "reference_runner": "a26b1a80ea0372bd3a617e5a284c173a1b1eaecc9cd7d58e28e5212755ae3c4e",
    "coordinate_loader": "b634f51f6951cd9360944436aff87665696f3d07850288e61f91852941d79fd4",
    "safe_framework": "379478e9ac9589b2e0ea703d32f3e2c7a24be093a2e8c546eed29297a71eea40",
    "framework": "20130800ed3bbdc3fa92a35f4f0e73ff2232b884eb214d4e72ae7d37e027d5f2",
    "ppi": "23155af843d8bc2a0bfc6cc3105219fc0ac1d2e739543331a38f8e90e6b2d15c",
}


def sealed(path, expected):
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"frozen input SHA mismatch: {path}")
    return actual


def index_by_context(path, expected_sha):
    sealed(path, expected_sha)
    rows = json.loads(Path(path).read_text())
    indexed = {row["context"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate context index")
    return indexed


@dataclass(frozen=True)
class PreparedContext:
    context: str
    prediction_ids: tuple
    changes: tuple
    reference: object
    structure_metadata: object
    x0: object
    x1_for_g1_only: object
    common_g1: object
    pins: dict


def common_g1_from_relaxed_wt(x1, device="cuda:0"):
    """Owning ProteinMPNN _dist arithmetic, FP32, full WT presence, self included.

    Formal parity must be checked against the pinned owning _dist on the same
    device. CPU top-k/tie order must not silently replace the CUDA reference.
    """
    import torch
    ca = x1["X"][None, :, 1, :].to(device=device, dtype=torch.float32)
    mask = x1["mask"][None].to(device=device, dtype=torch.float32)
    mask2 = mask[:, None, :] * mask[:, :, None]
    dx = ca[:, None, :, :] - ca[:, :, None, :]
    distances = mask2 * torch.sqrt((dx ** 2).sum(-1) + 1e-6)
    maximum = distances.max(-1, keepdim=True).values
    adjusted = distances + (1.0 - mask2) * maximum
    return torch.topk(adjusted, min(48, ca.shape[1]), dim=-1, largest=False).indices


def read_prepared_context(pc2, parser_backend, job_entry, view_entry, prediction_ids, g1_builder):
    """Reuse owning geometry/mutation mapping, then pass explicit common graph.

    g1_builder must reproduce frozen relaxed-WT48 neighbor IDs without model
    monkeypatching. Its parity with the owning graph is a separate hard gate.
    This reader does not claim that any currently available model meets it.
    """
    import torch
    if len(prediction_ids) != len(set(prediction_ids)) or not prediction_ids:
        raise ValueError("nonempty unique prediction roster required")
    context = job_entry["context"]
    if context != view_entry["context"] or not set(prediction_ids) <= set(job_entry["prediction_ids"]):
        raise ValueError("context or prediction membership mismatch")
    sealed(pc2.__file__, FROZEN_SHA["pc2"])
    sealed(pc2.REF_RUNNER, FROZEN_SHA["reference_runner"])
    sealed(pc2.parent.__file__, FROZEN_SHA["coordinate_loader"])
    sealed(pc2.sf.__file__, FROZEN_SHA["safe_framework"])
    sealed(pc2.f.__file__, FROZEN_SHA["framework"])
    sealed(parser_backend.ppi.__file__, FROZEN_SHA["ppi"])
    pins = {"job_sha256": sealed(job_entry["path"], job_entry["sha256"])}
    for key in ("x0", "x1"):
        pins[key + "_sha256"] = sealed(view_entry[key], view_entry[key + "_sha256"])
    ids = set(prediction_ids)
    chosen = dict(job_entry, prediction_ids=[pid for pid in job_entry["prediction_ids"] if pid in ids], rows=len(ids))
    sample, excluded = pc2.sf.adapted(chosen, parser_backend)
    got = [row["input_id"][4:] for row in sample["rows"]]
    if excluded or len(got) != len(ids) or set(got) != ids:
        raise ValueError("production mapping lost/duplicated a frozen prediction")
    job = json.loads(Path(job_entry["path"]).read_text())
    ref, st = parser_backend.ppi.load_complex_item(job["native_pdb"], sample["structure"]["left_chains"], sample["structure"]["right_chains"])
    x0 = pc2.parent.load_geometry(parser_backend, view_entry["x0"], job, ref, st)
    x1 = pc2.parent.load_geometry(parser_backend, view_entry["x1"], job, ref, st)
    for key in ("S", "mask", "atom_mask", "partner"):
        if not torch.equal(x0[key], x1[key]):
            raise ValueError("prepared x0/x1 support mismatch: " + key)
    changes = tuple(pc2.f.changes_for(ref, sample["rows"]))
    if not all(changes):
        raise ValueError("empty effective mutation in frozen cohort")
    common_g1 = g1_builder(x1)
    if common_g1.ndim != 3 or common_g1.shape[0] != 1 or common_g1.shape[1] != len(ref["S"]) or common_g1.shape[2] != min(48, len(ref["S"])) or common_g1.dtype != torch.long:
        raise ValueError("expected one frozen g1[L,48] graph")
    pins["g1_neighbors_sha256"] = hashlib.sha256(common_g1.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return PreparedContext(context, tuple(got), changes, ref, st, x0, x1, common_g1, pins)


def owning_chain_sequences(reference, structure_metadata):
    """Use owning parser residue order/partner map, no guessed missing residues."""
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    sequence = structure_metadata.sequence
    residue_ids = structure_metadata.residue_ids
    if len(sequence) != len(residue_ids) or len(sequence) != len(reference["S"]):
        raise ValueError("structure sequence/residue inventory length mismatch")
    chains = {}
    for i, (aa, key) in enumerate(zip(sequence, residue_ids)):
        expected = alphabet.index(aa) if aa in alphabet else 20 if aa == "X" else None
        observed = int(reference["S"][i])
        if expected is None or observed != expected:
            raise ValueError(f"structure sequence/AA mapping conflict at index={i} residue={key!r}: structural_AA={aa!r}, S={observed}, expected={expected}")
        chain, number, insertion = key
        partner = {0: "A", 1: "B"}.get(int(reference["partner"][i]))
        if partner is None:
            raise ValueError("unknown partner label")
        if chain not in chains:
            chains[chain] = {"chain": chain, "partner": partner, "sequence": "", "residue_ids": [], "backbone_valid": []}
        row = chains[chain]
        if row["partner"] != partner:
            raise ValueError("one chain spans both partners")
        row["sequence"] += aa
        row["residue_ids"].append([chain, int(number), str(insertion)])
        row["backbone_valid"].append(bool(reference["mask"][i]))
    for row in chains.values():
        row["unknown_count"] = row["sequence"].count("X")
        row["unknown_policy"] = "X/S20 retained as structural unknown; never 20-AA target supervision"
    return list(chains.values())


def export_structure_only_sequences(prepared_contexts, chain_sequence_reader):
    """No affinity values/observation IDs are accepted or exported.

    chain_sequence_reader(ref, st) must use audited parser mapping to return
    [{'chain': str, 'partner': 'A'|'B', 'sequence': AA string}, ...]. Do not
    reconstruct missing residues/chain IDs by guessing from label mutation IDs.
    """
    records = []
    seen = set()
    for prepared in prepared_contexts:
        if prepared.context in seen:
            raise ValueError("duplicate context in structure sequence export")
        seen.add(prepared.context)
        chains = chain_sequence_reader(prepared.reference, prepared.structure_metadata)
        if not chains or len({r["chain"] for r in chains}) != len(chains) or {r["partner"] for r in chains} != {"A", "B"}:
            raise ValueError("invalid biological partner chain mapping")
        for row in chains:
            seq = row["sequence"]
            if not seq or set(seq) - set("ACDEFGHIKLMNPQRSTVWYX"):
                raise ValueError("unsupported or missing structure-derived AA sequence")
            records.append({"context": prepared.context, "chain": row["chain"], "partner": row["partner"], "sequence": seq,
                            "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(), "x0_sha256": prepared.pins["x0_sha256"],
                            "residue_ids": row.get("residue_ids"), "backbone_valid": row.get("backbone_valid"),
                            "unknown_count": seq.count("X"), "unknown_policy": "X is not a standard-AA target",
                            "sequence_scope": "owning-parser structural residue sequence; no reconstruction of unresolved residues",
                            "role": "structure-derived overlap/exposure audit only; no affinity labels"})
    return records
