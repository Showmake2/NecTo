"""Read only a READY, SHA-verified fixed monomer library. No RDKit dependency.

Model code should use atom features, bonds, and intramolecular distances only.
AA IDs/names/SMILES and preparation energies are metadata, never node features.
"""
import hashlib
import json
import math
from pathlib import Path

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
NODE_FIELDS = ("atomic_number", "formal_charge", "aromatic", "in_ring", "total_H", "degree", "hybridization", "chiral_CIP", "role")
NODE_VOCAB = {"atomic_number": [6, 7, 8, 16], "formal_charge": [-1, 0, 1], "total_H": [0, 1, 2, 3, 4], "degree": [0, 1, 2, 3, 4], "hybridization": ["SP", "SP2", "SP3", "OTHER"], "chiral_CIP": ["none", "R", "S"], "role": ["backbone", "sidechain", "terminal"]}


def load_library(path, expected_ready_sha256):
    root = Path(path)
    ready_bytes = (root / "READY.json").read_bytes()
    if hashlib.sha256(ready_bytes).hexdigest() != expected_ready_sha256:
        raise ValueError("monomer READY pin mismatch")
    ready = json.loads(ready_bytes)
    if ready.get("status") != "READY" or ready.get("n_monomers") != 20 or ready.get("aa_order") != AA_ORDER:
        raise ValueError("incomplete monomer library")
    for name, pin in ready["files"].items():
        if Path(name).name != name:
            raise ValueError("unsafe library filename")
        data = (root / name).read_bytes()
        if len(data) != pin["size_bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError("library file hash mismatch: " + name)
    library = json.loads((root / "library.json").read_text(encoding="utf-8"))
    if library["aa_order"] != AA_ORDER or "".join(m["aa"] for m in library["monomers"]) != AA_ORDER:
        raise ValueError("AA mapping/order mismatch")
    if library["contract_sha256"] != ready["contract_sha256"]:
        raise ValueError("contract pin mismatch")
    return library


def chemenc_inputs(library):
    """20 disjoint graphs; pair distances are invariant to global rigid motion.

    Atom names and AA IDs are deliberately removed. Caller packs/pads graphs and
    freezes categorical vocabularies before training. No trainable z is cached.
    """
    result = []
    for m in library["monomers"]:
        xyz = m["positions_angstrom"]
        distances = [[math.sqrt(sum((x - y) ** 2 for x, y in zip(p, q))) for q in xyz] for p in xyz]
        result.append({"nodes": [{k: a[k] for k in NODE_FIELDS} for a in m["atoms"]], "bonds": m["bonds"], "pair_distance_angstrom": distances})
    return result


def tensorize_library(library, device="cpu", dtype=None):
    """Reference PyTorch packing, no RDKit/PyG; returns 20 disjoint graphs.

    x=[n,29], edge_index=[2,n*(n-1)], edge_attr=[n*(n-1),23].
    Geometry uses distances exclusively: 16 RBF centers 0..8 A, gamma=1 A^-2.
    Complete directed edges have 5 bond types + conjugated + in_ring + 16 RBF.
    Atom/bond ordering is metadata and does not enter x. No AA-ID feature.
    """
    import torch
    dtype = torch.float32 if dtype is None else dtype
    packed = []
    for m in library["monomers"]:
        rows = []
        for atom in m["atoms"]:
            values = []
            for field in ("atomic_number", "formal_charge"):
                vocabulary = NODE_VOCAB[field]
                if atom[field] not in vocabulary:
                    raise ValueError("unsupported chemical category: " + field)
                values.extend(float(atom[field] == v) for v in vocabulary)
            values.extend((float(atom["aromatic"]), float(atom["in_ring"])))
            for field in ("total_H", "degree", "hybridization", "chiral_CIP", "role"):
                vocabulary = NODE_VOCAB[field]
                value = atom[field]
                if field == "hybridization" and value not in vocabulary:
                    value = "OTHER"
                if value not in vocabulary:
                    raise ValueError("unsupported chemical category: " + field)
                values.extend(float(value == v) for v in vocabulary)
            rows.append(values)
        xyz = torch.tensor(m["positions_angstrom"], dtype=dtype, device=device)
        distances = torch.cdist(xyz, xyz)
        n = len(rows)
        source, dest = (~torch.eye(n, dtype=torch.bool, device=device)).nonzero(as_tuple=True)
        bond_by_pair = {tuple(sorted((b["i"], b["j"]))): b for b in m["bonds"]}
        attributes = []
        for i, j in zip(source.tolist(), dest.tolist()):
            bond = bond_by_pair.get(tuple(sorted((i, j))))
            kind = "nonbonded" if bond is None else "aromatic" if bond["aromatic"] else {1.0: "single", 2.0: "double", 3.0: "triple"}[bond["order"]]
            attributes.append([float(kind == t) for t in ("single", "double", "triple", "aromatic", "nonbonded")] + [float(bond["conjugated"]) if bond else 0.0, float(bond["in_ring"]) if bond else 0.0])
        base = torch.tensor(attributes, dtype=dtype, device=device)
        centers = torch.linspace(0.0, 8.0, 16, dtype=dtype, device=device)
        rbf = torch.exp(-(distances[source, dest, None] - centers) ** 2)
        packed.append({"x": torch.tensor(rows, dtype=dtype, device=device), "edge_index": torch.stack((source, dest)), "edge_attr": torch.cat((base, rbf), dim=-1)})
    return packed
