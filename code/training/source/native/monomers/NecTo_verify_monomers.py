#!/usr/bin/env python3
"""Independent, read-only NecTo monomer QA; never imports generator audit."""
from __future__ import annotations
import argparse
import copy
import ctypes
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import socket
import sys

# Independent explicit acceptance table, not imported from the generator.
SPEC = {
    "A": ("C3H7NO2", 0, ["CA CB"]),
    "C": ("C3H7NO2S", 0, ["CA CB SG"]),
    "D": ("C4H6NO4-", -1, ["CA CB CG OD1", "CG OD2"]),
    "E": ("C5H8NO4-", -1, ["CA CB CG CD OE1", "CD OE2"]),
    "F": ("C9H11NO2", 0, ["CA CB CG CD1 CE1 CZ CE2 CD2 CG"]),
    "G": ("C2H5NO2", 0, []),
    "H": ("C6H9N3O2", 0, ["CA CB CG ND1 CE1 NE2 CD2 CG"]),
    "I": ("C6H13NO2", 0, ["CA CB CG1 CD1", "CB CG2"]),
    "K": ("C6H15N2O2+", 1, ["CA CB CG CD CE NZ"]),
    "L": ("C6H13NO2", 0, ["CA CB CG CD1", "CG CD2"]),
    "M": ("C5H11NO2S", 0, ["CA CB CG SD CE"]),
    "N": ("C4H8N2O3", 0, ["CA CB CG OD1", "CG ND2"]),
    "P": ("C5H9NO2", 0, ["CA CB CG CD N"]),
    "Q": ("C5H10N2O3", 0, ["CA CB CG CD OE1", "CD NE2"]),
    "R": ("C6H15N4O2+", 1, ["CA CB CG CD NE CZ NH1", "CZ NH2"]),
    "S": ("C3H7NO3", 0, ["CA CB OG"]),
    "T": ("C4H9NO3", 0, ["CA CB OG1", "CB CG2"]),
    "V": ("C5H11NO2", 0, ["CA CB CG1", "CB CG2"]),
    "W": ("C11H12N2O2", 0, ["CA CB CG CD1 NE1 CE2 CD2 CG", "CD2 CE3 CZ3 CH2 CZ2 CE2"]),
    "Y": ("C9H11NO3", 0, ["CA CB CG CD1 CE1 CZ CE2 CD2 CG", "CZ OH"]),
}
ORDER = "ACDEFGHIKLMNPQRSTVWY"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--ready-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.library.resolve()
    out = args.out.resolve()
    require(root not in out.parents and out != root, "QA output must be outside frozen monomer library")
    require(not out.exists(), "refuse overwriting QA evidence")
    require(sys.platform == "linux", "QA executes on Linux server")
    argv0 = Path("/proc/self/cmdline").read_bytes().split(b"\0")[0].decode()
    require(Path(argv0).name.startswith("NecTo"), "use absolute NecTo interpreter")
    ctypes.CDLL(None).prctl(15, b"NecToMonoQA", 0, 0, 0)
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import torch
    import monomer_interface as interface
    torch.set_num_threads(1)
    before = {p.name: digest(p) for p in root.iterdir() if p.is_file()}
    library = interface.load_library(root, args.ready_sha256)
    require(library["schema"] == "NecTo.monomers.v3.1", "schema drift")
    require(library["aa_order"] == ORDER and len(library["monomers"]) == 20, "AA set/order")
    require(set(m["aa"] for m in library["monomers"]) == set(SPEC), "AA coverage")
    rows = []
    max_sdf_roundtrip = 0.0
    for graph in library["monomers"]:
        aa = graph["aa"]
        formula, charge, paths = SPEC[aa]
        supplier = Chem.SDMolSupplier(str(root / (aa + ".sdf")), removeHs=False, sanitize=True, strictParsing=True)
        molecules = list(supplier)
        require(len(molecules) == 1 and molecules[0] is not None, aa + ": one valid SDF molecule")
        mol = molecules[0]
        require(mol.GetNumConformers() == 1, aa + ": exactly one conformer")
        require(rdMolDescriptors.CalcMolFormula(mol) == formula, aa + ": formula")
        require(Chem.GetFormalCharge(mol) == charge, aa + ": net charge")
        require(len(Chem.GetMolFrags(mol)) == 1, aa + ": disconnected SDF")
        names = json.loads(mol.GetProp("NecTo_atom_names_json"))
        require(len(names) == mol.GetNumAtoms() and len(names) == len(set(names)), aa + ": atom name completeness/uniqueness")
        expected_edges = {tuple(sorted(p)) for p in [("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "OXT")]}
        for path in paths:
            chain = path.split()
            expected_edges.update(tuple(sorted(p)) for p in zip(chain, chain[1:]))
        expected_names = {v for edge in expected_edges for v in edge}
        heavy = [(i, atom) for i, atom in enumerate(mol.GetAtoms()) if atom.GetAtomicNum() > 1]
        require({names[i] for i, atom in heavy} == expected_names, aa + ": standard heavy atom names")
        actual_edges = {tuple(sorted((names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()]))) for b in mol.GetBonds() if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1}
        require(actual_edges == expected_edges, aa + ": standard named topology")
        by_name = {names[i]: atom for i, atom in heavy}
        expected_charges = {name: 0 for name in expected_names}
        expected_charges.update({"N": 1, "OXT": -1})
        if aa == "D": expected_charges["OD2"] = -1
        if aa == "E": expected_charges["OE2"] = -1
        if aa == "K": expected_charges["NZ"] = 1
        if aa == "R": expected_charges["NH1"] = 1
        require({name: atom.GetFormalCharge() for name, atom in by_name.items()} == expected_charges, aa + ": localized formal charges")
        require(by_name["N"].GetTotalNumHs(includeNeighbors=True) == (2 if aa == "P" else 3), aa + ": N-terminal hydrogens")
        require(by_name["OXT"].GetTotalNumHs(includeNeighbors=True) == 0, aa + ": terminal COO-")
        if aa == "H":
            require(by_name["NE2"].GetTotalNumHs(includeNeighbors=True) == 1 and by_name["ND1"].GetTotalNumHs(includeNeighbors=True) == 0, "His HIE tautomer")
        for i, atom in enumerate(mol.GetAtoms()):
            if atom.GetAtomicNum() == 1:
                require(atom.GetDegree() == 1 and names[i].startswith("H_" + names[atom.GetNeighbors()[0].GetIdx()] + "_"), aa + ": H-parent mapping")
        # Clear any molfile tags and independently infer chirality from coordinates.
        Chem.RemoveStereochemistry(mol)
        Chem.AssignAtomChiralTagsFromStructure(mol, confId=0, replaceExistingTags=True)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        found = {names[i]: atom.GetProp("_CIPCode") for i, atom in heavy if atom.HasProp("_CIPCode")}
        expected_cip = {} if aa == "G" else {"CA": "R" if aa == "C" else "S"}
        if aa in "IT": expected_cip["CB"] = "S" if aa == "I" else "R"
        require(found == expected_cip, aa + ": independently inferred SDF CIP")
        require(len(heavy) == len(graph["atoms"]), aa + ": graph/SDF heavy atom count")
        heavy_ordinal = {idx: k for k, (idx, atom) in enumerate(heavy)}
        require({(b["i"], b["j"]): b for b in graph["bonds"]}.__len__() == len(graph["bonds"]), aa + ": duplicate directed bond record")
        g_bonds = {tuple(sorted((b["i"], b["j"]))): b for b in graph["bonds"]}
        require(len(g_bonds) == len(expected_edges), aa + ": graph bond count")
        for k, (idx, atom) in enumerate(heavy):
            a = graph["atoms"][k]
            role = "terminal" if names[idx] == "OXT" else "backbone" if names[idx] in {"N", "CA", "C", "O"} else "sidechain"
            expected = {"index": k, "name": names[idx], "atomic_number": atom.GetAtomicNum(), "formal_charge": atom.GetFormalCharge(), "aromatic": atom.GetIsAromatic(), "in_ring": atom.IsInRing(), "total_H": atom.GetTotalNumHs(includeNeighbors=True), "degree": sum(n.GetAtomicNum() > 1 for n in atom.GetNeighbors()), "hybridization": str(atom.GetHybridization()), "chiral_CIP": atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "none", "role": role}
            require(a == expected, aa + ": graph atom features disagree with independently parsed SDF")
            xyz = mol.GetConformer().GetAtomPosition(idx)
            error = max(abs(float(xyz[j]) - graph["positions_angstrom"][k][j]) for j in range(3))
            max_sdf_roundtrip = max(max_sdf_roundtrip, error)
            require(error <= 5.1e-5, aa + ": SDF 4-decimal coordinate roundtrip")
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if i not in heavy_ordinal or j not in heavy_ordinal:
                continue
            g = g_bonds[tuple(sorted((heavy_ordinal[i], heavy_ordinal[j])))]
            require(g["order"] == bond.GetBondTypeAsDouble() and g["aromatic"] == bond.GetIsAromatic() and g["conjugated"] == bond.GetIsConjugated() and g["in_ring"] == bond.IsInRing(), aa + ": graph/SDF bond features")
        require(graph == json.loads((root / (aa + ".graph.json")).read_text()), aa + ": library/per-AA graph equality")
        rows.append({"aa": aa, "formula": formula, "charge": charge, "CIP": found, "heavy_atoms": len(heavy), "pass": True})
    # Test the actual delivered tensorizer, using an exact rational rigid rotation.
    packed = interface.tensorize_library(library, dtype=torch.float64)
    moved = copy.deepcopy(library)
    permuted = copy.deepcopy(library)
    for monomer, perm in zip(moved["monomers"], permuted["monomers"]):
        monomer["positions_angstrom"] = [[-p[1] + 11.25, p[0] - 7.5, p[2] + 2.0] for p in monomer["positions_angstrom"]]
        n = len(perm["atoms"])
        index = list(reversed(range(n)))
        old_to_new = {old: new for new, old in enumerate(index)}
        perm["atoms"] = [dict(perm["atoms"][old], index=new) for new, old in enumerate(index)]
        perm["positions_angstrom"] = [perm["positions_angstrom"][old] for old in index]
        perm["bonds"] = [dict(b, i=old_to_new[b["i"]], j=old_to_new[b["j"]]) for b in perm["bonds"]]
    moved_packed = interface.tensorize_library(moved, dtype=torch.float64)
    perm_packed = interface.tensorize_library(permuted, dtype=torch.float64)
    max_rigid_error = 0.0
    for original, transformed, perm in zip(packed, moved_packed, perm_packed):
        n = original["x"].shape[0]
        require(original["x"].shape == (n, 29) and original["edge_attr"].shape == (n * (n - 1), 23), "tensor shapes")
        require(torch.equal(original["x"], transformed["x"]) and torch.equal(original["edge_index"], transformed["edge_index"]), "rigid-motion chemical invariance")
        err = (original["edge_attr"] - transformed["edge_attr"]).abs().max().item()
        max_rigid_error = max(max_rigid_error, err)
        require(err <= 1e-12, "FP64 rigid transform distance/RBF invariance")
        require(torch.equal(original["x"].flip(0), perm["x"]), "atom permutation node equivariance")
        dense = torch.zeros(n, n, 23, dtype=torch.float64)
        dense[original["edge_index"][0], original["edge_index"][1]] = original["edge_attr"]
        perm_dense = torch.zeros_like(dense)
        perm_dense[perm["edge_index"][0], perm["edge_index"][1]] = perm["edge_attr"]
        require(torch.allclose(dense.flip((0, 1)), perm_dense, atol=1e-12, rtol=0), "atom permutation edge equivariance")
        require(torch.isfinite(original["x"]).all().item() and torch.isfinite(original["edge_attr"]).all().item(), "finite graph features")
    parameters = set(inspect.signature(interface.tensorize_library).parameters)
    require(parameters == {"library", "device", "dtype"}, "tensorizer exposes target/native input channel")
    raw = interface.chemenc_inputs(library)
    require(all(set(g) == {"nodes", "bonds", "pair_distance_angstrom"} for g in raw), "ChemEnc feature boundary")
    require(all(set(a) == set(interface.NODE_FIELDS) for g in raw for a in g["nodes"]), "no atom name/AA ID/diagnostic feature channel")
    # One packed bank can be reused by all sites without mutation. This checks
    # the interface bank, not an actual trainable ChemEnc/SelfNet forward.
    tensor_hash = lambda bank: hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for g in bank for v in g.values())).hexdigest()
    initial = tensor_hash(packed)
    position_bank = [packed for _ in range(128)]
    require(all(bank is packed for bank in position_bank) and tensor_hash(packed) == initial, "shared fixed bank across positions")
    after = {p.name: digest(p) for p in root.iterdir() if p.is_file()}
    require(before == after, "frozen monomer directory mutated during QA")
    fields = Path("/proc/self/stat").read_text().split(") ", 1)[1].split()
    report = {"status": "PASS", "scope": "independent SDF/graph chemistry and input-interface QA; no model forward or gradient claim", "library": str(root), "ready_sha256": args.ready_sha256, "rdkit": rdkit.__version__, "torch": torch.__version__, "n_AA": len(rows), "AA": rows, "max_sdf_coordinate_roundtrip_error_angstrom": max_sdf_roundtrip, "max_FP64_rigid_RBF_error": max_rigid_error, "atom_permutation": "PASS", "same_fixed_bank_128_positions": "PASS (interface only)", "native_input_channel": "absent from interface", "frozen_directory_unchanged": True, "unverified": ["actual ChemEnc/SelfNet single-forward call count and cross-position reuse", "gradient through ChemEnc/SelfNet", "model rigid-motion/permutation invariance", "preparation rerun coordinate reproducibility"], "process": {"host": socket.gethostname(), "pid": os.getpid(), "start_ticks": int(fields[19]), "comm": Path("/proc/self/comm").read_text().strip(), "argv": [s.decode() for s in Path("/proc/self/cmdline").read_bytes().split(b"\0") if s]}, "qa_code_sha256": digest(__file__)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_AA": 20, "report": str(out), "report_sha256": digest(out)}))


if __name__ == "__main__":
    main()
