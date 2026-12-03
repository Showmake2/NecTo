#!/usr/bin/env python3
"""Prepare the frozen NecTo v3 free-AA library on the Linux compute server.

No protein, native residue, target coordinate, rotamer or MPNN input is accepted.
The force-field energy is only a preparation diagnostic, never a model feature.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
# Each path expands into bonds; all other backbone bonds are common.
SIDE_PATHS = {
    "A": ["CA CB"], "C": ["CA CB SG"], "D": ["CA CB CG OD1", "CG OD2"],
    "E": ["CA CB CG CD OE1", "CD OE2"],
    "F": ["CA CB CG CD1 CE1 CZ CE2 CD2 CG"], "G": [],
    "H": ["CA CB CG ND1 CE1 NE2 CD2 CG"],
    "I": ["CA CB CG1 CD1", "CB CG2"], "K": ["CA CB CG CD CE NZ"],
    "L": ["CA CB CG CD1", "CG CD2"], "M": ["CA CB CG SD CE"],
    "N": ["CA CB CG OD1", "CG ND2"], "P": ["CA CB CG CD N"],
    "Q": ["CA CB CG CD OE1", "CD NE2"],
    "R": ["CA CB CG CD NE CZ NH1", "CZ NH2"], "S": ["CA CB OG"],
    "T": ["CA CB OG1", "CB CG2"], "V": ["CA CB CG1", "CB CG2"],
    "W": ["CA CB CG CD1 NE1 CE2 CD2 CG", "CD2 CE3 CZ3 CH2 CZ2 CE2"],
    "Y": ["CA CB CG CD1 CE1 CZ CE2 CD2 CG", "CZ OH"],
}
NET_CHARGE = {aa: (-1 if aa in "DE" else 1 if aa in "KR" else 0) for aa in AA_ORDER}
HEAVY_COUNTS = dict(zip(AA_ORDER, [6, 7, 9, 10, 12, 5, 11, 9, 10, 9, 9, 9, 8, 10, 12, 7, 8, 8, 15, 13]))
FORMULAE = dict(zip(AA_ORDER, ["C3H7NO2", "C3H7NO2S", "C4H6NO4-", "C5H8NO4-", "C9H11NO2", "C2H5NO2", "C6H9N3O2", "C6H13NO2", "C6H15N2O2+", "C6H13NO2", "C5H11NO2S", "C4H8N2O3", "C5H9NO2", "C5H10N2O3", "C6H15N4O2+", "C3H7NO3", "C4H9NO3", "C5H11NO2", "C11H12N2O2", "C9H11NO3"]))
CONTRACT = {
    "schema": "NecTo.monomers.v3.1", "aa_order": AA_ORDER,
    "source": "RDKit MolFromFASTA(single letter, flavor=0) plus explicit audited edits",
    "form": "free amino acid, zwitterionic termini; no caps or counterions",
    "terminal_N": "NH3+; Pro NH2+", "terminal_C": "C(=O)[O-], OXT carries -1",
    "side_states": {"D": "OD2 -1", "E": "OE2 -1", "K": "NZ +1 (3 H)", "R": "NH1 +1 (2 H, CZ=NH1)", "H": "HIE: NE2-H, ND1 unprotonated", "C": "SG-H neutral", "Y": "OH-H neutral"},
    "expected_net_charge": NET_CHARGE, "expected_formula": FORMULAE,
    "expected_heavy_atoms": HEAVY_COUNTS, "side_paths": SIDE_PATHS,
    "stereo": "Gly achiral; CA S except Cys R; Ile CB S; Thr CB R",
    "seed": "20261107 + zero-based index in aa_order",
    "embedding": {"method": "ETKDGv3", "numConfs": 1, "numThreads": 1, "maxIterations": 1000, "enforceChirality": True, "useRandomCoords": False, "clearConfs": True},
    "optimization": {"method": "MMFF94s", "maxIts": 1000, "forceTol": 1e-4, "energyTol": 1e-6, "nonBondedThresh": 100.0, "solvent": "none", "require_status_zero": True},
    "hydrogens": "explicit for preparation/SDF; absent as graph nodes; total_H retained per heavy atom",
    "graph": "heavy atoms; covalent bonds; xyz in angstrom; no names/AA ID/forcefield energy as ChemEnc features",
    "failure": "fail closed; no auto-retry seed, alternate tautomer, forcefield, or minimum selection",
    "scope": "one reusable conformer per AA; no per-target candidate sidechain/rotamer/SASA",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def contract_sha():
    return hashlib.sha256(json.dumps(CONTRACT, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def named_atoms(mol):
    result = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        info = atom.GetPDBResidueInfo()
        if info is None:
            raise ValueError("heavy atom lacks PDB name")
        name = info.GetName().strip()
        if name in result:
            raise ValueError("duplicate atom name " + name)
        result[name] = atom
    return result


def expected_bonds(aa):
    edges = {tuple(sorted(x)) for x in [("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "OXT")]}
    for path in SIDE_PATHS[aa]:
        nodes = path.split()
        edges.update(tuple(sorted(x)) for x in zip(nodes[:-1], nodes[1:]))
    return edges


def audit(mol, aa, Chem, rdMolDescriptors):
    atoms = named_atoms(mol)
    actual = {tuple(sorted((b.GetBeginAtom().GetPDBResidueInfo().GetName().strip(), b.GetEndAtom().GetPDBResidueInfo().GetName().strip()))) for b in mol.GetBonds() if b.GetBeginAtom().GetAtomicNum() != 1 and b.GetEndAtom().GetAtomicNum() != 1}
    if actual != expected_bonds(aa) or len(atoms) != HEAVY_COUNTS[aa]:
        raise ValueError(f"{aa}: named topology mismatch: {actual ^ expected_bonds(aa)}")
    expected_double = [("C", "O")]
    if aa in "DN": expected_double.append(("CG", "OD1"))
    if aa in "EQ": expected_double.append(("CD", "OE1"))
    if aa == "R": expected_double.append(("CZ", "NH1"))
    for left, right in expected_double:
        if mol.GetBondBetweenAtoms(atoms[left].GetIdx(), atoms[right].GetIdx()).GetBondTypeAsDouble() != 2.0:
            raise ValueError(f"{aa}: wrong pinned double bond {left}-{right}")
    if mol.GetBondBetweenAtoms(atoms["C"].GetIdx(), atoms["OXT"].GetIdx()).GetBondTypeAsDouble() != 1.0:
        raise ValueError(f"{aa}: wrong terminal carboxyl representation")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    expected = {} if aa == "G" else {"CA": "R" if aa == "C" else "S"}
    if aa in "IT":
        expected["CB"] = "S" if aa == "I" else "R"
    actual_stereo = {name: atom.GetProp("_CIPCode") for name, atom in atoms.items() if atom.HasProp("_CIPCode")}
    if actual_stereo != expected:
        raise ValueError(f"{aa}: chirality mismatch {actual_stereo} != {expected}")
    if Chem.GetFormalCharge(mol) != NET_CHARGE[aa]:
        raise ValueError(f"{aa}: wrong formal charge")
    formula = rdMolDescriptors.CalcMolFormula(mol)
    if formula != FORMULAE[aa]:
        raise ValueError(f"{aa}: wrong formula {formula} != {FORMULAE[aa]}")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"{aa}: disconnected molecule")
    if aa == "H" and (atoms["NE2"].GetTotalNumHs(includeNeighbors=True) != 1 or atoms["ND1"].GetTotalNumHs(includeNeighbors=True) != 0):
        raise ValueError("His is not fixed HIE")
    return {"formula": formula, "net_charge": NET_CHARGE[aa], "CIP": actual_stereo, "heavy_atoms": len(atoms)}


def build(aa, Chem, AllChem, rdMolDescriptors):
    mol = Chem.MolFromFASTA(aa, sanitize=True, flavor=0)
    if mol is None:
        raise ValueError("MolFromFASTA failed: " + aa)
    atoms = named_atoms(mol)
    edits = []
    # Explicit topology-based repair of upstream ILE CG1/CG2 nomenclature.
    if aa == "I" and mol.GetBondBetweenAtoms(atoms["CG2"].GetIdx(), atoms["CD1"].GetIdx()) is not None:
        atoms["CG1"].GetPDBResidueInfo().SetName(" CG2")
        atoms["CG2"].GetPDBResidueInfo().SetName(" CG1")
        edits.append("ILE: swap CG1/CG2 names to make CG1-CD1; no connectivity change")
        atoms = named_atoms(mol)
    changes = {"N": (1, 2 if aa == "P" else 3), "OXT": (-1, 0)}
    if aa == "D": changes["OD2"] = (-1, 0)
    if aa == "E": changes["OE2"] = (-1, 0)
    if aa == "K": changes["NZ"] = (1, 3)
    if aa == "R": changes["NH1"] = (1, 2)
    if aa == "H": changes.update({"ND1": (0, 0), "NE2": (0, 1)})
    for name, (charge, hydrogens) in changes.items():
        atoms[name].SetFormalCharge(charge)
        atoms[name].SetNumExplicitHs(hydrogens)
        atoms[name].SetNoImplicit(True)
    Chem.SanitizeMol(mol)
    expected = {} if aa == "G" else {"CA": "R" if aa == "C" else "S"}
    if aa in "IT": expected["CB"] = "S" if aa == "I" else "R"
    for name, cip in expected.items():
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        if not atoms[name].HasProp("_CIPCode"):
            raise ValueError(f"{aa}/{name}: missing template stereotag")
        if atoms[name].GetProp("_CIPCode") != cip:
            atoms[name].InvertChirality()
            edits.append(f"set {name} CIP to contract {cip}")
    pre = audit(mol, aa, Chem, rdMolDescriptors)
    mol = Chem.AddHs(mol, addCoords=False)
    # Deterministic hydrogen names: H_<parent-heavy-name>_<local-index>.
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            atom.SetProp("NecTo_atom_name", atom.GetPDBResidueInfo().GetName().strip())
    local_counts = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            parent = atom.GetNeighbors()[0].GetProp("NecTo_atom_name")
            local_counts[parent] = local_counts.get(parent, 0) + 1
            atom.SetProp("NecTo_atom_name", f"H_{parent}_{local_counts[parent]}")
    params = AllChem.ETKDGv3()
    params.randomSeed = 20261107 + AA_ORDER.index(aa)
    params.numThreads = 1
    params.maxIterations = 1000
    params.enforceChirality = True
    params.useRandomCoords = False
    params.clearConfs = True
    if AllChem.EmbedMolecule(mol, params) < 0:
        raise RuntimeError(f"{aa}: single-conformer embedding failed")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise RuntimeError(f"{aa}: MMFF parameters unavailable")
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    ff = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=100.0, confId=0, ignoreInterfragInteractions=True)
    status = ff.Minimize(maxIts=1000, forceTol=1e-4, energyTol=1e-6)
    if status != 0:
        raise RuntimeError(f"{aa}: MMFF did not converge; status={status}")
    energy = ff.CalcEnergy()
    if not math.isfinite(energy):
        raise ValueError(f"{aa}: nonfinite preparation energy")
    # Verify chirality from coordinates independently of template tags.
    coord = Chem.Mol(mol)
    Chem.RemoveStereochemistry(coord)
    Chem.AssignAtomChiralTagsFromStructure(coord, confId=0, replaceExistingTags=True)
    post = audit(coord, aa, Chem, rdMolDescriptors)
    if post != pre:
        raise ValueError(f"{aa}: coordinates changed chemistry/stereochemistry")
    return mol, pre, edits, energy


def graph(mol, aa, audit_result, edits, energy, Chem):
    heavy = Chem.RemoveHs(mol)
    Chem.SanitizeMol(heavy)  # MMFF may temporarily change aromaticity flags.
    Chem.AssignStereochemistry(heavy, cleanIt=True, force=True)
    atoms = []
    for atom in heavy.GetAtoms():
        name = atom.GetPDBResidueInfo().GetName().strip()
        role = "terminal" if name == "OXT" else "backbone" if name in {"N", "CA", "C", "O"} else "sidechain"
        atoms.append({"index": atom.GetIdx(), "name": name, "atomic_number": atom.GetAtomicNum(), "formal_charge": atom.GetFormalCharge(), "aromatic": atom.GetIsAromatic(), "in_ring": atom.IsInRing(), "total_H": atom.GetTotalNumHs(), "degree": atom.GetDegree(), "hybridization": str(atom.GetHybridization()), "chiral_CIP": atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "none", "role": role})
    bonds = [{"i": b.GetBeginAtomIdx(), "j": b.GetEndAtomIdx(), "order": b.GetBondTypeAsDouble(), "aromatic": b.GetIsAromatic(), "conjugated": b.GetIsConjugated(), "in_ring": b.IsInRing()} for b in heavy.GetBonds()]
    positions = [[float(v) for v in heavy.GetConformer().GetAtomPosition(i)] for i in range(heavy.GetNumAtoms())]
    if not all(math.isfinite(v) for p in positions for v in p):
        raise ValueError("nonfinite coordinates")
    return {"aa": aa, "atoms": atoms, "bonds": bonds, "positions_angstrom": positions, "audit": audit_result, "template_edits": edits, "preparation_diagnostic_only": {"MMFF94s_energy": energy, "not_model_feature": True}, "isomeric_smiles": Chem.MolToSmiles(heavy, isomericSmiles=True), "hydrogen_names": [a.GetProp("NecTo_atom_name") for a in mol.GetAtoms()]}


def process_receipt():
    ctypes.CDLL(None).prctl(15, b"NecToMonomers", 0, 0, 0)
    proc = Path("/proc/self")
    fields = (proc / "stat").read_text().split(") ", 1)[1].split()
    argv = (proc / "cmdline").read_bytes().split(b"\0")
    first = argv[0].decode(errors="replace")
    if not Path(first).name.startswith("NecTo"):
        raise RuntimeError("argv0 must start NecTo; use NecTo_prepare_monomers.sh")
    return {"host": socket.gethostname(), "pid": os.getpid(), "start_ticks": int(fields[19]), "comm": (proc / "comm").read_text().strip(), "argv": [a.decode(errors="replace") for a in argv if a], "tmux_session": os.environ.get("NECTO_SESSION", ""), "created_unix": time.time()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory, never overwritten")
    parser.add_argument("--expected-rdkit", required=True, help="exact version frozen after server dependency probe")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise SystemExit("Molecular preparation must run on the Linux research server")
    receipt = process_receipt()
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors
    if rdkit.__version__ != args.expected_rdkit:
        raise SystemExit(f"RDKit drift {rdkit.__version__} != {args.expected_rdkit}")
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "process_receipt.json", receipt)
    dump(args.out / "contract.json", CONTRACT)
    monomers = []
    try:
        for aa in AA_ORDER:
            mol, audit_result, edits, energy = build(aa, Chem, AllChem, rdMolDescriptors)
            g = graph(mol, aa, audit_result, edits, energy, Chem)
            audit(Chem.RemoveHs(mol), aa, Chem, rdMolDescriptors)
            mol.SetProp("_Name", "NecTo_free_AA_" + aa)
            mol.SetProp("NecTo_contract_sha256", contract_sha())
            mol.SetProp("NecTo_atom_names_json", json.dumps(g["hydrogen_names"]))
            writer = Chem.SDWriter(str(args.out / (aa + ".sdf")))
            writer.write(mol)
            writer.close()
            dump(args.out / (aa + ".graph.json"), g)
            monomers.append(g)
        lib = {"schema": CONTRACT["schema"], "aa_order": AA_ORDER, "contract_sha256": contract_sha(), "rdkit_version": rdkit.__version__, "monomers": monomers}
        dump(args.out / "library.json", lib)
        dump(args.out / "dependencies.json", {"python": platform.python_version(), "executable": sys.executable, "rdkit_version": rdkit.__version__, "rdkit_path": rdkit.__file__, "code_sha256": sha(__file__), "license": "RDKit BSD-3-Clause; preserve installed RDKit license if redistributing binaries"})
        files = {p.name: {"sha256": sha(p), "size_bytes": p.stat().st_size} for p in args.out.iterdir() if p.is_file()}
        dump(args.out / "READY.json", {"status": "READY", "n_monomers": 20, "aa_order": AA_ORDER, "contract_sha256": contract_sha(), "files": files})
        print(json.dumps({"status": "READY", "out": str(args.out), "ready_sha256": sha(args.out / "READY.json")}))
    except Exception as exc:
        dump(args.out / "FAILED.json", {"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc), "completed_AA": [m["aa"] for m in monomers]})
        raise


if __name__ == "__main__":
    main()
