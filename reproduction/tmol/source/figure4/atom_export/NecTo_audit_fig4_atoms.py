"""Independent, streaming whole-cohort TMol event/accounting audit.

Standard library only. No TMol/PyTorch import, atom-energy implementation, GPU
allocation, or scientific re-scoring. Execute in the existing Slurm allocation.
Does not import the producer's atom-accounting functions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import ctypes
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import time
import traceback


TERMS = ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec", "hbond", "lk_ball_iso",
         "lk_ball", "lk_bridge", "lk_bridge_uncpl")
BACKBONE = frozenset(("N", "CA", "C", "O", "OXT"))
HYDROGEN = frozenset(("H", "D", "T"))
SCOPES = ("sidechain_only", "full_residue")
WEIGHT_SOURCE_SHA256 = "e61f52691d7b8683848427d984621786616b973e1558759597c8be3291bcd6c0"
FROZEN_COMMIT = "17d2bc28066834bb970ab4fa1c74981e07d74445"
FROZEN_INPUT_SHA256 = {
    "contacts.csv": "a46afab01a48fb91c08295eb9e8cd13c7f06bd34ea1825a67d95489602106cfa",
    "atom_slot_names.json": "91a74af4ed166b647dfc32d3a0756f5e64f5ee22a456dde211c9601920722bb4",
    "structures.csv": "0ef3dcaeff958ee84d0f6db385667d6d9b45eb3c210f2e063ef30f94f8302471",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def close(actual, expected, label, atol=1e-9, rtol=1e-10):
    require(math.isfinite(float(actual)) and math.isfinite(float(expected)), label + ": nonfinite")
    error = abs(float(actual) - float(expected))
    require(error <= atol + rtol * abs(float(expected)),
            f"{label}: actual={actual!r}, expected={expected!r}, error={error!r}")
    return error


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def frozen_weights(path):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(digest == WEIGHT_SOURCE_SHA256, "Frozen beta2016.sfxn source SHA differs")
    result = {}
    active = False
    for line in data.decode().splitlines():
        if line.strip() == "weights:":
            active = True
            continue
        if active:
            match = re.fullmatch(r"\s{2}([A-Za-z_][A-Za-z_0-9]*):\s*([-+0-9.eE]+)\s*(?:#.*)?", line)
            if match:
                result[match.group(1)] = fp32(match.group(2))
    require(set(TERMS) <= set(result), "Frozen score file omits required interaction terms")
    return result, digest


def check_weights(weights, expected):
    require(set(TERMS) <= set(weights), "Weight inventory omits interaction term")
    require(set(expected) <= set(weights), "Weight inventory omits a nonzero frozen total term")
    for name, value in weights.items():
        require(math.isfinite(value) and value == expected.get(name, 0.0),
                f"Weight differs from official frozen beta2016: {name}={value}, expected={expected.get(name, 0.0)}")


def atoms_and_identity(meta):
    atoms = {int(a["index"]): a for a in meta["atoms"]}
    require(len(atoms) == len(meta["atoms"]) == int(meta["n_atoms"]), "Atom identity/count duplication")
    require(set(atoms) == set(range(len(atoms))), "Singleton global atom indices are not contiguous")
    adjacency = defaultdict(set)
    for i, j in meta["bonds"]:
        i, j = int(i), int(j)
        require(i in atoms and j in atoms, "Bond references absent atom")
        adjacency[i].add(j)
        adjacency[j].add(i)
    owners = {}
    observed = 0
    coordinates = []
    for index in range(len(atoms)):
        atom = atoms[index]
        xyz = atom["xyz"] if atom["xyz"] is not None else [math.nan] * 3
        require(len(xyz) == 3, "Coordinate width differs")
        coordinates.extend(xyz)
        if atom.get("is_virtual", False):
            continue
        owner = int(atom["heavy_owner"])
        require(owner in atoms and not atoms[owner].get("is_virtual", False), "Invalid heavy owner")
        if atom["element"].upper() in HYDROGEN:
            heavy_neighbors = [j for j in adjacency[index]
                               if atoms[j]["element"].upper() not in HYDROGEN
                               and not atoms[j].get("is_virtual", False)]
            require(heavy_neighbors == [owner] or set(heavy_neighbors) == {owner}, "H has no unique actual bonded heavy owner")
        else:
            require(owner == index, "Heavy atom does not own itself")
            require(all(math.isfinite(float(v)) for v in xyz), "Nonfinite real heavy coordinates")
            if atom.get("observed_xyz") is not None:
                expected = [fp32(value) for value in atom["observed_xyz"]]
                require(xyz == expected, "Observed heavy coordinate differs from original float32 input")
                observed += 1
        require(int(atoms[owner]["block"]) == int(atom["block"]), "H owner crosses residue")
        require(bool(atom["is_sidechain"]) == (atoms[owner]["name"] not in BACKBONE), "Sidechain flag differs from owner chemistry")
        owners[index] = owner
    # Producer computes its reference at float64 without moving source coordinates.
    digest = hashlib.sha256(str((1, len(atoms), 3)).encode())
    for value in coordinates:
        digest.update(struct.pack("<d", math.nan if math.isnan(value) else value))
    return atoms, owners, digest.hexdigest(), observed


def check_contacts(meta, source, slot_names, atoms):
    residues = {int(r["block"]): r for r in meta["residues"]}
    contacts = {int(c["contact_index"]): c for c in meta["contacts"]}
    require(set(contacts) == set(source), "Metadata contact identities differ from complete frozen input")
    for index, contact in contacts.items():
        raw = source[index]
        require(contact["status"] == "ready" and not contact.get("reasons"), "Unready contact in final output")
        for field in ("contact_id", "class_id"):
            require(contact[field] == raw[field], "Frozen contact " + field + " differs")
        require(int(contact["native_query"]) == int(raw["native_query"]), "Frozen native query differs")
        target, partner = residues[int(contact["target_block"])], residues[int(contact["partner_block"])]
        require(target["aa"] == raw["target_aa"] and partner["aa"] == raw["partner_aa"], "Target/partner identity differs")
        require(target["chain"] == partner["chain"] == raw["chain"], "Source chain differs")
        require(int(target["number"]) == int(raw["target"]) and int(partner["number"]) == int(raw["partner"]), "Source residue number differs")
        mask = int(raw["partner_mask"])
        slots = slot_names[raw["partner_aa"]]
        require(len(slots) == 14 and 0 <= mask < (1 << 14), "Invalid frozen atom14 mask")
        visible_names = {name for slot, name in enumerate(slots) if mask & (1 << slot) and name is not None}
        require(mask.bit_count() == len(visible_names) == int(raw["n_partner_atoms"]), "Mask contains unscored/absent slot")
        key_names = [x for x in re.split(r"[,;\s]+", raw["partner_atoms"].strip()) if x]
        require(len(set(key_names)) == len(key_names) == int(raw["n_expected"]), "Frozen key atom identities/count differ")
        visible = {int(partner["atom_by_name"][name]) for name in visible_names}
        keys = {int(partner["atom_by_name"][name]) for name in key_names}
        require(set(map(int, contact["visible_partner_atoms"])) == visible, "Visible partner projection differs from original bitmask")
        require(set(map(int, contact["key_atoms"])) == keys <= visible, "Key partner projection differs from source")
        for j in visible:
            require(int(atoms[j]["heavy_owner"]) == j and not atoms[j].get("is_virtual", False), "Visible mask contains non-heavy or virtual atom")
            require(not atoms[j].get("generated_terminal_OXT", False), "Generated terminal OXT entered scored visible mask")
        if contact["class_id"] in ("t_pi_pi", "cation_pi"):
            require(len(keys) == 6 and all(atoms[j]["element"].upper() == "C" for j in keys), "Aromatic key is not six specified carbons")
    return contacts


def audit_one(root, pdb, source, slot_names, expected_weights):
    meta = read_json(root / "cache/metadata" / f"{pdb}.json")
    receipt = read_json(root / "receipts/structures" / f"{pdb}.json")
    require(receipt["status"] == "complete", "Structure is not complete")
    atoms, owners, coordinate_hash, observed = atoms_and_identity(meta)
    contacts = check_contacts(meta, source, slot_names, atoms)
    pairs = {(int(c.get("pose", 0)), min(int(c["target_block"]), int(c["partner_block"])),
              max(int(c["target_block"]), int(c["partner_block"]))) for c in contacts.values()}
    raw_reference = read_json(root / "outputs/official_pair_references" / f"{pdb}.json")
    weights = raw_reference["weights"]
    check_weights(weights, expected_weights)
    require(weights == receipt["weights"], "Reference/structure receipt weights differ")
    require(raw_reference["reference_precision"] == "torch.float64", "Reference precision is incorrectly labelled")
    require(raw_reference["coordinate_sha256"] == coordinate_hash, "Reference coordinate identity differs from atom metadata")
    require(set(map(tuple, raw_reference["pairset"])) == pairs, "Reference blockpair set differs")
    expected_keys = {(p, term, a, b) for p, a, b in pairs for term in TERMS}
    rows = raw_reference["rows"]
    references = {(int(row["pose"]), row["term"], int(row["block_i"]), int(row["block_j"])): float(row["energy"]) for row in rows}
    require(len(references) == len(rows) and set(references) == expected_keys, "Raw reference does not cover exact nine-term pair universe")
    inventory = receipt["term_inventory"]
    require(set(inventory["atom_exported"]) == set(TERMS), "Term inventory differs")
    require(inventory["total_terms_unassigned"] == {name: value for name, value in weights.items() if name not in TERMS}, "Unassignable total terms were silently omitted or atom-assigned")
    unweighted = defaultdict(list)
    ledger = defaultdict(list)
    event_count = 0
    by_term_count = defaultdict(int)
    for event in json_lines(root / "outputs/events" / f"{pdb}.jsonl.gz"):
        term, value = event["term"], float(event["energy"])
        require(term in TERMS and math.isfinite(value) and value != 0, "Invalid archived nonzero event")
        i, j = int(event["atom_i"]), int(event["atom_j"])
        require(i in owners and j in owners, "Event assigned to absent/virtual atom")
        bi, bj = int(atoms[i]["block"]), int(atoms[j]["block"])
        require(sorted((bi, bj)) == sorted(event["scoring_blocks"]) and bi != bj, "Event scoring blocks differ from endpoints")
        p = int(event["pose"])
        key = (p, term, min(bi, bj), max(bi, bj))
        require(key in references, "Extra event outside requested official pair universe")
        unweighted[key].append(value)
        if term == "hbond":
            geometry = event["metadata"]
            require(i == int(geometry["D"]) and j == int(geometry["A"]), "Hydrogen bond energy not assigned to D/A endpoints")
            require(owners[int(geometry["H"])] == i, "Hydrogen-bond H is not bonded to declared donor")
            require(event["auxiliaries"] == [geometry["H"], geometry["B"], geometry["B0"]], "Hydrogen-bond geometry metadata differs")
        if term == "fa_lk" or term.startswith("lk_"):
            require(owners[i] == i and owners[j] == j, "Heavy-only solvation energy assigned to hydrogen")
        if term.startswith("lk_"):
            require(event["metadata"]["direction"] == "polar_i_from_occluder_j", "LKBall direction lost")
            require(event["metadata"]["water_anchor_i"] == i and event["metadata"]["water_anchor_j"] == j, "Virtual water anchor attribution differs")
        weighted = value * float(weights[term])
        oi, oj = owners[i], owners[j]
        for target, partner in ((oi, oj), (oj, oi)):
            target_block, partner_block = int(atoms[target]["block"]), int(atoms[partner]["block"])
            ledger[p, target_block, partner_block, "full_residue", partner, term].append(weighted)
            if atoms[target]["name"] not in BACKBONE:
                ledger[p, target_block, partner_block, "sidechain_only", partner, term].append(weighted)
        event_count += 1
        by_term_count[term] += 1
    require(event_count == receipt["nonzero_event_count"], "Archived event coverage differs from receipt")
    require(receipt["event_count"] == event_count + receipt["zero_events_omitted_from_archive"], "All/zero event receipt accounting differs")
    maximum = 0.0
    for key, expected in references.items():
        maximum = max(maximum, close(math.fsum(unweighted.get(key, ())), expected,
                                     f"{pdb}: official blockpair {key}", atol=1e-5, rtol=2e-5))
    closure = read_json(root / "outputs/closure" / f"{pdb}.json")
    require(closure["passed"] is True and closure["failures"] == [], "Producer blockpair gate did not pass")
    require(closure["atol"] == 1e-5 and closure["rtol"] == 2e-5, "Producer closure tolerance changed")
    require(closure["n_blockpairs_checked"] == len(expected_keys), "Producer closure coverage differs")
    close(maximum, closure["max_absolute_error"], "Recorded maximum closure error", atol=1e-12, rtol=1e-10)
    for row in closure["term_totals"]:
        matching = [key for key in expected_keys if key[:2] == (row["pose"], row["term"])]
        close(math.fsum(math.fsum(unweighted.get(key, ())) for key in matching), row["events"], "Event term sum")
        close(math.fsum(references[key] for key in matching), row["reference"], "Official reference term sum")
    expected_rows = {(index, scope) for index in contacts for scope in SCOPES}
    actual_rows = {}
    atom_rows = {}
    for row in json_lines(root / "outputs/atoms" / f"{pdb}.jsonl.gz"):
        key = (int(row["native_query"]), row["contact_id"], row["scope"])
        require(key not in atom_rows, "Duplicate atom contribution row")
        atom_rows[key] = row["contributions"]
    max_projection_error = 0.0
    for row in json_lines(root / "outputs/contacts" / f"{pdb}.jsonl.gz"):
        index, scope = int(row["contact_index"]), row["scope"]
        require((index, scope) in expected_rows and (index, scope) not in actual_rows, "Missing/extra/duplicate contact output identity")
        actual_rows[index, scope] = row
        contact = contacts[index]
        for name in ("contact_id", "native_query", "class_id", "target_block", "partner_block"):
            require(row[name] == contact[name], "Output contact identity differs: " + name)
        p, target, partner = int(contact.get("pose", 0)), int(contact["target_block"]), int(contact["partner_block"])
        visible, keys = set(map(int, contact["visible_partner_atoms"])), list(map(int, contact["key_atoms"]))
        projected = atom_rows.pop((int(contact["native_query"]), contact["contact_id"], scope))
        reported_atoms = {int(key): value for key, value in projected["atoms"].items()}
        require(set(reported_atoms) == visible and projected["weights"] == {term: weights[term] for term in sorted(TERMS)}, "Atom projection mask/weights differ")
        calculated = {}
        term_calculated = {}
        all_partner = [i for i, atom in atoms.items() if int(atom["block"]) == partner and i in owners and owners[i] == i]
        for j in all_partner:
            terms = {term: math.fsum(ledger.get((p, target, partner, scope, j, term), ())) for term in TERMS}
            term_calculated[j] = terms
            calculated[j] = math.fsum(terms.values())
            if j in visible:
                actual = reported_atoms[j]
                require(actual["name"] == atoms[j]["name"] and actual["element"] == atoms[j]["element"], "Projected atom identity differs")
                for term in TERMS:
                    max_projection_error = max(max_projection_error, close(actual["by_term"][term], terms[term], "Per-atom term projection"))
                max_projection_error = max(max_projection_error, close(actual["signed"], calculated[j], "Signed c_j"))
        outside = {int(key): value for key, value in projected["excluded_partner_heavy_signed"].items()}
        require(set(outside) <= set(all_partner) - visible, "Excluded projection contains an invalid atom")
        for j in set(all_partner) - visible:
            close(outside.get(j, 0.0), calculated[j], "Excluded heavy projection")
        visible_signed = math.fsum(calculated[j] for j in visible)
        excluded_signed = math.fsum(calculated[j] for j in set(all_partner) - visible)
        for field, expected in (("visible_signed_sum", visible_signed), ("excluded_signed_sum", excluded_signed),
                                ("selected_scope_signed_sum", visible_signed + excluded_signed)):
            close(row[field], expected, field)
            close(projected[field], expected, "Atom ledger " + field)
        magnitude = abs(math.fsum(calculated[j] for j in keys))
        numerator = math.fsum(abs(calculated[j]) for j in keys)
        denominator = math.fsum(abs(calculated[j]) for j in visible)
        require(denominator > 0, "Undefined share denominator in complete output")
        for name, expected in (("magnitude", magnitude), ("key_signed_sum", math.fsum(calculated[j] for j in keys)),
                               ("share_numerator", numerator), ("share_denominator", denominator),
                               ("share", numerator / denominator), ("share_percent", 100 * numerator / denominator)):
            close(row[name], expected, "Contact " + name)
        require(bool(row["aromatic_ring"]) == (contact["class_id"] in ("t_pi_pi", "cation_pi")), "Aromatic aggregation flag differs")
        for term in TERMS:
            close(row["key_by_term_signed"][term], math.fsum(term_calculated[j][term] for j in keys), "Key per-term signed ledger")
    require(set(actual_rows) == expected_rows and not atom_rows, "Full two-scope contact/atom output coverage differs")
    require(receipt["contact_count"] == len(contacts) and receipt["rows"] == len(expected_rows), "Structure contact count differs")
    return {"pdb": pdb, "passed": True, "contacts": len(contacts), "scope_rows": len(expected_rows),
            "blockpairs": len(pairs), "pair_term_values": len(expected_keys), "nonzero_events": event_count,
            "events_by_term": dict(by_term_count), "observed_heavy_atoms_bitwise_verified": observed,
            "maximum_official_blockpair_absolute_error": maximum,
            "maximum_projection_absolute_error": max_projection_error, "coordinate_sha256": coordinate_hash}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights-file", type=Path, default=Path(__file__).parent / "upstream/tmol__database__score_functions__beta2016.sfxn")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "receipts/independent_atom_audit.json"
    require(os.environ.get("SLURM_JOB_ID"), "Whole event audit must run in the existing Slurm allocation")
    ctypes.CDLL(None).prctl(15, b"NecToF4Audit", 0, 0, 0)
    before = time.monotonic()
    report = {"schema": "NecToTMolIndependentAtomAudit/v1", "passed": False,
              "frozen_commit": FROZEN_COMMIT, "slurm_job_id": os.environ["SLURM_JOB_ID"],
              "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "Exact complete frozen contact cohort; official nine-term references, events, atom ownership and both target scopes. No energy re-scoring or scientific summary estimates.",
              "structures": []}
    try:
        expected_weights, weight_sha = frozen_weights(args.weights_file)
        report["frozen_weight_source_sha256"] = weight_sha
        input_hashes = {name: hashlib.sha256((root / "inputs" / name).read_bytes()).hexdigest()
                        for name in FROZEN_INPUT_SHA256}
        require(input_hashes == FROZEN_INPUT_SHA256, "Input identity differs from the frozen complete contact/structure/atom-slot contract")
        report["frozen_input_sha256"] = input_hashes
        source = defaultdict(dict)
        with (root / "inputs/contacts.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                index = int(row["contact_index"])
                require(index not in source[row["pdb"]], "Duplicate frozen contact index")
                source[row["pdb"]][index] = row
        require(source, "Frozen contact cohort is empty")
        require(len(source) == 197 and sum(map(len, source.values())) == 12906,
                "The frozen complete 197-structure/12906-contact cohort is incomplete")
        expected_pdbs = set(source)
        for folder, suffix in (("outputs/closure", ".json"), ("outputs/official_pair_references", ".json"),
                               ("outputs/events", ".jsonl.gz"), ("outputs/atoms", ".jsonl.gz"),
                               ("outputs/contacts", ".jsonl.gz")):
            actual = {p.name[:-len(suffix)] for p in (root / folder).glob("*" + suffix)}
            require(actual == expected_pdbs, "Complete structure coverage differs: " + folder)
        prepared = read_json(root / "cache/prepare_receipt.json")
        require(prepared.get("complete") is True, "Final input preparation gate is incomplete")
        require(int(prepared["n_contacts_ready"]) == sum(map(len, source.values())) and int(prepared["n_contacts_blocked"]) == 0, "Complete prepared contact coverage differs")
        slot_names = read_json(root / "inputs/atom_slot_names.json")["atom14_slot_names"]
        for pdb in sorted(source):
            report["current_structure"] = pdb
            report["structures"].append(audit_one(root, pdb, source[pdb], slot_names, expected_weights))
            print(json.dumps({"pdb": pdb, "audit": "passed", "completed": len(report["structures"]), "total": len(source)}), flush=True)
        report.pop("current_structure", None)
        report.update(passed=True, structure_count=len(source), contact_count=sum(map(len, source.values())),
                      scope_row_count=2 * sum(map(len, source.values())),
                      maximum_official_blockpair_absolute_error=max(r["maximum_official_blockpair_absolute_error"] for r in report["structures"]),
                      maximum_projection_absolute_error=max(r["maximum_projection_absolute_error"] for r in report["structures"]))
    except Exception:
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - before
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)


if __name__ == "__main__":
    main()
