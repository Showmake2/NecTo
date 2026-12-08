"""Prepare complete frozen NecTo benchmark inputs for TMol; no scoring.

Every original source prediction ID is retained. Unsupported coordinates or
mutations are written as explicit errors. PDB segment chains prevent peptide
connections across missing residues. The JSON mappings preserve original
author keys and frozen coordinate indices independently of emitted numbering.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

AA3 = dict(zip(
    "ACDEFGHIKLMNPQRSTVWY",
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
))
AA1 = {three: one for one, three in AA3.items()}
AA1["MSE"] = "M"
# Owning RoseTTAFold atom14 ordering, including the RF-specific TRP ordering.
ATOM_NAMES = {
    "A": "N CA C O CB", "R": "N CA C O CB CG CD NE CZ NH1 NH2",
    "N": "N CA C O CB CG OD1 ND2", "D": "N CA C O CB CG OD1 OD2",
    "C": "N CA C O CB SG", "Q": "N CA C O CB CG CD OE1 NE2",
    "E": "N CA C O CB CG CD OE1 OE2", "G": "N CA C O",
    "H": "N CA C O CB CG ND1 CD2 CE1 NE2", "I": "N CA C O CB CG1 CG2 CD1",
    "L": "N CA C O CB CG CD1 CD2", "K": "N CA C O CB CG CD CE NZ",
    "M": "N CA C O CB CG SD CE", "F": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ",
    "P": "N CA C O CB CG CD", "S": "N CA C O CB OG",
    "T": "N CA C O CB OG1 CG2", "W": "N CA C O CB CG CD1 CD2 CE2 CE3 NE1 CZ2 CZ3 CH2",
    "Y": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH", "V": "N CA C O CB CG1 CG2",
    "X": "N CA C O",
}
BACKBONE = ("N", "CA", "C", "O")
CHAIN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def path_in(base, relative, expected_hash):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("source path escapes the frozen input directory")
    if not path.is_file() or digest(path) != expected_hash:
        raise ValueError(f"source file missing or checksum differs: {relative}")
    return path


def parse_pdb(path, selected_chains, policy):
    """Use the same alternate-location choice as each frozen input reader."""
    records = OrderedDict()
    ignored = Counter()
    ter_before = set()
    next_is_break = False
    for line in path.read_text(errors="strict").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("TER"):
            next_is_break = True
            continue
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            raise ValueError("truncated coordinate record")
        residue_name = line[17:20].strip().upper()
        chain = line[21]
        if chain not in selected_chains:
            ignored["other_chain_atoms"] += 1
            continue
        if residue_name not in AA1:
            ignored["nonstandard_" + residue_name] += 1
            continue
        # Binding's immutable residue_keys sometimes include an ordinary amino
        # acid stored as HETATM (e.g. terminal CYS in 4BFI). Its author key and
        # sequence identity, rather than the record label, define protein scope.
        if line.startswith("HETATM") and residue_name != "MSE" and policy != "binding":
            ignored["nonprotein_" + residue_name] += 1
            continue
        alt = line[16]
        allowed_alts = (" ", "A", "1") if policy == "folding" else (" ", "A")
        if alt not in allowed_alts:
            ignored["alternate_location"] += 1
            continue
        number = int(line[22:26])
        insertion = line[26].strip()
        key = (chain, number, insertion)
        aa = AA1[residue_name]
        name = line[12:16].strip()
        if residue_name == "MSE" and name == "SE":
            name = "SD"
        if name not in ATOM_NAMES[aa].split() and name != "OXT":
            ignored["nonstandard_or_hydrogen_atom"] += 1
            continue
        xyz = [float(line[a:a + 8]) for a in (30, 38, 46)]
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"nonfinite atom coordinates: {key} {name}")
        occupancy = float(line[54:60].strip() or 0.0)
        residue = records.setdefault(key, {"aa": aa, "atoms": {}, "mse": residue_name == "MSE"})
        if residue["aa"] != aa:
            raise ValueError(f"conflicting residue identity at {key}")
        previous = residue["atoms"].get(name)
        prefer = previous is None
        if policy == "folding":
            prefer = prefer or occupancy > previous["occupancy"]
        else:
            prefer = prefer or alt == " "
        if prefer:
            residue["atoms"][name] = {"xyz": xyz, "occupancy": occupancy}
        if next_is_break:
            ter_before.add(key)
            next_is_break = False
    # Match the benchmark's chain-ordering and residue identity map.
    ordered = []
    for chain in selected_chains:
        for key, residue in records.items():
            if key[0] == chain and any(name in residue["atoms"] for name in BACKBONE):
                ordered.append({**residue, "source_key": list(key), "explicit_break_before": key in ter_before})
    return ordered, dict(ignored)


def payload_records(path, reference, chain):
    # All payloads are locally archived, checksum-pinned project tensors.
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload.get("seq"), str):
        raise ValueError("RF14 payload has no explicit sequence")
    if reference is not None and payload["seq"] != reference:
        raise ValueError("RF14 payload/reference sequence differs")
    # RF14 manifests intentionally keep the authoritative sequence in the
    # checksum-pinned tensor payload, not in the input specification.
    reference = payload["seq"]
    coordinates = torch.as_tensor(payload["xyz"], device="cpu")
    observed = torch.as_tensor(payload["mask"], device="cpu").bool()
    if tuple(coordinates.shape) != (len(reference), 14, 3) or tuple(observed.shape) != (len(reference), 14):
        raise ValueError("RF14 coordinate or mask shape differs")
    residue_indices = payload.get("residue_idx")
    chain_indices = payload.get("chain_idx")
    indices = None if residue_indices is None else torch.as_tensor(residue_indices).tolist()
    chains = None if chain_indices is None else torch.as_tensor(chain_indices).tolist()
    records = []
    for i, aa in enumerate(reference):
        atoms = {}
        for k, name in enumerate(ATOM_NAMES.get(aa, ATOM_NAMES["X"]).split()):
            if observed[i, k]:
                xyz = coordinates[i, k].tolist()
                if not all(math.isfinite(v) for v in xyz):
                    raise ValueError(f"nonfinite observed payload atom at index {i}, {name}")
                atoms[name] = {"xyz": xyz, "occupancy": 1.0}
        records.append({
            "aa": aa, "atoms": atoms, "source_key": [chain, i + 1, ""],
            "explicit_break_before": bool(i and (
                (indices is not None and indices[i] != indices[i-1] + 1)
                or (chains is not None and chains[i] != chains[i-1])
            )),
            "payload_residue_idx": None if indices is None else indices[i],
            "payload_chain_idx": None if chains is None else chains[i],
        })
    return records, {
        "payload_field_keys": sorted(payload.keys()),
        "author_residue_numbers_available": False,
        "coordinate_index_is_full_payload_sequence_index": True,
    }


def author_adjacent(left, right):
    a = left["source_key"]
    b = right["source_key"]
    if a[0] != b[0]:
        return False
    if b[1] == a[1] + 1 and not b[2]:
        return True
    if b[1] == a[1] and b[2]:
        return not a[2] or ord(b[2]) == ord(a[2]) + 1
    return False


def atom_line(serial, name, residue, chain, number, atom):
    element = name[0]
    atom_field = name.rjust(3) + " " if len(name) < 4 else name[:4]
    x, y, z = atom["xyz"]
    return (f"ATOM  {serial:5d} {atom_field} {AA3[residue]:>3} {chain}{number:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{atom['occupancy']:6.2f}{0.0:6.2f}          {element:>2}")


def prepare_geometry(records, expected_sequence, partners):
    if "".join(r["aa"] for r in records) != expected_sequence:
        raise ValueError("PDB/payload sequence differs from frozen structure identity")
    included = []
    source_to_prepared = []
    segments = []
    omitted_empty = []
    for source_index, residue in enumerate(records):
        # Match TMol's documented N/CA/C input requirement explicitly, before
        # sequence indexing. O and side-chain leaf atoms can be reconstructed
        # by the official canonical importer. Never invent backbone positions.
        # The same coordinate-only rule applies to every WT and mutant; any
        # variant targeting an omitted residue is retained as an explicit error.
        if not residue["atoms"] or any(a not in residue["atoms"] for a in ("N", "CA", "C")):
            source_to_prepared.append(None)
            omitted_empty.append(source_index)
            continue
        if residue["aa"] not in AA3:
            raise ValueError(f"unhandled residue chemistry at source index {source_index}")
        missing_backbone = [name for name in BACKBONE if name not in residue["atoms"]]

        gap = not included or source_index != included[-1]["source_index"] + 1
        if included and not gap:
            previous = included[-1]
            distance = None
            if "C" in previous["atoms"] and "N" in residue["atoms"]:
                distance = math.dist(previous["atoms"]["C"]["xyz"], residue["atoms"]["N"]["xyz"])
            gap = (not author_adjacent(previous, residue)
                   or residue.get("explicit_break_before", False)
                   or (distance is not None and (distance > 2.0 or distance < 0.8)))
        if gap:
            if len(segments) >= len(CHAIN_ALPHABET):
                raise ValueError("more than 62 independent polymer segments cannot be represented in one PDB")
            segments.append({
                "segment_id": len(segments),
                "prepared_chain": CHAIN_ALPHABET[len(segments)],
                "original_chain": residue["source_key"][0],
                "indices": [],
            })
        segment = segments[-1]
        prepared_index = len(included)
        prepared_key = [segment["prepared_chain"], len(segment["indices"]) + 1, ""]
        item = {
            **residue, "source_index": source_index, "prepared_index": prepared_index,
            "prepared_key": prepared_key, "segment_id": segment["segment_id"],
        }
        included.append(item)
        segment["indices"].append(prepared_index)
        source_to_prepared.append(prepared_index)
    if not included:
        raise ValueError("no fully observed standard amino acid backbone")
    partner_indices = {
        label: [r["prepared_index"] for r in included if r["source_key"][0] in chains]
        for label, chains in partners.items()
    }
    if partners.get("right"):
        if not partner_indices["left"] or not partner_indices["right"]:
            raise ValueError("empty protein binding partner after coordinate validation")
        if sorted(partner_indices["left"] + partner_indices["right"]) != list(range(len(included))):
            raise ValueError("binding partner partition does not cover the prepared complex")
    return included, segments, source_to_prepared, partner_indices, omitted_empty


def write_pdb(path, residues):
    lines = ["REMARK 999 NecTo TMol input; original residue mapping is in the context JSON."]
    serial = 1
    previous_segment = None
    for residue in residues:
        if previous_segment is not None and residue["segment_id"] != previous_segment:
            lines.append("TER")
        previous_segment = residue["segment_id"]
        chain, number, _ = residue["prepared_key"]
        names = ATOM_NAMES[residue["aa"]].split()
        if "OXT" in residue["atoms"]:
            names.append("OXT")
        for name in names:
            if name in residue["atoms"]:
                lines.append(atom_line(serial, name, residue["aa"], chain, number, residue["atoms"][name]))
                serial += 1
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    # Independent fixed-column parse checks emitted names and coordinate order.
    written, _ = parse_pdb(path, list(dict.fromkeys(r["prepared_key"][0] for r in residues)), "binding")
    assert "".join(r["aa"] for r in written) == "".join(r["aa"] for r in residues)
    assert [r["source_key"] for r in written] == [r["prepared_key"] for r in residues]


def changes_for_row(task, row, job, reference):
    if task == "binding":
        changes = [(int(i), aa) for i, aa in row["changes"]]
        events = row["events"]
        by_key = {tuple(key): i for i, key in enumerate(job["residue_keys"])}
        event_changes = []
        for event in events:
            key = (event["chain"], int(event["num"]), event.get("icode", ""))
            index = by_key[key]
            if reference[index] != event["wt"]:
                raise ValueError("binding event WT identity differs from frozen reference")
            event_changes.append((index, event["mut"]))
        if sorted(changes) != sorted(event_changes):
            raise ValueError("binding author events and coordinate changes disagree")
        return changes
    if "changes" in row:
        return [(int(i), aa) for i, aa in row["changes"]]
    result = []
    for token in row["mutant"].split(":"):
        match = re.fullmatch(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])", token)
        if match is None:
            raise ValueError(f"invalid frozen folding mutation {token}")
        wt, position, mutant = match.groups()
        index = int(position) - 1
        if not 0 <= index < len(reference) or reference[index] != wt:
            raise ValueError(f"folding WT identity mismatch: {token}")
        result.append((index, mutant))
    return result


def prepare_context(job, task, base, output):
    context_id = job["reference_context_id"] if task == "binding" else job["job_id"]
    context_key = hashlib.sha256(context_id.encode()).hexdigest()[:24]
    if task == "binding":
        path = path_in(base, job["native_pdb"], job["native_pdb_sha256"])
        expected = job["sequence"]
        partners = job["partner_groups"]
        selected_chains = partners["left"] + partners["right"]
        records, ignored = parse_pdb(path, selected_chains, "binding")
        expected_keys = [tuple(key) for key in job["residue_keys"]]
        actual_keys = [tuple(r["source_key"]) for r in records]
        # Native benchmark PDBs are already chain-normalized. Permit an explicit
        # original-to-canonical map only when the archived keys require it.
        if any(key not in set(actual_keys) for key in expected_keys):
            mapping = job["canonical_chain_map"]
            inverse = {v: k for k, v in mapping.items()}
            original_chains = [inverse.get(c, c) for c in selected_chains]
            remapped, ignored = parse_pdb(path, original_chains, "binding")
            for residue in remapped:
                residue["source_key"][0] = mapping.get(residue["source_key"][0], residue["source_key"][0])
            records = remapped
        lookup = {tuple(r["source_key"]): r for r in records}
        if len(lookup) != len(records) or any(key not in lookup for key in expected_keys):
            raise ValueError("native PDB residues cannot map exactly to the frozen residue_keys")
        records = [lookup[key] for key in expected_keys]
    else:
        spec = job["input"]
        path = path_in(base, spec["path"], spec["sha256"])
        expected = spec.get("reference")
        chain = spec.get("chain", "A")
        partners = {"left": [chain], "right": []}
        if spec["kind"] == "pdb":
            if not isinstance(expected, str):
                raise ValueError("PDB manifest has no explicit reference sequence")
            records, ignored = parse_pdb(path, [chain], "folding")
        elif spec["kind"] == "payload":
            records, ignored = payload_records(path, expected, chain)
            expected = "".join(r["aa"] for r in records)
        else:
            raise ValueError(f"unknown folding source kind: {spec['kind']}")
    residues, segments, mapping, partition, omitted = prepare_geometry(records, expected, partners)
    context_dir = output / "contexts"
    pdb_path = context_dir / (context_key + ".pdb")
    write_pdb(pdb_path, residues)
    partner_paths = {}
    local_maps = {}
    for label, indices in partition.items():
        if not indices:
            continue
        chosen = [residues[i] for i in indices]
        partner_path = context_dir / (context_key + "." + label + ".pdb")
        write_pdb(partner_path, chosen)
        partner_paths[label] = str(partner_path.resolve())
        local_maps[label] = {str(global_index): local for local, global_index in enumerate(indices)}
    context = {
        "context_id": context_id, "context_key": context_key, "task": task,
        "status": "ready", "source_path": str(path), "source_sha256": digest(path),
        "pdb_path": str(pdb_path.resolve()), "pdb_sha256": digest(pdb_path),
        "reference_sequence": expected, "sequence": "".join(r["aa"] for r in residues),
        "missing_backbone": [{"source_index": r["source_index"], "prepared_index": r["prepared_index"],
                              "names": [a for a in BACKBONE if a not in r["atoms"]]}
                             for r in residues if any(a not in r["atoms"] for a in BACKBONE)],
        "residue_keys": [r["source_key"] for r in residues],
        "prepared_residue_keys": [r["prepared_key"] for r in residues],
        "source_to_prepared_index": mapping, "partner_indices": partition,
        "chain_segments": segments,
        "left_segments": [s["segment_id"] for s in segments if s["original_chain"] in partners["left"]],
        "right_segments": [s["segment_id"] for s in segments if s["original_chain"] in partners["right"]],
        "partner_pdb_paths": partner_paths, "partner_local_maps": local_maps,
        "ignored_records": ignored,
        "omitted_fully_unobserved_sequence_indices": [i for i in omitted if not records[i]["atoms"]],
        "omitted_incomplete_backbone_residues": [
            {"source_index": i, "source_key": records[i]["source_key"], "aa": records[i]["aa"],
             "missing_atoms": [a for a in ("N", "CA", "C") if a not in records[i]["atoms"]],
             "retained_observed_atoms": sorted(records[i]["atoms"]),
             "reason": "TMol official importer requires observed N/CA/C; coordinate-only omission"}
            for i in omitted if records[i]["atoms"]
        ],
        "MSE_to_MET_indices": [r["source_index"] for r in residues if r.get("mse")],
        "geometry_policy": "first model; frozen protein author keys; explicit chain/TER/author and C-N gap segmentation; omit residues missing observed N/CA/C with exact source mapping; official importer builds O/side-chain leaf atoms",
        "peptide_CN_distance_interval_A": [0.8, 2.0],
        "source_metadata": {k: v for k, v in job.items() if k not in ("rows", "residue_keys", "sequence")},
    }
    ctx_path = context_dir / (context_key + ".json")
    context["context_path"] = str(ctx_path.resolve())
    write_json(ctx_path, context)
    return context


def unit_record(task, job, row, context):
    unit_id = row["prediction_id"] if task == "binding" else row["id"]
    unit = {"id": unit_id, "context_id": context["context_id"], "task": task}
    if context["status"] != "ready":
        return {**unit, "status": "error", "error": context["error"]}
    try:
        changes = changes_for_row(task, row, job, context["reference_sequence"])
        if len(changes) != len({i for i, aa in changes}):
            raise ValueError("duplicate target sequence index")
        prepared = []
        wildtype = []
        for index, mutant in changes:
            if not 0 <= index < len(context["reference_sequence"]) or mutant not in AA3:
                raise ValueError("invalid mutation index or target amino acid")
            prepared_index = context["source_to_prepared_index"][index]
            if prepared_index is None:
                raise ValueError(f"mutation target has no observed backbone: {index}")
            incomplete = [r for r in context["missing_backbone"] if r["source_index"] == index
                          and any(a in r["names"] for a in ("N", "CA", "C"))]
            if incomplete:
                raise ValueError(f"mutation target backbone is incomplete: {index}: {incomplete[0]['names']}")
            prepared.append([prepared_index, mutant])
            wildtype.append([prepared_index, context["reference_sequence"][index]])
        prepared.sort(key=lambda x: x[0])
        key = json.dumps([context["pdb_sha256"], prepared, task], separators=(",", ":"))
        unit.update(
            status="ready", context_path=context["context_path"], pdb_path=context["pdb_path"],
            sequence=context["sequence"], mutations=prepared, source_mutations=changes,
            wildtype=wildtype, partner_indices=context["partner_indices"],
            left_segments=context["left_segments"], right_segments=context["right_segments"],
            partner_pdb_paths=context["partner_pdb_paths"],
            partner_local_maps=context["partner_local_maps"],
            dedup_key=hashlib.sha256(key.encode()).hexdigest(),
        )
    except Exception as error:
        unit.update(status="error", error=str(error))
    return unit



def folding_required_members(root, output):
    """Rebuild the immutable existing Figure 2 common cohort before new scores."""
    base = root / "data/paper/result_02"
    comparison = base / "folding/current_comparison.csv"
    backgrounds_path = base / "folding/raw_backgrounds.csv.gz"
    scores_path = base / "folding/raw_units_scores.csv.gz"
    membership_path = base / "inference/stability/source_row_membership.csv.gz"
    with comparison.open(encoding="utf-8-sig") as stream:
        methods = [row["method"] for row in csv.DictReader(stream)]
    with gzip.open(backgrounds_path, "rt") as stream:
        backgrounds = {row["group"]: row for row in csv.DictReader(stream)}
    statistics = {}
    with gzip.open(scores_path, "rt") as stream:
        for row in csv.DictReader(stream):
            try:
                values = [float(row[name]) for name in ["y", *methods]]
            except (ValueError, TypeError):
                continue
            if not all(math.isfinite(value) for value in values):
                continue
            info = statistics.setdefault(row["group"], {
                "low": values[:], "high": values[:], "units": [],
            })
            info["low"] = [min(a, b) for a, b in zip(info["low"], values)]
            info["high"] = [max(a, b) for a, b in zip(info["high"], values)]
            info["units"].append(row["unit_id"])
    units = set()
    eligible = []
    for group, info in statistics.items():
        if (len(info["units"]) >= 3
                and all(a < b for a, b in zip(info["low"], info["high"]))
                and backgrounds[group]["endpoint"] in ("ddG", "absolute_dG")):
            eligible.append(group)
            units.update(info["units"])
    if len(units) != 366334 or len(eligible) != 664:
        raise ValueError(f"frozen folding common cohort changed: {len(units)} units/{len(eligible)} backgrounds")
    required_ids = set()
    mapping_rows = []
    with gzip.open(membership_path, "rt") as stream:
        for row in csv.DictReader(stream):
            if row["unit_id"] in units:
                required_ids.add(row["id"])
                mapping_rows.append({"id": row["id"], "unit_id": row["unit_id"]})
    (output / "required_source_ids.txt").write_text(
        "\n".join(sorted(required_ids)) + "\n", encoding="utf-8"
    )
    (output / "common_unit_ids.txt").write_text(
        "\n".join(sorted(units)) + "\n", encoding="utf-8"
    )
    with gzip.open(output / "required_source_to_unit.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in mapping_rows:
            stream.write(json.dumps(row) + "\n")
    source = {
        "selection": "frozen Figure 2 14-method common cohort, independent of TMol scores",
        "common_units": len(units), "common_backgrounds": len(eligible),
        "required_source_ids": len(required_ids), "source_to_unit_rows": len(mapping_rows),
        "sources": {str(p): digest(p) for p in (comparison, backgrounds_path, scores_path, membership_path)},
    }
    write_json(output / "folding_selection.json", source)
    return required_ids, source

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("binding", "stability"), required=True)
    parser.add_argument("--folding-scope", choices=("common", "all"), default="common")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.out.resolve()
    if output.is_relative_to(root / "data"):
        raise ValueError("output cannot overwrite the frozen data tree")
    output.mkdir(parents=True, exist_ok=False)
    (output / "contexts").mkdir()
    base = root / "data/paper/result_02/inference" / args.task
    manifest_path = base / "scoring_manifest.json.gz"
    with gzip.open(manifest_path, "rt", encoding="utf-8") as stream:
        manifest = json.load(stream)
    required = None
    selection = None
    if args.task == "stability" and args.folding_scope == "common":
        required, selection = folding_required_members(root, output)
    summary = Counter()
    errors = []
    unique_ids = set()
    dedup = set()
    context_records = []
    units_path = output / "units.jsonl"
    with units_path.open("w", encoding="utf-8") as unit_stream:
        for job in manifest["jobs"]:
            selected_rows = [row for row in job["rows"] if required is None or row["id"] in required]
            if not selected_rows:
                continue
            context_id = job["reference_context_id"] if args.task == "binding" else job["job_id"]
            try:
                context = prepare_context(job, args.task, base, output)
            except Exception as error:
                context = {"context_id": context_id, "task": args.task,
                           "status": "error", "error": str(error)}
            context_records.append(context)
            summary["contexts_total"] += 1
            summary["contexts_" + context["status"]] += 1
            for row in selected_rows:
                unit = unit_record(args.task, job, row, context)
                if unit["id"] in unique_ids:
                    raise ValueError("duplicate source prediction ID in manifest")
                unique_ids.add(unit["id"])
                summary["units_total"] += 1
                summary["units_" + unit["status"]] += 1
                if unit["status"] == "ready":
                    dedup.add(unit["dedup_key"])
                else:
                    errors.append({"id": unit["id"], "context_id": context_id, "error": unit["error"]})
                unit_stream.write(json.dumps(unit, ensure_ascii=False, allow_nan=False) + "\n")
            print(json.dumps({"task": args.task, **summary}), flush=True)
    expected = 4697 if args.task == "binding" else (len(required) if required is not None else 372882)
    assert len(unique_ids) == expected and summary["units_total"] == expected
    if required is not None:
        assert unique_ids == required
    summary["unique_prepared_states"] = len(dedup)
    receipt = {
        "task": args.task, "scope": "complete frozen source manifest",
        "root": str(root), "manifest_sha256": digest(manifest_path),
        "script_sha256": digest(Path(__file__)), "units_sha256": digest(units_path),
        "model_inference_performed": False, "labels_read": False,
        "all_required_source_ids_retained": True,
        "source_manifest_prediction_ids": 4697 if args.task == "binding" else 372882,
        "source_manifest_contexts": len(manifest["jobs"]),
        "selection": selection, **summary,
        "all_units_ready": summary["units_error"] == 0,
    }
    write_json(output / "contexts.json", context_records)
    write_json(output / "errors.json", errors)
    write_json(output / "preparation_receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if receipt["all_units_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

