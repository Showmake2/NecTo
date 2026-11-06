"""CSV prediction with explicit PDB author-residue mapping and retained errors."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

TOKEN = re.compile(r"^([^:]):([ACDEFGHIKLMNPQRSTVWY])(-?\d+)([A-Za-z]?)([ACDEFGHIKLMNPQRSTVWY])$")
FIELDS = ["id", "mutations", "score", "status", "error", "scoring_mode"]

def parse_changes(text, residues):
    """A:K27R;A:D52N; '_' denotes a blank PDB chain. Author numbering is used."""
    ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
    lookup = {(r["chain"], r["number"], r["icode"]): (i, r) for i, r in enumerate(residues)}
    changes = {}; seen = set()
    tokens = [token.strip() for token in str(text or "").split(";") if token.strip()]
    if len(tokens) > 3:
        raise ValueError("At most three substitutions per variant are supported.")
    for token in tokens:
        match = TOKEN.fullmatch(token)
        if not match:
            raise ValueError(f"Invalid mutation {token!r}; use A:K27R or A:K27AR for insertion code A.")
        chain, wt, number, insertion, mt = match.groups()
        key = (" " if chain == "_" else chain, int(number), insertion)
        if key not in lookup:
            raise ValueError(f"PDB author residue absent from selected chains: {token}")
        index, residue = lookup[key]
        if index in seen:
            raise ValueError(f"Repeated mutation position: {token}")
        seen.add(index)
        if wt != residue["aa"]:
            raise ValueError(f"Wild type mismatch at {token}: structure contains {residue['aa']}.")
        if not residue["mutable"]:
            raise ValueError(f"Residue lacks a standard identity or complete N/CA/C/O backbone: {token}")
        if wt != mt:
            changes[index] = ALPHABET.index(mt)
    return changes

def chain_list(value):
    return [" " if c == "_" else c for c in value.split(",") if c]

def predict(args):
    from .structures import parse_pdb
    from .inference import Engine, build_item
    structure = parse_pdb(args.pdb.read_text(encoding="utf-8"))
    left, right = chain_list(args.left), chain_list(args.right)
    if not left or len(set(left + right)) != len(left + right) or any(c not in structure["chains"] for c in left + right):
        raise ValueError("Choose existing non-overlapping PDB chains using --left and --right; use _ for blank chain.")
    if args.task == "ddg" and (len(left) != 1 or right):
        raise ValueError("ddg requires exactly one --left chain and no --right chain.")
    if args.task == "ppi" and not right:
        raise ValueError("ppi requires --left and --right partner chains.")
    item, residues = build_item(structure, dict(task=args.task, left=left, right=right))
    mode = "ddg_conditional_fp32" if args.task == "ddg" else "ppi_regraph_partners_fp64"
    with args.input.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "mutations" not in reader.fieldnames:
            raise ValueError("Input CSV must contain a mutations column; id is optional.")
        inputs = list(reader)
    if not inputs:
        raise ValueError("Input CSV has no variants.")
    engine = Engine(args.device, args.checkpoint)
    rows, indices, changes = [], [], []
    for index, row in enumerate(inputs):
        output = dict(id=row.get("id") or str(index + 1), mutations=row["mutations"], score="NA", status="NA", error="", scoring_mode=mode)
        rows.append(output)
        try:
            if row["mutations"] is None:
                raise ValueError("Malformed CSV row: mutations cell is missing; use an explicit empty cell for wild type.")
            change = parse_changes(row["mutations"], residues)
            if not change:
                output.update(score=0.0, status="noop")
            else:
                indices.append(index); changes.append(change)
        except (ValueError, TypeError, KeyError) as exc:
            output["error"] = str(exc)
    if changes:
        try:
            values = engine.score(item, changes, args.task)
            for index, value in zip(indices, values):
                rows[index].update(score=value, status="scored")
        except Exception:
            # A failing site set must not erase valid variants from the output.
            for index, change in zip(indices, changes):
                try:
                    rows[index].update(score=engine.score(item, [change], args.task)[0], status="scored")
                except Exception as exc:
                    rows[index]["error"] = f"{type(exc).__name__}: {exc}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
    mapping = args.mapping or args.output.with_suffix(".mapping.csv")
    mapping.parent.mkdir(parents=True, exist_ok=True)
    with mapping.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model_index", "chain", "author_number", "insertion_code", "wild_type", "mutable"])
        writer.writeheader()
        for index, residue in enumerate(residues):
            writer.writerow(dict(model_index=index, chain=residue["chain"].strip() or "_", author_number=residue["number"], insertion_code=residue["icode"], wild_type=residue["aa"], mutable=residue["mutable"]))
    metadata = dict(model=engine.identity, task=args.task, scoring_mode=mode,
                    structure_sha256=structure["sha256"], left=left, right=right,
                    warnings=structure["warnings"], score_definition="E(WT)-E(mutant)" if args.task == "ddg" else "complex delta minus separately regraphed partner deltas",
                    units="statistical score; arbitrary units", mapping=str(mapping),
                    counts={s: sum(r["status"] == s for r in rows) for s in ("scored", "noop", "NA")})
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output), **metadata["counts"])))
    return 2 if metadata["counts"]["NA"] else 0

def main(argv=None):
    parser = argparse.ArgumentParser(description="NecTo frozen merged A1 seed42 step150000")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("predict", help="Score the variants supplied in a CSV.")
    command.add_argument("--pdb", type=Path, required=True)
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--task", choices=["ddg", "ppi"], default="ddg")
    command.add_argument("--left", required=True, help="Comma-separated author chain IDs; _ means blank.")
    command.add_argument("--right", default="", help="PPI partner chain IDs.")
    command.add_argument("--mapping", type=Path)
    command.add_argument("--device", default="auto")
    command.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    try:
        code = predict(args)
    except Exception as exc:
        print(f"NecTo error: {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)
