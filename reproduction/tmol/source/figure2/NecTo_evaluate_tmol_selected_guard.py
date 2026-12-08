#!/usr/bin/env python3
"""Evaluate fresh TMol output only after full frozen Figure 2 coverage.

No inference is performed. Worker scores must be negative raw TMol delta-delta
energies: larger values are more favourable. No conversion to kcal/mol, fitted
scale, fitted offset, or label-dependent change of sign is performed.

Example:
  python NecTo_evaluate_tmol.py --root /path/NecTo-main \
      --results /path/task/results --output /path/task/metrics --task binding

Results may name the worker's exact task directory, or its parent containing
binding/ and stability/. Every required source ID and every originally eligible
background must pass; incomplete or constant predictions never yield a subset
metric. NDCG is outside this Figure 2 SPCC/PCC evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


MODEL_NAME = "TMol-local-FastRelax"
EXPECTED_COUNTS = {
    "binding": {"required_ids": 4697, "observations": 5089, "backgrounds": 255},
    "folding": {"required_ids": 370451, "observations": 366334, "backgrounds": 664},
}
METRIC_FILES = ("comparison.csv", "per_background.csv", "metrics.json", "scored_units.csv.gz")


class EvaluationError(ValueError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def check(condition, message, **details):
    if not condition:
        raise EvaluationError(message, **details)


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def object_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def ids_hash(values):
    return hashlib.sha256(("\n".join(sorted(map(str, values))) + "\n").encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def load_folding(root):
    """Same source selection and unit averaging as the released result_02 code."""
    base = root / "data/paper/result_02"
    data = base / "folding"
    sources = [data / p for p in (
        "raw_units_scores.csv.gz", "raw_backgrounds.csv.gz", "current_comparison.csv",
        "current_scatter_coordinates.npz", "interaction_unit_predictions.csv.gz")]
    sources.append(base / "inference/stability/source_row_membership.csv.gz")
    raw = read(sources[0], dtype={"unit_id": str, "group": str})
    backgrounds = read(sources[1], dtype={"group": str}).set_index("group")
    expected = read(sources[2])
    methods = expected.method.tolist()
    check(raw.unit_id.is_unique, "Frozen folding unit IDs are not unique")
    finite = raw[np.isfinite(raw[["y", *methods]]).all(axis=1)]
    grouped = finite.groupby("group", sort=True)
    valid = grouped.size().gt(2) & grouped[["y", *methods]].nunique().gt(1).all(axis=1)
    chosen = pd.concat([g for k, g in grouped if valid.loc[k]], ignore_index=True)
    chosen = chosen[chosen.group.map(backgrounds.endpoint).isin(["ddG", "absolute_dG"])].copy()
    check(len(chosen) == 366334 and chosen.group.nunique() == 664, "Frozen folding cohort changed")
    with np.load(sources[3], allow_pickle=False) as archive:
        points = archive["stability"]
    group_y = chosen.groupby("group").y
    yz = (chosen.y - group_y.transform("mean")) / group_y.transform("std", ddof=0)
    check(points.shape == (366334, 2) and np.allclose(yz, points[:, 0], rtol=0, atol=1e-10),
          "Frozen folding coordinate/unit alignment failed")
    parts = []
    for chunk in pd.read_csv(sources[4], chunksize=200000, float_precision="round_trip"):
        parts.append(chunk.loc[chunk.method.eq("Full_interaction"), ["unit_id", "score"]])
    current = pd.concat(parts, ignore_index=True)
    check(current.unit_id.is_unique, "Frozen interaction-unit reference scores are duplicated")
    chosen["NecTo"] = chosen.unit_id.map(current.set_index("unit_id").score)
    check(np.isfinite(chosen.NecTo).all(), "Missing frozen folding interaction score")
    membership = read(sources[5], dtype={"id": str, "unit_id": str})
    # Restrict to the already frozen free-energy cohort before its identity guard.
    # Excluded dTm endpoints in the full source table can reuse a source ID.
    membership = membership[membership.unit_id.isin(chosen.unit_id)][["id", "unit_id"]].copy()
    check(membership.id.notna().all() and membership.id.is_unique, "Source-row IDs are not unique in the frozen common cohort")
    check(len(membership) == 370451, "Frozen source membership row count changed")
    prepared = Path('/cluster/data/hushantong/ProteinPotts/tmol_fig2_20261205/inputs/stability')
    selection = json.loads((prepared / 'folding_selection.json').read_text())
    check(file_hash(sources[5]) == selection['sources'][str(sources[5])], "Original source membership file changed")
    frozen_mapping = pd.read_json(prepared / 'required_source_to_unit.jsonl.gz', lines=True,
                                  dtype={'id': str, 'unit_id': str})
    check(list(zip(membership.id, membership.unit_id)) == list(zip(frozen_mapping.id, frozen_mapping.unit_id)),
          "Selected membership differs from the pre-inference frozen row-to-unit mapping")
    check(set(membership.unit_id) == set(chosen.unit_id), "A common folding unit has no source rows")
    check(membership.id.nunique() == 370451, "Frozen folding source-ID count changed")
    return chosen, membership, methods, "group", "y", sources, expected


def load_binding(root):
    base = root / "data/paper/result_02/binding"
    sources = [base / p for p in ("labels.csv", "component.csv", "baseline_scores.csv.gz", "comparison.csv")]
    labels = read(sources[0], dtype={"prediction_id": str})
    labels = labels[labels.censoring.eq("none")].copy()
    check(len(labels) == 5291 and labels.observation_id.is_unique, "Frozen binding labels changed")
    component = read(sources[1], dtype={"id": str}).rename(columns={
        "id": "prediction_id", "context": "reference_context_id", "I_atom": "NecTo"})
    check(component.prediction_id.is_unique and len(component) == 4697, "Frozen binding IDs changed")
    check(set(labels.prediction_id) == set(component.prediction_id), "Binding label/source-ID mismatch")
    keys = ["prediction_id", "reference_context_id", "mutation_order"]
    frame = labels.merge(component[keys + ["NecTo"]], on=keys, how="left", validate="many_to_one")
    baselines = read(sources[2], dtype={"prediction_id": str}).pivot(
        index="prediction_id", columns="method", values="score")
    baseline = baselines.reindex(frame.prediction_id)
    names = [m for m in baseline.columns[np.isfinite(baseline).all(axis=0)] if m != "NecTo"]
    check(len(names) == 13, "Frozen set of binding baseline methods changed")
    for method in names:
        frame[method] = baseline[method].to_numpy()
    methods = ["NecTo", *names]
    columns = ["experimental_binding_score", *methods]
    valid = []
    for name, group in frame.groupby("background", sort=True):
        if (len(group) > 2 and np.isfinite(group[columns]).all().all()
                and group[columns].nunique().gt(1).all()):
            valid.append(name)
    chosen = frame[frame.background.isin(valid)].copy()
    check(len(chosen) == 5089 and len(valid) == 255, "Frozen binding SPCC cohort changed")
    membership = component[["prediction_id"]].rename(columns={"prediction_id": "id"})
    return chosen, membership, methods, "background", "experimental_binding_score", sources, read(sources[3])


def prediction_directories(results, task):
    if (results / "protocol.json").is_file() and (results / "predictions").is_dir():
        return [results]
    aliases = ("binding",) if task == "binding" else ("stability", "folding")
    directories = [results / name for name in aliases if (results / name / "protocol.json").is_file()]
    check(bool(directories), "No worker task protocol/predictions directory found", results=str(results))
    return directories


def validate_record(row, task, expected_protocol_hash):
    check(row.get("status") == "complete", "Prediction did not complete")
    check(row.get("task") == ("binding" if task == "binding" else "stability"), "Prediction task mismatch")
    check(row.get("protocol_sha256") == expected_protocol_hash, "Prediction protocol mismatch")
    trajectories = row.get("trajectories")
    check(isinstance(trajectories, list) and len(trajectories) == 3, "Exactly three complete trajectories required")
    seeds = [record.get("seed") for record in trajectories]
    check(all(isinstance(seed, int) for seed in seeds) and len(set(seeds)) == 3, "Trajectory seeds are invalid/duplicated")
    scores, ddgs = [], []
    roles = ("C", "A", "B") if task == "binding" else ("C",)
    for record in trajectories:
        energies = record.get("endpoint_energies", {})
        check(set(energies) == {f"{role}_{state}" for role in roles for state in ("WT", "Mut")},
              "Endpoint energy membership differs from task protocol")
        check(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                  for x in energies.values()), "Nonfinite/invalid endpoint energy")
        ddg = energies["C_Mut"] - energies["C_WT"]
        if task == "binding":
            ddg -= energies["A_Mut"] - energies["A_WT"]
            ddg -= energies["B_Mut"] - energies["B_WT"]
        for name, expected in (("ddg", ddg), ("score", -ddg)):
            value = record.get(name)
            check(isinstance(value, (int, float)) and math.isfinite(value)
                  and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-8),
                  "Trajectory score/ddG endpoint formula or sign mismatch")
        backbone_change = record.get("maximum_backbone_coordinate_change")
        check(isinstance(backbone_change, (int, float)) and math.isfinite(backbone_change)
              and 0 <= backbone_change <= 1e-4, "Backbone movement exceeds the fixed-backbone protocol")
        scores.append(record["score"])
        ddgs.append(record["ddg"])
    for name, expected in (("score", math.fsum(scores) / 3), ("ddg", math.fsum(ddgs) / 3)):
        value = row.get(name)
        check(isinstance(value, (int, float)) and math.isfinite(value)
              and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-8),
              "Final score differs from the arithmetic mean of three trajectories")
    return float(row["score"])


def load_predictions(results, task, required_ids):
    """Audit every worker endpoint and retain all unsupported IDs explicitly."""
    required_ids = set(required_ids)
    scores, protocols, errors, seen = {}, [], [], set()
    counts = Counter()
    directories = prediction_directories(results, task)
    for directory in directories:
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8-sig"))
        check(protocol.get("tmol_version") == "1.0.0" and protocol.get("independent_trajectories") == 3
              and protocol.get("labels_used") is False and protocol.get("score_direction") == "higher_is_more_favourable",
              "Worker protocol is not the frozen label-free TMol 1.0 three-trajectory protocol")
        protocol_hash = object_hash(protocol)
        protocols.append({"path": str(directory / "protocol.json"), "sha256": file_hash(directory / "protocol.json"),
                          "protocol_sha256": protocol_hash, "contract": protocol})
        for path in sorted((directory / "predictions").glob("*.json")):
            counts["files"] += 1
            if counts["files"] % 10000 == 0:
                print(json.dumps({'stage': 'prediction_validation', 'files_read': counts['files'],
                                  'successful_so_far': len(scores), 'invalid_so_far': counts['invalid_files'],
                                  'utc': dt.datetime.now(dt.timezone.utc).isoformat()}), flush=True)
            try:
                row = json.loads(path.read_text(encoding="utf-8-sig"))
                identifier = row.get("id")
                check(isinstance(identifier, str) and bool(identifier), "Missing/invalid source prediction ID")
                if identifier in seen:
                    counts["duplicate_ids"] += 1
                    raise EvaluationError("Duplicate source prediction ID")
                seen.add(identifier)
                if identifier not in required_ids:
                    counts["unexpected_ids"] += 1
                    raise EvaluationError("Prediction ID is outside the fixed required cohort")
                scores[identifier] = validate_record(row, task, protocol_hash)
            except (EvaluationError, ValueError, TypeError, KeyError) as error:
                counts["invalid_files"] += 1
                if len(errors) < 30:
                    errors.append({"path": str(path), "error": str(error)})
    unique_protocols = {item["protocol_sha256"] for item in protocols}
    missing = required_ids - set(scores)
    coverage = {"expected_prediction_ids": len(required_ids), "successful_prediction_ids": len(scores),
                "missing_prediction_ids": len(missing), "missing_id_examples": sorted(missing)[:30],
                "invalid_files": counts["invalid_files"], "duplicate_prediction_ids": counts["duplicate_ids"],
                "unexpected_prediction_ids": counts["unexpected_ids"], "prediction_files": counts["files"],
                "required_id_LF_sha256": ids_hash(required_ids), "error_examples": errors, "protocols": protocols}
    coverage["full_prediction_coverage"] = not missing and not counts["invalid_files"] and len(unique_protocols) == 1
    return scores, coverage


def strict_metrics(frame, methods, group_column, label_column, spcc):
    columns = [label_column, *methods]
    check(np.isfinite(frame[columns].to_numpy(float)).all(), "Nonfinite value in full evaluation table")
    rows, failures = [], []
    for name, group in frame.groupby(group_column, sort=True):
        for method in methods:
            value = spcc(group[label_column], group[method])
            if not np.isfinite(value):
                failures.append({"background": str(name), "method": method, "n": len(group),
                                 "label_unique": int(group[label_column].nunique()),
                                 "score_unique": int(group[method].nunique())})
            else:
                rows.append({"background": name, "method": method, "n": len(group), "SPCC": value})
    check(not failures, "At least one originally eligible background has invalid ranks; no subset metrics generated",
          rank_eligibility_failures=failures)
    table = pd.DataFrame(rows)
    summary = []
    groups = frame.groupby(group_column)
    yz = (frame[label_column] - groups[label_column].transform("mean")) / groups[label_column].transform("std", ddof=0)
    for method in methods:
        values = table[table.method.eq(method)]
        sz = (frame[method] - groups[method].transform("mean")) / groups[method].transform("std", ddof=0)
        summary.append({"method": method,
                        "weighted_SPCC": float(np.average(values.SPCC, weights=values.n)),
                        "PCC_z": float(np.corrcoef(yz, sz)[0, 1]),
                        "backgrounds": len(values), "observations": int(values.n.sum())})
    return table, pd.DataFrame(summary).sort_values("weighted_SPCC", ascending=False).reset_index(drop=True)


def run(args, coverage):
    sys.path.insert(0, str(args.root))
    from reproduction.results.common import spcc
    loader = load_binding if args.task == "binding" else load_folding
    frame, membership, native_methods, group, label, sources, expected = loader(args.root)
    coverage.update(frozen_cohort=EXPECTED_COUNTS[args.task],
                    source_files={str(path): file_hash(path) for path in sources},
                    evaluator_sha256=file_hash(Path(__file__)),
                    released_metric_code_sha256=file_hash(args.root / "reproduction/results/common.py"),
                    cohort_loader_reference_sha256=file_hash(args.root / "reproduction/results/result_02.py"))
    scores, source_coverage = load_predictions(args.results, args.task, membership.id)
    coverage.update(source_coverage)
    check(coverage["full_prediction_coverage"], "Full successful source-ID coverage has not been achieved")
    if args.task == "folding":
        membership["score"] = membership.id.map(scores)
        grouped = membership.groupby("unit_id", sort=True).score
        aggregate = grouped.agg(["mean", "count", "size"])
        check(aggregate["count"].eq(aggregate["size"]).all(), "An aggregate folding unit has incomplete source scores")
        frame[MODEL_NAME] = frame.unit_id.map(aggregate["mean"])
    else:
        frame[MODEL_NAME] = frame.prediction_id.map(scores)
    # Native scores verify that our roster and weighting reproduce the release.
    per_background, summary = strict_metrics(frame, [*native_methods, MODEL_NAME], group, label, spcc)
    native = summary.set_index("method").weighted_SPCC.reindex(native_methods)
    reference_column = "SPCC" if args.task == "binding" else "weighted_SPCC"
    archived = expected.set_index("method")[reference_column].reindex(native_methods)
    check(np.allclose(native, archived, rtol=0, atol=2e-12), "Released reference SPCC reproduction failed")
    counts = EXPECTED_COUNTS[args.task]
    check(summary.backgrounds.eq(counts["backgrounds"]).all()
          and summary.observations.eq(counts["observations"]).all(), "Evaluation background/observation coverage differs")
    coverage.update(status="complete", full_cohort=True, metrics_generated=True,
                    evaluated_observations=len(frame), evaluated_backgrounds=int(frame[group].nunique()),
                    ranked_backgrounds_retained=True,
                    unit_aggregation="arithmetic mean of every mapped source-row score" if args.task == "folding"
                    else "one source prediction reused for every frozen uncensored observation")
    output = args.output / args.task
    per_background.to_csv(output / "per_background.csv", index=False)
    summary.to_csv(output / "comparison.csv", index=False)
    identifiers = ["unit_id", "group", "y"] if args.task == "folding" else [
        "observation_id", "prediction_id", "background", "experimental_binding_score"]
    frame[identifiers + ["NecTo", "FoldX", MODEL_NAME]].to_csv(output / "scored_units.csv.gz", index=False)
    metric_report = {
        "task": args.task, "full_cohort": True,
        "weighted_SPCC": "sum(n_background * Spearman_background) / sum(n_background)",
        "PCC_z": "pooled Pearson after population-standardization within each original background",
        "ties": "average ranks, exactly as reproduction/results/common.py:spcc",
        "score_units": "raw, uncalibrated TMol score units (REU-like); not kcal/mol",
        "score_sign": "score = -delta_delta_energy; higher is more favourable; no fitted transform",
        "binding_reference": "(E_complex_mut-E_A_mut-E_B_mut) - (E_complex_wt-E_A_wt-E_B_wt)",
        "folding_reference": "folded-state E_mut-E_wt with default beta2016 reference terms",
        "native_reference_use": "archived predictions are same-cohort reference values, not fresh inference",
        "comparison": summary.to_dict("records"),
        "focused_comparison": summary[summary.method.isin([MODEL_NAME, "NecTo", "FoldX"])].to_dict("records"),
    }
    write_json(output / "metrics.json", metric_report)
    return metric_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("binding", "folding"), required=True)
    args = parser.parse_args()
    args.root, args.results, args.output = (p.resolve() for p in (args.root, args.results, args.output))
    check((args.root / "reproduction/results/result_02.py").is_file(), "Root is not the released NecTo-main tree")
    check(args.results.is_dir(), "Worker results directory does not exist")
    check(not args.output.is_relative_to(args.root), "Keep fresh evaluation outputs outside the frozen release")
    check(not args.output.is_relative_to(args.results) and not args.results.is_relative_to(args.output),
          "Evaluation and worker result directories must be separate")
    output = args.output / args.task
    output.mkdir(parents=True, exist_ok=True)
    # Invalidate only this evaluator's named prior products before a new audit.
    # This prevents a previously successful run looking current after a failure.
    for name in METRIC_FILES:
        (output / name).unlink(missing_ok=True)
    coverage = {"task": args.task, "status": "validating", "full_cohort": False, "metrics_generated": False,
                "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "root": str(args.root), "results": str(args.results)}
    write_json(output / "coverage.json", coverage)
    try:
        run(args, coverage)
    except (EvaluationError, OSError, ValueError, TypeError, KeyError) as error:
        coverage.update(status="blocked", full_cohort=False, metrics_generated=False, error=str(error))
        if isinstance(error, EvaluationError):
            coverage.update(error.details)
        write_json(output / "coverage.json", coverage)
        print(json.dumps({"task": args.task, "status": "blocked", "metrics_generated": False,
                          "error": str(error), "coverage": str(output / "coverage.json")}, ensure_ascii=False))
        return 2
    write_json(output / "coverage.json", coverage)
    print(json.dumps({"task": args.task, "status": "complete", "full_cohort": True,
                      "metrics": str(output / "metrics.json"), "coverage": str(output / "coverage.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
