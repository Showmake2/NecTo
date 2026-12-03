"""Analyze frozen NecTo SelfNet scores in independently measured RSA strata."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
H_COLUMNS = [f"h_{aa}" for aa in AA_ORDER]
CORE_MAX = 0.05
SURFACE_MIN = 0.25
ANGLE_BIN = 30
RSA_BIN = 0.05
SITE_IDENTITY = ("sample_id", "source", "chain_index", "chain_id", "residue_index", "insertion_code", "native_aa")


def read_rows(path, required):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
        yield from reader


def csv_write(path, rows, fieldnames=None):
    headers = list(rows[0]) if fieldnames is None else fieldnames
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def finite_or_missing(text):
    if text is None or not text.strip() or text.strip().lower() in {"nan", "na", "null"}:
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Infinite numeric field: {text!r}")
    return value


def position_key(row):
    return row["protein_id"].strip(), int(row["position"])


def read_rsa(path):
    result = {}
    need = ("protein_id", "position", "rsa", "native_complete", "model_eligible", *SITE_IDENTITY)
    for row in read_rows(path, need):
        key = position_key(row)
        if key in result:
            raise ValueError(f"Duplicate RSA position {key}")
        rsa = finite_or_missing(row["rsa"])
        if rsa is not None and rsa < 0:
            raise ValueError(f"Negative RSA at position {key}: {rsa}")
        complete = int(row["native_complete"])
        eligible = int(row["model_eligible"])
        if complete not in (0, 1) or eligible not in (0, 1):
            raise ValueError(f"Invalid completeness or model eligibility at position {key}")
        if (rsa is not None) != bool(complete):
            raise ValueError(f"RSA presence disagrees with native completeness at {key}")
        result[key] = (rsa, eligible, identity(row))
    if not result:
        raise ValueError(f"No RSA rows in {path}")
    return result


def identity(row):
    return tuple(row[field].strip() for field in SITE_IDENTITY)


def angle_bin(rad, shift=0):
    """Assign radians to circular 30-degree bins. Shift offsets the bin edges."""
    return int(((math.degrees(rad) + 180 - shift) % 360) // ANGLE_BIN)


def rsa_bin(rsa):
    """Assign RSA to 5-percentage-point strata. Preserve valid RSA above one."""
    return math.floor(rsa / RSA_BIN + 1e-10)


def collect(self_path, rsa_rows):
    keys = set()
    structures = {}
    global_counts = Counter()
    structure_counts = defaultdict(Counter)
    strata = defaultdict(dict)
    need = ("protein_id", "position", "cluster_id", "phi_rad", "psi_rad", "backbone_class", *SITE_IDENTITY, *H_COLUMNS)

    for row in read_rows(self_path, need):
        key = position_key(row)
        if key in keys:
            raise ValueError(f"Duplicate SelfNet position {key}")
        keys.add(key)
        structure = key[0]
        meta = (row["cluster_id"], row["source"], row["sample_id"])
        if not all(meta) or structures.setdefault(structure, meta) != meta:
            raise ValueError(f"Missing or inconsistent structure metadata for {structure}")
        counts = structure_counts[structure]
        counts["self_sites"] += 1

        # Every candidate at a site must share the same eligibility and reference mean.
        h = np.array([float(row[column]) for column in H_COLUMNS], dtype=float)
        if not np.isfinite(h).all():
            raise ValueError(f"Non-finite SelfNet output at {key}")
        h -= h.mean()
        if key not in rsa_rows:
            raise ValueError(f"Missing RSA-table record for SelfNet key {key}")
        rsa, model_eligible, rsa_identity = rsa_rows[key]
        counts["mapped_sites"] += 1
        h_chain = int(row["chain_index"])
        h_native = row["native_aa"]
        if not model_eligible or identity(row) != rsa_identity:
            raise ValueError(f"RSA/source identity or eligibility mismatch at {key}")
        if h_native not in AA_ORDER or len(h_native) != 1:
            raise ValueError(f"Invalid recorded native identity at {key}: {h_native}")
        if rsa is None:
            counts["rsa_not_available"] += 1
            continue
        counts["rsa_available"] += 1
        counts["rsa_above_one"] += rsa > 1
        if rsa <= CORE_MAX:
            exposure_side = "core"
        elif rsa >= SURFACE_MIN:
            exposure_side = "surface"
        else:
            exposure_side = "intermediate"
        counts[f"rsa_{exposure_side}"] += 1

        phi = finite_or_missing(row["phi_rad"])
        psi = finite_or_missing(row["psi_rad"])
        if phi is None or psi is None:
            counts["missing_phi_psi_among_rsa"] += 1
            continue
        counts["rsa_with_phi_psi"] += 1
        counts[f"rsa_{exposure_side}_with_phi_psi"] += 1
        prefix = (structure, h_chain)

        if exposure_side != "intermediate":
            angles = (angle_bin(phi), angle_bin(psi))
            shifted = (angle_bin(phi, 15), angle_bin(psi, 15))
            strata_inputs = (
                ("surface_minus_core", prefix + angles, exposure_side),
                ("surface_minus_core_native_matched", prefix + (h_native,) + angles, exposure_side),
                ("surface_minus_core_shifted_15deg", prefix + shifted, exposure_side),
            )
            for contrast, stratum, side in strata_inputs:
                add_score(strata[contrast], stratum, side, h)

        backbone = row["backbone_class"]
        if backbone in ("positive_phi", "alpha_like"):
            counts[f"rsa_{backbone}"] += 1
            stratum = prefix + (rsa_bin(rsa),)
            add_score(strata["positive_phi_minus_alpha_like"], stratum, backbone, h)
            add_score(strata["positive_phi_minus_alpha_like_native_matched"],
                      stratum + (h_native,), backbone, h)

    for counts in structure_counts.values():
        global_counts.update(counts)
    global_counts["self_structures"] = len(structures)
    global_counts["self_association_components"] = len({row[0] for row in structures.values()})
    global_counts["rsa_records"] = len(rsa_rows)
    global_counts["rsa_records_without_self"] = sum(key not in keys for key in rsa_rows)
    missing_eligible = [key for key, (_, eligible, _) in rsa_rows.items() if eligible and key not in keys]
    if missing_eligible:
        raise ValueError(f"{len(missing_eligible)} model-eligible RSA records lack SelfNet scores, e.g. {missing_eligible[:5]}")
    return structures, strata, global_counts, structure_counts


def add_score(strata, stratum, side, h):
    side_data = strata.setdefault(stratum, {})
    if side in side_data:
        count, score_sum = side_data[side]
        score_sum += h
        side_data[side] = count + 1, score_sum
    else:
        side_data[side] = 1, h.copy()


def match_strata(strata, left_key, right_key):
    """Keep joint strata, average their contrasts within each structure."""
    meta = defaultdict(Counter)
    effects = {}
    for (structure, *_), sides in strata.items():
        if left_key not in sides or right_key not in sides:
            continue
        left_n, left_sum = sides[left_key]
        right_n, right_sum = sides[right_key]
        weight = min(left_n, right_n)
        contrast = (left_sum / left_n - right_sum / right_n) * weight
        if structure in effects:
            effects[structure] += contrast
        else:
            effects[structure] = contrast
        meta[structure].update(left_sites=left_n, right_sites=right_n,
                               matched_strata=1, stratum_weight_sum=weight)

    for structure in effects:
        effects[structure] /= meta[structure]["stratum_weight_sum"]
    return effects, meta


def component_bootstrap(effects, components, reps, seed):
    """Resample intact components and recover the structure-weighted mean each time."""
    components, membership = np.unique(components, return_inverse=True)
    totals = np.zeros((len(components), effects.shape[1]))
    np.add.at(totals, membership, effects)
    sizes = np.bincount(membership)
    if len(components) <= 1:
        empty = np.full(effects.shape[1], np.nan)
        return empty, empty
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(components), np.full(len(components), 1 / len(components)), size=reps)
    mean_draws = (draws @ totals) / (draws @ sizes)[:, None]
    return np.quantile(mean_draws, [0.025, 0.975], axis=0)


def summarize(contrast, effects, metadata, structures, left, right, reps, seed):
    metrics = list(AA_ORDER)
    add_gp = contrast.startswith("positive_phi")
    if add_gp:
        metrics.append("G-P")
    counts = Counter()
    for part in metadata.values():
        counts.update(part)
    ids = sorted(effects)
    components = [structures[key][0] for key in ids]
    if ids:
        values = np.stack([effects[key] for key in ids])
        if add_gp:
            values = np.column_stack((values, values[:, AA_ORDER.index("G")] - values[:, AA_ORDER.index("P")]))
        estimates = values.mean(axis=0)
        low, high = component_bootstrap(values, components, reps, seed)
    else:
        estimates = low = high = np.full(len(metrics), np.nan)

    result_rows = []
    for label, estimate, lower, upper in zip(metrics, estimates, low, high):
        result_rows.append(dict(contrast=contrast, aa=label, mean_difference=output_value(estimate),
                                ci95_low=output_value(lower), ci95_high=output_value(upper),
                                left=left, right=right, left_sites=counts["left_sites"],
                                right_sites=counts["right_sites"], matched_strata=counts["matched_strata"],
                                stratum_weight_sum=counts["stratum_weight_sum"],
                                structures=len(ids), association_components=len(set(components))))

    by_structure = []
    for key in ids:
        cluster, source, sample = structures[key]
        by_structure.append(dict(contrast=contrast, protein_id=key, cluster_id=cluster, source=source,
                                 sample_id=sample, **metadata[key],
                                 **{f"difference_{aa}": effect for aa, effect in zip(AA_ORDER, effects[key])}))
    return result_rows, by_structure, dict(Counter(structures[key][1] for key in ids))


def output_value(value):
    return float(value) if math.isfinite(value) else ""


def run(args):
    rsa_rows = read_rsa(args.rsa)
    structures, strata, coverage, per_structure_counts = collect(args.self_scores, rsa_rows)
    outputs = []
    structure_effects = []
    source_coverage = {}
    comparisons = {
        "surface_minus_core": ("surface", "core"),
        "surface_minus_core_native_matched": ("surface", "core"),
        "surface_minus_core_shifted_15deg": ("surface", "core"),
        "positive_phi_minus_alpha_like": ("positive_phi", "alpha_like"),
        "positive_phi_minus_alpha_like_native_matched": ("positive_phi", "alpha_like"),
    }
    primary = ("surface_minus_core", "positive_phi_minus_alpha_like")
    for index, (contrast, (left, right)) in enumerate(comparisons.items()):
        effects, meta = match_strata(strata[contrast], left, right)
        if contrast in primary and not effects:
            raise ValueError(f"No jointly eligible strata for {contrast}")
        rows, by_structure, by_source = summarize(contrast, effects, meta, structures, left, right,
                                                 args.bootstrap, args.seed + index)
        outputs.extend(rows)
        structure_effects.extend(by_structure)
        source_coverage[contrast] = by_source
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output / "all_effects.csv", outputs)
    csv_write(args.output / "20AA_surface_minus_core.csv",
              [row for row in outputs if row["contrast"] == "surface_minus_core"])
    csv_write(args.output / "Gly_Pro_backbone.csv",
              [row for row in outputs if row["contrast"].startswith("positive_phi") and row["aa"] in ("G", "P", "G-P")])
    csv_write(args.output / "per_structure_effects.csv", structure_effects)
    count_fields = sorted({key for part in per_structure_counts.values() for key in part})
    count_rows = []
    for key, counts in sorted(per_structure_counts.items()):
        cluster, source, sample = structures[key]
        count_rows.append(dict(protein_id=key, cluster_id=cluster, source=source, sample_id=sample,
                               **{metric: counts[metric] for metric in count_fields}))
    csv_write(args.output / "per_structure_coverage.csv", count_rows)
    payload = dict(input_self_scores=str(args.self_scores), input_rsa=str(args.rsa),
                   site_keys=["protein_id", "position"], counts=dict(coverage),
                   matched_structures_by_source=source_coverage,
                   surfaces=dict(core_rsa_max=CORE_MAX, surface_rsa_min=SURFACE_MIN,
                                 match_within="same structure, same chain, same circular phi and psi 30-degree bin"),
                   backbone=dict(positive_phi="frozen backbone_class positive_phi",
                                 alpha_like="frozen backbone_class alpha_like",
                                 match_within="same structure, same chain, same 0.05-wide native RSA bin"),
                   weighting="20-state site centering; left-minus-right stratum mean; within structure weight by min(left_n,right_n) then equal-weight structure means",
                   confidence_intervals="pointwise percentile bootstrap, resampling intact association components",
                   bootstrap_reps=args.bootstrap, bootstrap_seed=args.seed,
                   note="Matched strata contain both conditions. Counts include all sites in eligible strata and are not one-to-one pair counts. Missing RSA/phi/psi are not imputed.")
    (args.output / "coverage.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output), counts=dict(coverage), matched_structures_by_source=source_coverage)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-scores", required=True, type=Path)
    parser.add_argument("--rsa", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    run(args)


if __name__ == "__main__":
    main()
