# Original SHA256: 6224d09c8f8f9a5f549cf1451806201312d6d7be124c10a3ad9be3d7cfeab7c8
"""Pair folding SPCC on the exact fourteen-method Figure 2c cohort."""
import hashlib
import itertools
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
PROJECT = RESULTS.parent
DATA = PROJECT / "work/reproduction_sync_20261106/NecTo/data/results/result_02"
FIG2 = RESULTS / "2026-11-27_Figure2_energy_units/stability"
READOUT_SOURCE = RESULTS / "2026-11-27_NecTo_stab_full_exposure_reference"
SEED = 20261029
REPLICATES = 5000


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(ids):
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()


def select_common(units, methods):
    columns = ["y", *methods]
    finite = units.loc[np.isfinite(units[columns]).all(axis=1)]
    grouped = finite.groupby("group", sort=True)
    eligible = grouped.size().ge(3) & grouped[columns].nunique().gt(1).all(axis=1)
    return finite.loc[finite.group.isin(eligible.index[eligible])].sort_values(
        "group", kind="stable").copy()


def summarize(rows, metrics, weighting):
    # A protein has total weight one under protein-equal aggregation. Experimental
    # backgrounds within that protein retain their observed relative sample weights.
    w = rows.n.astype(float)
    if weighting == "protein_equal":
        w = w / rows.groupby("protein").n.transform("sum")
    stats = rows[metrics].multiply(w, axis=0)
    stats["denominator"] = w
    blocks = stats.groupby(rows.block, sort=True).sum().to_numpy()
    total = blocks.sum(axis=0)
    value = total[:-1] / total[-1]
    if len(blocks) < 10:
        return value, np.full((2, len(metrics)), np.nan)
    rng = np.random.default_rng(SEED)
    pieces = []
    for offset in range(0, REPLICATES, 250):
        indices = rng.integers(len(blocks), size=(min(250, REPLICATES - offset), len(blocks)))
        draws = blocks[indices].sum(axis=1)
        pieces.append(draws[:, :-1] / draws[:, -1:])
    return value, np.quantile(np.vstack(pieces), [.025, .975], axis=0)


def size(rows):
    return dict(n=int(rows.n.sum()), backgrounds=len(rows),
                proteins=rows.protein.nunique(), blocks=rows.block.nunique())


def paired_rows(stratum, rows):
    metrics = ["NecTo", "PottsMPNN", "difference"]
    results = []
    for mode in ("variant_weighted", "protein_equal"):
        values, ci = summarize(rows, metrics, mode)
        results.append(dict(stratum=stratum, weighting=mode, **size(rows),
                            necto_spcc=values[0], pottsmpnn_spcc=values[1], delta=values[2],
                            ci_low=ci[0, 2], ci_high=ci[1, 2], necto_ci_low=ci[0, 0],
                            necto_ci_high=ci[1, 0], pottsmpnn_ci_low=ci[0, 1],
                            pottsmpnn_ci_high=ci[1, 1]))
    return results


def background_stats(frame):
    rows = []
    for group, part in frame.groupby("group", sort=True):
        rho = part[["y", "NecTo", "PottsMPNN"]].rank(method="average").corr().loc["y"]
        assert len(part) >= 3 and np.isfinite(rho).all()
        rows.append(dict(group=group, n=len(part), NecTo=rho["NecTo"],
                         PottsMPNN=rho["PottsMPNN"], difference=rho["NecTo"] - rho["PottsMPNN"]))
    return pd.DataFrame(rows).set_index("group")


def main():
    figure = json.loads((FIG2 / "metrics.json").read_text(encoding="utf-8"))
    raw = DATA / "raw_units_scores.csv.gz"
    background_path = DATA / "raw_backgrounds.csv.gz"
    membership_path = DATA / "raw_source_membership.csv.gz"
    genotype_path = DATA / "unit_genotype_mapping.csv.gz"
    coordinate_path = FIG2 / "scatter_coordinates.npz"
    manifest = json.loads((DATA / "raw_export_manifest.json").read_text())
    genotype_sha = json.loads((DATA / "genotype_mapping_provenance.json").read_text())["output_sha256"]
    for f in [raw, background_path, membership_path]:
        assert digest(f) == manifest["files"][f.name]["sha256"]
    assert digest(genotype_path) == genotype_sha
    assert digest(coordinate_path) == figure["outputs"][coordinate_path.name]
    roster = read_csv(background_path).set_index("group")
    assert roster.index.is_unique
    assert roster.groupby("reference_sequence_sha256").block.nunique().max() == 1
    methods = read_csv(FIG2 / "comparison.csv").method.tolist()
    data = read_csv(raw)
    assert len(methods) == 14 and data.unit_id.is_unique
    membership = read_csv(membership_path)
    assert membership.unit_id.is_unique and set(membership.unit_id) == set(data.unit_id)
    mapping = read_csv(genotype_path)
    assert mapping.unit_id.is_unique and set(mapping.unit_id) == set(data.unit_id)
    data["dataset"] = data.unit_id.map(membership.set_index("unit_id").dataset)
    data["genotype_id"] = data.unit_id.map(mapping.set_index("unit_id").genotype_id)
    data["family"] = data.group.map(roster.family)
    data["endpoint"] = data.group.map(roster.endpoint)
    assert data.groupby("dataset").family.nunique().max() == 1
    registry = data.loc[data.endpoint.eq("ddG")]
    assert len(registry) == figure["b_folding_ddG_only"]["units"]
    eligible = select_common(registry, methods)
    assert fingerprint(eligible.unit_id) == figure["c"]["ID_LF_sha256"]
    with np.load(coordinate_path) as archived:
        xy = archived["stability"]
    gy = eligible.groupby("group").y
    z = (eligible.y - gy.transform("mean")) / gy.transform("std", ddof=0)
    assert np.max(np.abs(xy[:, 0] - z)) < 1e-9
    assert np.isfinite(xy).all()
    # Only the official plotted y coordinate carries the current BB150k readout.
    eligible["NecTo"] = xy[:, 1]
    info = roster[["reference_sequence_sha256", "family", "block"]].rename(
        columns={"reference_sequence_sha256":"protein"})
    stats = background_stats(eligible).join(info, validate="one_to_one")
    assert size(stats) == dict(n=366334, backgrounds=664, proteins=432, blocks=295)
    stats.to_csv(HERE / "source_by_background.csv")
    results = paired_rows("all", stats)
    results += paired_rows("without_MegaScale", stats.loc[stats.family.ne("MegaScale")])
    for family, sub in stats.groupby("family", sort=True):
        results += paired_rows(family, sub)
    stratas = pd.DataFrame(results)
    overall = stratas.iloc[0]
    assert np.isclose(overall.necto_spcc, figure["c"]["SPCC_weighted"], rtol=0, atol=2e-12)
    np.testing.assert_allclose([overall.ci_low, overall.ci_high],
                               figure["c"]["ci95_NecTo_minus_PottsMPNN"], atol=2e-12, rtol=0)
    stratas.to_csv(HERE / "strata_paired.csv", index=False)
    archived = read_csv(HERE / "archived_common_readouts.csv")
    metric = archived.pivot(index="group", columns="method", values="SPCC")
    assert (archived.groupby("group").n.first().sort_index() == stats.n.sort_index()).all()
    assert metric.index.equals(stats.index)
    assert np.allclose(metric.Full_interaction, stats.NecTo, rtol=0, atol=2e-12)
    assert (archived.groupby("group").block.first().sort_index() == stats.block.sort_index()).all()
    assert (archived.groupby("group").context.first().sort_index() == stats.protein.sort_index()).all()
    readout_names = ["Full", "Full_surface", "Full_interaction"]
    readout_stats = stats[["n", "block", "protein"]].join(metric)
    score, ci = summarize(readout_stats, readout_names, "variant_weighted")
    pd.DataFrame([dict(readout=m, spcc=score[i], **size(stats), ci_low=ci[0, i], ci_high=ci[1, i])
                  for i, m in enumerate(readout_names)]).to_csv(HERE / "readouts.csv", index=False)
    rows = []
    for m, baseline in itertools.combinations(readout_names, 2):
        delta = readout_stats.assign(diff=readout_stats[baseline]-readout_stats[m])
        value, interval = summarize(delta, ["diff"], "variant_weighted")
        rows.append(dict(readout=baseline, reference=m, delta=value[0], ci_low=interval[0,0],
                         ci_high=interval[1,0], **size(stats)))
    pd.DataFrame(rows).to_csv(HERE / "readouts_paired.csv", index=False)

    def counts(frame, suffix):
        return frame.groupby(["family","dataset"]).agg(
            n=("unit_id","size"), backgrounds=("group","nunique")).add_suffix("_"+suffix)
    counts(registry,"registered_ddg").join(counts(eligible,"common")).fillna(0).astype(int).to_csv(
        HERE / "source_counts.csv")
    mega_genotypes = set(data.loc[data.family.eq("MegaScale"), "genotype_id"])
    duplicated = eligible.loc[eligible.family.ne("MegaScale") & eligible.genotype_id.isin(mega_genotypes)]
    residual = eligible.loc[eligible.family.ne("MegaScale") & ~eligible.genotype_id.isin(mega_genotypes)]
    strict = select_common(residual, methods)
    strict_stats = background_stats(strict).join(info)
    pd.DataFrame(paired_rows("without_any_MegaScale_genotype", strict_stats)).to_csv(
        HERE / "cross_source_sensitivity.csv", index=False)
    receipt = dict(sample_definition="Figure 2c common folding ddG, 14 methods, all group eligibility held",
                   cohort_sha256=fingerprint(eligible.unit_id), bootstrap_replicates=REPLICATES,
                   seed=SEED, interval="paired pointwise percentile, related protein blocks, n_blocks>=10",
                   sample_sizes=size(stats), protein_equal="Within protein sample-weighted across backgrounds, then uniform across proteins",
                   aggregation_family="Primary frozen background family; each registered unit has exactly one frozen dataset membership",
                   non_mega_common_genotype_shared_with_registry_mega=len(duplicated),
                   non_mega_shared_distinct_genotypes=duplicated.genotype_id.nunique(),
                   non_mega_shared_distinct_proteins=duplicated.group.map(roster.reference_sequence_sha256).nunique(),
                   n_forward=0, python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                   source_hashes={p.name:digest(p) for p in [raw,background_path,membership_path,genotype_path,
                                   coordinate_path,HERE/"archived_common_readouts.csv"]})
    (HERE / "audit.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+"\n",
                                      encoding="utf-8")
    print(stratas[["stratum","weighting","n","necto_spcc","pottsmpnn_spcc","delta","ci_low","ci_high"]].to_string(index=False))
    print("non-MegaScale genotype overlap with MegaScale:",len(duplicated))


if __name__ == "__main__":
    main()
