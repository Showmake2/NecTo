"""Recompute Figure 2e within-background Spearman correlations and paired block intervals."""
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PAPER = Path("/cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/paper_results_BB150k_20261115_v1")
INPUTS = {
    "result3/components/component.csv": "c7189076021ac581085b2691dfd4af63e8e33b57e715e17f80e51fa80458fb02",
    "inputs/reference/PPI_baseline_scores.csv.gz": "42975e157d77684b3859f03ee4b7f108f3f331e5316f78485482ba2a148e4553",
    "inputs/reference/PPI_labels.csv": "87dab1b6bf699c028d2acbeab05ce3c047491be100ab5184744c053c11fb31fc",
    "inputs/reference/PPI_related_blocks.csv": "34bc837572295377deb93b534129ab5795d75743585ca81b6e4b880982a1e686",
    "code/aggregation/NecTo_BB150k_component_statistics.py": "f30d1f93d1fa3528098175ea3f30706da8726f6812c73bc9dbd79d94dc635fa8",
    "code/math_source/run.py": "c44e0d069cf03b577fd0e51acafe26ab25dea1dc41c67a11201770e597ebab81",
}
SEED, REPLICATES = 20261118, 10000


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roster_hash(ids):
    return hashlib.sha256(("\n".join(sorted(map(str, ids)))+"\n").encode()).hexdigest()


def read_frozen():
    for path, digest in INPUTS.items():
        assert file_hash(PAPER / path) == digest, path
    source = PAPER / "code/aggregation/NecTo_BB150k_component_statistics.py"
    spec = importlib.util.spec_from_file_location("frozen", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    api = module.load_api()
    registered, exact = api.labels_table(api.read_csv(PAPER/"inputs/reference/PPI_labels.csv"))
    components = api.read_csv(PAPER/"result3/components/component.csv").rename(columns={
        "id":"prediction_id", "context":"reference_context_id", "I_atom":"NecTo"})
    keys = ["prediction_id", "reference_context_id", "mutation_order"]
    frame = exact.merge(components[keys + ["NecTo"]], on=keys, validate="many_to_one")
    assert len(frame) == 5291 and frame.observation_id.is_unique
    external = api.baseline_table(api.read_csv(PAPER/"inputs/reference/PPI_baseline_scores.csv.gz"))
    external = external.pivot(index="prediction_id", columns="method", values="score").reindex(frame.prediction_id)
    names = external.columns[np.isfinite(external).all(axis=0)].tolist()
    assert len(names) == 13 and "FoldX" in names
    for name in names:
        frame[name] = external[name].to_numpy()
    blocks = pd.read_csv(PAPER/"inputs/reference/PPI_related_blocks.csv", dtype=str)
    assert blocks.context.is_unique and blocks.related_block.nunique() == 77
    frame["block"] = frame.reference_context_id.map(blocks.set_index("context").related_block)
    assert frame.block.notna().all()
    assert frame.groupby("background").reference_context_id.nunique().max() == 1
    return registered, frame, ["NecTo", *names], module, api


def per_background(frame, target_methods):
    results = []
    for background, group in frame.groupby("background", sort=True):
        y = group.experimental_binding_score
        row = dict(background=background, block=group.block.iloc[0],
                   context=group.reference_context_id.iloc[0], n=len(group),
                   prediction_ids=group.prediction_id.nunique(), sources="|".join(sorted(set(group.source_dataset))),
                   observation_sha256=roster_hash(group.observation_id))
        for method in target_methods:
            assert group[method].notna().all()
            reason = ""
            if len(group) <= 2:
                reason = "fewer_than_3_observations"
            elif y.nunique() == 1:
                reason = "constant_label"
            elif group[method].nunique() == 1:
                reason = "constant_prediction"
            row[method] = np.nan if reason else y.rank(method="average").corr(group[method].rank(method="average"))
            row[method + "_reason"] = reason
        row["eligible"] = all(np.isfinite(row[m]) for m in target_methods)
        results.append(row)
    return pd.DataFrame(results)


def counts(frame):
    counts = frame.prediction_id.value_counts()
    return dict(observations=len(frame), backgrounds=frame.background.nunique(),
                contexts=frame.reference_context_id.nunique(), blocks=frame.block.nunique(),
                prediction_ids=len(counts), repeated_prediction_ids=int((counts > 1).sum()),
                observations_in_repeated_predictions=int(counts[counts > 1].sum()),
                observations_beyond_one_per_prediction=int((counts-1).sum()))


def summarize(raw, weighting, scope):
    inclusion = raw[raw.eligible]
    weights = inclusion.n.to_numpy() if weighting == "observation" else np.ones(len(inclusion))
    row = dict(stratum=scope, weighting=weighting, observations=int(inclusion.n.sum()),
               backgrounds=len(inclusion), blocks=inclusion.block.nunique())
    block_frame = pd.DataFrame(dict(block=inclusion.block, w=weights,
                   necto=weights*inclusion.NecTo, foldx=weights*inclusion.FoldX))
    blocks = block_frame.groupby("block", sort=True)[["w", "necto", "foldx"]].sum().to_numpy()
    nblocks = len(blocks)
    row.update(necto_spcc=np.nan, foldx_spcc=np.nan,delta=np.nan,ci_low=np.nan,ci_high=np.nan,
               necto_ci_low=np.nan,necto_ci_high=np.nan,foldx_ci_low=np.nan,foldx_ci_high=np.nan,
               status="undefined_no_valid_backgrounds")
    if not nblocks:
        return row
    totals = blocks.sum(axis=0)
    row["necto_spcc"], row["foldx_spcc"] = totals[1:]/totals[0]
    row["delta"] = row["necto_spcc"]-row["foldx_spcc"]
    if nblocks < 10:
        row["status"] = "interval_unreported_fewer_than_10_related_blocks"
        return row
    rng = np.random.default_rng(SEED)
    draws = []
    for start in range(0,REPLICATES,250):
        sample = rng.integers(0,nblocks,size=(min(250,REPLICATES-start), nblocks))
        sums = blocks[sample].sum(axis=1)
        draws.append(sums[:,1:]/sums[:,[0]])
    sims = np.concatenate(draws)
    row["necto_ci_low"], row["necto_ci_high"] = np.quantile(sims[:,0], [.025,.975])
    row["foldx_ci_low"], row["foldx_ci_high"] = np.quantile(sims[:,1], [.025,.975])
    row["ci_low"], row["ci_high"] = np.quantile(sims[:,0]-sims[:,1], [.025,.975])
    row["status"] = "estimated"
    return row


def main():
    registered, exact, methods, stats, api = read_frozen()
    full = per_background(exact, methods)
    common = exact[exact.background.isin(full.loc[full.eligible,"background"])].copy()
    candidate_id_hash = roster_hash(common.observation_id)
    assert candidate_id_hash == "8067520cffd53938912e6ad2ed6265430be3fc9187e8cb17529618fd80731560"
    assert (len(common),common.background.nunique()) == (5089,255)
    full.to_csv(OUT/"registration_backgrounds.csv",index=False)
    split = {
        "all": common,
        "skempi2": common[common.source_dataset.eq("SKEMPI2")],
        "ab_bind": common[common.source_dataset.eq("AB-Bind")],
        "single": common[common.mutation_order.eq(1)],
        "double": common[common.mutation_order.eq(2)],
        "three_plus": common[common.mutation_order.ge(3)],
    }
    assert len(split["all"]) == sum(len(split[k]) for k in ("skempi2","ab_bind"))
    assert len(split["all"]) == sum(len(split[k]) for k in ("single","double","three_plus"))
    records, details, summaries, flow = [], [], [], []
    for scope, frame in split.items():
        table = per_background(frame, ["NecTo","FoldX"])
        table.insert(0,"stratum",scope)
        details.append(table)
        valid = frame.background.isin(table.loc[table.eligible, "background"])
        records.append(frame[["observation_id","prediction_id","source_dataset","background",
                              "reference_context_id","mutation_order","block","experimental_binding_score",
                              "NecTo","FoldX"]].assign(stratum=scope,eligible=valid))
        for period, df in [("entered", frame),("included", frame[valid]),("excluded",frame[~valid])]:
            flow.append(dict(stratum=scope,stage=period,**counts(df)))
        for weighting in ("observation","background"):
            summaries.append(summarize(table,weighting,scope))
    result = pd.DataFrame(summaries)
    main_row = result[(result.stratum == "all") & (result.weighting == "observation")].iloc[0]
    assert abs(main_row.necto_spcc-0.4306204625639219) < 1e-12
    assert abs(main_row.foldx_spcc-0.38720566307009874) < 1e-12
    # Replay the original paired-CI implementation for the overall primary estimate.
    ref = details[0].set_index("background")
    long = ref[["n","context","NecTo","FoldX"]].reset_index().melt(
        id_vars=["background","n","context"],var_name="method",value_name="SPCC")
    blockmap = common.drop_duplicates("reference_context_id").set_index("reference_context_id").block
    check=stats.paired_ci(long,ref,"NecTo","FoldX","SPCC","related_block",blockmap.to_dict(),
                          replicates=REPLICATES,seed=SEED)
    assert np.allclose([main_row.delta,main_row.ci_low,main_row.ci_high],
                       [check["difference"],check["CI_low"],check["CI_high"]],rtol=0,atol=1e-13)
    pd.DataFrame(flow).to_csv(OUT/"denominator_flow.csv",index=False)
    pd.concat(details, ignore_index=True).to_csv(OUT/"backgrounds_by_stratum.csv",index=False)
    pd.concat(records,ignore_index=True).to_csv(OUT/"observation_membership.csv.gz",index=False,
                                               compression={"method":"gzip","mtime":0})
    result.to_csv(OUT/"stratified_summary.csv",index=False)
    # Shared prediction IDs across data sources are retained as distinct original observations.
    multi_source = common.groupby("prediction_id").source_dataset.nunique().gt(1)
    crossing = common.groupby("background").source_dataset.nunique().gt(1)
    report = dict(paper_inputs=str(PAPER),input_sha256=INPUTS,model_forward=0,
        cohort_hash=candidate_id_hash,registered=len(registered),quantitative=counts(exact),common=counts(common),
        methods=methods,source_counts=common.source_dataset.value_counts().to_dict(),
        shared_prediction_ids_across_sources=int(multi_source.sum()),backgrounds_crossing_sources=int(crossing.sum()),
        source_sha256=file_hash(Path(__file__)),official_paired_replay=check, replicates=REPLICATES,seed=SEED,
        environment=dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        outputs={path.name:file_hash(path) for path in OUT.iterdir() if path.suffix==".csv" or path.name.endswith(".csv.gz")})
    (OUT/"binding_receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(result.to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
