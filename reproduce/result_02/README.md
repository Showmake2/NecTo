# Result 2: Stability ranking

Current manuscript: 6 November 2026. This section covers **Figure 2 and Supplementary Figures 1-2**. Use [the panel map](../FIGURE_MAP.md#result-2) for exact primary inputs, output paths and counting units.

## Run this result

From the merged `NecTo/` repository root, after [analysis-environment setup](../../REVIEWER_GUIDE.md#2-create-the-analysis-environment):

```bash
python reproduce/run.py --result 2 --output reproduce/output/result-02-review-20261106
```

The requested path is an output parent. Files for this section are under `result_02/` inside it. Inspect the new parent `reproduction_receipt.json` and section receipt; the all-results verifier requires a complete six-result run. Use a fresh parent for each run and retain both required packages even for one result.

Primary output paths relative to this section's directory:

- `main_summary.csv`
- `raw_recomputed_main_backgrounds.csv`
- `supplement_summary.csv`
- `paired_block_bootstrap.csv`
- `genotype_inventory/inventory_totals.csv`
- `current_manuscript/d_protein_points.csv`
- `current_manuscript/e_protein_points.csv`
- `current_manuscript/exposure_plotted_means.csv`
- `current_manuscript/f_group_weighted_means_and_CI.csv`
- `current_manuscript/f_source_exposure_effects.csv`
- `current_manuscript/exposure_audit.json`
- `receipt.json`

## Calculation details

Inputs remain under `data/results/result_02/`. The raw unit-score table, backgrounds, source memberships and unit-to-genotype mapping support independent metrics and inventory checks. Main NecTo SPCC/NDCG means are 0.654/0.869 on 805 backgrounds / 368,275 eligible units. The inventory contains 369,093 endpoint/background units, 366,997 canonical genotypes and 597 reference proteins. Metrics are recalculated independently within each eligible background, source and substitution-order stratum, preserving NA and cross-source memberships.

Current Supplement 1 is the substitution-count comparison; Supplement 2 is aggregation sensitivity and matched paired comparison. Source/endpoint/coverage tables retained from the older six-supplement arrangement remain Source Data rather than six current supplementary figures. Exposure and learning measurements are saved upstream inputs; their alignment searches and NLL forward passes are not rerun.

## Figure 2d-f training-exposure calculations

`exposure_per_background_with_strata.csv` contains the saved sampling/homology annotations and background metrics used by these panels. The current calculation aggregates its 805 eligible NecTo backgrounds / 368,275 observations to **466 source-group/protein points for d** and **465 unique-protein points for e**. The four panel-d weighted SPCC means are MegaScale sampled/unsampled 0.735/0.657 and other sources 0.410/0.475. `exposure_plotted_means.csv` has ten rows: the four d means and six identity-bin means for e. One reference protein contributes to both source groups in d, explaining 466 versus 465 points. These are the current plotted levels; the older generic `training_exposure_summary.csv` is not a substitute.

For f, require at least ten related-protein blocks in each sampling group. Four sources meet that rule, producing eight plotted group means in `f_group_weighted_means_and_CI.csv`. The six-source `f_source_exposure_effects.csv` audit retains the two ineligible contrasts without intervals. Five thousand joint related-block resamples per source, with seed 20261028, give group intervals and sampled-minus-unsampled contrast intervals from the same draws. The current panel displays the group means; contrast intervals are Source Data. All four eligible contrast intervals include zero. Sampling assignments and sequence-alignment annotations are reused inputs, while protein aggregation, means and bootstrap intervals are recalculated.

## Figure 2a genotype lineage (1 November 2026)

`unit_genotype_mapping.csv.gz` supplies one canonical genotype identity for each score unit. Both full replay and smoke verify the complete inventory. A standalone inventory command is:

```bash
python reproduce/genotype_inventory.py --output reproduce/output/genotype-inventory-20261106
```

Expected counts: 366,997 genotypes, 597 reference proteins and 369,093 units. There are 967 multi-unit genotypes and 2,096 extra endpoint/background units; 368,043 source-specific genotype memberships include 1,046 extra cross-source memberships. These are different duplication axes. The audit reconstructs 597 global-protein, 792 source-protein, 49 mutation-count and eight source-summary rows.

## Current final figure export

```bash
python reproduce/figures.py --figure 2 --with-supplements --reference-only --output reproduce/figure_output/result-02-reference-20261106
```

This verifies and exports the current sealed PNG/PPTX files under `manuscript_reference/result_02/`. It is final-layout copying, not new plotting or model inference. The archived original builders require `--legacy-generators`; their old panel arrangements do not reconstruct the current final figure. See [the figure instructions](../README.md#original-manuscript-figure-generators).
