# Result 3: Binding prediction and scoring comparisons

Current manuscript: 6 November 2026. This section covers **Figure 3 and Supplementary Figures 3-6**. Use [the panel map](../FIGURE_MAP.md#result-3) for exact primary inputs, output paths and counting units.

## Run this result

From the merged `NecTo/` repository root, after [analysis-environment setup](../../REVIEWER_GUIDE.md#2-create-the-analysis-environment):

```bash
python reproduce/run.py --result 3 --output reproduce/output/result-03-review-20261106
```

The requested path is an output parent. Files for this section are under `result_03/` inside it. Inspect the new parent `reproduction_receipt.json` and section receipt; the all-results verifier requires a complete six-result run. Use a fresh parent for each run and retain both required packages even for one result.

Primary output paths relative to this section's directory:

- `weighted_summary.csv`
- `coverage.csv`
- `current_manuscript/readout_per_background.csv`
- `current_manuscript/readout_summary.csv`
- `current_manuscript/fusion_observations.csv`
- `current_manuscript/correlation_unique_variants.csv`
- `current_manuscript/correlation_summary.csv`
- `receipt.json`

## Calculation details

The unchanged benchmark inputs are `data/results/result_03/labels.csv`, `baseline_scores.csv.gz`, `necto_predictions.csv` and the saved reference tables. The new readout inputs are under `data/results/current_20261106/ppi_readouts/`. There are 5,400 experimental observations from SKEMPI2 and AB-Bind. Censored observations remain in the inventory and are excluded from exact-label performance metrics. NecTo SPCC uses 257 backgrounds / 5,099 observations (0.416); both NDCG ends use 261 / 5,147 (0.756/0.720). Repeated observations and method-specific finite scores are retained.

Figure 3a is the 1N8Z B:D102W decomposition; b/c show training and the method comparison. Figure 3d now shows mutation-chain similarity/exposure, using the recalculated 223 chain-complex units / 4,204 observations. Complex-level exposure is in current Supplement 5. Some generated `current_paper/` files retain old panel numbers: use the current figure map rather than inferring the paper role from a historical filename.

Figure 3e/f use the common cohort of 256 backgrounds / 5,092 observations. Figure 3e adds binding-oriented raw NecTo and FoldX scores with unit weights, giving SPCC 0.459, compared with 0.417/0.386 separately. This replaces the older within-background percentile-rank fusion. Figure 3f compares interface-only (0.317), intact-complex joint Potts log-ratio, independently regraphed C-A-B (0.385), I+F (0.401) and full I+F+G (0.417). Potts joint log-ratio is not sitewise pseudolikelihood.

New tables are written under `current_manuscript/`, including `readout_per_background.csv`, `readout_summary.csv` and `fusion_observations.csv`. The eight-row readout summary also retains FoldX, the raw sum and F+G for audit; five rows correspond to the Figure 3f approaches. Prediction-correlation output contains 4,697 deduplicated variant/context pairs, with Spearman correlation 0.604003. Supplements 3/4 cover substitution orders and matched/source comparisons; Supplement 6 covers prediction correlation and paired component sensitivities. Readout construction, deduplication, raw addition and eligibility are explicit calculations on saved records. They do not run comparison models or new NecTo inference.

## Current final figure export

```bash
python reproduce/figures.py --figure 3 --with-supplements --reference-only --output reproduce/figure_output/result-03-reference-20261106
```

This verifies and exports the current sealed PNG/PPTX files under `manuscript_reference/result_03/`. It is final-layout copying, not new plotting or model inference. The archived original builders require `--legacy-generators`; their old panel arrangements do not reconstruct the current final figure. See [the figure instructions](../README.md#original-manuscript-figure-generators).
