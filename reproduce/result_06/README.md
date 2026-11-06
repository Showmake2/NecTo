# Result 6: Inference acceleration and web platform

Current manuscript: 6 November 2026. This section covers **Figure 6, Supplementary Figure 10 and Supplementary Table 1**. Use [the panel map](../FIGURE_MAP.md#result-6) for exact primary inputs, output paths and counting units.

## Run this result

From the merged `NecTo/` repository root, after [analysis-environment setup](../../REVIEWER_GUIDE.md#2-create-the-analysis-environment):

```bash
python reproduce/run.py --result 6 --output reproduce/output/result-06-review-20261106
```

The requested path is an output parent. Files for this section are under `result_06/` inside it. Inspect the new parent `reproduction_receipt.json` and section receipt; the all-results verifier requires a complete six-result run. Use a fresh parent for each run and retain both required packages even for one result.

Primary output paths relative to this section's directory:

- `paired_speedup_summary.csv`
- `per_background_statistics.csv`
- `stage_means_and_residual.csv`
- `receipt.json`

## Calculation details

Inputs remain `data/results/result_06/measurements.csv`, `paired_measurements.csv` and `reference_background_statistics.csv`. The existing experiment contains 40 backgrounds (20 proteins, 20 complexes), 20 fixed candidate positions, double/triple substitutions and three technical repeats: 480 complete requests and 240 same-GPU exhaustive/accelerated pairs. Every compared Top-10 was recovered.

Recalculate pooled-pair median speedups, 80 background/order summaries, mean/sample SD, stage sums and position-set reductions. Main pooled medians are stability double/triple 1.94/5.20 and binding 2.04/4.34. Current Supplement 10c instead uses each background's median of three paired ratios; the estimators differ. With resident weights, full-request time includes PDB processing through Top-10 JSON. Binding scores use independently constructed complex/partner graphs. Original GPUs were shared, and no new timing or search job is launched.

Supplement 10 contains stage times, position sets and background speedups. Supplementary Table 1 has 80 displayed rows, backed by 480 raw requests and 240 paired requests. Full-precision replay writes `per_background_statistics.csv`; workbook generation is explained in the figure instructions. The local website belongs to the [user guide](../../USER_GUIDE.md); its existing bounded search must not be described as a fresh execution of the separately measured accelerator. Historical acceleration code is documented in [inference_reference/README.md](inference_reference/README.md).

## Current final figure export

```bash
python reproduce/figures.py --figure 6 --with-supplements --reference-only --output reproduce/figure_output/result-06-reference-20261106
```

This verifies and exports the current sealed PNG/PPTX files under `manuscript_reference/result_06/`. It is final-layout copying, not new plotting or model inference. The archived original builders require `--legacy-generators`; their old panel arrangements do not reconstruct the current final figure. See [the figure instructions](../README.md#original-manuscript-figure-generators).
