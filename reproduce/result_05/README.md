# Result 5: Training and model ablations

Current manuscript: 6 November 2026. This section covers **Figure 5 and Supplementary Figures 8-9**. Use [the panel map](../FIGURE_MAP.md#result-5) for exact primary inputs, output paths and counting units.

## Run this result

From the merged `NecTo/` repository root, after [analysis-environment setup](../../REVIEWER_GUIDE.md#2-create-the-analysis-environment):

```bash
python reproduce/run.py --result 5 --output reproduce/output/result-05-review-20261106
```

The requested path is an output parent. Files for this section are under `result_05/` inside it. Inspect the new parent `reproduction_receipt.json` and section receipt; the all-results verifier requires a complete six-result run. Use a fresh parent for each run and retain both required packages even for one result.

Primary output paths relative to this section's directory:

- `ablation_summary.csv`
- `current_manuscript/ablation_dual_ndcg.csv`
- `current_manuscript/nll_150k.csv`
- `current_manuscript/nll_150k_audit.json`
- `receipt.json`

## Calculation details

Existing matched predictions and learning measurements live under `data/results/result_05/`; current 150k reconstruction inputs are under `data/results/current_20261106/nll_150k/`. The runner retains 12,744 matched background comparisons (12 conditions x [805 stability + 257 binding backgrounds]), including points outside the +/-0.30 display range. Retraining after component removal differs from disabling exposure/packing terms with fixed weights. Source/mask trajectories use random seed 42 and are not independent training replicates.

Figure 5c now reports favourable-end NDCG changes for stability and binding, not the former feature-effect view. Source Data and Supplement 8d retain the unfavourable ends. Current Figure 5d uses **150,000 updates**, replacing the archived 50k NLL table. `current_manuscript/nll_150k.csv` contains 20 training-mask/evaluation-mask aggregates. The frozen evaluation pool has 763 structures x four masks x five models = 15,260 per-structure records. The plotted source-equal aggregation uses AFDB 258 + PLINDER 187 + Teddymer 317 = 762 structures. The one PDB structure is retained for per-item validation and excluded from that main mean. `nll_150k_audit.json` records the counts and cluster/source weighting. Delta NLL subtracts Mixed under the same evaluation mask. No NLL forward pass is rerun.

Supplement 8 covers training-data/representation trajectories and unfavourable-end ranking. Supplement 9 covers masking trajectories and observation-weighted versus equal-background endpoints. The separately evaluated 150k fixed reference (binding SPCC 0.415985) differs from the saved learning-curve endpoint (0.414494); use the relevant comparison rather than replacing one with the other. Both task-specific NDCG tails and their directions are retained.

## Current final figure export

```bash
python reproduce/figures.py --figure 5 --with-supplements --reference-only --output reproduce/figure_output/result-05-reference-20261106
```

This verifies and exports the current sealed PNG/PPTX files under `manuscript_reference/result_05/`. It is final-layout copying, not new plotting or model inference. The archived original builders require `--legacy-generators`; their old panel arrangements do not reconstruct the current final figure. See [the figure instructions](../README.md#original-manuscript-figure-generators).
