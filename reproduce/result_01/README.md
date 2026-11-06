# Result 1: Learning explicit residue interactions

Current manuscript: 6 November 2026. This section covers **Figure 1**. Use [the panel map](../FIGURE_MAP.md#result-1) for exact primary inputs, output paths and counting units.

## Run this result

From the merged `NecTo/` repository root, after [analysis-environment setup](../../REVIEWER_GUIDE.md#2-create-the-analysis-environment):

```bash
python reproduce/run.py --result 1 --output reproduce/output/result-01-review-20261106
```

The requested path is an output parent. Files for this section are under `result_01/` inside it. Inspect the new parent `reproduction_receipt.json` and section receipt; the all-results verifier requires a complete six-result run. Use a fresh parent for each run and retain both required packages even for one result.

Primary output paths relative to this section's directory:

- `training_composition.csv`
- `current_manuscript/figure_1a_heatmap.csv`
- `receipt.json`

## Calculation details

Input: `data/results/result_01/training_contract.json`. Recompute 1,281,209 training inputs + 1,280 monitoring inputs + 116,755 quarantined inputs = 1,399,244 deduplicated structural inputs. PDB 372,411, PLINDER 54,434, AFDB 344,243 and Teddymer 510,121 sum to the training total. Source abundance differs from sampling quotas and equal masking-task shares. Figure 1a now illustrates complex-context coupling changes for 1N8Z B:D102, while b/c describe training and representation. `current_manuscript/figure_1a_heatmap.csv` re-exports and checks the eight-neighbour x 20-amino-acid numerical heatmap, including the zero wild-type D column. The current final illustration is supplied as a sealed figure asset; replay does not reconstruct molecular artwork or train the model.

## Current final figure export

```bash
python reproduce/figures.py --figure 1 --with-supplements --reference-only --output reproduce/figure_output/result-01-reference-20261106
```

This verifies and exports the current sealed PNG/PPTX files under `manuscript_reference/result_01/`. It is final-layout copying, not new plotting or model inference. The archived original builders require `--legacy-generators`; their old panel arrangements do not reconstruct the current final figure. See [the figure instructions](../README.md#original-manuscript-figure-generators).
