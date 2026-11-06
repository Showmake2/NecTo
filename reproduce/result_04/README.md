# Result 4: p53-MDM2 residue-level interpretation

Current manuscript: 6 November 2026. This section covers **Figure 4 and Supplementary Figure 7**. Use [the panel map](../FIGURE_MAP.md#result-4) for exact primary inputs, output paths and counting units.

## Run this result

From the merged `NecTo/` repository root, after [analysis-environment setup](../../REVIEWER_GUIDE.md#2-create-the-analysis-environment):

```bash
python reproduce/run.py --result 4 --output reproduce/output/result-04-review-20261106
```

The requested path is an output parent. Files for this section are under `result_04/` inside it. Inspect the new parent `reproduction_receipt.json` and section receipt; the all-results verifier requires a complete six-result run. Use a fresh parent for each run and retain both required packages even for one result.

Primary output paths relative to this section's directory:

- `current_manuscript/p53_interface_matrix.csv`
- `current_manuscript/p53_top20.csv`
- `current_manuscript/p53_sites.csv`
- `current_manuscript/anchor_states.csv`
- `current_manuscript/anchor_field_components.csv`
- `current_manuscript/p53_audit.json`
- `receipt.json`

## Calculation details

Current Result 4 is the p53-MDM2 interpretation study. Inputs are under `data/results/current_20261106/p53_mdm2/`; the prior Fab-HER2 case and physical-allocation comparison remain historical data and are not the current Figure 4.

The light calculation exports `current_manuscript/p53_interface_matrix.csv` (12 x 85 = 1,020 possible pairs, preserving inactive edges as NA), `p53_top20.csv` (20 edges), `p53_sites.csv` (12 Ala substitutions), `anchor_states.csv` (40 candidate states at F19/W23), and `p53_audit.json`. There are 338 active model edges; the top 20 absolute coupling changes involve 14 MDM2 residues. Nine pairs belong to both the closest-distance top 20 and largest-|coupling-change| top 20.

Check the highlighted contacts: W23A-G58 distance 3.49 angstrom and coupling change -2.70; F19A-G58 3.72 angstrom and -0.03; W23A-L54 +0.46. The F19L interface/local-field changes are +1.68/-4.34 and final score -4.40; W23L totals -10.89. The 12-site experimental table preserves ND for F19A/W23A instead of inventing finite affinities. L26A and L22A KD ratios are approximately 61 and 11. Literature evidence from different peptide constructs remains labelled separately.

Supplement 7 shows the full edge matrix, distance/coupling rank overlap and complex-minus-masked-reference field decomposition. These are saved-state term calculations and structural-distance records. The script does not generate new state encodings, molecular structures or experimental affinities.

## Current final figure export

```bash
python reproduce/figures.py --figure 4 --with-supplements --reference-only --output reproduce/figure_output/result-04-reference-20261106
```

This verifies and exports the current sealed PNG/PPTX files under `manuscript_reference/result_04/`. It is final-layout copying, not new plotting or model inference. The archived original builders require `--legacy-generators`; their old panel arrangements do not reconstruct the current final figure. See [the figure instructions](../README.md#original-manuscript-figure-generators).
