# Saved output examples and current outputs

The existing tables and plots in this directory were produced by earlier author-side runs. Their manifest records those exact files and original receipts. They are examples, not evidence that a reader's new command passed.

| Section | Existing example | Current use |
|---|---|---|
| 1 | [Training composition](result_01/training_composition.csv) | Unchanged count/split summary |
| 2 | [Main summary](result_02/main_summary.csv) and [genotype totals](result_02/genotype_inventory_totals.csv) | Unchanged benchmark/inventory contract; new run uses `genotype_inventory/inventory_totals.csv` |
| 3 | [Weighted summary](result_03/weighted_summary.csv) | Unchanged broad method metric; new readout/fusion tables are generated under `result_03/current_manuscript/` |
| 4 | [Historical matched summary](result_04/matched_background_summary.csv) | Historical Fab-HER2/attribution output; not the current p53-MDM2 Result 4 |
| 5 | [Ablation summary](result_05/ablation_summary.csv) | Existing background comparison; current 150k NLL is generated under `result_05/current_manuscript/` |
| 6 | [Paired speedup summary](result_06/paired_speedup_summary.csv) | Unchanged recorded timing summary |

Use [the current figure map](../FIGURE_MAP.md) for all current outputs, including Result 4 `p53_interface_matrix.csv`, `p53_top20.csv`, `p53_sites.csv`, `anchor_states.csv` and `p53_audit.json`; Result 3 readout/fusion tables; and Result 5 `nll_150k.csv`/audit. Do not compare current p53 outputs with the old eight-observation Fab-HER2 case or current 150k NLL with the archived 50k example.

Smoke performance subsets for Results 2/3 are compared to their matching per-background references, not complete-dataset means. Current section receipts identify the checks actually performed. A full replay followed by the current paper verifier is required for the complete printed-paper gate. Finite/NA states, identities and numerical tables establish agreement; cross-platform PNG byte equality is not a numerical test. Final manuscript layout copying is a separate route.

## Current addendum examples

Once available in the complete package, the current saved examples are:

- [Readout summary](current_20261106/result_03/readout_summary.csv) and [prediction correlation](current_20261106/result_03/correlation_summary.csv).
- [p53-MDM2 audit](current_20261106/result_04/p53_audit.json) and [12-site table](current_20261106/result_04/p53_sites.csv).
- [150k NLL](current_20261106/result_05/nll_150k.csv) and [both-end NDCG changes](current_20261106/result_05/ablation_dual_ndcg.csv).

These files are author-side examples under the current contract. Fresh calculations and their receipts still belong in the reader's requested output directory.
