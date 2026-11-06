# Frozen evidence for the current Results 1-6

The current contract is the 6 November 2026 manuscript. Follow [the reproduction guide](../../reproduce/README.md) and [the figure map](../../reproduce/FIGURE_MAP.md).

| Directory | Evidence |
|---|---|
| `result_01` | Training-input and split contract |
| `result_02` | Stability unit scores/labels, genotype mapping, backgrounds, source memberships, exposure and learning measurements |
| `result_03` | Binding labels, baseline/NecTo scores and unchanged metric/exposure references |
| `result_04` | Preserved historical attribution/Fab-HER2/FoldX analyses; some component sensitivity references are reused by current Result 3 |
| `result_05` | Matched ablation backgrounds, ranking metrics and saved learning/reconstruction measurements |
| `result_06` | Recorded request times, paired requests and search-recovery audit |
| `current_20261106/ppi_readouts` | Current raw-score fusion and same-weight scoring comparisons |
| `current_20261106/p53_mdm2` | Current Result 4 interpretation inputs |
| `current_20261106/nll_150k` | Current Figure 5d reconstruction inputs at 150,000 updates |

The input manifest seals numerical files. `manuscript_versions.json` identifies the current Word and its selected final figures; `paper_contract.json` identifies current printed-value/denominator checks. New outputs are written separately under the selected replay directory. Source/reference filenames with older panel numbers do not assign their current manuscript role; the map does.

Original byte identities and portable source seals remain traceable. Operational historical locations may be replaced with nonresolving `evidence://` provenance labels, which are not runtime dependencies. Undefined metric cells, raw score statuses, source memberships and experimental observation multiplicity are retained. Literature ND and inactive p53 graph pairs are explicit. Existing source terms/predictions/NLL/timing records are not new forward passes or experimental measurements.
