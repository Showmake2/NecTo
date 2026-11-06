# Technical documentation index

The two main entry points are [using NecTo](../USER_GUIDE.md) and [reviewing the manuscript](../REVIEWER_GUIDE.md). Read the technical pages below only as needed.

| Question | Document |
|---|---|
| How do I use the website, CLI or Python interface? | [Usage and input/output definitions](usage.md) |
| What do scores mean, and which PPI graph protocol applies? | [Protocol distinctions](protocols.md), [saved-common-graph API](paper_scoring.md) |
| Which training/test data, splits and sampling rules were used? | [Data and provenance](data.md), [benchmark contracts](../data/benchmarks/README.md) |
| Where can I download the original training and test sources? | [Source downloads and frozen-version notes](DATA_SOURCES.md), [machine-readable links](../data/benchmarks/download_links.json) |
| How were comparison predictions produced? | [Baseline workflows](baselines.md) |
| How do I prepare data, train or restore a checkpoint? | [Training](training.md) |
| Can I check a new server without repeating expensive experiments? | [Low-cost portability check](portability.md) |
| What should successful outputs look like? | [Saved output examples](../reproduce/expected_outputs/README.md) |
| Which input and output corresponds to each paper panel or table? | [Figure and table map](../reproduce/FIGURE_MAP.md), [machine-readable map](../reproduce/panel_map.csv) |
| Which checks actually ran? | [Validation record](validation.md), [clean-server receipt](validation/portability_validation.json) |
| How are the release files divided? | [Distribution layout](distribution.md) |

Generated `result_01` through `result_06` outputs follow the current manuscript. Some preserved input/example directories retain historical assignments, notably the prior `result_04` case. The current figure map resolves these roles and the `current_20261106/` addendum. Frozen inputs, saved examples and newly generated outputs have distinct roles; do not replace references with a new run's output.

Historical source locations in the provenance manifests use reversible UTF-8 percent-encoded `evidence://` identifiers. They identify author-side evidence rather than files required on a reader's machine. Runtime paths are repository-relative and use ASCII names. [Finalisation changes](validation/finalization_changes.json) records file renames and English display/log text changes; numerical cells, scientific identifiers and original-source hashes are retained.

Machine-readable verification records are grouped in `validation/`. Historical receipts retain the file names and hashes tested at the time; finalisation records explain earlier naming changes and alias consolidation. The current numerical manifest records the complete input count, including the current manuscript addendum, generalization/paired analyses and complete Result 2 genotype mapping. Use the manifest itself for file identities and sizes.

Naming conventions: lower-case descriptive `snake_case` for scripts and data tables, `result_01` through `result_06` for manuscript sections, and explicit `reference_`, `supplement_` or `expected_` prefixes for file roles. Standard entry documents retain their conventional uppercase names. Frozen experiment IDs, checkpoint steps and cohort identifiers remain where they identify a scientific protocol, rather than a draft version.

The [final release audit](validation/finalization_validation.json) records path, manifest, runtime and template-render checks after cleanup.
