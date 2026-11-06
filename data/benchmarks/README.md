# Benchmark contracts

[contracts.json](contracts.json) separates the current Results 2–6 cohorts and metrics. Its `R4` is the current p53-MDM2 case; `historical_R4` preserves the earlier component-cohort contract with its original counts. [Source entry points and availability gaps](sources.json), [verified download links](download_links.json) and [the source guide](../../docs/DATA_SOURCES.md) identify required original inputs. Actual saved result CSVs live in [../results/](../results/); they are referenced, without duplicate prediction copies.

`stability_background_definitions.csv` contains 1,452 main and three supplementary backgrounds. Respect `scope`. This is not a complete variant member roster.

R3 starts with 5,400 physical binding-ΔΔG observations. Current Figure 3e/f uses a shared 256-background / 5,092-observation cohort for raw-score fusion and same-model readout comparisons. The full-score SPCC is 0.417 and the unit-weight raw NecTo+FoldX sum gives 0.459. Current R4 covers 12 p53 Ala substitutions, 85 MDM2 residues and 338 active model edges; inactive edges and experimental ND remain explicit. The older Fab-HER2/component analysis and percentile-rank fusion are historical inputs, with current ownership defined by the panel map. R6 uses a separate partner-graph reconstruction protocol. These counts and protocols are not interchangeable.

Recompute supported statistics from the repository root with `python reproduce/run.py --result all`. This reads saved data; it does not retrieve all input structures, retrain NecTo, or invoke external baselines.
