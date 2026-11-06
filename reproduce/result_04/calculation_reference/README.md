# Historical attribution and percentile-rank fusion calculations

Archived pre-6-November analysis. The current Result 4 is [p53-MDM2](../README.md); current Figure 3e uses raw score addition via `reproduce/current_manuscript.py`. The scripts here retain their original scientific definition and are not the default current-result entry.

`paired_attribution.py` contains the exact `marginal`, `attribution` and `pool_cubes` functions extracted from the frozen production mathematics. Inputs are arrays with axes `(view, environment, component, WT/MUT reversion state)`. It normalises each view on the same reversion cube, pools conditional probabilities with equal view priors, computes log MUT/WT odds, and applies exact three-component Shapley attribution. I, F and G sum to the cycle-first model score. These are dimensionless score attributions, not physical energies. Recomputing the nonlinear attribution for every published prediction requires the original state cubes/common-g1 structures; only the resulting attribution CSVs are bundled.

`recompute_fusion.py` reads the released Result 3 labels and NecTo/FoldX predictions and reconstructs the supplementary fixed 50:50 percentile-rank fusion. It ranks unique candidates within each supplied background, restores label-observation multiplicities, calculates metric-specific common-background SPCC/two NDCGs and 10,000 reference-context bootstrap intervals (seed 20261029). It uses NumPy/pandas, fits no weights and does not run FoldX:

```bash
python reproduce/result_04/calculation_reference/recompute_fusion.py
```

Outputs are placed in its local `output/` directory. This is the independent exact-ddG supplementary cohort; its metric-matched SPCC cohort is 256 backgrounds / 5,095 observations, distinct from historical Figure 4e (I 256/5,092; F+G and Full 257/5,099). The calculation was archived and syntax-checked; the supplied reference summaries and generated figure pipeline are separately validated in the release receipts. The source manifest records original and adapted hashes.

The previous Result 4 path reaggregated five saved physical-allocation repeats. The current `run.py --result 4` instead verifies the p53-MDM2 tables and does not execute that historical analysis. Producing the original FoldX energies still requires licensed FoldX, the exact repaired/repacked WT/MUT structures and original run settings. No FoldX binary, installation, new structure calculation or physical-mechanism validation is supplied by these analysis entries. The model's native canonical field/pair decomposition is also implemented in `src/necto/canonical.py` and the browser explanation code in `src/necto_web/explanation.py`; its graph/score protocol must be checked before applying it to the paper's common-g1 attribution.
