# Reproduce current manuscript results

The current contract is the **6 November 2026 manuscript**: Results 1-6, Figures 1-6, Supplementary Figures 1-10 and Supplementary Table 1. Start with [REVIEWER_GUIDE.md](../REVIEWER_GUIDE.md) for platform-specific installation and the full walkthrough. [FIGURE_MAP.md](FIGURE_MAP.md) and [panel_map.csv](panel_map.csv) give panel-specific inputs, commands, outputs and expected counts.

Merge the complete code-model and paper-data packages in the same `NecTo/` directory. Run from that root with Python 3.12 and the analysis dependencies:

```bash
python -m pip install -r reproduce/requirements.txt
python reproduce/run.py --verify-only
python reproduce/smoke.py --seed 20261030 --backgrounds 8 --output reproduce/output/reviewer-smoke-20261106
python reproduce/run.py --result all --output reproduce/output/reviewer-full-20261106
python reproduce/verify_paper.py --replay reproduce/output/reviewer-full-20261106
```

The smoke samples complete performance backgrounds for Results 2/3 and uses small saved-stage calculations elsewhere. Full replay recomputes all included numerical summaries. Use a fresh output parent for each run. A single result, for example `python reproduce/run.py --result 4 --output reproduce/output/result-04-review-20261106`, writes its tables inside `result_04/` under the requested parent. Inspect its own receipt; the all-results verifier requires all six results.

The top receipt records the manifest, Word hash, result entries and dependency versions. `verify_paper.py` writes current printed-value/denominator checks and must pass every row. Do not assume that the earlier manuscript's 61 checks or input count describes this version. Do not run Python with `-O`, because validation uses assertions.

| Result | Current numerical content | Primary evidence reused |
|---|---|---|
| [1](result_01/README.md) | Training count/split conservation and proportions | Frozen training-count contract; no retraining |
| [2](result_02/README.md) | Genotype inventory; saved labels/scores to SPCC/NDCG, matched coverage and bootstrap | Consensus labels, raw unit scores, exposure and learning records |
| [3](result_03/README.md) | Binding method metrics, exposure, raw NecTo+FoldX sum, same-weight readout comparisons | Labels and saved predictions/readout scores |
| [4](result_04/README.md) | p53-MDM2 interface matrix, top edges, Ala and anchor substitutions, field decomposition | Frozen structural state terms, wild-type distances and experimental literature records |
| [5](result_05/README.md) | Matched ablation metrics, both NDCG ends, learning curves and 150k mask NLL | Saved ablation predictions/metrics and reconstruction measurements |
| [6](result_06/README.md) | Recorded request times, paired speedups, stage totals, search recovery and table summaries | Existing paired timing/search records; no new GPU measurements |

`current_manuscript.py` provides the new Result 3 readout/fusion, Result 4 case and Result 5 150k reconstruction analyses. Their outputs are inside each section's `current_manuscript/` directory. Some unchanged calculations retain `current_paper/` or legacy-named files; the current panel map assigns their paper role. Earlier source tables are preserved for provenance and are not automatically current claims.

`data/results/manifest.json` seals numerical inputs. `data/results/manuscript_versions.json` binds the current manuscript and embedded final images, while `paper_contract.json` defines the checks. The source manifests retain original and portable code identities. Undefined values remain empty CSV cells / JSON null; missing predictions are never zero-imputed. SPCC, NDCG and exposure strata have their own valid observations and counting units.

The current Figure 3e combines binding-oriented raw scores with unit coefficients and no rescaling. Figure 3f retains the common 256-background / 5,092-observation cohort for the readout comparison. Joint intact-complex log-probability ratio and sitewise pseudolikelihood are distinct quantities. Historical percentile-rank fusion, the Fab-HER2 case and 50k NLL tables remain archived but do not define the current panels.

## Original manuscript figure generators

### Exact current-layout export

```bash
python reproduce/figures.py --figure all --with-supplements --reference-only --output reproduce/figure_output/reviewer-reference-20261106
```

The analysis environment is sufficient. This command verifies and copies **16 PNG/PPTX pairs**: six main figures and ten supplements. Its receipt is `manuscript_reference/receipt.json`. It does not run model inference, replot data or render Office decks. Supplementary Table 1 is a separate workbook, not a figure pair. The [panel map](FIGURE_MAP.md) links its 80 displayed rows to the Result 6 full-precision calculations.

### Archived builders

The older Python/Node builders are retained for source transparency. Calling them requires **`--legacy-generators`**. Their figure layouts, supplement numbering and some analysis choices belong to the earlier manuscript. They must not be described as a reconstruction of the 6 November final figures.

```bash
python -m pip install -r reproduce/requirements-figures.txt
# Optional native supplementary builder dependency:
npm install --prefix reproduce
python reproduce/figures.py --figure 6 --with-supplements --legacy-generators --output reproduce/figure_output/legacy-result-06
```

The Result 6 legacy builder also writes the formula workbook at `result_06/supplement/output/NecTo_Efficiency_Supplementary_Table.xlsx`. `Supplementary table` has 80 display rows, `Background statistics` full-precision values/formulas, and `Raw requests`/`Paired requests` 480/240 records. The companion `NecTo_Efficiency_Background_Statistics.csv` permits value checking without Excel. Current numerical replay produces `result_06/per_background_statistics.csv` independently of Node.

Other archived builders require licensed Arial fonts via `--font-dir /path/to/Arial/fonts` or `NECTO_FONT_DIR`. Windows can use `C:/Windows/Fonts`; fonts are not bundled. Use `npm.cmd` if PowerShell blocks `npm.ps1`. Native PPTX construction is distinct from fresh image rendering. `--render-powerpoint` requires Windows PowerPoint and is optional; stored final PNGs provide the approved appearance.

Retain complete packages rather than extracting only the primary scientific tables. Figure assets, illustrations, templates and historical source tables are independently sealed. [CALCULATION_SOURCES.md](CALCULATION_SOURCES.md) and the section guides state which operations are actual saved-data calculations and which upstream experiments need external assets.
