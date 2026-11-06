---
name: necto-reproduce
description: Reproduce current NecTo manuscript Results 1-6 from frozen predictions and stage records, check numerical claims and coverage, and report evidence. Use for full or selected-result replay and current figure export.
---

# Reproduce NecTo manuscript results

Help a reviewer run the same calculations available in the manual guide. Default to the low-cost `reproduce/smoke.py` route for a new server or unspecified pipeline check. Run complete replay only when requested. Never start new model inference, training or timing as a hidden prerequisite.

## Resolve the current version

Locate the merged NecTo repository and read `REVIEWER_GUIDE.md`, `reproduce/README.md`, `docs/paper_alignment.md`, `reproduce/FIGURE_MAP.md` and the selected result README. The current contract is the **6 November 2026 manuscript**, with six main figures, ten supplements and Supplementary Table 1. Read the current input/check counts from manifests and fresh receipts, not old hard-coded values or historical validation records.

Keep the complete code-model and paper-data archives merged into one root. The complete manifest is verified even for a selected result. Numerical replay requires NumPy/pandas/Matplotlib, not comparison-model installations, FoldX, a GPU, training data or model weights.

## Choose the requested route

| Request | Route |
|---|---|
| New-server or low-cost pipeline check | `python reproduce/smoke.py --seed 20261030 --backgrounds 8 --output reproduce/output/review-<timestamp>` |
| Complete numerical replay | `python reproduce/run.py --result all --output reproduce/output/review-<timestamp>`, then `python reproduce/verify_paper.py --replay <same-output>` |
| One numerical result | `run.py --result N`, N=1-6; inspect that result's receipt; do not run the all-results verifier |
| Current final figure files | `python reproduce/figures.py --figure all --with-supplements --reference-only --output reproduce/figure_output/review-<timestamp>` |
| Archived builders explicitly requested | Read figure dependencies, then use `--legacy-generators`; label the layouts historical |
| New predictions | `USER_GUIDE.md`, `docs/usage.md` and the declared PPI API contract; separate inference scope |

Use a real timestamp and a new output parent. Use the documented platform-specific isolated environment; do not alter unrelated environments. Run Python normally, not `-O`. Wait for completion and inspect the new receipts, actual files, finite/NA masks and numerical tolerances. A checksum pass or an archived receipt is not a completed run.

The smoke samples full metric backgrounds in Results 2/3 while checking the complete 369,093-unit genotype inventory (366,997 genotypes / 597 proteins). Do not compare a sampled mean with the full benchmark mean. Other sections reuse small saved-stage calculations. Report sampled IDs and seed. A successful smoke does not automatically authorise full replay.

## Preserve the scientific contract

- Preserve labels, scores, source membership, repeated observations, censoring, eligible counts and missing values. SPCC and NDCG eligibility differ.
- Use the frozen checkpoint/data/graph/readout contract. The browser partner-regraph mode is distinct from the benchmark's fixed-neighbour partner references.
- Current Figure 3e adds binding-oriented raw NecTo and FoldX scores with unit weights and no rescaling. Do not substitute archived percentile-rank fusion. Figure 3e/f share 256 backgrounds / 5,092 observations; this is distinct from the broader 0.416 benchmark cohort.
- Joint intact-complex Potts log-ratio is not sitewise pseudolikelihood. Preserve the five readout definitions in Figure 3f.
- Current Result 4 is p53-MDM2: preserve inactive edges as NA, experimental ND, 12 Ala substitutions, 338 active edges and the anchor-state decomposition. The older Fab-HER2 case is historical.
- Current Figure 5d uses saved 150k NLL with its declared cluster/source weighting and 762 plotted structures. The archived 50k table does not reproduce it.
- Result 6 aggregates recorded timing/search measurements; it does not measure the reviewer's hardware or execute the browser's search. Keep pooled-pair and per-background speedups distinct.
- Reference export copies 16 sealed PNG/PPTX pairs and writes `manuscript_reference/receipt.json`; it is not new data plotting or Office rendering. Table 1 is a separate workbook. Archived generators have historical layouts.

If a command fails, preserve its log/partial outputs and investigate the concrete dependency or asset failure. Do not alter scientific values, eligibility, tolerances or reference files to make it pass. Explain any legitimate software fix and rerun to a fresh output directory.

## Report the actual evidence

Write `review_report.md` in the requested output directory. Include execution date, interpreter/dependencies, exact commands, input-manifest hash and verified count; requested sections; expected/observed values and denominators; passed/failed/incomplete/skipped status; numerical differences/tolerances; and paths to new receipts/tables. Use `panel_map.csv` to connect requested panels with primary inputs and output files.

Distinguish recalculated values from reused labels, predictions, structural state terms, reconstruction records, timings and artwork. Read the actual number of paper checks from `paper_verification.json` and require all current checks to pass after a full run. Do not use historical clean-server validation to certify newly changed code. Leave authoritative input/reference tables unchanged and give the reviewer the same manual command used.
