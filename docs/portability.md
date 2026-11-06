# Historical manuscript update (31 October)

The historical 31 October version included Figure 3d/e and Supplements 16/17 plus the then-corrected Figure 4e cohort. The current 6 November contract and figure numbering are in the reviewer guide and paper alignment; the validation below keeps its original scope. See [paper alignment](paper_alignment.md) for counts and actual validation scope. Earlier receipts below retain their original dates.

# Check a new server without repeating expensive experiments

Use existing stage tables as the handoff between expensive experiments and manuscript calculations. A pipeline check establishes that the selected code executes on those inputs and agrees with frozen outputs. It does not regenerate every upstream prediction, checkpoint, structure or timing record.

## Minimal analysis environment

Merge `NecTo-code-model.zip` and `NecTo-paper-data.zip` into the same `NecTo/` directory. Python 3.12 was tested. On Linux:

```bash
python3 -m venv .venv-review
.venv-review/bin/python -m pip install -r reproduce/requirements.txt
.venv-review/bin/python reproduce/smoke.py --seed 20261030 --backgrounds 8 --output reproduce/output/server-check
```

On Windows, use `.venv-review\Scripts\python.exe`. The environment must be separate from unrelated projects. CPU execution is sufficient; analysis needs neither PyTorch nor FoldX. Use a new output directory on each run. An absolute script path also works from outside the checkout; inputs resolve relative to the script.

The smoke verifies every file listed in the numerical input manifest and the supplied saved-output examples. It samples **complete backgrounds**, not rows within a background, so SPCC/NDCG denominators remain meaningful. Change `--seed` for an additional sample; a different sample does not have to give the full-data weighted average.

## Stage inputs and expected outputs

| Result | Reused stage input | Executed check | Expected output |
|---|---|---|---|
| 1 | Training counts and task contract | Existing count/proportion calculation and count conservation | `result_01/training_composition.csv`; 1,281,209 training inputs |
| 2 | Frozen unit labels and 14 methods' scores | Eight randomly chosen complete backgrounds; shared metric functions; finite masks and effective-ID hashes | `result_02/sample_comparisons.csv`, `effective_ids.csv`; expected/observed n, SPCC and NDCG |
| 3 | Frozen exact labels and 16 methods' predictions | Eight randomly chosen complete backgrounds; shared metric functions; censoring, repeated observations and missing scores retained | `result_03/sample_comparisons.csv`, `sample_coverage.csv`; SPCC and both NDCG tails |
| 4 | Saved I/F/G allocations and FoldX residue repeats | Existing score-closure, association and mean/SD calculations; comparison with saved output tables | `result_04/matched_background_summary.csv`, `foldx_key_residue_mean_sd.csv` |
| 5 | Saved matched-background ablation metrics and NLL tables | Existing weighted aggregation and NLL differences; no retraining | `result_05/ablation_summary.csv`, `saved_NLL_50k.csv` |
| 6 | 480 stored requests and 240 matched pairs | Existing timing/statistical aggregation; no new hardware timing | `result_06/paired_speedup_summary.csv`, `per_background_statistics.csv` |

Every result writes a `receipt.json`; the top-level `smoke_receipt.json` records status, seed, sampled IDs, dependency versions, errors and checks performed. `report.md` is the readable index. A nonzero process exit or a failed section requires inspection; a plot or output file alone does not establish success.

[Saved output examples](../reproduce/expected_outputs/README.md) contain 15 existing tables/analysis plots copied from the completed author-side replay, with hashes and provenance. These examples do not replace newly generated receipts. The sample comparisons use each section's original background references; the complete examples illustrate full-section outputs.

## Additional routes and their requirements

| Route | Small check / entry | Extra requirements and scope |
|---|---|---|
| Model inference | The bundled 1UBQ command in [USER_GUIDE.md](../USER_GUIDE.md) | Install NecTo/PyTorch and use the frozen checkpoint. Expect three `scored` and two `noop` rows; reference scores are in `examples/expected_1ubq_cpu.csv`. Small FP32 platform differences may occur. |
| Local website | `python -m unittest discover -s tests -p test_web_smoke.py -v` after installing NecTo | Starts and closes its own loopback service; checks real upload, one candidate, contribution reconciliation and export. No public server is needed. |
| Training implementation | `python training/run.py --smoke` | Small synthetic CPU forward/backward and optimizer/RNG recovery test; full training needs the external tensor packs and full resource plan. |
| Original manuscript figures | [figures.py](../reproduce/README.md#original-manuscript-figure-generators) | Install figure requirements. Figures 2–5 require licensed Arial files; native PPT rendering needs a compatible renderer. Result 6's supplementary builder additionally needs Node/pptxgenjs. Tables and analysis plots do not require these. |
| Comparison methods | Supplied prediction CSVs and [workflow descriptions](baselines.md) | No compared model is executed by this check. Regenerating its predictions additionally requires that method's environment, weights, inputs and applicable licence. |
| Full attribution or timing generation | [Calculation source index](../reproduce/CALCULATION_SOURCES.md) | Full saved state cubes/common graphs or the exact 40-background timing fixtures remain external. Saved stage tables allow downstream checks without those expensive stages. |

The default `smoke.py` command never starts the optional model, website, training or figure checks. Select those routes separately when they are in scope. A successful sampled check is evidence for the tested execution paths and data subset, not a claim that all optional environments or upstream computations were rerun.

## Actual clean-server check (30 October 2026)

The release archives were transferred to a second Linux server, verified and extracted into a new directory. A fresh Python 3.12.3 virtual environment with `include-system-site-packages = false` installed the analysis, figure and CPU model dependencies. Commands ran from outside the checkout with no inherited `PYTHONPATH`; NecTo imported from the new environment's `site-packages`.

- All six saved-table smoke paths passed, including 99 numerical input seals and 15 saved-output examples. Results 2 and 3 each used eight randomly selected complete backgrounds, with all 14 and 16 supplied methods respectively.
- The 1UBQ CLI output matched the five existing reference rows exactly (three scores, two no-op rows; maximum score difference 0). The real loopback HTTP test passed upload, scoring, explanation and export. The synthetic training-state recovery and fixed-graph API checks also passed.
- Original Figures 1 and 6 built native editable decks on Linux. Figure 1 exposed platform-dependent PNG compression bytes; the repaired mapper verified all 21 illustrations using exact file hashes or exact decoded pixels. A deliberately changed pixel was rejected. No image-content tolerance was introduced.
- Original Figures 2–5, supplementary builders and Office rendering were not rerun in this check. Their font, Node and renderer requirements remain as documented above. No full training, full benchmark inference or new timing experiment was run.

The [machine-readable receipt](validation/portability_validation.json) records sample identities, comparisons, scope and the hashes of the checked code. The [tested dependency inventory](../environments/portability-linux-tested.txt) records installed versions; it is an inventory, not a universal installation command. This verifies one clean Linux deployment in addition to the earlier Windows replay, not every possible server configuration.
