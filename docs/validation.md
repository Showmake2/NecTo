GitHub preparation binding, 6 November 2026: [current manuscript metadata and passed low-cost smoke](validation/github_release_preparation_20261106.json). This links the final title/Methods and completed availability statements to the unchanged Results assets and scientific inputs; earlier validation receipts below retain their original manuscript hashes.

Current 6 November manuscript sync: [validation receipt](validation/manuscript_sync_20261106.json). The current contract contains six results, six main figures, ten supplements and Supplementary Table 1. The complete saved-data replay plus final updated paths passed; 164 numerical/source-panel checks passed, and 16 current figure pairs match Word media. Supplementary Table 1 matched all 800 Word cells. Earlier records below retain their dates, input counts and scope.

Current 2 November ordinary-user check: [new-server installation, browser and CLI receipt](validation/user_walkthrough_validation.json). The actual code-model archive was transferred to a second Linux server and installed in a new isolated environment. Browser stability/PPI predictions, explanation exports and 3D contribution views were checked before CLI parity. The temporary application and SSH tunnel were closed after testing.

Current 2 November reviewer walkthrough: [validation receipt](validation/reviewer_walkthrough_validation.json). Actual archives were extracted into a new directory, dependencies installed in a fresh Python environment, and the documented numerical and optional figure routes executed. All six saved-table results, 61 paper checks, 23 final figure pairs and Supplementary Table 1 passed. The [panel map](../reproduce/FIGURE_MAP.md) identifies inputs, output paths, counts and final manuscript numbering. No retraining, new inference or Office rendering was performed.

Current 1 November numerical audit: [validation receipt](validation/paper_alignment_validation.json) (61 printed-paper checks; Results 1-6 saved-data replay).

# Historical manuscript update (1 November 2026)

The current release includes the 31 October Figure 3d/e and Supplements 16/17 plus the corrected Figure 4e cohort. See [paper alignment](paper_alignment.md) for counts and actual validation scope. Earlier receipts below retain their original dates.

# Validation performed for this local release

These checks used the bundled source and the exact manuscript checkpoint. No scientific model was retrained and no full stability/PPI benchmark inference was repeated.

**New-server validation:** a second Linux host with a fresh isolated environment passed the saved-table smoke paths for Results 1–6, installed CLI/web checks, synthetic training-state and fixed-graph checks, and native Figure 1/6 construction. See [the tested scope and repaired PNG portability issue](portability.md#actual-clean-server-check-30-october-2026) and [the new receipt](validation/portability_validation.json). This check reused stage tables and sampled Results 2/3 rather than repeating expensive upstream computations.

| Layer | Actual check |
|---|---|
| Frozen model | Full checkpoint SHA256, 8,150,790 parameters, byte-identical data/features/architecture source seals |
| Inference | 27 CPU tests: actual checkpoint loading, target information removal, conditional energy agreement, grouping/no-op invariance, residue topology, parser and contribution accounting |
| CSV example | Real 1UBQ input; three scored rows and two retained no-op rows; output in `examples/expected_1ubq_cpu.csv` |
| Installed package | Wheel installed with `--no-deps --target` into an empty package directory; imports resolve to that directory from a temporary working directory; CLI scored/noop/NA handling verified |
| Local website | HTTP end-to-end test against that installed wheel: homepage, JavaScript/3Dmol, checkpoint identity, upload, one candidate, CSV export, reconciled explanation and invalid-token rejection; the test service was closed |
| Fixed-graph API | One CPU software-fixture test: explicit graph/source identity, common support, partner isolation, D=I+F+G reconciliation and restored model graph method; not a biological PPI experiment |
| Training | Five protocol/tensor/export tests, plus forward/backward and full optimizer/RNG state recovery smoke; replay was bitwise identical |
| Training metadata | 30 full-table checks, 13 exported file seals; all 1,399,244 members, clusters/parents/aliases, 1,281,209 training weights and the complete 2,400,000-draw schedule |
| Results 1–6 | See the per-result [numerical receipt](../reproduce/validation/reproduction_receipt.json) and [figure/source receipt](../reproduce/validation/figure_and_source_receipt.json) |

The runtime used Python 3.12.3, PyTorch 2.8.0+cu128 and NumPy 1.26.4 on Linux; model and web tests used CPU. The wheel check reused these installed numerical dependencies. It establishes relocation of the packaged code, not a fresh download/install of every dependency or testing on every OS/GPU.

All A1 sampling weights were independently recomputed from the chain clusters (maximum relative difference 7.53e-16). Every 1,000-update window satisfied the source × masking quotas. Scheduled membership is distinguished from an independent audit of the historical training trace.

R2's replay covers 369,093 units and 14 methods, including background SPCC/NDCG, supplementary strata, common-coverage comparisons, missing values and effective-ID hashes. R3 uses saved prediction and label tables with original observation multiplicity. R6 recomputes 480 request records, 240 pairs and 80 condition summaries; these are historical shared-GPU measurements, not a new speed benchmark.

## Re-run software checks

After installing the package and placing the frozen checkpoint:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python training/run.py --smoke
python reproduce/run.py --verify-only
python reproduce/run.py --result all
```

The website smoke starts only its own short-lived loopback service and closes it. The training smoke uses a small synthetic engineering fixture, not the full production run. Full retraining requires the external tensor packs; fresh paper PPI inference also requires the corresponding saved graph, coordinates and mapping contract. Those missing external assets are not supplied by the prediction CSVs.

A separate clean Windows/Python 3.12.14 virtual environment was created, dependencies were installed directly from `reproduce/requirements.txt`, and Results 1–6 all completed with exit code zero. The [clean-environment receipt](validation/clean_reproduction_validation.json) records that run; [the complete package lock](../environments/reproduction-tested-lock.txt) records transitive versions. This installation check covers numerical replay, not fresh installation of the optional original-figure/Office toolchain.


The Result 2 genotype-lineage omission is resolved: all 369,093 unit identities now map to 366,997 distinct genotypes and 597 proteins. The complete inventory check runs in both Result 2 and the smoke route. See the [closure receipt](validation/genotype_lineage_validation.json).
