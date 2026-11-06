# Reproduce the NecTo manuscript

This guide follows the **6 November 2026 manuscript**: six Results sections, six main figures, ten supplementary figures and Supplementary Table 1. The current figure/table index is [FIGURE_MAP.md](reproduce/FIGURE_MAP.md), with a machine-readable [panel map](reproduce/panel_map.csv). Earlier validation records retain their original dates and contracts.

## 1. Merge the required packages

Download the matching files from [release v1.0.0](https://github.com/Showmake2/NecTo/releases/tag/v1.0.0):

| Download | Required for this route? |
|---|---|
| [NecTo-code-model.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-code-model.zip) | Yes: analysis scripts, environment requirements and documentation |
| [NecTo-paper-data.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-paper-data.zip) | Yes: frozen manuscript inputs and final figure assets |
| [NecTo-training-metadata.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-training-metadata.zip) | Optional: complete training-membership, split and sampling metadata; no full coordinate/tensor packs |
| [manifest.json](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/manifest.json) | Recommended: package/member sizes and SHA256 checksums |

The repository remains private during prepublication preparation, so download access requires an authorised GitHub account until public release. A Git clone or GitHub's automatic source archive does not contain the checkpoint and large data packages. Use the release assets above even when starting from a clone.

Extract code-model and paper-data into the **same parent directory**, allowing their contents to merge into one `NecTo/` root. From the folder containing the downloaded ZIPs:

```bash
python3 -m zipfile -e NecTo-code-model.zip .
python3 -m zipfile -e NecTo-paper-data.zip .
# Optional: inspect complete training metadata.
python3 -m zipfile -e NecTo-training-metadata.zip .
cd NecTo
```

Use `py -3` instead of `python3` on Windows. Each ZIP already starts with `NecTo/`; extracting inside an existing `NecTo/` creates the wrong nested path. For a clone named `NecTo`, extract into its parent. Neither required archive alone contains the complete reproduction inputs. Ordinary prediction uses the smaller code-model package and [USER_GUIDE.md](USER_GUIDE.md); this reviewer route does not require model inference. [DATA_SOURCES.md](docs/DATA_SOURCES.md) links all training/test sources and identifies historical versions; use the released frozen tables for the manuscript counts.

Open a terminal in the merged `NecTo/` root. It must contain `pyproject.toml`, `reproduce/run.py`, `data/results/manifest.json` and `data/results/current_20261106/`. Retain the complete paper-data package for single-result runs too: the manifest checks the complete frozen input set, and the PPI analyses reuse common tables.

## 2. Create the analysis environment

The tested analysis interpreter is Python 3.12. In Windows PowerShell:

```powershell
py -3.12 -m venv .venv-review
& .\.venv-review\Scripts\python.exe -m pip install -r reproduce/requirements.txt
& .\.venv-review\Scripts\python.exe reproduce/run.py --verify-only
```

For later commands on Windows, replace `python` with `& .\.venv-review\Scripts\python.exe`; activation is not required. On Linux/macOS:

```bash
python3.12 -m venv .venv-review
source .venv-review/bin/activate
python -m pip install -r reproduce/requirements.txt
python reproduce/run.py --verify-only
```

Use `python3` for environment creation if it is your Python 3.12 interpreter. All commands below start in the repository root. Verification prints the number of frozen inputs checked; compare it with the current manifest, not an older receipt. A checksum pass establishes file integrity, while the calculations below establish numerical agreement. Missing files or hash failures require the matching package; do not change reference values to obtain a pass.

## 3. Start with the low-cost check

```bash
python reproduce/smoke.py --seed 20261030 --backgrounds 8 --output reproduce/output/reviewer-smoke-20261106
```

Use a new output directory for each run. Inspect its `smoke_receipt.json` and requested section receipts. Results 2/3 performance checks sample complete backgrounds; the other sections reuse small saved-stage tables. The complete Result 2 genotype inventory is checked even when its performance subset is sampled. A sampled aggregate is not expected to equal the complete benchmark mean. This route does not launch training, new model inference or GPU timing.

## 4. Recompute all current numerical results

```bash
python reproduce/run.py --result all --output reproduce/output/reviewer-full-20261106
python reproduce/verify_paper.py --replay reproduce/output/reviewer-full-20261106
```

The output parent contains `result_01/` through `result_06/`, `reproduction_receipt.json`, `paper_claim_checks.csv` and `paper_verification.json`. Every current printed-paper check must pass. Read the actual check count from the current contract/receipt; older records of 61 checks describe the earlier manuscript. Inspect finite/NA masks, denominators and tolerances as well as exit status.

`reproduce/current_manuscript.py` supplies the updated PPI readout comparisons, p53-MDM2 case and 150k NLL analysis. `run.py` calls it for the relevant sections and writes these outputs inside each section's `current_manuscript/` subdirectory. Existing prediction/label tables, structural state outputs and training measurements remain inputs; no upstream prediction or NLL forward pass is claimed.

For one section, for example:

```bash
python reproduce/run.py --result 4 --output reproduce/output/result-04-review-20261106
```

Its files are nested under `result_04/` inside that parent. Inspect that section's new receipt and tables. The all-results `verify_paper.py` requires a complete Results 1-6 run; do not pass it a smoke or single-result directory. Run Python normally, without `-O`, because the calculation uses assertion-backed integrity/parity checks.

## 5. Match the outputs to the paper

| Section | Current paper items | Main checks |
|---|---|---|
| [Result 1](reproduce/result_01/README.md) | Figure 1 | 1,281,209 training inputs; source and split conservation; task/architecture illustration |
| [Result 2](reproduce/result_02/README.md) | Figure 2; Supplements 1-2 | 366,997 genotypes / 597 proteins; 369,093 endpoint units; NecTo SPCC 0.654 and NDCG 0.869 |
| [Result 3](reproduce/result_03/README.md) | Figure 3; Supplements 3-6 | 5,400 label observations; valid SPCC 257 backgrounds / 5,099 observations; raw-score fusion and same-weight readout comparisons on 256 / 5,092 |
| [Result 4](reproduce/result_04/README.md) | Figure 4; Supplement 7 | p53-MDM2: 12 Ala substitutions, 85 receptor residues, 338 active model edges, top 20 edges / 14 receptor partners |
| [Result 5](reproduce/result_05/README.md) | Figure 5; Supplements 8-9 | Retrained/fixed-weight ablations; favourable/unfavourable NDCG; 150k NLL under four masks, 762 plotted structures |
| [Result 6](reproduce/result_06/README.md) | Figure 6; Supplement 10; Supplementary Table 1 | 480 requests / 240 pairs / 80 groups; complete Top-10 recovery; pooled median speedups 1.94/5.20/2.04/4.34 |

The [figure map](reproduce/FIGURE_MAP.md) names the primary input files, exact output paths, counting units and calculation route for every panel/table. Source-group and output filenames may retain historical numbers; the mapping, current contract and figure index determine their current paper role.

## 6. Export the current figure layouts

```bash
python reproduce/figures.py --figure all --with-supplements --reference-only --output reproduce/figure_output/reviewer-reference-20261106
```

Expected output: `manuscript_reference/receipt.json`, **16 PNG/PPTX pairs** (six main figures and ten supplements), under `manuscript_reference/result_01/` through `result_06/`. The command verifies and copies the sealed current layouts; it is not new plotting, model inference or Office rendering. It does not export Supplementary Table 1. The data-driven numerical outputs are generated by `run.py`; [the figure instructions](reproduce/README.md#original-manuscript-figure-generators) distinguish those outputs from final artwork and the archived original builders.

Archived original figure generators require the explicit `--legacy-generators` flag and optional plotting/rendering dependencies. Their historical panel arrangements and numbering do not reconstruct the current manuscript. Use the reference export above for the final assembled layouts and the figure map for current source-table calculations.

### Optional agent-assisted reproduction

An agent can read [skills/necto-reproduce/SKILL.md](skills/necto-reproduce/SKILL.md) directly; no special plugin is needed. A reviewer can request:

> Read `skills/necto-reproduce/SKILL.md` and `reproduce/FIGURE_MAP.md`. Use the current 6 November manuscript contract. Create an isolated analysis environment and run the documented low-cost check in a new output directory. Report requested sections, commands, exact inputs, expected/observed counts and numerical outputs. Do not start model inference, training or timing. Use full replay or legacy builders only if requested.

For complete numerical reproduction, request `run.py --result all` and then `verify_paper.py` on that same output. For one result, inspect that section's receipt instead.

## 7. Interpretation and provenance

SPCC requires more than two effective observations and nonconstant labels/predictions. NDCG has its own finite-value/tie rules. Keep observation multiplicity, source memberships and missing scores. The broad method comparison gives NecTo SPCC 0.416 on its valid cohort; Figure 3e/f use the shared 256-background / 5,092-observation cohort, where NecTo SPCC is 0.417. Figure 3e adds binding-oriented **raw NecTo and FoldX scores with unit weights and no rescaling**, giving 0.459. The earlier percentile-rank fusion is a historical analysis, not the current panel.

Figure 3f distinguishes interface-only, intact-complex joint Potts log-ratio, independently regraphed C-A-B, I+F and full I+F+G. Joint Potts log-ratio is not a sum of sitewise pseudolikelihood scores. Result 4 is now the p53-MDM2 case; the prior Fab-HER2 case remains historical evidence and must not be reported as the current Result 4.

The checkpoint SHA256 is `459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434`. Numerical replay does not load it. [Paper alignment](docs/paper_alignment.md), [data provenance](docs/data.md), [comparison workflows](docs/baselines.md), [protocol definitions](docs/protocols.md) and [calculation sources](reproduce/CALCULATION_SOURCES.md) identify reused upstream evidence. Full training tensors, inference structures/graphs and timing hardware are separate requirements.

[Validation records](docs/validation.md) retain their dates and tested scopes. Current numerical and figure receipts must come from the reader's new output directory. Earlier Windows/Linux checks do not automatically validate changed code or new scientific claims. Repository and release access remains private until publication is finalised.

The [6 November validation receipt](docs/validation/manuscript_sync_20261106.json) records the current saved-data replay, current panel checks, smoke check and final-figure export. The [current English legends](reproduce/MANUSCRIPT_LEGENDS.md) identify panel meanings.
