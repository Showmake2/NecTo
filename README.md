# NecTo

**Learning explicit amino acid interactions to predict mutational effects on protein–protein binding**

NecTo learns structure-conditioned amino-acid fields and pairwise couplings with a self-supervised inverse-folding task. This repository provides the frozen manuscript model, a local browser application, training code and a separate reproduction route for Results 1–6.

**Start with [USER_GUIDE.md](USER_GUIDE.md) to use the model, or [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md) to reproduce the manuscript.** These are the two main entry documents; the pages below provide technical detail.

Use the local website for ordinary prediction. For review, start with the saved-table smoke check and compare its outputs with the supplied examples. The [technical documentation index](docs/README.md) links the detailed data, protocol, training and validation material.

## Download release v1.0.0

Use the packages on the [v1.0.0 release page](https://github.com/Showmake2/NecTo/releases/tag/v1.0.0):

| Download | Use |
|---|---|
| [NecTo-code-model.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-code-model.zip) | Website and code inference, frozen checkpoint, example inputs and reproduction scripts |
| [NecTo-paper-data.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-paper-data.zip) | Frozen manuscript data and figure assets; merge with code-model for paper reproduction |
| [NecTo-training-metadata.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-training-metadata.zip) | Optional complete training-membership, split and sampling metadata plus the initial checkpoint; no full coordinate/tensor packs |
| [manifest.json](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/manifest.json) | Package sizes, SHA256 checksums and member inventory |

For prediction, download only code-model. For manuscript replay, download code-model and paper-data. Each ZIP contains the same `NecTo/` top-level directory: extract the required ZIPs into one parent directory and allow their contents to merge. For example, from the folder containing the downloaded ZIPs:

```bash
python3 -m zipfile -e NecTo-code-model.zip .
python3 -m zipfile -e NecTo-paper-data.zip .
# Optional: inspect complete training metadata.
python3 -m zipfile -e NecTo-training-metadata.zip .
cd NecTo
```

Use `py -3` instead of `python3` on Windows. A Git clone or GitHub's automatically generated source ZIP does not include the checkpoint and large data packages. If using a clone named `NecTo`, extract the release ZIPs into its parent so they merge into that clone; do not create `NecTo/NecTo/`. [Upstream training/test downloads](docs/DATA_SOURCES.md) and their [machine-readable inventory](data/benchmarks/download_links.json) distinguish source data from the frozen manuscript tables. The repository is private during prepublication preparation; its owner controls access until public release.

## Choose an entry point

| Goal | Start here | Requirements |
|---|---|---|
| Recommended: make and explore predictions in a browser | [Local website](USER_GUIDE.md#3-recommended-use-the-local-website) | Python, PyTorch; CPU supported; no account or external service |
| Run scripted or batch predictions | [Command-line and Python usage](docs/usage.md) | Same model environment |
| Recompute manuscript statistics from predictions | [Results 1–6](reproduce/README.md) | NumPy, pandas, Matplotlib; no GPU or comparison-model installation |
| Rebuild manuscript figures | [Original figure generators](reproduce/README.md#original-manuscript-figure-generators) | Figure dependencies; Office only for native slide rendering |
| Inspect training/test membership and provenance | [Data guide](docs/data.md) | Compressed CSV/JSON files |
| Train or resume NecTo | [Training guide](docs/training.md) | CUDA and prepared tensor packs; see asset availability |

## Use NecTo

For most users, start with the local website. On a new computer/server, first follow [the complete environment setup and SSH tunnel instructions](USER_GUIDE.md#2-install). The abbreviated commands below assume that setup is complete:

```bash
python -m pip install -e .
python -m necto_web --device cpu
```

The supplied local release contains `weights/necto.pt`. Its full SHA256 is checked before loading. If weights are stored elsewhere, pass `--checkpoint /path/to/necto.pt` or set `NECTO_CHECKPOINT`. The browser listens on `127.0.0.1:8765` and includes structure inspection, candidate scoring, contribution analysis and CSV/JSON export. A CUDA device can be selected with `--device cuda:0`.

For batch jobs or integration into scripts, use the command-line interface:

```bash
python -m necto predict --pdb examples/1UBQ.pdb --left A --input examples/1ubq_variants.csv --output outputs/1ubq.csv --device cpu
```

Variant CSVs use explicit author chain/residue identifiers, including insertion codes. Every input row is retained as `scored`, `noop`, or `NA`, with the reason recorded for invalid rows. See [input syntax and output definitions](docs/usage.md) before using a new structure.

The frozen model has 8,150,790 parameters and was trained for 150,000 steps. Outputs are statistical compatibility differences, not calibrated kcal/mol. The browser's partner-regraph scoring protocol and the manuscript's fixed-graph PPI analysis are named separately. See [protocol distinctions](docs/protocols.md); changing the graph or masking context changes the calculation.

## Reproduce the paper without running comparison models

The current 6 November 2026 contract includes six main figures, ten supplementary figures and Supplementary Table 1. It replaces the earlier Fig. 4 case with p53-MDM2 and adds raw-score fusion, shared-model readout comparisons and 150k reconstruction analysis. Use the [current paper alignment](docs/paper_alignment.md) and [panel map](reproduce/FIGURE_MAP.md). Historical validation records retain their original scopes.

This route does not require installing NecTo, PyTorch, FoldX or any compared model:

```bash
python -m pip install -r reproduce/requirements.txt
python reproduce/smoke.py --output reproduce/output/server-check
```

This low-cost check samples complete backgrounds for Results 2/3 and runs the small saved-table calculations for Results 1/4/5/6. [Saved output examples](reproduce/expected_outputs/README.md) show the expected tables and analysis plots. For complete numerical replay, use `python reproduce/run.py --result all`; select one section with `--result 2` (or 1–6). Inputs resolve relative to the repository, and outputs are written separately. Frozen prediction tables preserve missing values and experimental observation multiplicity. The scripts verify input hashes, recompute metrics, check reference values and write a machine-readable receipt. [Comparison-method provenance](docs/baselines.md) describes how the supplied predictions were obtained.

You can run these commands manually or ask an agent to follow the optional [necto-reproduce skill](skills/necto-reproduce/SKILL.md). Both routes use the same scripts and numerical checks; see [agent-assisted reproduction](REVIEWER_GUIDE.md#optional-agent-assisted-reproduction).

## Repository map

| Directory | Contents | Start here |
|---|---|---|
| `src/` | NecTo model, inference, website and frozen feature/energy implementations | [User guide](USER_GUIDE.md) |
| `weights/`, `examples/` | Frozen model, small input and expected prediction output | [Usage](docs/usage.md) |
| `training/` | Data packing, training and full-state resume | [Training](docs/training.md) |
| `data/training/` | Membership, clusters, weights, masking and draw schedules | [Data guide](docs/data.md) |
| `data/benchmarks/` | Test contracts, sources and comparison provenance | [Benchmark index](data/benchmarks/README.md) |
| `data/results/result_01/` to `result_06/` | Frozen stage inputs, organised by manuscript result | [Result data index](data/results/README.md) |
| `reproduce/result_01/` to `result_06/` | Section instructions and original calculation references | [Reproduction guide](reproduce/README.md) |
| `reproduce/expected_outputs/` | Existing output tables and analysis plots for comparison | [Output examples](reproduce/expected_outputs/README.md) |
| `reproduce/original_figures/` | Original figure code and frozen artwork | [Figure rebuilding](reproduce/README.md#original-manuscript-figure-generators) |
| `skills/necto-reproduce/` | Optional agent-assisted review workflow | [Skill](skills/necto-reproduce/SKILL.md) |
| `tests/`, `environments/` | Software checks and tested dependency inventories | [Validation](docs/validation.md) |
| `docs/`, `scripts/` | Technical documentation and release packaging | [Documentation index](docs/README.md) |

Generated results belong in the requested output directory. They are separate from frozen inputs and the saved reference examples. All distributed file and directory names use ASCII; the public documentation is in English.

## Release status

The repository and versioned packages are prepared at [Showmake2/NecTo](https://github.com/Showmake2/NecTo), with private access during manuscript preparation. Release packages include the inference checkpoint and numerical reproduction data. Full training coordinates/tensor packs remain external; the metadata and pack preparation interfaces describe the required assets. [Validation](docs/validation.md) distinguishes actual tests from full retraining and unperformed benchmark inference.

Third-party notices are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Dataset licences apply separately, including Teddymer's non-commercial restriction. The authors still need to choose the licence for their own code before a public release.

