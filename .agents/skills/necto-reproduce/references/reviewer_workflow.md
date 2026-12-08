# Reviewer workflow

Run from the repository root in the operating system selected for inference.

## 1. Plan

```bash
python .agents/skills/necto-reproduce/scripts/prepare_review.py plan --repo . --task both --methods all --workdir .runtime/reviewer-session
```

Choose a new work directory. Select `folding`, `binding` or `both` and the requested
method list. Inspect OS, Python, CPU, RAM, disk and GPU resources. Budget downloads,
environments, expanded weights and temporary files; ESM-1v has five checkpoints totalling
about 39 GB. Use Linux/WSL for Linux-native dependencies. COORDinator, FoldX and
StructureDCA run on CPU.

## 2. Prepare data and environments

Read `data/README.md` and `data/SOURCES.md`. The main checkpoint and small structure
cohorts are tracked in Git. Install the paper references and verify the installed groups:

```bash
python data/download.py --group paper-data
python data/manage.py verify --group software --group paper-data --group tmol-data
```

For fresh learning-trajectory or ablation inference, also download `trajectory-models`
or `auxiliary-models`. URLs and SHA256 pins are in `data/archives.json`. For a private
repository, use the reviewer's `GH_TOKEN` with repository read access.

Create an analysis environment with `reproduction/requirements.txt`, a NecTo environment
from `code/README.md`, and compatible comparator environments from
[baseline_setup.md](baseline_setup.md). Install matching PyTorch/geometric builds.
Record interpreter paths, package versions and installation commands.

## 3. Acquire assets and configure

Fetch the registered sources, weights, tokenizers and quantizers. Verify SHA256 pins;
MIF source pins use Git blob SHA1. Register real input-specific MSAs and provenance.
Use the reviewer's licensed FoldX installation.

The agent fills `assets.local.json` and `environments.local.json` using the structures
in the generated example files. Asset paths resolve from the asset manifest; interpreter
paths resolve from the environment manifest.

```bash
python .agents/skills/necto-reproduce/scripts/prepare_review.py configure --plan .runtime/reviewer-session/review_plan.json --assets .runtime/reviewer-session/assets.local.json --environments .runtime/reviewer-session/environments.local.json --output .runtime/reviewer-session/config.local.json
```

Read the inspection JSON. Exit 2 lists incomplete configuration. Resolve available
items and continue with configured methods. Request a specific missing archive,
licence or required file when needed.

## 4. Run inference

```bash
python reproduction/baselines/pipeline.py plan --input reproduction/baselines/examples/input.csv --config .runtime/reviewer-session/config.local.json --methods NecTo,ESM-2 --output reproduction/output/reviewer-small-run --device cpu
python reproduction/baselines/pipeline.py run --input reproduction/baselines/examples/input.csv --config .runtime/reviewer-session/config.local.json --methods NecTo,ESM-2 --output reproduction/output/reviewer-small-run --resume --device cpu
```

Choose methods and device for the requested input. Plan and run use identical inputs,
configuration, code and device. Paper CSV export and coordinate selection are described
in `reproduction/baselines/UNIFIED_CSV.md`. Outputs retain original IDs and columns.

## 5. Reproduce numerical results

```bash
python reproduction/run.py --result all
```

Use the analysis environment and inspect section receipts. Compare saved predictions
and new forwards by their frozen IDs and protocols.

## 6. Deliver

Write `review_report.md` and `review_receipt.json` with environment and asset identities,
configuration, commands, input/model hashes, prediction CSV, status counts, reference
differences and checks. File inspection, imports, real forwards and numerical replay
are separate report stages.
