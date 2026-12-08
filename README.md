# NecTo

Protein mutation scoring with explicit residue and atom contributions.

| Directory | Contents |
|---|---|
| [code](code/README.md) | Model, structure processing, scoring and training |
| [web](web/README.md) | Local Mutation Studio |
| [data](data/README.md) | Inputs, predictions, checkpoints and downloads |
| [reproduction](reproduction/REPRODUCTION_MAP.md) | Manuscript Results 2–5 |

## Agent setup

Use [necto-reproduce](.agents/skills/necto-reproduce/SKILL.md) with a terminal-enabled agent:

> Use $necto-reproduce to prepare this machine, reproduce Results 2–5 and run small
> inference checks for the requested methods. Generate the local configuration,
> prediction CSV and validation report.

The agent installs dependencies, obtains pinned public assets and configures local paths.

## Local website

Use Python 3.12. The main checkpoint and example structures are included.

```bash
git clone https://github.com/Showmake2/NecTo.git NecTo-main
cd NecTo-main
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: & .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r code/requirements.txt -e ./code -e ./web
python web/NecTo_web.py --device cpu
```

Open [localhost:8765](http://127.0.0.1:8765). Select **Paper · 7KQ1**, then
**Explain variant** to calculate B:S146R and inspect atom contributions.
On macOS, install `torch==2.8.0` from PyPI. GPU setup: [web guide](web/README.md).

## Reproduce results

In a separate analysis environment:

```bash
python -m pip install -r reproduction/requirements.txt
python data/download.py --group paper-data
python data/manage.py verify --group software --group paper-data --group tmol-data
python reproduction/run.py --result all
```

Outputs contain tables, plots and receipts under `reproduction/output/`.
Use `--result 2`, `3`, `4` or `5` to select a section.

TMol is included in Results 2 and 4: the 15-method folding/binding comparison and
the six-class atom-contribution comparison. Its complete prediction tables and
contact records are included in the repository. See [TMol reproduction](reproduction/tmol/README.md)
for numerical replay and fresh force-field scoring.

## Inference

[Unified CSV inference](reproduction/baselines/UNIFIED_CSV.md) appends NecTo and comparator
scores, statuses and reasons to the original rows. [Paper inference](reproduction/INFERENCE.md)
uses the supplied structure and graph manifests.

Model: seed 42, step 150,000, 8,123,469 parameters. Scores use dimensionless compatibility units.
Small datasets are tracked under `data/paper/`. Large upstream datasets are linked in
[data sources](data/SOURCES.md); larger derived outputs and additional checkpoints are
checksum-pinned [release assets](https://github.com/Showmake2/NecTo/releases/tag/manuscript-2026-12-03).
See [validation](VALIDATION.md), [data](data/README.md) and [source notices](THIRD_PARTY_NOTICES.md).
