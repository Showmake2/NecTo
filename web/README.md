# Mutation Studio

Local mutation scoring and atom/residue inspection using the Figure 5 interface.

## Install

From the repository root, with Python 3.12. The main checkpoint is included:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r code/requirements.txt -e ./code -e ./web
python web/NecTo_web.py --device cpu --receipt web/output/startup.json
```

PowerShell activation: `& .\.venv\Scripts\Activate.ps1`.
On macOS, install `torch==2.8.0` from PyPI. For CUDA, install a matching PyTorch build
and select `--device cuda:0`. Open [localhost:8765](http://127.0.0.1:8765).
Use `--no-browser`, `--port` and `--checkpoint` to select launch settings.

## Use

1. Select **NecTo-stab** or **NecTo-PPI** and load a WT structure.
2. Select chains, mutation sites and candidate count.
3. Run a screen or open **Atom contributions** and press **Explain variant**.
4. Inspect WT/Mut/difference values, click atoms, and download CSV/JSON.

Scores use dimensionless compatibility units. Folding uses atom+HH; binding uses
cross-partner I at every mutation order. The structure viewer displays the input WT.

## Figure 5 example

Select **Paper · 7KQ1**, using partners A/B and B:S146R. Press **Explain variant**,
then select **A:HIS44 O**.

| Output | Reference |
|---|---:|
| Interface score | +0.9228 |
| His44 O WT | -0.0077 |
| His44 O Mut | -0.0851 |
| His44 O difference | +0.0774 |
| Supported heavy-atom rows | 74 |

The optional `?layout=figure5` view uses the manuscript's compact stylesheet.

## Check

```bash
python web/check_health.py --url http://127.0.0.1:8765
python web/NecTo_test_web.py
```

`/healthz` and `/api/status` report model readiness. Checkpoint identity remains in
exports and diagnostics. The renderer is bundled locally. Source hashes are listed
in `source_manifest.json`.

## Container

```bash
docker build -f web/Dockerfile -t necto-local .
docker run --rm -p 127.0.0.1:8765:8765 necto-local
```
