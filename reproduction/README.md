# Results 2–5 reproduction

Use the [panel map](REPRODUCTION_MAP.md), [validation record](../VALIDATION.md) and result guides:

| Result | Content | Guide |
|---|---|---|
| 2 | Folding/binding comparisons, shared cohorts and training curves | [Result 2](result_02/README.md) |
| 3 | Self-energy, solvent exposure, contact chemistry and atom allocation | [Result 3](result_03/README.md) |
| 4 | Fixed contact cohorts and 16-checkpoint trajectories | [Result 4](result_04/README.md) |
| 5 | Website and mutation-to-atom case studies | [Result 5](result_05/README.md) |

Results 2 and 4 also run the [TMol analyses](tmol/README.md) automatically. TMol
data are included in Git; the existing `paper-data` download supplies the common
NecTo inputs and references.

## Recalculate tables and plots

From a cloned repository, create a Python 3.12 analysis environment and download the paper references:

```bash
python -m venv .analysis-venv
# Linux/macOS: source .analysis-venv/bin/activate
# Windows: & .\.analysis-venv\Scripts\Activate.ps1
python -m pip install -r reproduction/requirements.txt
python data/download.py --group paper-data
python data/manage.py verify --group software --group paper-data --group tmol-data
python reproduction/run.py --result all --output reproduction/output/review-all
```

The analysis reads saved raw predictions, atom channels and optimizer-step logs.
TMol outputs appear under `result_02/tmol/` and `result_04/tmol/`, including
15-method comparisons, six-class means, atom shares and paired correlations.
Each result writes tables, plots and a receipt. The aggregate
`reproduction_receipt.json` lists completed calculations and remaining stages;
`--require-complete` returns nonzero when stages remain. Use a new output directory.

## Evaluate models

| Task | Entry |
|---|---|
| Main model, smoke or full cohorts | [INFERENCE.md](INFERENCE.md) |
| Filtered and self-head variants | [Auxiliary models](../code/auxiliary/README.md) |
| NecTo plus external methods on one CSV | [Unified CSV](baselines/UNIFIED_CSV.md) |
| Original training recipe and data | [Training](../code/training/README.md) |
| Automatic setup and review | [necto-reproduce skill](../.agents/skills/necto-reproduce/SKILL.md) |

Model evaluation uses the registered checkpoint, prepared residue mapping, joint
masks and fixed graphs. The final checkpoint serves website inference and endpoint
review; checkpoint trajectories and auxiliary models are separate archives.
