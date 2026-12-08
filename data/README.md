# Data

The main BB150k checkpoint, small protein cohorts, case inputs and figure tables are
tracked in Git. [SOURCES.md](SOURCES.md) links the original large datasets and papers;
[upstream_sources.json](upstream_sources.json) records source selections.
The six small folding benchmark families are available separately in
[small_datasets](small_datasets/README.md), with original observation and row identities.

## Reproduction assets

Larger derived outputs and additional checkpoints are stored in the same repository's
[manuscript release](https://github.com/Showmake2/NecTo/releases/tag/manuscript-2026-12-03).
The standard-library downloader verifies archive and file SHA256 values before installation:

```bash
python data/download.py --group paper-data
python data/manage.py verify --group software --group paper-data --group tmol-data
python reproduction/run.py --result all
```

| Group | Contents | Required for |
|---|---|---|
| `paper-data` | Complete inputs, experimental labels, frozen predictions and panel references | Results 2–5 numerical reanalysis and full input manifests |
| `trajectory-models` | 16 checkpoints from 0 to 150k | Fresh learning-trajectory inference |
| `auxiliary-models` | Filtered and self-head checkpoints | Fresh ablation inference |
| `tmol-data` | Git-tracked complete TMol predictions and matched atom-contact records | Added Figure 2c,d and Figure 4g,h analyses |

```bash
python data/download.py --group trajectory-models --group auxiliary-models
python data/manage.py verify
```

The main model is already in `code/weights/`; no extra download is needed for the
website. Archives are cached in `.runtime/downloads/`. Existing matching files are
reused. Changed inputs are preserved and reported. For private-repository access,
set `GH_TOKEN` or `GITHUB_TOKEN` to a token with repository read access.

TMol data are included directly under `paper/result_02/tmol/` and
`paper/result_04/tmol/`; no TMol archive download is required. Verify them with
`python data/manage.py verify --group tmol-data`. Their separate group preserves
the existing published `paper-data` archive. Fresh force-field scoring uses the
setup and frozen source in [reproduction/tmol](../reproduction/tmol/README.md).

## Inputs

| Location | Contents |
|---|---|
| `paper/result_02/folding`, `binding` | Experimental observations, model scores and frozen cohorts |
| `paper/result_02/inference/stability` | Folding inference jobs, structures and prepared inputs |
| `paper/result_02/inference/binding` | 264 binding contexts and prepared graphs |
| `paper/result_03` | Self terms, atom interactions and contact registries |
| `paper/result_04` | Physical queries and outputs at 16 checkpoints |
| `paper/result_05` | CI2 and PCNA–p21 inputs and atom contributions |

[Panel sources](../reproduction/panel_sources.json) identify evaluation protocols.
Raw training data are obtained from the original sources; the frozen selection,
split manifests and preparation code are in [training](../code/training/README.md).

## Maintainer tools

`manage.py seal` records local release files, `verify` checks selected groups, and
`pack --output dist/NEW_RELEASE` builds archives from a complete checkout. Use the
supplied manifest for reviewer runs; sealing a partial checkout does not restore data.
