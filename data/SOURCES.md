# Data sources

Small structure inputs, selected benchmark tables and figure source data are stored directly under `data/paper/`. The six small folding datasets are also provided as separate tables in [`small_datasets/`](small_datasets/README.md), including observations, scores and source-row identities. The main BB150k checkpoint is in `code/weights/`. Larger reference-prediction archives and trajectory/auxiliary checkpoints are distributed in the project repository release `manuscript-2026-12-03`.

## Original datasets

| Source | Official entry | Use |
|---|---|---|
| ProteinMPNN PDB20210802 | [Training instructions](https://github.com/dauparas/ProteinMPNN/tree/main/training), [2 August 2021 archive](https://files.ipd.uw.edu/pub/training_sets/pdb_2021aug02.tar.gz) | Original PDB chain training source. |
| Proteina-Complexa | [Original paper](https://doi.org/10.48550/arXiv.2603.27950), [author data lists](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa) | Additional PDB chain selections. |
| PLINDER | [Official data portal](https://www.plinder.sh/), [paper](https://doi.org/10.1101/2024.07.17.603955) | Receptor protein coordinates. |
| La-Proteina / AFDB v4 | [La-Proteina paper](https://doi.org/10.48550/arXiv.2507.09466), [AFDB downloads](https://alphafold.ebi.ac.uk/download), [AFDB paper](https://doi.org/10.1093/nar/gkad1011) | Selected predicted monomers and Foldcomp reconstruction. |
| Teddymer | [Official downloads](https://teddymer.foldseek.com/), [source paper](https://doi.org/10.48550/arXiv.2603.27950) | Contacting-domain pairs from predicted monomers. |
| MegaScale | [Author deposit, v2_230420](https://doi.org/10.5281/zenodo.7992926), [paper](https://doi.org/10.1038/s41586-023-06328-6) | Folding free-energy measurements. |
| SKEMPI 2.0 | [Official database](https://life.bsc.es/pid/skempi2/database/index), [paper](https://doi.org/10.1093/bioinformatics/bty635) | Binding free-energy measurements. |
| AB-Bind | [Author data](https://github.com/sarahsirin/AB-Bind-Database), [paper](https://doi.org/10.1002/pro.2829) | Antibody/partner binding measurements. |

## Direct repository inputs

| Path | Contents |
|---|---|
| `paper/result_02/inference/binding/` | 264 binding contexts, source input views, prepared tensors and scoring manifest. |
| `paper/result_03/inference/contacts/` | 198 contact structures and registered physical queries. |
| `paper/result_03/inference/source/` | Illustrated contact structures and atom readouts. |
| `paper/result_03/structures/` | 8Q35 self-energy illustration. |
| `paper/result_05/` | CI2 7A1H and PCNA–p21 7KQ1 inputs, measurements and atom-ranking tables. |
| `paper/result_02/tmol/` | Complete TMol folding/binding prediction tables, coverage and protocol receipts. |
| `paper/result_04/tmol/` | Matched native-contact registry, all 25,812 TMol scope records and atom-audit receipts. |

`upstream_sources.json` records primary URLs, identifiers and version selections. The manuscript Methods identifies the additional small folding benchmark sources; their selected records and source tables are included with Result 2.

TMol uses these same frozen benchmark inputs. Its added data are included in Git
and indexed in [tmol_sources.json](tmol_sources.json); no new experimental dataset
is required. [Reproduction instructions](../reproduction/tmol/README.md) provide
the pinned TMol 1.0.0 source, environment and physical-scoring entries.
