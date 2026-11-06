# Training and test data downloads

Verified on 6 November 2026. This guide links the public source providers and the NecTo frozen data release. [Machine-readable links](../data/benchmarks/download_links.json) record the verification method and version cautions for each source. A source download provides the upstream data; the NecTo membership tables and frozen benchmark rosters determine which records enter the manuscript.

## NecTo release packages

| Package | Contents |
|---|---|
| [NecTo-code-model.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-code-model.zip) | Model and website code, trained checkpoint, examples and analysis scripts |
| [NecTo-paper-data.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-paper-data.zip) | Frozen benchmark labels and predictions, manuscript source tables and figure assets |
| [NecTo-training-metadata.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-training-metadata.zip) | Complete membership, aliases/parents, chain clusters, cells, weights, monitor/probe targets, sampling schedule and initial checkpoint |
| [manifest.json](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/manifest.json) | Archive/member sizes and SHA256 checksums |

Use the same [v1.0.0 release](https://github.com/Showmake2/NecTo/releases/tag/v1.0.0) for all packages. Access is private during manuscript preparation. Each ZIP has a `NecTo/` root; extract into a common parent directory and allow the contents to merge, as shown in [the reviewer guide](../REVIEWER_GUIDE.md#1-merge-the-required-packages). Git clone and GitHub's automatically generated source archive do not include the checkpoint or large data packages.

The training-metadata package describes all 1,281,209 training members and the frozen split/sampling rules. It does not contain the full processed coordinate/tensor packs or a historical optimizer state. Their public archive URL is not yet supplied; see [availability.json](../data/training/availability.json). Source coordinate retrieval plus membership metadata is not by itself an exact replay of historical tensor preprocessing. Existing model inference and saved-table paper reproduction use the released checkpoint and paper-data packages and do not require complete retraining.

## Structural data for self-supervised training

| Source | Download entry | Version and use in NecTo |
|---|---|---|
| Original PDB / ProteinMPNN | [Full 2021aug02 archive](https://files.ipd.uw.edu/pub/training_sets/pdb_2021aug02.tar.gz), [small sample](https://files.ipd.uw.edu/pub/training_sets/pdb_2021aug02_sample.tar.gz), [author instructions](https://github.com/dauparas/ProteinMPNN/tree/main/training) | Author archive is dated 2 August 2021; NecTo uses its frozen selected members, not the entire archive |
| Additional PDB | [RCSB file-download services](https://www.rcsb.org/docs/programmatic-access/file-download-services), [HTTPS coordinate archive](https://files.rcsb.org/) | Retrieve the pinned PDB IDs; additional inputs use first-model asymmetric-unit protein chains |
| PLINDER | [Official repository and download instructions](https://github.com/plinder-org/plinder), [current 2026-09 archive](https://cameo3d.org/plinder/PLINDER-2026-09/) | Protein coordinates only; the current release must not silently replace the historical selected snapshot |
| AFDB | [Official downloads](https://alphafold.ebi.ac.uk/download), [EBI bulk archive](https://ftp.ebi.ac.uk/pub/databases/alphafold/) | NecTo uses selected v4 structures; retain the historical version rather than latest |
| Teddymer | [Official download index](https://teddymer.steineggerlab.workers.dev/), [dimer PDB archive](https://teddymer.steineggerlab.workers.dev/foldseek/teddymer_dimerpdbs.tar), [Foldseek database](https://teddymer.steineggerlab.workers.dev/foldseek/teddymer.tar.gz) | Synthetic domain-contact pairs derived from AFDB parent proteins; not experimental complexes |

The full ProteinMPNN archive is about 16.5 GB; the official Teddymer PDB tar is about 351.6 GB. Download only the required source assets. Large payloads were not downloaded during this link audit.

The additional source selections follow [Proteina-Complexa commit acf55a89a9a7206d5ce9abc0bf2246c3b3829f92](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa/tree/acf55a89a9a7206d5ce9abc0bf2246c3b3829f92). [Training sources](../data/training/sources.json) provide pinned PDB/PLINDER/Teddymer selection indices, the AFDB configuration and their historical checksums. The [training contract](../data/training/contract.json) defines deduplication, splits, clustering and sampling. Source-index identity and coordinate identity are separate checks.

AFDB data are CC BY 4.0; official Teddymer data are CC BY-NC 4.0. PLINDER's current notices differ from historical releases. Respect the terms of the actual data version and the relevant original source; the NecTo repository does not change those terms. See [third-party notices](../THIRD_PARTY_NOTICES.md).

## Stability benchmark sources

| Source | Download entry | Frozen-version distinction |
|---|---|---|
| MegaScale | [Author Zenodo v2_230420 deposit](https://doi.org/10.5281/zenodo.7992926), [processed K50/dG ZIP](https://zenodo.org/records/7992926/files/Processed_K50_dG_datasets.zip?download=1) | NecTo uses a frozen single/double-mutant subset; the complete experimental study and ThermoMPNN subset have different counts |
| S669 | [Author CSV](https://github.com/Gonglab-THU/GeoStab/blob/main/data/ddG/S669.csv), [raw download](https://raw.githubusercontent.com/Gonglab-THU/GeoStab/main/data/ddG/S669.csv) | Use the released NecTo roster and original dataset citation |
| S571 | [Author CSV](https://github.com/Gonglab-THU/GeoStab/blob/main/data/dTm/S571.csv), [raw download](https://raw.githubusercontent.com/Gonglab-THU/GeoStab/refs/heads/main/data/dTm/S571.csv) | Current upstream has 571 data rows; the frozen processed NecTo source frame has 557 observations and 545 genotypes |
| M1261 | [GeoStab author data repository](https://github.com/Gonglab-THU/GeoStab/tree/main/data) | The individual raw-file URL was not independently resolved here; use the frozen release tables for its 1,254 source records / 1,003 genotypes |
| PTMul | [Official benchmark](https://protddg-bench.github.io/ptmul/), [CSV](https://protddg-bench.github.io/data/ptmul.csv) | NecTo's original-version-derived 909 observations differ from the 914 original and later 846-row author versions |
| FireProt | [ThermoMPNN-curated single-mutant archive](https://doi.org/10.5281/zenodo.8169289), [ZIP](https://zenodo.org/records/8169289/files/fireprot_upload.zip?download=1); [FireProtDB high-order exports](https://loschmidt.chemi.muni.cz/fireprotdb/download/) | The curated archive contains `csvs/4_fireprotDB_bestpH.csv`; additional high-order records come from FireProtDB. Neither one alone is the full NecTo FireProt cohort |
| ThermoMutDB | [Official database with search/export and API](https://biosig.lab.uq.edu.au/thermomutdb/) | Preserve the original 13,337-row snapshot and frozen selected higher-order records; latest database export is not the frozen input |
| SH3 | [Primary article and supporting files](https://pmc.ncbi.nlm.nih.gov/articles/PMC12267658/), [absolute dG spreadsheet](https://pmc.ncbi.nlm.nih.gov/articles/instance/12267658/bin/PRO-34-e70210-s007.xlsx), [Table S5 ddG spreadsheet](https://pmc.ncbi.nlm.nih.gov/articles/instance/12267658/bin/PRO-34-e70210-s002.xlsx) | NecTo uses 17 resolved variants and absolute chemical-denaturation dG, rather than folding ddG or the full 36-variant study |

SH3 binary files can trigger the publisher/PMC anti-bot check; use the primary article's supporting-material links if a direct file URL does not return the spreadsheet. ThermoMutDB's export portal is verified, but a stable full-snapshot direct CSV URL is not asserted. Source records, canonical genotypes, endpoint units and eligible scoring observations are different counting units. [The benchmark contract](../data/benchmarks/contracts.json) and [Result 2 instructions](../reproduce/result_02/README.md) identify the frozen manuscript denominators.

## Binding benchmark and interpretation sources

| Source | Download entry | Frozen-version distinction |
|---|---|---|
| SKEMPI2 | [Official download page](https://life.bsc.es/pid/skempi2/database/index), [CSV](https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv) | Current Result 3 contains 4,545 source observations before its documented exactness/metric filters |
| AB-Bind | [Author experimental CSV](https://github.com/sarahsirin/AB-Bind-Database/blob/master/AB-Bind_experimental_data.csv), [raw download](https://github.com/sarahsirin/AB-Bind-Database/raw/refs/heads/master/AB-Bind_experimental_data.csv) | Current Result 3 contains 855 source observations; experimental and modeled structures remain distinguished |
| p53-MDM2 interpretation | [PDB 1YCR](https://www.rcsb.org/structure/1YCR); [Ala-scan primary study, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2856455/#T3) | Current Result 4 uses 12 Ala substitutions, 85 receptor residues, 338 active model edges and 40 F19/W23 candidate states; F19A/W23A experimental ND remains ND |

The 5,400-observation Result 3 roster preserves repeated experimental observations; do not globally deduplicate by prediction ID. Current Figure 3e/f uses 256 shared backgrounds / 5,092 observations. Current Result 4 is p53-MDM2. Historical AbDesign/Fab-HER2 and percentile-rank-fusion inputs remain labelled as historical and do not define the current Result 4 or the physical-ddG benchmark. See [paper alignment](paper_alignment.md) and [the panel map](../reproduce/FIGURE_MAP.md).

For reproducing the paper, use the saved labels and comparison predictions in the paper-data package. [Baseline workflow notes](baselines.md) describe how those predictions were generated; installing FoldX or downloading third-party model weights is not required for numerical replay. Original source/data restrictions still apply, and author code-licence decisions do not relicense third-party datasets.
