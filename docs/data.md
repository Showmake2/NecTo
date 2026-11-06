# Data, frozen identities, and availability

The main checkpoint is NecTo, seed 42, 150,000 updates, 8,150,790 parameters, SHA256 `459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434`. Counts and saved scores in this release refer to this identity where explicitly stated. Historical learning curves and comparison methods retain their own identities.

This repository provides contracts, source entry points, saved benchmark predictions where available, and aggregate tables. **Complete training member/split/sampling metadata is available as an optional companion archive; full source coordinate/tensor packs are not included.** See [training availability](../data/training/availability.json) and [benchmark contracts](../data/benchmarks/contracts.json) before interpreting a reproducibility claim.

## Training pool and split

| Primary source | Training inputs | Monitor | Quarantine | Draw quota |
|---|---:|---:|---:|---:|
| Original canonical PDB | 336,665 | 256 | 95,303 | 30% |
| Additional PDB | 35,746 | 256 | 9,770 | 10% |
| PLINDER protein coordinates | 54,434 | 256 | 11,597 | 10% |
| AFDB | 344,243 | 256 | 8 | 25% |
| Teddymer | 510,121 | 256 | 77 | 25% |
| Total | 1,281,209 | 1,280 | 116,755 | 100% |

PDB contributes 372,411 training inputs in total. “Input” means a complete normalized structure-conditioned model input, which can contain multiple chains. It does not mean a unique protein sequence, independent family, experimental complex, or gradient update. Teddymer contains synthetic pairs of domains from AFDB parent proteins. PLINDER contributes protein coordinates; this NecTo model does not consume ligand coordinates.

The original union contains 1,400,265 records. Exact input deduplication merges 1,021 records into 1,399,244 inputs and retains 1,401,348 provenance aliases, including aliases already recorded upstream. Identity includes the 21-state target sequence, observed atom masks, float32 coordinates, chain/residue indices, breaks, and insertion codes. Matching sequence alone does not merge different contexts. Primary source precedence is canonical, PDB, PLINDER, AFDB, Teddymer. Original canonical validation chains are not added as canonical training records.

With seed 7301, the monitor selects 256 inputs per source by length-quantile round robin, reserving at least 64 multichain examples in PDB and PLINDER. Inputs sharing a monitor-chain cluster in any frozen 95%, 90%, or 70% map, or a monitor parent/alias key, are quarantined as complete inputs. Quarantine does not recursively expand through unrelated chains of already quarantined inputs. The 640 training probes are a subset of training. This is a development monitor, not an independent final blind test.

Clustering uses MMseqs2 Linclust separately at the three identity thresholds, with 90% bidirectional coverage. Direct representative alignments are checked using literal known amino-acid identity over alignment length; X and gaps do not count as identities. Failed nonself assignments become singletons. These heuristic representative clusters are not exhaustive all-pairs components, and the three maps are not assumed nested. Reported train/monitor zero overlap applies to these frozen maps and parent keys. It does not certify absence of every possible homolog.

The selected sampling arm uses 95% cluster incidence and α = 1. Let n_c be the number of distinct complete training inputs containing cluster c, counting a repeated homomer cluster once per input, and a_ic the fraction of valid residues of input i assigned to c. Its weight is w_i = 1 / Σ_c a_ic n_c. Weights are normalized within source × valid-length bin (64 residues) × chain-count bin (1, 2, 3–4, ≥5). Cell mass preserves the member-uniform cell fraction within each source. The source quotas above are quotas of structure draws, separately balanced for the four mask modes in 1,000-update windows of 16 structures per update. Cumulative deficit rounding preserves rare cells. This preserves positive support; it does not make all clusters exactly equally exposed. No additional geometry boost is used in the main arm.

The preparation audit's 100,000 trial draws are not the actual exposure log of a 150,000-update training run. The five-source monitor with four fixed masks is also distinct from the separately frozen historical three-source all-mask NLL learning curve. Full machine-readable rules and source seals are in [training contract](../data/training/contract.json).

## Current benchmark and interpretation cohorts

The current manuscript is the 6 November 2026 version. [Paper alignment](paper_alignment.md) and [the panel map](../reproduce/FIGURE_MAP.md) determine the current result/figure roles.

| Result | Cohort and released level | Protocol boundary |
|---|---|---|
| R2, stability | 372,882 source record IDs; 369,093 endpoint units with 14 saved method scores; 366,997 genotypes / 597 proteins; 1,452 main backgrounds | Genotype, endpoint and experimental conditions; source memberships retained separately |
| R3, binding | 5,400 observations: SKEMPI2 4,545 + AB-Bind 855; 5,291 exact observations before metric eligibility | Fixed wild-type coordinates/common-neighbour partner references; AbDesign excluded |
| R3e/f, fusion and readout comparison | Shared 256 backgrounds / 5,092 observations; raw NecTo+binding-oriented FoldX sum and same-model readouts | Unit raw-score addition without rescaling; not the archived percentile-rank fusion |
| R3 Supplement 6 | 4,697 unique variant/context prediction pairs for correlation; joint component cohort 256 / 5,092 for paired sensitivities | Deduplication for prediction correlation differs from preserved observation multiplicity for experimental ranking |
| R4, p53-MDM2 | 12 Ala substitutions; 12 x 85 possible pairs / 338 active graph edges; 40 F19/W23 candidate states | Saved WT-context terms/distances; inactive pairs and experimental ND retained |
| R5, ablations | Matched background metrics and saved trajectories; 150k reconstruction pool 763 structures, main aggregate 762 | Retraining and fixed-weight interventions differ; one PDB NLL item retained in audit but excluded from three-source main mean |
| R6, efficiency | 40 backgrounds, 480 requests, 240 pairs; orders 2/3; three technical repeats | Independently regraphed partners; distinct from R3 benchmark common-neighbour protocol |

The R2 background definition file has three additional supplementary abundance backgrounds. Its `scope` field must be respected. The R2 source composition fixes PTMul at the original-version-derived 909-observation frame; a separate author-curated 846-row version is not interchangeable. Likewise, MegaScale study measurements, author files, frozen variants, and unique genotypes are different counting units. Original-source URLs and version caveats are in [benchmark sources](../data/benchmarks/sources.json).

For R2, repeated measurements of the same final genotype in the same frozen background are averaged before reading predictions; endpoints and experimental conditions remain distinct. R3 preserves its supplied observation/background roster, including repeated labels of the same `prediction_id`. Do not globally deduplicate that table by prediction ID. The historical `result_04/` attribution/Fab-HER2 tables retain their original cohorts. They do not define current Result 4; current p53-MDM2 inputs are under `current_20261106/p53_mdm2/`. Current readout/fusion observation rosters are supplied under `current_20261106/ppi_readouts/`.

SPCC uses average ranks and requires effective n > 2 with nonconstant labels and predictions. NDCG uses k = max(1, floor(0.1 n)), per-background linear min–max relevance, and expected gains over prediction ties. Constant predictions remain valid for NDCG when labels vary. Aggregation weights each valid background by its effective n, separately for each metric. Missing predictions, censoring, unsupported inputs, constant-score exclusions, and finite values are distinct states; none is replaced with zero.

R3 methods all start with the same 5,400 labels; exact/finite filtering and metric eligibility are applied per method. Its frozen NecTo SPCC cohort has 257 backgrounds / 5,099 observations, while NDCG has 261 / 5,147. These effective denominators do not redefine the source cohort. Scores use the recorded favorable-effect orientation; label signs are not chosen by correlation. Physical binding ΔΔG is negated in `experimental_binding_score`.

## Working with the released data

Run from the repository root:

```bash
python reproduce/run.py --result all
python reproduce/run.py --result 3
```

See [reproduction guide](../reproduce/README.md) and [results data index](../data/results/README.md). R3 exposes `labels.csv`, `baseline_scores.csv.gz`, and `necto_predictions.csv`; use their keys and the supplied runner. The separate 7,389-row NecTo prediction table contains two preserved NA values. The runner replaces the historical NecTo column in the comparison snapshot with this independently sealed table.

These commands recompute supported statistics from saved values. R2 provides `raw_units_scores.csv.gz` (unit ID, background, label, mutation order and 14 method columns), `raw_source_membership.csv.gz`, and `raw_backgrounds.csv.gz`; its export manifest seals the original sources and preserves missing coverage. The 369,093 units are not the 372,882 source-record count or a count of unique experimental proteins. R6 reproduces saved paired timing statistics; it does not repeat timing or prove identical performance on another machine. See [baseline scoring notes](baselines.md) for the original inference workflows.

The released R2 unit-level replay has been checked against the frozen main, supplementary, paired and coverage tables, including effective-ID hashes. Numerical differences are below 1e-15; see [the reproduction receipt](../reproduce/validation/reproduction_receipt.json). This verifies saved-data statistics and does not constitute new model inference.

## Obtaining inputs and retaining source rights

[Training sources](../data/training/sources.json) provide pinned selection-index URLs and historical checksums. PDB coordinates are [CC0](https://www.rcsb.org/pages/usage-policy), AFDB data are [CC BY 4.0](https://alphafold.ebi.ac.uk/faq), and official Teddymer files are [CC BY-NC 4.0](https://teddymer.steineggerlab.workers.dev/). The pinned Complexa repository has [multiple component licenses](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa/blob/acf55a89a9a7206d5ce9abc0bf2246c3b3829f92/LICENSE); coordinate rights and selected-index rights are separate. The [current PLINDER notice](https://github.com/plinder-org/plinder#license) differs from historical releases, so the historical snapshot's applicable notices remain a release gap here.

For direct upstream archives, database exports and version-specific cautions, see [DATA_SOURCES.md](DATA_SOURCES.md) and [download_links.json](../data/benchmarks/download_links.json). The [versioned release](https://github.com/Showmake2/NecTo/releases/tag/v1.0.0) supplies the NecTo frozen metadata and paper-data packages separately from those upstream downloads.

Source entry points do not reconstruct exact selected identities, coordinates, preprocessing, or membership. Complete training membership, aliases/parents, chain clusters, cells, weights, monitor/probe targets and the full 150k schedule are provided as compressed metadata exports, with file SHA/size receipts in `availability.json` and `export_manifest.json`. Full raw tensor packs still have no public archive URL. Benchmark raw-source snapshot licenses and full download ledgers are not independently cleared here. This repository's code license does not relicense those source datasets.

Exact retraining or new inference needs the omitted full input/mutation/partner maps, source coordinates and preprocessing seals. R6 additionally needs the frozen 20 selected positions per background. Preserve these gaps when citing this package; complete training metadata does not by itself supply the omitted coordinate/tensor data or historical optimizer state.
