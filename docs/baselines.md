# Comparison methods and saved-score reproduction

The default reproduction path reads the saved predictions and tables in [data/results](../data/results/README.md). It does not install or invoke third-party models or physical software:

```bash
python reproduce/run.py --result all
python reproduce/run.py --result 3
```

See [reproduce/README.md](../reproduce/README.md) for supported statistics and comparison tolerances. R2 provides 369,093 genotype-endpoint-unit labels and 14 method score columns in `raw_units_scores.csv.gz`, with frozen source membership and background files. R3 supports recomputation from observations and saved scores. Its 16 methods are NecTo, FoldX, PottsMPNN, FAMPNN, StructureDCA [RSA], ProteinMPNN, ESM-IF1, COORDinator, Caliby, VenusREM, ESM-2, ESM-1v, SaProt, CarbonDesign, ProSST-4096, and MIF. R2 has a different method roster, including Pythia. Do not add or remove methods merely to match the other task.

## CSV keys, signs, and coverage

R3 [labels.csv](../data/results/result_03/labels.csv) contains 5,400 experimental observations. `prediction_id` identifies the requested variant/context score. `(background, observation_id)` identifies the supplied observation roster; the same prediction may appear more than once. The physical `label_normalized` ΔΔG has higher-is-weaker-binding direction; `experimental_binding_score` is its negative.

[baseline_scores.csv.gz](../data/results/result_03/baseline_scores.csv.gz) holds the comparison snapshot. The runner removes its historical NecTo column and joins [necto_predictions.csv](../data/results/result_03/necto_predictions.csv), the separately sealed 7,389-row table with two preserved NA values, by prediction ID. Use the runner's join/filter rules rather than averaging or deduplicating all observation rows yourself. All methods begin with the same 5,400 labels; censoring, score coverage, constant-score exclusions, and n > 2 are then handled per method and metric. Missing values are not zero.

Current Figure 3e adds binding-oriented raw NecTo and FoldX scores with unit weights and no rescaling on 256 backgrounds / 5,092 observations. Its frozen observation table and the same-model readout comparisons are under `data/results/current_20261106/ppi_readouts/`. Figure 3f's rebuilt C-A-B uses the same NecTo weights while independently rebuilding complex/partner neighbour graphs; it is distinct from the common-neighbour partner-reference main score.

The archived `result_04/supplement_common_observations.csv` and its percentile-rank fusion belong to an earlier manuscript, with separately matched eligibility (256 / 5,095 for SPCC). That historical analysis is not current Figure 3e. Current Result 4 is the p53-MDM2 case. See [data.md](data.md) for current and historical cohort boundaries.

## Original inference workflows

The following records describe the original adapters and frozen choices. They are not an assertion that every original dependency, full manifest, coordinate file, or retrieval database has been bundled. Where an exact end-to-end rerun is unsupported, retain the saved predictions and report the missing provenance instead of substituting a current model/default. [Archived asset seals](../data/benchmarks/baseline_asset_seals.json) record the subset whose local source receipts were directly checked.

| Method | Recorded scoring workflow and key settings |
|---|---|
| NecTo | Frozen 150k checkpoint specified in [data contract](../data/training/contract.json). Stability uses E(WT) − E(MUT); the main PPI coordinate/graph contract must match the selected result. R6 isolated-partner regraphing is separate. |
| ProteinMPNN | `v_48_020`, 48 neighbors, inference coordinate noise 0. Score the full changed sequence under the recorded decoding-order protocol; historical stability uses four coupled orders, while historical PPI uses one deterministic order. These are distinct settings, not a single universal likelihood. |
| PottsMPNN | `pottsmpnn_msa_20.pt`; native directed Potts Hamiltonian with all substitutions applied simultaneously. Preserve its native h/J counting and PPI complex-minus-partners cycle. The later native-scoring audit supersedes interpretations based on a fabricated token-likelihood readout. |
| COORDinator | Native multichain `net_best.pt`; seed 0; author energy-table convention with reciprocal averaging and self interactions once; float64 energy accumulation. PPI uses the recorded complex-minus-partners energy difference. It is not interchangeable with TERMinator. |
| Caliby | Frozen `caliby.ckpt`; seed 0, batch 1, zero added conformers/noise. Backbone-conditioned native Potts energy with AF3 amino-acid IDs, float64 accumulation and complex-minus-partners cycle. Sampling/packing options present in a config are not evidence that they were used for scoring. |
| FAMPNN | `fampnn_0_3_cath.pt`; sequence-only disabled, native side-chain procedure, 50 linear steps, step scale 1.5, churn 0, noise 1. Seed from variant/system SHA256, without labels. Recorded PPI readout is complex-minus-partners log-odds. |
| CarbonDesign | Native MRF(MUT) − MRF(WT), summed over changed physical chains with the auxiliary ESM-2 encoder. This is a chainwise readout, not an invented cross-partner binding cycle. Unsupported lengths/inputs remain missing. |
| ESM-IF1 | Fixed `esm_if1_gvp4_t16_142M_UR50` weight and geometry. Native autoregressive sequence likelihood. The checked multichain PPI worker places each changed target chain first using the native multichain coordinate convention; it sums full-target log-likelihood differences over changed chains, retaining partner coordinates. GPU forward/CPU native loss summation is preserved. |
| ESM-2 | `esm2_t33_650M_UR50D`; FP32 masked-marginal scoring with the frozen mutation/window adapter. Sequence-only input does not become partner-structure modeling. Preserve the original multi-site masking/context rule when regenerating scores. |
| ESM-1v | Five UR90S members 1–5; mean log-odds, frozen focal window up to 1,022 residues. Preserve multi-site context, per-chain handling and ensemble member identity; do not substitute one member for the ensemble. |
| MIF | Original MIF-4 model. The checked PPI worker uses per-physical-chain WT single-mask log-odds summed additively at mutation sites; it retains insertion-aware numbering/gaps and does not concatenate chain boundaries. This is not a thermodynamic binding cycle. Historical stability full-sequence-likelihood scores have separate provenance. |
| SaProt | `SaProt-650M-PDB`; freeze WT Foldseek 3Di tokens, mask amino acids at the joint target set, marginalize AA probabilities over structure states, and sum log-odds with float64 accumulation. Foldseek, token mapping, model and scoring-subgraph SHAs are separate assets. |
| ProSST-4096 | Fixed 4,096-token structure vocabulary, exact AA/structure-token alignment and original mutation readout. Freeze the quantizer and model separately; a model name alone does not identify both. |
| VenusREM | Original ProSST-2048 retrieval-augmented readout with real MSA and historical α = 0.8. Preserve retrieval database version, query sequences, filtering, MSA files and hashes; no label-fitted replacement mixing weight. |
| StructureDCA / StructureDCA [RSA] | Per-protein MSA Potts fit, not a fixed global neural checkpoint. Archived settings: 8 Å contacts, λh = λJ = 1, asymmetric regularizer 0.001, minimum identity 0.25, sequence weighting threshold 0.8, at most 2,000 PLM iterations. Retain RSA branch and MSA provenance separately. |
| Pythia, R2 only | Native single-site MUT/WT log ratio; multiple substitutions use explicitly additive WT-context single-site scores. Do not describe this extension as a native jointly modeled high-order energy. |
| FoldX | Original licensed binary and rotabase identities; RepairPDB → complete multi-substitution BuildModel; five paired runs at 298.15 K, pH 7, ionic strength 0.05 M. Score favorable effects as negative MUT-minus-WT ΔΔG. PPI additionally evaluates WT/MUT binding energy with frozen partner groups. Preserve actual command/receipt details and unsupported-input reasons. |

## Re-running an external method

1. Obtain the original implementation and weights from its author, together with the correct license. Pin the actual code revision, weight SHA256 and every auxiliary encoder/tokenizer/quantizer. Public code availability and training-data independence are separate properties.
2. Restore the selected benchmark's exact label-free input roster: coordinate SHA, chains/partners, insertion-aware residue map, WT residues, final multi-site genotype, and source/condition fields. Check every WT site and backbone requirement before scoring. Do not silently repair a mismatch by changing the biological input.
3. Recreate the recorded method-specific readout, precision, random seed/decoding schedule, window/mask rules and retrieval assets. Export one score or explicit NA reason per prediction ID, preserving raw method scores and the separately declared favorable-effect sign.
4. Join the frozen observation roster and run the same metric code as the release, reporting native and common-ID coverage. Compare only matching label, structure, graph, method and checkpoint contracts. Keep inferred or unavailable training exposure as unknown.

Exact command-line reruns for all methods are not provided by this repository because the complete original manifests, coordinate/mutation maps, retrieval assets and software environments are not all published. The table above documents the available original execution evidence; it does not fill these gaps with guessed defaults. The package does not install or redistribute FoldX, rotabase, Rosetta, or external model weights.

Official implementation/documentation entry points include [ProteinMPNN](https://github.com/dauparas/ProteinMPNN), [PottsMPNN](https://github.com/KeatingLab/PottsMPNN), [COORDinator](https://github.com/alexjli/terminator_public), [ESM](https://github.com/facebookresearch/esm), [CarbonDesign](https://github.com/zhanghaicang/carbonmatrix_public), [SaProt](https://huggingface.co/westlake-repl/SaProt_650M_PDB), [ProSST](https://huggingface.co/AI4Protein/ProSST-4096), and [FoldX BuildModel](https://foldxsuite.crg.eu/command/BuildModel). For other methods, obtain the source revision recorded with the originating saved-score artifact; a guessed repository URL is not a reproducible source identifier.
