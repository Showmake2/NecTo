# Comparator inference and source records

Result 2 uses 13 folding and 13 binding comparators, with 16 distinct external methods. The [unified CSV pipeline](UNIFIED_CSV.md) runs NecTo and these methods in separate environments and joins outputs by row ID.

Start with the [agent setup workflow](../../.agents/skills/necto-reproduce/references/reviewer_workflow.md) or a family guide below. [methods.json](methods.json) records task rosters, official sources, model/source hashes, configurations and execution records. [METHODS_REPORTING.md](METHODS_REPORTING.md) supplies the manuscript protocol table.

## Methods

F/B denotes inclusion in the manuscript folding/binding comparison.

| Method | Task | Model and readout | Guide |
|---|---|---|---|
| ProteinMPNN | F, B | `v_48_020`; full-sequence likelihood, task-specific order/reduction | [Structural](adapters/structural/README.md) |
| PottsMPNN | F, B | `pottsmpnn_msa_20.pt`; joint directed Potts energy; binding cycle | [Structural](adapters/structural/README.md) |
| COORDinator | F, B | Multichain `net_best.pt`; CPU direct-complex energy | [Structural](adapters/structural/README.md) |
| Caliby | B | `caliby.ckpt`; direct-complex Potts energy | [Structural](adapters/structural/README.md) |
| ESM-2 | F, B | `esm2_t33_650M_UR50D`; WT masked marginals | [Sequence](adapters/sequence/README.md) |
| ESM-1v | F, B | Five UR90S members; mean mutation log odds | [Sequence](adapters/sequence/README.md) |
| ESM-IF1 | F, B | `esm_if1_gvp4_t16_142M_UR50`; target-first multichain likelihood | [Sequence](adapters/sequence/README.md) |
| SaProt | F, B | `SaProt-650M-PDB`; WT Foldseek 3Di and joint AA masks | [Sequence](adapters/sequence/README.md) |
| ProSST-4096 | F, B | Fixed model, AE and 4,096-state quantizer | [Sequence](adapters/sequence/README.md) |
| MIF | F, B | Original MIF; physical-chain WT single-mask additive log odds | [Sequence](adapters/sequence/README.md) |
| Pythia | F | c and p models; WT-context additive single-site log ratios | [Sequence](adapters/sequence/README.md) |
| FAMPNN | B | `fampnn_0_3_cath.pt`; native single/multiple scoring | [Special](adapters/special/README.md) |
| CarbonDesign | B | Default checkpoint plus ESM-2; changed-chain MRF differences | [Special](adapters/special/README.md) |
| FoldX | F, B | RepairPDB, complete-genotype BuildModel, five paired runs | [Special](adapters/special/README.md) |
| VenusREM | F | ProSST-2048 plus genuine MSA retrieval; α=0.8 | [Special](adapters/special/README.md) |
| StructureDCA | F | Per-input MSA Potts fit and joint-genotype evaluation | [Special](adapters/special/README.md) |

All 16 methods have recorded small forward tests in [unified_inference_20261201.json](validation/unified_inference_20261201.json). Per-method receipts identify tested inputs and reference differences. Deployment requires the registered assets, compatible environments, FoldX licensing and input-specific MSAs where applicable.

## Audit and export

```bash
python reproduction/baselines/audit.py --output reproduction/output/my-baseline-audit.json
python reproduction/baselines/export_requests.py --task folding --limit-jobs 1 --output reproduction/output/folding-baseline-requests.jsonl.gz
python reproduction/baselines/export_requests.py --task binding --coordinate-view native --limit-jobs 1 --output reproduction/output/binding-baseline-requests.jsonl.gz
```

These commands inspect records and export label-free requests. For row-oriented input to the runners, use `export_csv.py` as described in [UNIFIED_CSV.md](UNIFIED_CSV.md). Binding exports select `native`, `x0` or `x1` explicitly.

## Paper IDs and evaluation

| Task | Input and score records | Current comparison |
|---|---|---|
| Folding | `data/paper/result_02/inference/stability/scoring_manifest.json.gz`; source IDs map to `unit_id` through `source_row_membership.csv.gz`. External columns are in `folding/raw_units_scores.csv.gz`; BB150k scores are in `interaction_unit_predictions.csv.gz`. | Raw table: 369,093 genotype–endpoint units. Figure 2: 366,334 units in 664 backgrounds. |
| Binding | `data/paper/result_02/inference/binding/scoring_manifest.json.gz`; retain `prediction_id`, partner groups, canonical chain map and author residue keys. Scores join to experimental observations by prediction ID. | 5,291 quantitative observations before metric eligibility; Figure 2: 5,089 observations in 255 backgrounds. |

The binding archive contains 7,389 IDs per saved method, including historical columns. VenusREM and StructureDCA [RSA] are additional saved binding methods; the main comparison selects the registered 13-method roster.

One prediction can serve multiple observations. Keep that multiplicity, endpoint restrictions and background eligibility when calculating metrics with `results/result_02.py`. New predictions record input/model hashes, `protocol_id`, score direction, status and reason. Scores are favourable upwards, retaining each method's joint, additive, chainwise or cycle definition.

## Source and environment records

`archive/*.py.txt` preserves the original experiment wrappers as reference text, with hashes in [source_index.json](source_index.json). Execute the portable `adapters/` runners. `environments/` and family guides record upstream requirements and observed versions; the agent workflow uses these records to create local environments and configurations.
