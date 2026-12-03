# Sequence and structure-token adapters

Seven methods accept normalized requests from the [unified CSV pipeline](../../UNIFIED_CSV.md): ESM-2, five-member ESM-1v, ESM-IF1, SaProt, ProSST-4096, MIF and Pythia.

```bash
python reproduction/baselines/adapters/sequence/run.py --method ESM-2 --input requests.jsonl --output predictions.jsonl --config my-assets.json --device cpu
```

Use [config.example.json](config.example.json) with local absolute paths, or a combined `methods` mapping. An asset accepts a path or `{path,sha256}`. Source and auxiliary hashes are in [asset_pins.json](asset_pins.json); model hashes are checked by the kernel.

## Assets and readouts

| Method | Configuration | Scoring |
|---|---|---|
| ESM-2 | `weights`: original `esm2_t33_650M_UR50D.pt` | FP32 WT single-site masked marginals, physical-chain focal windows up to 1,022 residues; sum independent mutation log odds. |
| ESM-1v | `weights`: all five UR90S members 1–5 | Same site/window rule; arithmetic mean across members. The original checkpoints total about 39 GB. |
| ESM-IF1 | `weight`: `esm_if1_gvp4_t16_142M_UR50.pt` | N/CA/C geometry; changed target chain first, native multichain concatenation and NaN spacers. Full target-chain MUT−WT log likelihood, GPU forward/native CPU reduction. |
| SaProt | `model_dir`, `foldseek` | Real WT Foldseek 3Di; joint AA target masks, visible WT structure tokens, marginalization over 21 structure states, FP64 log odds. |
| ProSST-4096 | `model_dir`, `source_dir` | Fixed AE/4,096-state cluster, complete standard-residue NCACO chain, A/1..L numbering. Exact token sequence, +3 token offset, BOS=1/EOS=2, WT-visible additive log odds. |
| MIF | `weight`: `mif.pt`, `source_dir` | Original MIF, 3,442,338 parameters, 30-token alphabet; full-chain graph, one target masked at a time, other identities WT; additive target log odds. |
| Pythia | `source_dir`, `weights`: original c and p | Native softmax/NumPy log ratio, summed across both models and WT-context mutation sites; favourable sign. Observed CB is retained, with the author's virtual-CB fallback. Folding roster. |

Pythia source/weight pins are in `../../records/Pythia_backend_contract.json`.
MIF source Git-blob pins and the exact checkpoint identity are recorded in
`reference/mif_asset_metadata.json` and `../../methods.json`. SaProt's two fixed
historical provenance JSONs are supplied in the reproduction skill's
`assets/saprot_provenance/`; copy them unchanged into the local model directory.

## Input preparation

PDB parsing uses the first model, physical chains and blank/A alternate locations,
with blank records preferred. MSE maps to MET. Mutation keys retain author
numbering, insertion codes and checked `sequence_index`. RF14 uses the original
`seq`, `xyz[L,14,3]`, `mask[L,14]` and reference sequence. Every target must map;
an unsupported target rejects the complete genotype.

MIF retains author-numbering gaps/insertion advances as X/NaN positions. RF14
retains the observed envelope and internal known sequence/missing coordinates.
Current folding source branches—ordinary datasets, MegaScale and the two case
sources—select WT single-mask additive MIF. Selectors and hashes are in
[provenance.json](provenance.json). SaProt's original folding-source acceptance
records and all task-specific wrapper identities are retained there as well.

## Environment and execution

Install the fixed upstream source and its dependencies in an isolated environment.
[requirements-observed.txt](requirements-observed.txt) and
[environment_observed.json](validation/environment_observed.json) record the tested
runtime. Match PyG/scatter/cluster wheels to the chosen PyTorch/CUDA build.
The adapter supplies the documented Biotite `filter_backbone` compatibility alias
using `filter_peptide_backbone`. Model assets are acquired before execution.

Linux execution uses a `NecTo` executable and records PID/start ticks/comm/argv;
CUDA identity is checked before scoring. Foldseek runs as `NecTo-Foldseek`.
Each request returns `scored`, `noop`, `unsupported`, `missing_asset` or `error`.
Failures retain `score:null` and a reason. In-session reuse records
`native_forward_calls_in_session` and `frozen_table_reused`.

## Recorded checks

| Record | Executed input and result |
|---|---|
| `validation/smoke_receipt.json` | Seven real method checks: 1UBQ K27R, exact request repeat, no-op and absent input. First score uses a forward; repeat uses the in-session result; missing input stays explicit. |
| `validation/attempt_01/` | Initial Biotite import failures and successful pre-fix method outputs. |
| `validation/rf14_receipt.json` | M1261:676, a real three-mutation RF14 row, scored by MIF, ESM-IF1 and Pythia. |
| `validation/rf14_frozen_comparison.json` | Pythia exact; MIF difference 2.38×10⁻⁷; ESM-IF1 difference 6.10×10⁻⁵. |
