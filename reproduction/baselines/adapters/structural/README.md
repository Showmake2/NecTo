# Structural baseline adapters

ProteinMPNN, PottsMPNN, COORDinator and Caliby run their native model/scoring
functions on normalized requests from the [unified CSV pipeline](../../UNIFIED_CSV.md).

```bash
python reproduction/baselines/adapters/structural/run.py --method ProteinMPNN --input requests.jsonl --output output/ProteinMPNN.jsonl --config structural-assets.json --device cuda:0
```

Install the fixed upstream source in an isolated environment and fill
[config.example.json](config.example.json) with local paths. Paths may be absolute
or relative to the configuration file. Source files and checkpoints are checked
against [methods.json](../../methods.json).

## Models and protocols

| Method | Required configuration | Native favourable-effect readout |
|---|---|---|
| ProteinMPNN | `source_dir`, `checkpoint`: `v_48_020.pt` | K48, noise 0, complete changed sequence, coupled WT/MUT order. Folding v3: full sum log likelihood, seed `int(input_sha256[:8],16)`. Binding: mean valid-residue full-complex log likelihood, seed from SHA256(input hash + native chain order). Score MUT−WT. |
| PottsMPNN | `source_dir`, `checkpoint`: `pottsmpnn_msa_20.pt` | `run_encoder → functionalize_etab → pad(0,2,0,2) → calc_eners(filter=False)`. Simultaneous genotype and native directed Hamiltonian. Folding WT−MUT; binding complex−left−right cycle. |
| COORDinator | `source_dir`, `checkpoint`: multichain `net_best.pt`, `model_hparams` | Fixed CPU reference; K=min(30,L), noise 0, complete standard backbones, three-decimal coordinates. Reciprocal terms averaged, self terms once. Direct-complex WT−MUT. |
| Caliby | `source_dir`, `checkpoint`: `caliby.ckpt` | Native featurizer, AF3 IDs, batch 1, `noise=None`, `compute_potts_params` and CPU FP64 `compute_potts_energy`. Simultaneous genotype; direct-complex WT−MUT. First context is checked against author `score_samples`. |

COORDinator overrides a shared CUDA request to CPU and records the reason.
The recovered K30 helper and its equality check are in
[native_helpers.py](native_helpers.py), with hashes in
[source_provenance.json](source_provenance.json).

## Input and execution records

PDB inputs retain physical chains, author numbers, gaps and insertion codes.
ProteinMPNN/PottsMPNN use author `parse_PDB` and `tied_featurize`, validating WT
identity and backbone at each target. RF14 folding inputs use `seq/xyz/mask` and
one-based reference positions; missing atoms enter native featurization as NaN.
Caliby writes observed atoms using the MSE-parent and blank-preferred altloc rules.

Consecutive requests may reuse geometry/tables for the same verified input,
task and partner groups. Metadata records `frozen_table_reused` and the forward
count; file changes trigger a new hash check. ProteinMPNN evaluates the changed
sequence through its decoder. Linux runs as `NecTo-Struct`; CUDA identity is
checked after allocation. Temporary/compiler caches default beside the output;
`NECTO_BASELINE_CACHE_DIR` selects another location.

Each ID returns a finite favourable score, zero/no-op, or an explicit
`unsupported`, `missing_asset` or `error` reason. `raw_score` retains native
energies/likelihoods and metadata records source, weight, environment and process.

## Recorded comparisons

| Input/check | Result |
|---|---|
| Current 2OOB_A_B single/double | COORDinator and Caliby exact; ProteinMPNN maximum difference 1.1921×10⁻⁷. |
| PottsMPNN, same two binding variants | Maximum difference 4.8828×10⁻⁴ in native FP32 energies around 6,000; fixed-table batch-size 1/2/8 audit reproduces the reference range. |
| Current M1261 three/four-mutant RF14 folding rows | ProteinMPNN and PottsMPNN exact; COORDinator CPU differences 2.50×10⁻⁴ and 2.99×10⁻⁴. |

The current Caliby/COORDinator binding export uses the direct-complex worker.
Historical cycle branches remain in the source archive. ProteinMPNN folding uses
the recovered one-order payload-seed v3 protocol; historical four-order and
MegaScale seed branches retain their own source records. Per-source comparisons
use the matching input, seed and protocol identifiers.
