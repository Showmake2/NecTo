# Own auxiliary models

These are the additional NecTo models used in Extended Data 2–3 and 8.
They have independent checkpoint identities and explicit inference entrypoints.
The external comparison methods are documented separately under
[`reproduction/baselines`](../../reproduction/baselines).

| CLI model | Architecture/training difference | Parameters | Stored checkpoints |
|---|---|---:|---|
| `filtered` | BB architecture trained with the frozen benchmark/homology exclusion recipe | 8,123,469 | 0, 10k, …, 150k |
| `node` | Independent SelfNet replaced by a post-message node linear 320→20 site-energy head | 8,048,716 | 0, 10k, …, 150k |
| `none` | Independent SelfNet removed; site self-energy is zero | 8,042,296 | 0, 10k, …, 150k |

There are **48 checkpoints**, totalling **1,556,113,712 bytes**. Their exact
paths, sizes and SHA256 values are in
[`checkpoint_inventory.json`](checkpoint_inventory.json).
[`configs/`](configs) and [`source/`](source) preserve the original frozen
configurations, factories and site-ablation implementation. Historical author
paths in those files provide provenance; inference resolves files in this
checkout.

## Installation and model assets

Install the main software environment described in [the core guide](../README.md).
The auxiliary loader uses the **main model package**, including
`code/weights/necto_BB150k.pt` and `directions960.f64le`, to initialize the common
module layout and chemical-graph assets. It then strictly replaces every
registered parameter and buffer with the selected auxiliary checkpoint.
The node/none models remove SelfNet from that layout and use their own frozen
architecture source. The shared exposure directions are a fixed asset.

For deployment, extract the software, main model and optional auxiliary-model
archives into the same `NecTo-main` checkout. Benchmark inference also needs
the paper-data archive. See [the data archive guide](../../data/README.md).
Weights resolve to:

```text
data/model/auxiliary/
  checkpoints.json
  filtered/step000000.pt ... step150000.pt
  node/step000000.pt     ... step150000.pt
  none/step000000.pt     ... step150000.pt
```

The author-server transport archive is
`/cluster/data/hushantong/NecTo-main/data/auxiliary-packages-v1/NecTo-own-auxiliary-models.tar`.
It contains the same 48 checkpoints and registry under a `NecTo-main/` root.
Its size is **1,556,234,240 bytes** and SHA256 is
`628968665c4f92fe0c16e3ccf9e66ddc7bdbe12c43d1b40484b84b73b0575248`.
[The package manifest](data_package_manifest.json) records every member.
The final distribution also supplies a separate auxiliary-model ZIP with its
own archive digest. Use the archive type and digest stated by its manifest.

## Commands

Run from the `NecTo-main` root. Global arguments precede the subcommand:

```bash
python code/auxiliary/run.py --model filtered inspect
python code/auxiliary/run.py --model node --step 150000 predict --pdb code/examples/1UBQ.pdb --input code/examples/variants.csv --output reproduction/output/aux-node/example.csv
python code/auxiliary/run.py --model none --step 150000 batch-binding --manifest data/paper/result_02/inference/binding/scoring_manifest.json.gz --output reproduction/output/aux-none/binding-smoke --max-jobs 1
```

Use `--device cuda:0` before the subcommand for CUDA. On Linux, the entrypoint
establishes a `NecToAuxInfer` process identity before model loading and preserves
the active environment's Python paths. CUDA inference verifies the actual
process name through `nvidia-smi` before a model forward pass.

`predict` uses PDB author identifiers. `batch-stability` uses the original joint
target sets and WT48 graph. `batch-binding` uses the frozen prepared x0 input
and original CUDA common-g1 graph. The manuscript readouts are interaction-only
stability and raw cross-partner I for binding. Scores retain their arbitrary
model units. `--protocol full` on `predict` selects the full diagnostic readout.
For binding, `--protocol single_I_multi_Full` selects the historical single-I,
multiple-Full branch.

The checkpoint sweep regenerates predictions at each selected weight snapshot:

```bash
python code/auxiliary/run.py --model filtered curve --steps 10000,150000 --task binding --max-jobs 1 --output reproduction/output/aux-filtered/two-step-smoke
python code/auxiliary/run.py --model node --device cuda:0 curve --steps all --task both --output reproduction/output/aux-node/all-steps
```

`all` selects the 15 published 10k-to-150k checkpoints; include `0` explicitly
when needed. Each step gets separate generated predictions and a receipt.
`--max-jobs 1` reports an incomplete-cohort smoke check. Omit it for full
benchmark inference. The sweep loads stored weights and performs inference;
the original model is not retrained. Original scalar training-loss traces
are stored under `data/paper/result_02/training_trace/`.

For custom prepared inputs, import `load_engine` from `loader.py` and use the
same `score_prepared(..., export_tables=True)` interface as the main Engine.
Changing checkpoints clears cached tables; the checkpoint SHA also participates
in the cache identity.

## Actual checks

[Final-model smoke checks](validation/final_models_smoke.json) used the real
150k weights for stability and PPI inference on CPU. The node/none models also
matched seven tensors from the original factory's saved forward outputs
byte-for-byte. The none model returned exactly zero self-energy.
[The main checkpoint cache regression](../validation/checkpoint_cache_regression.json)
verified that the same prepared mutation mask changes its raw tables and score
from 10k to 150k, and returns to the frozen 150k reference within tolerance.
These bounded checks are separate from full-cohort auxiliary inference and
fresh training.

[All 48 checkpoint checks](validation/all_48_checkpoints_load.json) verified
each weight hash, step/seed/variant/config identity, strict state loading and
finite model tensors. This validates the stored snapshots without retraining
them or repeating the complete benchmark at all 48 points.
