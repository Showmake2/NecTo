# NecTo core code

The manuscript model is **BB150k**, with 8,123,469 parameters, seed 42 and
step 150,000. Checkpoint SHA256:
`a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890`.
The checkpoint includes the monomer chemical graph buffers.

## Install and predict

From the `NecTo-main` root, in a Python environment containing PyTorch:

```bash
python -m pip install -e ./code
NecTo inspect
NecTo predict --pdb code/examples/1UBQ.pdb --input code/examples/variants.csv --output outputs/example.csv --task stability --left A
```

CPU is the default. For CUDA, install a matching PyTorch build and add
`--device cuda:0`. Editable installation uses `code/weights/necto_BB150k.pt`.
For wheel installation, set `NECTO_CHECKPOINT` and place
`directions960.f64le` beside the checkpoint. The loader verifies checkpoint
and architecture hashes before loading.

## Code and data flow

Module paths are relative to `code/src/`.

| Stage | Implementation | Contents |
|---|---|---|
| Parse inputs | `necto/pdb_reference.py`, `necto/stability_reference.py`, `proteinpotts/atoms.py` | Author residue IDs, RF14 coordinates and observed atom masks |
| Mask targets | `evaluation/r1_scoring_v2.py:context_from_prepared` | Joint target identity/sidechain masking |
| Build geometry | `models/common_graph.py`, `proteinpotts/features.py`, `pottsenergy/arch.py` | Fixed WT48 neighbors and selected WT coordinates |
| Run model | `necto/bb150k/model.py`, `atom_head.py`, `h30_parent.py` | SelfNet, visible atom c20 and hidden–hidden couplings |
| Read scores | `necto/bb150k/scoring/readout.py`, `scoring.py` | FP64 component sums and endpoint closure |
| Call API | `necto/api.py` | Model loading, protocols and contribution exports |
| Run paper batches | `necto/batch.py` | Prediction IDs, joint masks and prepared inputs |

```mermaid
flowchart LR
    A[WT PDB or prepared RF14 input] --> B[Author residue and partner mapping]
    B --> C[Joint target mask]
    C --> D[Hide target identity and native side chains]
    D --> E[WT48 graph and geometry]
    E --> F[BB150k model]
    F --> G[Self20 / atom c20 / HH tables]
    G --> H[Task readout and WT minus mutant]
    H --> I[Scores / atom contributions / receipts]
```

Start with [the API](src/necto/api.py), [batch handling](src/necto/batch.py)
and [the model](src/necto/bb150k/model.py). Input manifests connect paper
prediction IDs to structures, masks and observations. `source_manifest.json`
and `necto/source_seals.json` record implementation hashes.

## Readouts and API

| Task/protocol | Score |
|---|---|
| Stability: default `interaction_only` | WT−mutant visible atom + hidden–hidden terms |
| Binding: default `I` | WT−mutant cross-partner atom + hidden–hidden terms, all mutation orders |
| `full` | Stability total; binding complex−partner A−partner B total |
| Historical `single_I_multi_Full` | I for one effective substitution; joint Full for multiple substitutions |

Scores are learned compatibility changes in arbitrary units. PDB uploads
construct a WT48 graph; paper batches use frozen prepared x0 coordinates
and the original CUDA common-g1 graph from relaxed WT x1.

```python
from necto.api import Engine
engine = Engine(device="cpu")
result = engine.score(
    "code/examples/1UBQ.pdb",
    [dict(chain="A", number=27, insertion="", wt="K", mutant="R")],
    task="stability", left=["A"], protocol="interaction_only",
)
```

Prepared inputs use `engine.score_prepared(item, changes, metadata=metadata,
task="binding", protocol="I", graph=frozen_graph, export_tables=True)`.
`item` contains `X[L,4,3]`, `X14[L,14,3]`, `S[L]`, `atom_mask[L,14]`,
`mask[L]`, `partner[L]`, `residue_idx[L]` and `chain_idx[L]`. `changes` maps
zero-based residue indices to native20 amino-acid indices. Metadata supplies
`sequence` and unique `(chain, author_number, insertion)` IDs. `raw_tables`
exports self20, atom c20, HH20×20 and observation membership for each context.

## Manuscript batches

Install the data package, then run from the root:

```bash
NecTo batch-stability --manifest data/paper/result_02/inference/stability/scoring_manifest.json.gz --output outputs/result_02/stability --device cuda:0
NecTo batch-binding --manifest data/paper/result_02/inference/binding/scoring_manifest.json.gz --output outputs/result_02/binding --protocol I --device cuda:0
```

Binding uses the frozen x0/common-g1 tensors. Add `--max-jobs 1` for a smoke
run or `--export-tables` to save raw explanations. Outputs and run receipts
are written to the selected output directory.

## Validation

```bash
python -m unittest discover -s code/tests -v
```

| Check | Recorded result |
|---|---|
| Original/portable 2PTC model comparison | All 209 state tensors and 19 forward tensors have identical byte hashes |
| Wheel installation | Imported and predicted with an external checkpoint in a separate target directory |
| CUDA CLI and batches | Passed; actual `NecToInfer` GPU process identity verified with `nvidia-smi` |

Receipts are in `validation/`. CLI startup receipts use `NECTO_RUNTIME_DIR`
or `.NecTo-runtime` in the current directory, preserving the environment's
resolved Python paths when starting the named process.
