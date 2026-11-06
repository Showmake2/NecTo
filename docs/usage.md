# Using the frozen NecTo model

For most users, the **local website is the recommended entry point** for predictions, structure inspection and contribution analysis. Use the command line or Python for batch workflows and integration into your own scripts. See [USER_GUIDE.md](../USER_GUIDE.md) for the guided route.

The package requires Python 3.10 or later; the step-by-step tested installation uses Python 3.12. Follow [the isolated environment and pinned runtime setup](../USER_GUIDE.md#2-install) first, then install this checkout:

```sh
python -m pip install -e .
python -m necto_web --device cpu
```

PowerShell users can put each command on one line. `python -m necto` and `python -m necto_web` also work. The browser opens on `http://127.0.0.1:8765`; `--no-browser` disables automatic opening and `--port 8766` changes the port. The server binds only to loopback and runs one scoring job at a time. For a remote server, follow [the SSH tunnel instructions](../USER_GUIDE.md#start-the-application); the browser opens on your own computer while NecTo runs on the server. Uploaded structures and results stay in memory for the session. Export results before stopping the server.

The default weight file is `weights/necto.pt` in this source checkout. An installed wheel requires an explicit `--checkpoint /path/to/necto.pt` or `NECTO_CHECKPOINT`. Every load verifies SHA256 `459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434` before deserializing the original checkpoint. This is merged A1 seed42, step 150000, 8,150,790 parameters. The loader also seals the data, structural feature and architecture sources. A different checkpoint is rejected. Checkpoint and inputs must be trusted; arbitrary PyTorch training files may contain executable serialization metadata.

## Command-line inference for batch workflows

```sh
python -m necto predict --pdb examples/1UBQ.pdb --left A --input examples/1ubq_variants.csv --output outputs/1ubq.csv --device cpu
```

## CSV input and residue identity

The CSV requires a `mutations` column and accepts an optional `id` column. Each variant contains up to three substitutions, separated by semicolons:

```csv
id,mutations
single,A:K27R
double,A:K27R;A:D52N
wild_type,
explicit_identity,A:K27K
```

`A:K27R` means author chain A, wild-type K, PDB author residue number 27, mutant R. `A:K27AR` selects author residue 27 with insertion code A. `_:K27R` selects a blank chain ID. These are PDB residue identifiers, never atom serial numbers or zero-based sequence positions. Wild-type identity, chain membership, insertion code and complete N/CA/C/O backbone are checked. Duplicate positions are errors. Missing-backbone or unknown residues cannot be selected for mutation. Nonprotein ligands and waters are displayed by the browser but excluded from model inputs. MSE is mapped to methionine. Only the first PDB model and blank/A alternate locations are used; blank locations take precedence.

The output contains one row per input row, in the original order. `status=scored` identifies a finite score, `noop` identifies unchanged sequence with score exactly zero, and `NA` retains a variant that could not be evaluated with its explicit error. Identity substitutions are removed before choosing hidden sites: `A:K27K;A:D52N` has the same target set as `A:D52N`. Invalid variants are never zero-imputed or silently omitted. Exit status is 0 when all rows succeed, 2 when an output includes any NA rows, and 1 for a request-level failure. `<stem>.mapping.csv` records the model index to author-residue map; `<stem>.json` records model/structure identity, protocol, warnings and coverage. For `--output outputs/1ubq.csv`, the companions are `outputs/1ubq.mapping.csv` and `outputs/1ubq.json` (the `.csv` suffix is replaced). Use `--mapping` to choose a different mapping path.

For `ddg`, choose exactly one `--left` chain. For PPI use `--task ppi --left A --right B`; each partner may contain comma-separated chains, with no overlap. For example, `--left A,C --right B` treats A+C as one partner. Missing chains are errors. The bundled ordinary workflow uses ubiquitin 1UBQ. The browser also retains the existing 2PTC structure example for checking partner selection.

## Score protocols and interpretation

The CLI and browser share `necto.inference.Engine` and the same checkpoint loader. The current protocol names are:

| Mode | Score readout | Graph convention |
| --- | --- | --- |
| `ddg_conditional_fp32` | E(WT) − E(mutant), with the existing FP32 conditional-table readout | Single selected chain; contiguous model residue indices, as in the previous browser |
| `ppi_regraph_partners_fp64` | Complex score delta minus each isolated partner's score delta, with canonical FP64 readout | Encode the complex and each affected partner separately; recompute neighbor graphs for each partner |

Higher scores indicate greater model preference under the declared protocol. Scores have arbitrary statistical units; they are not measured ΔΔG, binding affinity, melting temperature, or kcal/mol. The browser's explanation uses the model's fixed zero-sum gauge, assigns each local field to its residue and splits each undirected pair equally between endpoints. This algebraic allocation does not establish a causal molecular mechanism. Structural colors refer to the uploaded coordinates, not a predicted mutant structure.

The paper's Result 3/4 interpretation analyses use a saved common graph/fixed structural view. Their fixed-graph scores and I/F/G decompositions must not be substituted with the browser's separately regraphed partner scores. The browser preserves its existing graph construction and scoring mathematics while replacing the old F11 loader with merged A1. Its topology wrapper explicitly copies item `chain_idx` and `residue_idx` into the batch; the sealed training/efficiency `data.py` is retained byte-for-byte. Within a PPI chain the browser makes author indices monotone to handle insertion codes, adds the existing per-chain offset, and retains chain identities when constructing isolated partners. These details are recorded here because they can change encoder context.

The browser retains its prior exhaustive enumeration for small spaces and bounded beam search for large spaces. It is not the Figure 6 certified candidate-search implementation, and this package does not claim a new Figure 6 timing or numerical reproduction. In bounded beam mode, combinations outside the proposal shortlist may be missed; the report records whether the global optimum was exhaustively verified. Browser elapsed time is an application measurement and is not an isolated GPU benchmark.

## Python and checks

```python
from necto.model import PreparedContextPotts
from necto.inference import Engine
engine = Engine(device="cpu")
print(engine.identity)
```

The architecture uses the bundled ProteinMPNN utility module by default, without a workstation-specific path config. `proteinpotts.data`, `proteinpotts.features`, and `pottsenergy.arch` are the frozen implementations required by this checkpoint. `necto.model.PreparedContextPotts` preserves the frozen forward implementation; only its stale introductory development comment was removed.

Run the CPU checks from this checkout:

```sh
python -m unittest discover -s tests -p 'test_inference*.py' -v
```

The model checks load the released checkpoint, verify parameter/source identity, compare conditional readout with native energy differences, verify no-op and target masking invariants, and check preservation of residue/chain topology. The explanation checks reconcile undirected pair accounting against explicit energies. The PDB/CSV checks cover blank chains, insertion codes, wild-type mismatches, invalid identifiers, duplicate positions and missing backbone. These are software/numerical checks; they do not validate experimental effects.
