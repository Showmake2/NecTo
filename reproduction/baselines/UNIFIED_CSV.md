# One CSV, multiple methods

`pipeline.py` starts each method in its own environment and appends scores, statuses and reasons to `predictions.csv`, joined by unique `id`. Original rows, measurements and notes are retained; model requests contain inputs and mutations.

For automatic setup, give an agent the [reviewer workflow](../../.agents/skills/necto-reproduce/references/reviewer_workflow.md). It discovers the machine, acquires pinned assets, creates environments and generates the local configuration. Sources and required assets are listed in [methods.json](methods.json) and the adapter guides.

## Run a small CSV

Run from the repository root. Keep the same device, input and configuration for planning and execution:

```bash
python reproduction/baselines/pipeline.py plan --input reproduction/baselines/examples/input.csv --methods NecTo,ESM-2,ProteinMPNN --config my-baselines.json --output reproduction/output/my-comparison --device cuda:0
python reproduction/baselines/pipeline.py run --input reproduction/baselines/examples/input.csv --methods NecTo,ESM-2,ProteinMPNN --config my-baselines.json --output reproduction/output/my-comparison --resume --device cuda:0
```

Use `--device cpu` on a CPU machine. For NecTo alone, `--config` is optional when the current environment has the [core package](../../code/README.md) installed. `--methods all` selects NecTo and 16 external methods; task-specific rosters apply to each row.

## Input columns

| Column | Format |
|---|---|
| `id` | Unique, nonempty row ID. Give repeated experimental observations separate IDs. |
| `task` | `folding` or `binding`. |
| `input_path` | PDB or RF14 file; `pdb_path` is an alias. Relative paths resolve from the CSV directory. |
| `input_kind` | `pdb` or `rf14`; PDB extensions can be inferred. RF14 uses the original `seq/xyz/mask` payload. |
| `left`, `right` | Comma-separated physical chains; `_` denotes a blank chain ID. Folding selects one left chain; binding requires disjoint partner sets. |
| `mutations` | `A:K27R;B:S146R`; one joint genotype per row. Insertion-code example: `A:G27AV`. Retain declared WT→WT sites. |
| `numbering` | `author` (default), or one-based within-chain `sequence`. PDB requests are WT-checked and normalized to author IDs. |
| `reference_sequence` | Required for RF14; optional and checked for PDB. |
| `context_path` | Optional label-free paper sidecar from `export_csv.py`; relative to the CSV. |

See [examples/input.csv](examples/input.csv). Each adapter retains its input preparation and scoring protocol. FoldX requires a licensed binary and rotabase; VenusREM/StructureDCA require genuine input-specific MSA or fitted assets.

## Export paper inputs

Export on the calculation host so paths point to its extracted data:

```bash
python reproduction/baselines/export_csv.py --task folding --max-jobs 1 --max-rows-per-job 2 --output reproduction/output/folding-inputs
python reproduction/baselines/export_csv.py --task binding --coordinate-view native --max-jobs 1 --max-rows-per-job 2 --output reproduction/output/binding-inputs
python reproduction/baselines/pipeline.py run --input reproduction/output/binding-inputs/input.csv --methods NecTo,ProteinMPNN,PottsMPNN,COORDinator,Caliby --config my-baselines.json --device cuda:0 --output reproduction/output/binding-new-predictions
```

Remove both limits for a full input export. Folding source-row IDs map through the frozen membership table to evaluation units. Binding `prediction_id` maps to one or more observations. Result 2 analysis applies the cohort, censoring, background and metric rules.

Select binding coordinates explicitly: `native`, `x0` or `x1`. Paper NecTo sidecars select frozen x0/common-g1 tensors and all-order I; new PDB requests construct a WT48 graph. Per-method outputs record these choices.

## Outputs and resume

| Output | Contents |
|---|---|
| `requests.jsonl` | Normalized, label-free requests. |
| `predictions.csv` | Original rows plus `<method>`, `<method>__status`, `<method>__reason`. |
| `methods/<method>/` | Model logs, full prediction JSONL and SHA256 receipt. |
| `receipt.json` | Row counts, method coverage, gaps and final CSV hash. |

Missing, failed and unsupported predictions have empty scores and a reason. Methods outside a row's task roster receive `not_applicable`. Missing applicable rows produce exit code 2 and a count in `gaps`. Computed zeros and protocol-specific no-ops retain their execution metadata.

`--resume` accepts completed outputs with matching input, structure, sidecar, configuration and adapter hashes. Changed assets or protocols use a new output directory. Full metadata streams to JSONL; the merge index retains scores, statuses, reasons and forward flags. In-session WT-table reuse is recorded by `frozen_table_reused` and the forward count.

See [unified_inference_20261201.json](validation/unified_inference_20261201.json) for executed small tests and paper-reference comparisons.
