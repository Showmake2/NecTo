# Model inference

Install the [core package](../code/README.md) and extract the model and paper-data
archives. Endpoint predictions use the 150k checkpoint; trajectories use their
registered checkpoint archives.

## Unified entry

```bash
python reproduction/infer.py --result all --scope smoke --device cpu --output reproduction/output/forward-plan --dry-run
python reproduction/infer.py --result all --scope smoke --device cpu --output reproduction/output/forward-smoke
python reproduction/infer.py --result all --scope full --device cuda:0 --output reproduction/output/forward-full
```

Choose a new output directory. `inference_receipt.json` and individual logs record
commands, exit codes, counts and reference differences. `smoke` selects small
structure/checkpoint subsets; `full` evaluates the supplied NecTo cohorts.

## Result 2: folding and binding

```bash
NecTo batch-stability --manifest data/paper/result_02/inference/stability/scoring_manifest.json.gz --output reproduction/output/folding-forward --device cuda:0
NecTo batch-binding --manifest data/paper/result_02/inference/binding/scoring_manifest.json.gz --coordinate-view x0 --graph-view frozen --protocol I --output reproduction/output/binding-forward --device cuda:0
```

| Task | Input and aggregation |
|---|---|
| Folding | 795 original jobs with declared joint masks, including unchanged targets. Current score `S_atom + S_HH`; `score_full` and components are also written. Map 372,882 source prediction IDs through `source_row_membership.csv.gz` to genotype–endpoint units. Figure 2 uses 366,334 observations in 664 backgrounds. |
| Binding | 264 contexts / 4,697 prediction IDs. Use prepared RF14 coordinates, mapped mutations and original common-g1 graph with `--graph-view frozen`. Interface I applies to all mutation orders. The label roster contains 5,400 observations; Figure 2 uses 5,089 in 255 backgrounds after quantitative/common-cohort filters. |

Historical `single_I_multi_Full` remains separately named. Reconstructed CPU
nearest-neighbour graphs are available for diagnostics; paper scoring selects
the registered prepared graph.

Compare final-checkpoint outputs:

```bash
python reproduction/compare_predictions.py --stability reproduction/output/folding-forward/source_predictions.jsonl.gz --binding reproduction/output/binding-forward/source_predictions.jsonl.gz --output reproduction/output/prediction-comparison --require-full
```

The comparison maps source IDs to genotype–endpoint units and checks cohort
coverage and raw-score differences. Default score tolerance is `1e-4`.
Subset checks omit `--require-full` and report missing IDs. Unknown IDs, NA and
non-finite predictions produce explicit failures.

Evaluate stored benchmark checkpoints:

```bash
python reproduction/infer_learning_curve.py --steps all --task both --device cuda:0 --output reproduction/output/benchmark-checkpoints
```

This scores the fixed inputs at 10k, 20k, …, 150k and records checkpoint hashes.
For a small test use `--steps 10000 --max-jobs 1`. Original training-window values
are reconstructed from scalar logs by the Result 2 analysis.

## Result 3: self-energy and atom chemistry

```bash
python reproduction/infer_result03.py --mode all --device cuda:0 --output reproduction/output/result03-forward
```

The command regenerates six illustrated atom c20 tables and self-energy outputs
for 763 structures / 246,095 positions. Use `--limit-structures 1` for a small
self-energy check. `--with-rsa` also recalculates coordinate-derived solvent
exposure; otherwise analysis uses the saved RSA features.

```bash
python reproduction/run.py --result 3 --self-scores reproduction/output/result03-forward/self/self_sites.csv.gz --output reproduction/output/result03-new-analysis
```

With newly computed RSA, add
`--rsa reproduction/output/result03-forward/self/native_rsa.csv.gz`.
The 198-structure contact cohort is registered in
`data/paper/result_03/inference/contacts`, with contact definitions, matched
controls, sequence clusters and geometric annotations.

## Result 4: contact contributions over training

```bash
python reproduction/infer_contacts.py --steps 150000 --max-structures 1 --device cpu --output reproduction/output/contact-smoke
python reproduction/infer_contacts.py --steps all --device cuda:0 --batch-size 8 --output reproduction/output/contact-trajectory
```

The scorer evaluates 48,338 registered physical queries across 198 structures and
writes `stepXXXXXX.npz` with query indices, signed sums, magnitudes and shares.
Invariant geometry is cached; each structure/checkpoint's first batch is checked
against a full forward. The receipt compares arrays and finite-value masks with
the reference using a per-query CPU/CUDA tolerance of `3e-5`.

`--resume` requires matching script, inputs, checkpoints, device and batch settings.
Analyse all 16 complete arrays with the fixed registry and cluster bootstrap:

```bash
python reproduction/run.py --result 4 --fresh-contacts reproduction/output/contact-trajectory --output reproduction/output/contact-new-analysis
```

Fresh-array analysis uses `3e-5` forward tolerance; saved-array numerical analysis
uses `2e-12`. Original magnitude/share reference runs retain their floating-point
differences. The registered T-shaped cohort has 127 contacts; the manuscript
Methods text lists 126.

## Result 5: mutation-to-atom cases

```bash
python reproduction/infer_result05.py --device cpu --output reproduction/output/result05-forward
```

| Case | Input and readout |
|---|---|
| CI2 D55G | 7A1H, folding interaction score. |
| Website S146R | Independent 7KQ1 A/B context. |
| PCNA–p21 T145R/S146R | Complete PCNA A/C/E context; peptide copies B and D scored separately, then averaged with divisor 2. |

Outputs include raw atom channels, score closure, rankings and reference differences.

## Additional models and sources

The [auxiliary archive](../code/auxiliary/README.md) supplies the filtered model
and node-self/no-self variants, each with 16 checkpoints. Extract it together
with the main archive and verify `model` plus `auxiliary-models`; the loader uses
the shared architecture and the selected model's strict checkpoint identity.

Both 150k-step scalar logs are under `data/paper/result_02/training_trace`.
Result 2 reconstructs 30 displayed 10k-window means. The original NLL-labelled
curve selects `loss = nll + 1e-4 * reg`; pure NLL is reported separately.

For external methods, use the [unified CSV pipeline](baselines/UNIFIED_CSV.md).
The [baseline guides](baselines/README.md) list the 16 methods, local setup,
protocols and required assets. Training uses the
[original training recipe](../code/training/README.md). Geometric annotation,
measurements and editable artwork are indexed in [panel_sources.json](panel_sources.json).
