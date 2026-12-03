# BB150k training source and data

The paper checkpoint is `H30_atom_bb_allKreg`, seed 42, step 150,000.
This directory contains its training lineage, configuration snapshots and
data-package builders.

Download large original datasets from [data sources](../../data/SOURCES.md).
`../../data/upstream_sources.json` records the public entries and frozen selections;
raw training archives are kept outside Git.

## Source map

| Entry | Purpose |
|---|---|
| `source/formal_BB/train/NecTo_H30_atom_bb_rank.py` | Distributed training loop and full-state resume |
| `source/formal_BB/train/h30_atom_bb_factory.py` | Architecture, scientific identity and D0 data binding |
| `source/formal_BB/train/ddp_update.py` | Whole-batch gradient update across ranks |
| `source/parent_H30/` | Inherited H30 trainer/factory |
| `source/native/adapter/d0_adapter.py` | RF14 normalization, targets, topology, labels and masks |
| `source/native/training/` | Optimizer, loss, initialization and telemetry |
| `configs/*.original.json` | Original frozen configurations and source paths |
| `training_assets.json` | Asset paths, read-access checks and sizes |
| `build_data_packages.py` | Training archive builder |

## Data flow and training

Frozen D0 membership and the draw index locate
`(pack_path, offset, nbytes, blob_sha, content_sha)` records. The adapter
verifies each record, restores RF14 coordinates/masks and chain topology,
then hides target identity and native sidechains. Stored draws and schedule
define sampling and masking. Training uses native20 mixed-site likelihood,
whole-16-structure weighting, all-generated-K regularization and the recorded
noise/optimizer schedule. The BB arm adds observed N/CA/C/O atom records to
the inherited sidechain atom head.

The original distributed configuration has a 200k cap; the selected paper
endpoint is 150k. A new training run binds its output directory, endpoint,
initialization, optimizer and stochastic contracts explicitly. Paper inference
uses the supplied frozen checkpoints and trajectories.

## Population and sampling

| Scope | Count |
|---|---:|
| Eligible D0 training population | 1,281,209 records |
| Monitor population | 1,280 records |
| Original replay export | 1,251,909 train + 1,280 monitor = 1,253,189 records |
| First 150,000 updates | 2,400,000 draws; 891,085 unique training IDs |
| Original 200,000-update schedule | 989,949 unique training IDs |
| Population complement | 29,300 records: AFDB 8,452; canonical 6,660; Plinder 56; Teddymer 14,132 |
| Separate pool metadata | 116,755 quarantined records; 1,401,348 alias rows |

Both stored schedules are covered by the replay export. The complement adds
the remaining eligible population with original serialized blobs and
blob/normalized-content SHA256 checks. Population, monitor, quarantine and
alias counts retain their separate definitions.

## Packages and indexes

| Package | Contents and size |
|---|---|
| Raw source packs | 31 files; 81,284,859,003 bytes |
| Original metadata/schedules | Approximately 4.2 GB |
| Replay bundle | 32 tar files; 86,202,593,280 bytes |
| Complete population bundle | 33 tar files; 88,725,452,800 bytes; 32 coordinate packs |

The server stores the archives; this checkout includes their manifests:
`data_package_manifest.json`, `combined_data_package_manifest.json` and
`population_complement_manifest.json`. Extract archives from the parent of
`NecTo-main`; all members share the `NecTo-main/data/training/` root.
Resolve indexed pack paths relative to that training directory.

- `metadata/portable_index.sqlite`: replay export and original sampling schedule.
- `population-complement/index.sqlite`: the 29,300 additional records.
- `population-complement/population_index.sqlite`: all 1,281,209 train and
  1,280 monitor records.

`build_population_complement.py` is the current recovery entry point.
`source/population_export_runtime_v1.py` records the implementation used for
the first bundle; source hashes and resume/archive checks are in the receipts.

## Build or resume archives

On the author server:

```bash
python code/training/build_data_packages.py --output /absolute/NecTo-main/data/training-packages
# After reviewing the size plan, materialize uploadable parts:
python code/training/build_data_packages.py --output /absolute/NecTo-main/data/training-packages --build
# Resume the same package plan after interruption:
python code/training/build_data_packages.py --output /absolute/NecTo-main/data/training-packages --build --resume
```

Each raw pack becomes one tar; a metadata tar contains the original databases
and portable index. One streaming pass computes source/archive SHA256 values
and checks stable source stats. Persistent part receipts and a finalization
journal support resume. The portable index remaps `pack_path`, retaining
offsets, IDs, splits, membership, masks and sampling arrays.

## Validation records

| Record | Verified facts |
|---|---|
| `../validation/training_pack_validation.json` | Archive contents and unchanged non-path SQLite columns |
| `dataset_scope_audit.json` | Replay IDs, source identity/hash provenance and locator bounds for all 31 packs |
| `../validation/population_complement_validation.json` | All 29,300 complement blobs normalized; full-population IDs and identity fields match D0/pool; all locators fit the 32 coordinate packs |
