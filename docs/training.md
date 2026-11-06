# Training and recovery

The portable training entry implements the **merged A1 main model**, seed 42, rather than the older original-canonical model, window-sampling variants, or ablation arms. Its four-layer / width-320 architecture has 8,150,790 parameters. Dataset identity and α = 1 sampling remain fixed by [the data contract](../data/training/contract.json).

The source functions for atom14 normalization, content hashing, multichain collation, target sampling and coordinate noise were extracted from the actual execution snapshot. [Source provenance](../training/source_provenance.json) records their SHA256 identities. Normal imports and explicit paths replace server-specific imports and paths. The portable runner is new orchestration code; a passing engineering smoke does not establish bitwise reproduction of a full historical GPU run.

## Required assets

1. Exact model `base_config` and original initialization checkpoint, with SHA256. The released 150k model-only checkpoint is an inference weight, not a from-scratch initialization or a complete training recovery checkpoint.
2. The complete historical `schedule.npy` and `draws_A1.npy`, each covering 2,400,000 structure draws for 150,000 updates. Their 100k prefix must be the original prefix; continuation appends draws rather than resampling prior updates. Each effective batch of 16 has one mask mode.
3. A portable `index.sqlite` with unchanged input IDs and an `inputs.pack` containing the corresponding original serialized tensors. Table `samples` supplies `id, sample_id, source, length, valid_residues, chain_count, nbytes, blob_sha, content_sha, split, cell, offset`. No host address or old absolute file path is needed for lookup. `monitor_clusters` and fixed-mask JSONLs are additionally needed for the original monitoring protocol.

Full raw tensor packs are not part of the small code release. Metadata availability and actual downloadable archives are tracked separately in [availability.json](../data/training/availability.json). A member CSV, source list or saved schedule is not a replacement for the coordinate blobs. Missing inputs stop the runner.

For a new dataset, the preserved packer accepts a JSONL manifest with `sample_id`, `source`, `structure_path`, `format` (`pdb`, `cif`, `atom14_pt`), `group_id`, parent IDs and provenance; optional `chain_ids` selects explicit author chains. Assembly context must already be correct. For example:

```bash
python training/pack.py --manifest inputs.jsonl --exclusions exclusions.json --output new_atom14_pack
python training/pack.py --self-test
```

This is input ingestion. It does not apply the later merged-A1 monitor quarantine or regenerate its cluster-weighted sampler. The old packer's connected exclusion rules and the merged monitor's nonrecursive quarantine are distinct stages; do not substitute one for the other.

To relocate an already frozen index and its blobs, run `python training/export_data.py --help`. Provide source index/schedule/draw SHA256 seals. **For the main model, use the final 150k continuation index and its complete 2.4-million-draw schedule, not the initial 5k compact index.** The final index has `pack_path` pointers to the initial pack and appended files; the exporter follows each pointer with its own offset. For a single-pack historical index without pointers, explicitly provide `--source-pack /path/inputs.pack`; for a merged master index, `samples.path`/offset are supported. Output preserves IDs and raw bytes and verifies every copied blob. No new sampling, structure prediction or identity deduplication occurs. Keep this potentially large operation on a compute/data-storage machine.

## Loss and update protocol

Each structure's loss is the mean 21-state conditional cross-entropy over its selected targets, including the X state. The effective-batch NLL averages those 16 structure means; it is not a residue-weighted mean over the entire batch. Single/pair/block/all modes are taken from the frozen schedule. Target seeds are `42 * 1000000 + step * 32 + microbatch_index`, using the original linear-memory reciprocal-pair sampler and original other-mode sampler. In this implementation, block mode selects a random 15–50% subset; its historical name does not imply a contiguous sequence segment.

Microbatches preserve input order and a 3,000 padded-token ceiling. Clean float32 site descriptors are computed before the original 0.2 Å coordinate perturbation. Hidden target identities/side-chain observations are removed before contextual features are built. Per-update model/dropout RNG is seeded with `42000000 + step` after preparation, matching the original worker.

The coupling penalty covers all active generated couplings, including visible-environment interactions folded into fields. Its microbatch contribution is weighted by active directed kept slots × 400 divided by that count for the entire effective batch. NLL is weighted by microbatch structure count / 16. The coefficient is 1e-4. Do not independently average the penalty over microbatches.

AdamW uses β = (0.9, 0.999), ε = 1e-8, weight decay 0.01 and gradient norm clipping at 1.0. Training uses original BF16 CUDA autocast, deterministic execution, TF32 disabled. CPU is supported only by the explicit synthetic engineering smoke, not as an interchangeable main-training precision protocol.

Learning-rate step is zero-based. Warmup is `(step + 1) / 1000 * 3e-4` for the first 1,000 updates. The original cosine then reaches 3e-5 at step 100,000. **The continuation keeps 3e-5 thereafter.** Extending the cosine horizon to 150k, restarting warmup, or allowing the cosine to rise again changes the protocol. Base 0–100k and continuation 100k–150k are separately labeled in the trace.

## Start, resume and verify

The included [main_model.json](../training/main_model.json) contains the actual frozen main-model architecture, optimizer protocol, original initialization SHA, final continuation-index seal and historical runtime. Its `base_config` preserves the original fields, with only the machine-specific `source_dir` replaced by the packaged dependency location. The separate `main_model.example.json` illustrates the schema and is not the primary scientific configuration.

When a complete frozen scientific configuration and original initialization are supplied, bind them to the exact exported portable pack automatically. This verifies the exported files and original initialization and writes a new, fully populated configuration without starting training:

```bash
python training/prepare_config.py --scientific-config training/main_model.json --pack /data/portable_pack --initial /data/initial.pt --output /data/main_model.json
```

The included scientific configuration intentionally does not pretend that the original multi-pack index is the repacked portable single-file layout. `prepare_config.py` binds the latter's actual checksums after exporting its raw tensors. The scientific configuration's initialization SHA is already fixed. A missing tensor pack cannot be bypassed by this preparation command.

```bash
python training/run.py --config /data/main_model.json --data /data/portable_pack --output /data/necto_run --device cuda:0
python training/run.py --config /data/main_model.json --data /data/portable_pack --output /data/necto_run --resume /data/necto_run/recovery_100000.pt --resume-sha256 EXACT_SHA256 --device cuda:0
```

The output has an exclusive lock, identity JSON, per-update trace, the latest two full recovery checkpoints and model-only checkpoints every 5k. Identity seals the actual model/training/core source files and runtime version. A full recovery contains model, optimizer, Python/NumPy/Torch/CUDA RNG, completed step, draw offset and committed trace byte count. Resume checks SHA/identity and truncates only uncommitted trace suffix bytes. Keep the full committed trace with the checkpoint. Model-only weights are rejected for recovery. Existing runs require explicit recovery; the entry does not restart them from scratch.

A historical checkpoint has its own identity rather than this portable runner's identity. To import it, explicitly seal its canonical JSON identity in `legacy_identity_sha256` in the configuration and pass its exact checkpoint SHA. The parent identity is retained in the new identity. Preserve the original trace and state; this records an engineering transition, not an assertion that historical and portable worker SHAs are identical.

`--stop-step` can bound an engineering run within the same schedule; its completion record reports `completed=false` until step 150,000. The runner never submits downstream benchmark inference automatically. Original five-source fixed-mask FP32 monitoring and retrospective downstream curves remain separate evaluations and require their own complete frozen metadata. Do not interpret a training exit code, step file, or smoke receipt as a validated scientific result.

```bash
python training/run.py --smoke
python -m unittest discover -s tests -p 'test_training*.py'
```

The synthetic smoke runs CPU forward/backward, optimizer steps, full state capture/restore and replay equality. It does not load benchmark labels, use the scientific training pool, or alter the released checkpoint. Test reports must distinguish an executed dynamic smoke from skipped tensor tests on a machine without PyTorch.
