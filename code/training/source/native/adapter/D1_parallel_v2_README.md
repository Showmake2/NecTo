# D1 v2 parallel projection

The v1 pilot took 315 seconds for 2 × 1,200 records, including 1,000 full QA
records per split: approximately 7.6 records/s, 99% CPU use and no I/O wait.
Costs came from per-atom adaptation, deep copies, label/sidechain poisoning,
permutations and repeated adapter calls. Raw reads use seek plus blob SHA;
shared assemblies retain the original SHA/extraction checks.

`NecTo_project_D1_parallel_v2.py` uses 24 spawned ProcessPoolExecutor workers,
one numerical thread each, and at most 96 pending futures. The coordinator
preserves source order, bounded reads, streaming manifest SHA, exclusive
manifest/SQLite writes and group/parent/full-sequence audits. Workers read raw
records, apply v2, run QA and return counts/digests; arrays stay out of IPC.
The 3 GB source manifest is streamed.

Each initializer sets comm to `NecTo_D1worker`, verifies actual argv0
`NecTo_integrate`, then loads the reader. Host/PID/start_ticks/comm/argv are
recorded in `worker_identities`. OMP/BLAS thread counts are 1. This projection
uses CPUs.

The first 1,000 valid output records per split receive full `qa_record` checks.
Already-issued tasks may add up to one pending window of QA, recorded as
`qa_actual_performed`. Input digests retain key, dtype, shape and exact bytes;
diagnostic digests use the same first three eligible masked targets. The
coordinator rereads the first 50 valid outputs per split serially and compares
counts, full/masked digests and original target indices. Increase this count
with `--compare-serial-rows`. Full mode checks source SHA/row counts, ≥1,000 QA
records per split, serial equality, process identity and exact overlap gates.

## Run

```bash
NecTo_integrate -m pytest -q test_protein_adapter_v2.py test_D1_parallel_v2.py
```

The first pilot processes at most 200 source rows per split and compares all
200 available valid outputs serially. It returns `partial`, exit code 2:

```bash
/cluster/data/hushantong/ProteinPotts/PMI_ENV/bin/NecTo_integrate NecTo_project_D1_parallel_v2.py \
 --reader /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/NecTo_dataset_reader_v2.py \
 --train /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/train_manifest.jsonl \
 --validation /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/validation_manifest.jsonl \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/data/D1_parallel_v2_pilot200 \
 --workers 24 --max-pending 96 --max-rows 200 --compare-serial-rows 200
```

Quality exclusions can reduce the valid output count below 200; use the actual
comparison denominator. A separate 1,200/split pilot with
`--max-rows 1200 --compare-serial-rows 50` provides 1,000 real QA records per
split. After both pilots and serial comparisons pass, remove `--max-rows` for
the full 1.47M projection. Estimate throughput from measured parallel runs.

Use a fresh output directory. Every 50 processed records the coordinator
flushes output, commits SQLite and updates `receipt.running.json`/stdout.
`manifest_rows` counts committed rows; written/physical counts can include up
to 96 pending tasks. Waiting for the next source-order record is expected.

Restart uses a new directory and streams the source again; this version has no
resume/append mode. SIGTERM/KeyboardInterrupt records `failed_fatal`, cancels
unstarted tasks and waits for bounded running work. After a forced stop, use
the saved process identities to inspect this run's remaining children.
Performance changes retain QA, masking, atom inclusion and failure handling;
new implementations are compared on complete dtype/shape/byte outputs.
