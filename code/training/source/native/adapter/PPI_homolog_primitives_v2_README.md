# Direct homolog audit v2: native MMseqs2 modules

`NecTo_PPI_homolog_primitives_v2.py` runs the native modules in sequence:
createdb(query), createdb(target), prefilter, align and convertalis. The older
easy-search v1 source supplies parsing/process-snapshot helpers. Its historical
workflow included `/bin/sh`/`clustering.sh`; v2 uses direct module processes.

Version 18-8cc5c and the four module help commands returned 0 in five tool
identity checks. v2 binds help receipt SHA
`f10fa8daa6d9143b750eb4aa1b2ed6e09dca1f2ecc1a908ef3b91c7f48ef7171`
and binary SHA
`b7ef6e0e33df5dd4fa9cf988cbd8b4988c11a3a1255d2c377f13e1bb40c157fb`.
The direct-module recipe follows the [v18 manual](https://github.com/soedinglab/MMseqs2/wiki/Home/67ba9c6637b4b5121a73e5de034dd0c3414d2b81),
[module registry](https://raw.githubusercontent.com/soedinglab/MMseqs2/18-8cc5c/src/MMseqsBase.cpp)
and [Parameters.cpp](https://raw.githubusercontent.com/soedinglab/MMseqs2/18-8cc5c/src/commons/Parameters.cpp).

Stage arguments are: createdb protein dbtype 1/shuffle 0; prefilter sensitivity
7.5/max-seqs 300/threads 64/split-memory-limit 64G; align minid .3/coverage
.8/covmode 0/E 1e−3/alignmentmode 3/seq-id-mode 0. Convertalis emits
`query,target,fident,qcov,tcov,evalue`. Outputs are independently checked for
identity≥0.3, both coverages≥0.8 and E≤1e−3. The recipe is a single
prefilter→align pass with the recorded candidate limit.

Each stage calls `Popen(argv,shell=False)` once and records PID/comm/argv0,
then samples descendants every 10 ms. A helper process, a non-NecTo root,
an uncaptured root identity or a nonzero exit fails the stage. Logs and
receipts are retained; only this new session is cleaned up. The fixed native
module structure, binary/help identities and fixture form the launch checks.

## Fixture and full run

Run the 4 bounded helper tests:

```bash
NecTo_integrate -m pytest -q test_PPI_homolog_primitives_v2.py
```

The fixture uses two fixed-seed synthetic 180-AA sequences as both queries
and targets. Each self-match must have identity and both coverages≥.999,
with all 5 stage identity/exit checks passed:

```bash
NecTo_integrate NecTo_PPI_homolog_primitives_v2.py \
 --mode fixture \
 --mmseqs /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/bin/NecTo_mmseqs \
 --help-receipt /path/to/exact/mmseqs_help_receipt.json \
 --threads 2 --disk-budget-gib 2 \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_primitives_fixture_v2 \
 --execute
```

A full run requires the completed fixture with matching code/binary hashes.
It uses all 691 queries in 264 contexts and shares one search between D1 and
mapped D0 full-source refs:

```bash
NecTo_integrate NecTo_PPI_homolog_primitives_v2.py \
 --mode full \
 --mmseqs /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/bin/NecTo_mmseqs \
 --help-receipt /path/to/exact/mmseqs_help_receipt.json \
 --fixture-receipt /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_primitives_fixture_v2/receipt.json \
 --queries /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_structural_sequences_v2/partner_chain_sequences.jsonl \
 --target-fasta /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/sequence_groups/global_identity30cov80_v1/full_source_sequences.fasta \
 --target-scope 'owning joint full-source sequence universe; D0 mapping coverage separately audited' \
 --threads 64 --disk-budget-gib 10 \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_primitives_full_v2 \
 --execute
```

Without `--execute`, the script writes only a plan. Preserve the exact bytes
of the help receipt; changes to code require a fresh two-sequence fixture.
The target FASTA is approximately 446 MB. New query/target databases are
written within the run. The controller records target bytes, current free
space, the 10 GiB disk budget and final run bytes. The 64G setting controls
prefilter split memory. Source SHA and every stage command are recorded.

Restart uses a new directory and fixture; there is no resume/append mode.
Successful full output has `state=complete_direct_operational_search` and
the `primitive_v2` schema. The normalized TSV, complete query SHA/count,
target scope and receipt feed `NecTo_audit_PPI_exposure.py` for D0 and D1.

On 2026-11-07, a 65-character hand-copied binary SHA was replaced by the
owning JSON's 64-character value before any scientific primitive ran. Tests
check the 64-hex constant and exact owning receipt. Deploy the same-byte
`mmseqs_owning_help_receipt.json` beside the tests; it must match `HELP_SHA`.
The repaired run uses a new `fixture_v3` directory and the same search recipe.
