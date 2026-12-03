# PPI training-exposure audit

The audit separates source membership from actual training draws. It uses
`PPI_structural_sequences_v2`: 691 chains in 264 contexts, with X/S20 retained
as unknown and `query_id=context|partner|chain` as the identity map.

`NecTo_audit_PPI_exposure.py` writes SQLite, per-context D0/D1 summaries, a
receipt and `report.md`. Evidence types are frozen-input-chain exact sequence,
full-source exact sequence, PDB parent and direct operational homolog matches.
D0 matches are deduplicated by context, evidence and structural view before
joining the original 2,400,000-slot `draws_A1`. Outputs distinguish pool views,
drawn unique views and slot occurrence counts.

PDB parents require typed IDs such as `pdb:xxxx`. The owning `all_job_index`
must identify PPI structures as `stc:<4charPDB>_<chains>`; other forms stay
unknown. D0 full-parent scope comes from `legacy_lineage/full_v1/lineage.sqlite`.
Pool `sample_id+content_sha` binds lineage samples, then refs and aliases→refs;
only `full_scope_complete=1` enters the full-source map. Unbound IDs, missing
scope and content conflicts have separate denominators. The original
`sequence_scope` is retained, and crop-chain exact matches have their own type.

D1 manifests stream `full_source_sequence_sha256s` and `parent_ids`, preserving
splits and missing/incomplete scope. `published_joint_candidate_pool` denotes
the candidate pool; `protein_projection` requires its completed receipt,
output hashes and counts. D1 draw counts are reported only when draw data exist.

One direct search against the D1 full-source FASTA can also serve mapped D0
refs. Matches require identity≥0.30, qcov≥0.80, tcov≥0.80 and E≤1e−3, in
fraction units, with finite values. Direct alignments and the legacy 30/80
connected groups are separate evidence. The `max-seqs 300` search limit is
recorded with the searched FASTA scope.

## Run exact audit

```bash
NecTo_integrate -m pytest -q test_PPI_exposure.py
```

Run in a new server code/output directory; the original published joint
manifests can be used before D1 projection finishes:

```bash
NecTo_integrate NecTo_audit_PPI_exposure.py \
 --queries /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_structural_sequences_v2/partner_chain_sequences.jsonl \
 --query-receipt /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_structural_sequences_v2/receipt.json \
 --context-job-index /path/to/owning/all_job_index.json \
 --d0-pool /vdc/projects/hst/outputs/ProteinPotts/necto_merged_sampling_prep_20261021_v1/merged.sqlite \
 --d0-lineage /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/legacy_lineage/full_v1/lineage.sqlite \
 --draws /vdc/projects/hst/outputs/ProteinPotts/necto_merged_continue150k_20261024_v1/data/draws_A1.npy \
 --d1-train /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/train_manifest.jsonl \
 --d1-validation /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/validation_manifest.jsonl \
 --d1-role published_joint_candidate_pool \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_exposure_exact_v1
```

Sources use immutable SQLite attachments and `temp_store=MEMORY`. Full mode
checks the 264-context A+B map, query receipt/SHA, draw SHA/shape and published
D1 pins. `--pilot 1000` limits only D1 rows per split, retains the complete D0
metadata/draw/lineage audit and returns `partial`, exit code 2. Without a
homology TSV, the receipt records homology as unexecuted.

## Direct homolog search

`NecTo_PPI_homolog_search.py` writes a plan by default; `--execute` runs the
recorded `NecTo_mmseqs` entry. The historical recipe is minid .3, coverage .8,
covmode 0, alignmentmode 3, sensitivity 7.5, E 1e−3, max-seqs 300, 64 threads
and split-memory 64G. Output columns are
`query,target,fident,qcov,tcov,evalue`. FASTA headers and sequence hashes are
checked against the explicit source scope.

```bash
NecTo_integrate NecTo_PPI_homolog_search.py \
 --queries /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_structural_sequences_v2/partner_chain_sequences.jsonl \
 --target-fasta /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/sequence_groups/global_identity30cov80_v1/full_source_sequences.fasta \
 --mmseqs /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/bin/NecTo_mmseqs \
 --validated-launch-receipt /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/sequence_groups/global_identity30cov80_v1/mmseqs_launch_receipt.json \
 --target-scope 'owning joint global identity30cov80 full-source sequence universe; not guaranteed all D0 parents' \
 --threads 64 \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_direct_v1 \
 --execute
```

The owning launch receipt supplies the tool identity SHA. Tool and descendant
comm/argv0 are sampled every 0.2 seconds in the new session; identity failures
stop this run's process group and retain logs. Receipts retain tool version and
actual scientific argv. `--query-limit 10` creates a partial-query pilot
against the same complete target universe. Add the resulting evidence to a
new exact-audit directory:

```text
--d0-alignments /path/to/PPI_homolog_direct_v1/direct_homolog_hits.tsv
--d1-alignments /path/to/PPI_homolog_direct_v1/direct_homolog_hits.tsv
--homology-receipt /path/to/PPI_homolog_direct_v1/receipt.json
```

For a completed protein projection, use a new audit directory with
`--d1-role protein_projection` and
`--d1-source-receipt /path/to/D1_projection_v2/receipt.json`.
