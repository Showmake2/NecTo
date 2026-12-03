# PPI exposure audit v3: completed-union mapping

`NecTo_audit_PPI_exposure_v3.py` adds completed-union evidence while retaining
the v2 scope: 419,844 complete and 862,645 unknown views. Its receipt binds
the v2 receipt SHA and keeps `owning_lineage_scope` separate from
`completed_union_scope_extension`.

The owning union has 989,394 ready of 1,239,543 inputs, with 250,082 pending
and 67 failed. The manifest is 2,276,001,236 bytes, SHA
`7967e2196f5fd6683a936cd9c02ecf81945f41813d706891d2116fc3979c87fe`.
The completed-union receipt must match published legacy scope proof
`711a9af5312e6e3830cdbd9003f0a2a90d4b43fa298fcb2b9b50f34631263cf3`.
Coverage is measured against all 1,282,489 original D0 views.

The ready manifest is streamed and each record is checked against original D0
`sample_id+legacy_content_sha256+legacy_blob_sha256+legacy_index_id`.
Verified full-source/parent/sequence mappings supply the extension; records
outside D0 train/monitor are counted separately and content conflicts fail with
a ledger. Original membership, splits and draws are retained.

`union_views / union_fullsource_map` and the union evidence types extend the
direct-lineage map. Coverage uses the deduplicated union of bound views,
with additional coverage and remaining unknowns reported separately. Checks
cover source/summary pins, streaming manifest SHA/bytes/row count and stable
file stats. Converted CPU bundle hashes and original Torch content hashes
remain distinct identities.

The existing 78,620-alignment TSV serves D0 and D1. New evidence kinds are
`exact_full_source_union_raw`, `exact_full_source_union_model_normalized` and
`direct_homolog_full_source_union`; each context/pool/view/draw denominator is
deduplicated independently. v2 raw-chain and PDB-parent evidence remains.

## Run

Run the 3 bounded fixtures, then use a new output directory on pro6000-2:

```bash
NecTo_integrate -m pytest -q test_PPI_exposure_v3.py
```

```bash
NecTo_integrate NecTo_audit_PPI_exposure_v3.py \
 --queries /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_structural_sequences_v2/partner_chain_sequences.jsonl \
 --query-receipt /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_structural_sequences_v2/receipt.json \
 --context-job-index /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/inputs/all_job_index.json \
 --d0-pool /vdc/projects/hst/outputs/ProteinPotts/necto_merged_sampling_prep_20261021_v1/merged.sqlite \
 --d0-lineage /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/legacy_lineage/full_v1/lineage.sqlite \
 --d0-union-receipt /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/legacy_features/complete_union_v2/consolidation_receipt.json \
 --baseline-receipt /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_exposure_exact_v2/receipt.json \
 --draws /vdc/projects/hst/outputs/ProteinPotts/necto_merged_continue150k_20261024_v1/data/draws_A1.npy \
 --d0-alignments /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_primitives_full_v2/direct_homolog_hits.tsv \
 --d1-alignments /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_primitives_full_v2/direct_homolog_hits.tsv \
 --homology-receipt /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_homolog_primitives_full_v2/receipt.json \
 --d1-train /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/train_manifest.jsonl \
 --d1-validation /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/validation_manifest.jsonl \
 --d1-role published_joint_candidate_pool \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/evaluation/PPI_exposure_union_v3
```

Use the actual primitive-search receipt's `normalized_tsv` path and bind its
query source SHA and all 691 chains. A separate projection-membership audit
uses the projection manifest and owning receipt in a new output directory.
SQLite attachments use `immutable=1` and `temp_store=MEMORY`; D1 complete
manifest SHA/count checks are retained. `--pilot` limits D1 rows only, while
the entire union metadata SHA is still checked. Restart uses a new directory;
there is no append/resume mode. These counts identify source-view and draw
matches; crop/mask visibility is tracked at its own scope.
