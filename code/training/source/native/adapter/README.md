# Protein adapter and D1 projection v1

`protein_adapter_v1.py` projects the new joint D1 data to protein views. It
uses the original reader's raw records, SHA checks, shared assemblies and
normalization; D0 remains the original frozen-pool dataset.

Encoder `inputs` contain only sequence, node/target masks, observed N/CA/C/O
backbone and masks, chain/residue topology, peptide edges and observed atom14
coordinates/elements/chemical-known flags. Labels, eligibility, provenance and
raw indices are separate. A masked target retains four observed backbone slots;
its sidechains are removed. Unknown amino acids contribute observed backbone
only and are ineligible targets. Raw bonds, caches and source IDs are excluded.

Ragged atoms map to atom14 through verified atom names and elements. Unsupported,
duplicate or empty names and conflicting element/backbone observations fail.
OXT is excluded and counted. Missing/degenerate-backbone nodes have
`node_mask=false`, no atom endpoints and no target eligibility. Frame thresholds
are vector length 1e−6 Å and angle sine 1e−6.

Projection streams the original manifest and checks each raw record SHA.
SQLite tracks sample-ID uniqueness and group/parent/full-sequence split overlap.
Every valid candidate receives data checks; the first 1,000 usable records per
split also receive label/sidechain poisoning, atom permutation and
missing/degenerate-backbone QA. Original full-manifest SHA/row counts must match
the published pins. Failures and registered unknown/no-target exclusions are
recorded separately.

The manifest stores adapter version/rules, counts, raw locators and provenance.
Training reads it with `ProjectionDataset.read_row`, which applies the adapter.
Ligand metadata in `raw_record` remains provenance. Multichain counts and
exact-sequence overlap are reported at their measured scopes.

## Run

Use the existing NecTo-named interpreter on the server and record resource and
process identities:

```bash
cd /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/code/adapter
/cluster/data/hushantong/ProteinPotts/PMI_ENV/bin/NecTo_integrate -m pytest -q test_protein_adapter_v1.py
/cluster/data/hushantong/ProteinPotts/PMI_ENV/bin/NecTo_integrate NecTo_project_D1.py \
  --reader /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/NecTo_dataset_reader_v2.py \
  --train /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/train_manifest.jsonl \
  --validation /cluster/data/hushantong/ProteinPotts/joint_X_20261106_v1/published/final06_v1/validation_manifest.jsonl \
  --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/data/D1_protein_v1
```

`--max-rows 1200` limits each split to 1,200 rows, returns `partial` and exit
code 2 when no record fails. Full mode streams the complete published pool.
Use a new output directory and a background session with logs/progress. The
projection writes its own receipts; R0 model/optimizer/exposure gates remain
separate from dataset projection.
