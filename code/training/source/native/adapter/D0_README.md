# D0 frozen-pool adapter

D0 retains the original train/monitor split, source, old_group, parent, chain
sequence hashes and c95/c90/c70 groups. Its index stores raw locators and pool
input IDs. The original manifest contains 1,281,209 train and 1,280 monitor
records; the historical draw index contains 1,239,543 exported records. The
150k run uses 2,400,000 draws, 891,085 unique IDs and a 2,400,000 × 3 schedule.

`d0_adapter.py` uses the owning `necto_complexa_pack_20261018` implementation's
`normalize` and `content_hash`. It checks the raw blob SHA before `torch.load`
and the normalized content SHA afterwards. Exported packs are preferred; the
same pool record's original path/offset is the fallback, with the same two hash
checks. SQLite inputs use `immutable=1`, `mode=ro` and `temp_store=MEMORY`;
new manifests are written to the selected output directory.

Targets require a standard amino acid (<20), observed N/CA/C/O and a
nondegenerate N/CA/C frame. Contexts retain backbone coordinates and
chain/residue topology. Target identities, sidechains, existence patterns,
site/cache fields, labels and eligibility metadata remain outside the context.
The RF TRP NE1 slot is 10. `atoms.element_table` uses IDs 0/1/2/3/4 for
absent/C/N/O/S. Unknown residues may supply valid backbone context; supervised
classification has 20 states and the input mask/unknown code is 20.

## API

```python
import torch
from d0_adapter import dependencies, D0Dataset, adapt, collate_contexts
legacy, atoms = dependencies(legacy_module_path, atoms_module_path)
data = D0Dataset(pool_path, draw_index_path, legacy, atoms)
payload, provenance = data.load(original_input_id)
result = adapt(payload, torch.tensor([target_residue_index]), atoms)
# result['context'] is a singleton batch for R1Bridge.
# Only M has target labels; labels is a separate supervision buffer for training PLL.
# Use collate_contexts for multiple structures; recompute graphs/site descriptors from context.
batch = collate_contexts([result])
metadata = data.metadata(original_input_id)  # Original parents/chains/aliases for auditing
data.close()
```

Run the fixture in a new server code directory:

```bash
/cluster/data/hushantong/ProteinPotts/PMI_ENV/bin/NecTo_integrate -m pytest -q test_d0_adapter.py
```

A pilot reads 10 records per split and returns status `partial`, exit code 2:

```bash
/cluster/data/hushantong/ProteinPotts/PMI_ENV/bin/NecTo_integrate NecTo_project_D0.py \
 --pool /vdc/projects/hst/outputs/ProteinPotts/necto_merged_sampling_prep_20261021_v1/merged.sqlite \
 --draw-index /vdc/projects/hst/outputs/ProteinPotts/necto_merged_continue150k_20261024_v1/data/index.sqlite \
 --draws /vdc/projects/hst/outputs/ProteinPotts/necto_merged_continue150k_20261024_v1/data/draws_A1.npy \
 --schedule /vdc/projects/hst/outputs/ProteinPotts/necto_merged_continue150k_20261024_v1/data/schedule.npy \
 --legacy-module /path/to/owning/necto_complexa_pack_20261018.py \
 --atoms-module /path/to/owning/proteinpotts/atoms.py \
 --output /cluster/data/hushantong/ProteinPotts/ppi_self_atom_integrated_v3/data/D0_pilot_v1 \
 --pilot 10
```

Use the owning modules pinned by SHA prefixes `cb0cc167…` (legacy) and
`39ff09f5…` (atoms). The script verifies NecTo argv0/comm. For full validation,
remove `--pilot 10` and choose a fresh output directory. QA covers at least
1,000 train records and all 1,280 monitor records, including target poisoning,
atom-existence changes, cache poisoning and missing/degenerate-backbone cases.
Progress updates every 25 records. Full mode builds `D0_manifest.sqlite`, checks
that every draw ID is train, and audits parent/sequence/c95/c90/c70/old_group
overlap across the complete pool. c90/c70 overlap is retained as measured.

Read failures or records without an eligible target enter `exclusions.jsonl`
and fail the run. Any exclusion/remapping policy must be registered and shared
by the three training groups. `backbone_valid_but_not_eligible` records the
effect of target qualification. Each training read repeats record and target
checks. Full-data QA, model/optimizer checks and the R0 gates have separate
receipts; this controller writes no READY marker. Deploy new versions into new
code/output directories with their source hashes.
