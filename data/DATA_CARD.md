# Data card

## Contents

Structures, mutations, experimental observations, prepared graphs, model checkpoints
and prediction tables for manuscript Results 2–5. Identity and panel mapping are in
`reproduction/manuscript_results.json` and `reproduction/panel_sources.json`.

## Training population

| Quantity | Count |
|---|---:|
| Archives | 33 |
| Bytes | 88,725,452,800 |
| Training records | 1,281,209 |
| Monitor records | 1,280 |
| Sampled draws | 2,400,000 |
| Distinct consumed training IDs | 891,085 |

The original replay export contains 1,251,909 training records. The population
complement supplies the remaining 29,300. The combined archive inventory is in
`code/training/combined_data_package_manifest.json`.

## Sources and units

Sources include MegaScale, curated stability collections, SKEMPI 2.0, AB-Bind,
CI2 and PCNA–p21. Structure IDs, chains, DOI records and hashes are supplied.
Experimental labels retain source units; model scores use compatibility units.
Observation multiplicity, censoring and missing values are retained.

Source rights and project licensing: [third-party notices](../THIRD_PARTY_NOTICES.md).
Archive filenames, sizes, SHA256 and hosting locations are recorded in `archives.json`.
