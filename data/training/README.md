# Training metadata and input availability

The main model's complete pool metadata is provided in the optional training-metadata companion archive, separately from the lightweight source-code archive. `members.csv.gz` contains 1,399,244 normalized inputs, including 1,281,209 training inputs, 1,280 monitor inputs and 116,755 quarantine inputs. `aliases.csv.gz`, `parents.csv.gz`, `chains.csv.gz`, `cluster_keys.csv.gz`, `cells.csv.gz`, and `sampling_weights.csv.gz` retain identity, split and sampler contracts. No source tensor coordinates are included in these tables.

The monitor/probe JSONLs and fixed target masks are included. `schedule.npy.gz` and `draws_A1.npy.gz` contain the complete 2,400,000 structure draws for 150,000 updates. Decompress them before training; their uncompressed SHA256 seals are in `contract.json`. The schedules are frozen historical draws, not newly resampled examples.

`export_manifest.json` records exact compressed-file bytes/SHA and source database identity. `availability.json` distinguishes provided metadata from missing coordinate/tensor packs and historical recovery state. A metadata export is not a complete runnable training dataset by itself; no public full-tensor archive URL has been assigned.

Read [training instructions](../../docs/training.md), [data contract](contract.json), and [source licenses](sources.json). Teddymer is CC BY-NC 4.0. Source rights remain separate from the NecTo code license.
