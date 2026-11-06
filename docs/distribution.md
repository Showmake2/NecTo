# Distribution layout

`python scripts/package_release.py` creates three independently checksummed ZIP archives beside the repository. Each archive has the same `NecTo/` root; extract selected archives into the same parent directory.

| Archive | Purpose |
|---|---|
| `NecTo-code-model.zip` | Source, tests, command-line/browser entry points, example and frozen inference weights |
| `NecTo-paper-data.zip` | Frozen comparison prediction CSVs, manuscript data and original figure source assets |
| `NecTo-training-metadata.zip` | Full training membership/cluster/weight/mask/schedule metadata and original initialisation |

Ordinary prediction requires only the first archive. Numerical paper reproduction requires the first two; its separate requirements file avoids installing PyTorch. Training metadata is optional and does not include training coordinate/tensor packs. The complete local repository already contains all three sets.

The code-model archive also includes the reviewer skill, low-cost `reproduce/smoke.py` entry and small saved-output examples. The smoke needs the paper-data archive for the actual stage inputs. Use it to check a new server before choosing any full-section recalculation.

The generated manifest records size and SHA256 of every archived file and archive. ZIP CRCs are read back. Python caches, environments and generated output directories are excluded. Large assets are ignored by ordinary Git tracking and should be published as versioned release/data assets when a hosting location has been chosen. No URL or DOI is invented.

The final delivery contains a clean `NecTo/` checkout and `packages/` with the three ZIPs and their manifest. The checkout excludes development build directories, caches, local Git internals and temporary test outputs. Packaging rejects non-ASCII file paths. Public documentation, display labels and log messages are in English; percent-encoded historical evidence identifiers preserve source traceability.
