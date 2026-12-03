# Special baseline adapters

StructureDCA, VenusREM, FoldX, FAMPNN and CarbonDesign accept normalized requests
from the [unified CSV pipeline](../../UNIFIED_CSV.md). Each output records status,
input/model hashes, protocol, process identity and actual computation. FoldX
physical scoring is included in `model_forward`.

```bash
python reproduction/baselines/adapters/special/run.py --method FAMPNN --input requests.jsonl --output output/fampnn.jsonl --config config.json --device cuda:0
```

Use [config.example.json](config.example.json) with local asset paths and the
fixed identities in [methods.json](../../methods.json). Upstream projects use
separate environments; observed smoke configurations are in `validation/`.

## Configuration

| Method | Keys and required assets | Native protocol |
|---|---|---|
| FAMPNN | `source_root`, `checkpoint`; optional `score_config`, `protocol`. Original `fampnn_0_3_cath.pt`, OpenFold code, PyTorch/OmegaConf/torchtyping/einops/geometric dependencies. | Default `native_complex_v5`; native `single`/`multiple`, sequence-only disabled, 50 linear side-chain steps, scale 1.5. `binding_cycle_v1` is a separately named complex−left−right option. |
| CarbonDesign | `source_root`, `checkpoint`, `esm_checkpoint`; optional `model_config`, `data_config`, `max_chain_length` (600). Default checkpoint, auxiliary ESM-2, native feature JSON, PyTorch/ESM/ml_collections/einops. | Full genotype on each changed physical chain; sum native MRF(MUT)−MRF(WT). Author MRF validates the first short-chain result. |
| FoldX | `binary`, `rotabase`, `license_confirmed`; optional `binary_sha256`, `rotabase_sha256`, `timeout_seconds`. Licensed OS-compatible program and matching rotabase. | RepairPDB then complete-genotype BuildModel, five paired WT/MUT structures; binding additionally runs AnalyseComplex. Negative MUT−WT ΔΔG, 298.15 K, pH 7, ionic strength 0.05 M. |
| VenusREM | `source_root`, `model_root`, `quantizer_checkpoint`, `cluster_root`, `msas`. Original ProSST-2048 model/tokenizer/AE.pt/2048.joblib, transformers, PyG/scatter, joblib and structure dependencies. | WT-visible physical-chain profile and genuine MSA retrieval mixture, α=0.8. |
| StructureDCA | `source_root`, `input_assets`, `allow_fit` (false), `reweight_by_rsa` (false). Original source/PLM C++ backend, littlecsv and scientific dependencies. CPU. | Negative native joint-genotype `eval_mutation`; optional RSA branch. Exact alignment and symmetric homomer genotypes are checked. |

FoldX licensing is confirmed by the user with `license_confirmed:true` after
providing the program. Source/model hashes accompany each run. Extracted
CarbonDesign and VenusREM functions are identified in
[reference/SOURCE_PINS.json](reference/SOURCE_PINS.json).

## Input preparation

The parent pipeline normalizes `id`, `task`, input/hash, partner chains and
mutations. PDB author keys retain chain, number and insertion code. RF14 uses
sequence numbering and its checked reference. Selected PDB chains preserve atom
coordinates; RF14 conversion writes observed RoseTTAFold atom14 coordinates at
PDB precision. RF14 binding requests return `unsupported` because the payload
lacks a multichain author map.

Linux execution uses `NecTo-Special`; FoldX runs as `NecTo-FoldX`. PID/start
ticks/comm/argv and CUDA identity are recorded. Keep `.jsonl.artifacts/` for
logs, native FoldX tables and coordinate conversions. Missing assets, unsupported
inputs and calculation errors retain null scores and explicit reasons.

## Build StructureDCA

Use Python with NumPy, Biopython and setuptools, a C++17 compiler and Python
development headers. The setup script downloads and verifies the fixed official
source, installs `littlecsv==1.0.6` into a private target, and builds the author's
C++ extension:

```bash
python reproduction/baselines/adapters/special/setup_sdca.py --target /your/private/NecTo-sdca-runtime
```

Set `source_root=TARGET/dependencies`; the target must be new or empty.
Commit: `95f70b5c9eb70e0c28b8bd76725129bce4909a72`.
Official archive: [fixed source](https://codeload.github.com/3BioCompBio/StructureDCA/tar.gz/95f70b5c9eb70e0c28b8bd76725129bce4909a72).
Archive SHA256: `cd92b28da117253398c8d510c3aac4c59403825398215fdd4a710392cbfbfa16`.
`setup_receipt.json` records source/compiler output hashes and dependency versions.
The recorded Linux build used Python 3.12.3 and g++.

## MSA and fitted parameters

VenusREM `msas` maps full observed-chain sequence SHA256 to `{path,sha256,provenance}`.
StructureDCA `input_assets` maps the input SHA or unique-chain-list SHA to
`{msa_path,msa_sha256,provenance,coefficients_path,coefficients_sha256,cache_dir}`.
Heteromers require genuine paired MSA evidence, `service_native_pairing:true`.
New per-input fitting uses `allow_fit:true`; 2,000 is the maximum PLM iteration count.

The 1UBQ validation used a genuine 21,576-row ColabFold `env` MSA retrieved on
2026-10-16 and converted by the archived two-file A3M-to-A2M procedure.
A2M SHA256: `fb6d3df0345ab724435717e07f6d554a4c5d641938cb42f9057760704a6b1545`.
[msa_provenance.json](validation/msa_provenance.json) records acquisition and
conversion. Obtain that original A2M for exact matching, or record a new genuine
search and its snapshot/hash. The alignment is a separately acquired asset;
its absence produces `missing_asset`. Fitted files under
`validation/StructureDCA_1UBQ/` match this input/structure/MSA.

## Recorded checks

| Method/check | Result |
|---|---|
| FAMPNN | 1UBQ K27R and joint mutant scored; no-op checked. Independent repeat difference 9.5367431640625×10⁻⁷, within the 1×10⁻⁶ check. |
| CarbonDesign | 1UBQ single/joint mutants scored; no-op checked; author MRF comparison passed. |
| FoldX | K27R: −0.5124831400000001 kcal/mol from five paired native runs. |
| VenusREM | K27R: −1.7016570568084717 with the genuine MSA. Initial missing-MSA receipt retained. |
| StructureDCA | Native MSA fit: K27R −4.117576599121094. Re-evaluation from pinned coefficients exact; initial missing-dependency receipt retained. |

[validation/summary.json](validation/summary.json) indexes outputs and code hashes.
Use [METHODS_REPORTING.md](../../METHODS_REPORTING.md) for manuscript protocol details.
