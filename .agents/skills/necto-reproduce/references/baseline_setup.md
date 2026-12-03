# Comparator setup

Use the reviewer's machine and generate its environment and asset manifests.
Commands run from the repository root. Short paths below resolve from
`reproduction/baselines/`.

## Asset indexes

| Index | Fields |
|---|---|
| `methods.json` | `main_figure_rosters`, `official_entry`, `revisions`, `weight_asset_pins`, `upstream_code_asset_pins` |
| `adapters/sequence/asset_pins.json` | Structure-model, tokenizer and quantizer files |
| `adapters/sequence/reference/mif_asset_metadata.json` | Original MIF source revision and Git blobs |
| `records/Pythia_backend_contract.json` | Pythia source and model contract |
| `adapters/special/reference/SOURCE_PINS.json` | Native CarbonDesign and VenusREM helpers |

Fetch registered upstream revisions and verify file identities. For a missing commit,
identify the matching official snapshot using the registered source-file hashes.
Record the actual revision, download URL and checksum. Store assets under the reviewer
runtime directory.

## Environments

Use an analysis environment with `reproduction/requirements.txt` and a core environment
with `code` installed. Create compatible sequence/structural environments; FAMPNN,
CarbonDesign and StructureDCA may use separate environments. Select PyTorch and
geometric wheels for the detected CPU/CUDA platform. Read each upstream installation
specification before installing its dependencies.

The observed sequence stack is in `adapters/sequence/requirements-observed.txt`.
Key versions: fair-esm 2.0.0, transformers 4.46.3, NumPy 1.26.4, Biopython 1.85,
Biotite 1.4.0. Native Linux tools can run in an available Linux/WSL environment.
The helper and inference pipeline run in that same execution OS.

## Methods

Each entry also receives its local `python` executable. Source and model paths refer
to the freshly installed files.

| Method | Configuration keys | Assets and readout |
|---|---|---|
| ProteinMPNN | `source_dir`, `checkpoint` | Vanilla `v_48_020`; 48 neighbors; native full-sequence likelihood. |
| PottsMPNN | `source_dir`, `checkpoint` | `pottsmpnn_msa_20.pt`; joint native Potts energy. |
| COORDinator | `source_dir`, `checkpoint`, optional `model_hparams` | `multichain_coordinator/net_best.pt`; native direct-complex energy; CPU. |
| Caliby | `source_dir`, `checkpoint` | `caliby.ckpt`; native direct-complex energy. |
| ESM-2 | `weights` | One `esm2_t33_650M_UR50D` checkpoint; WT single-mask log odds. |
| ESM-1v | `weights` | All five UR90S members; mean mutation log odds; about 39 GB of weight files. |
| ESM-IF1 | `weight` | `esm_if1_gvp4_t16_142M_UR50`; changed-chain full likelihood. |
| SaProt | `model_dir`, `foldseek` | `SaProt_650M_PDB`, pinned Foldseek and WT 3Di tokens; joint AA masking. |
| ProSST-4096 | `model_dir`, `source_dir` | Matching model/tokenizer, `AE.pt` and `4096.joblib`; WT-visible log odds. |
| MIF | `weight`, `source_dir` | Original `mif.pt`; WT single-mask additive score. |
| Pythia | `weights`, `source_dir` | Both `pythia-c.pt` and `pythia-p.pt`; additive native single-site scores. |
| VenusREM | `source_root`, `model_root`, `quantizer_checkpoint`, `cluster_root`, `msas` | ProSST-2048, `AE.pt`, `2048.joblib`, real MSA; mixture alpha 0.8. |
| StructureDCA | `source_root`, `input_assets`, `allow_fit`, `reweight_by_rsa` | Native input-specific Potts fit; CPU. |
| FoldX | `binary`, `rotabase`, `license_confirmed` | Reviewer's licensed installation; RepairPDB and five paired BuildModel runs; CPU. |
| FAMPNN | `source_root`, `checkpoint`, `protocol` | `fampnn_0_3_cath.pt`; `native_complex_v5` or named `binding_cycle_v1`. |
| CarbonDesign | `source_root`, `checkpoint`, `esm_checkpoint` | Native default checkpoint and ESM-2; chainwise MRF difference. |

Detailed input/score definitions are in the three adapter-family READMEs. The current
folding and binding rosters each contain 13 external methods. Use the requested task's
roster and keep the method's registered readout.

## Special assets

**MIF.** The recovered weight SHA256 is
`9e9bf274e792cf4a13b7288df69e509f193a835ddbeecb3a86aa12604f80dec8`.
The 40-character source pins are Git blob SHA1:
`SHA1(b"blob " + str(len(data)).encode() + b"\0" + data)`.

**SaProt.** Copy both JSON files from the skill's `assets/saprot_provenance/` into
`model_dir`, beside `config.json` and the model weight. They retain the historical
asset identities required by the adapter. Record the new installation separately.

**StructureDCA.** Build the fixed native backend in a new target:

```bash
python reproduction/baselines/adapters/special/setup_sdca.py --target .runtime/reviewer-session/sdca
```

Set `source_root` to the target's `dependencies` directory. This uses official commit
`95f70b5c9eb70e0c28b8bd76725129bce4909a72` and littlecsv 1.0.6. A C++17 compiler,
Python headers and the scientific dependencies are required.

**MSAs.** VenusREM `msas` maps sequence SHA256 to `{path, sha256, provenance}`.
StructureDCA `input_assets` maps input SHA256 to
`{msa_path, msa_sha256, provenance, cache_dir}` plus fitted coefficient paths/hashes
when supplied. Use real query-aligned A2M files and record database/search identity.
For a new small StructureDCA fit, use `allow_fit=true`; registered parameters use
`allow_fit=false`. Its original limit is 2,000 PLM iterations.

## Generate configuration

The agent populates the local manifest examples produced by:

```bash
python .agents/skills/necto-reproduce/scripts/prepare_review.py plan --repo . --task both --methods all --workdir .runtime/reviewer-session
python .agents/skills/necto-reproduce/scripts/prepare_review.py configure --plan .runtime/reviewer-session/review_plan.json --assets .runtime/reviewer-session/assets.local.json --environments .runtime/reviewer-session/environments.local.json --output .runtime/reviewer-session/config.local.json
```

Run the configured methods on a small CSV using `pipeline.py plan` then `run` with
the same `--device`. Check IDs, statuses, scores and receipts. Resolve missing public
assets automatically; request the specific licensed or unavailable input when needed.
Deliver local configuration, prediction CSV and the validation report.
