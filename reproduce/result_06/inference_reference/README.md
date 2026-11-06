# Source of the measured acceleration procedure

These are parameterised copies of the actual request/search/preparation code used for the frozen A1 seed42 150k efficiency measurements. They accompany the measured CSVs; `run.py --result 6` only reanalyses those measurements. The source manifest is [`../../calculation_source_manifest.json`](../../calculation_source_manifest.json).

| File | Role |
|---|---|
| `lazy_request.py` | Native single-site proxy plus dual proxy; GPU position-set simulated annealing; proxy coverage guard; exact native reranking and full Top-10 JSON |
| `cached_preparation.py` | Request-local structure/message preparation cache; target identities/sidechains removed before aggregation; exact target-set reuse |
| `a1_native_model.py` | Prepared-context model with the original parameter names and state loading |
| `a1_training_reference.py` | Original training-forward reference used in the post-return numerical audit |
| `benchmark.py` | Frozen FP32 encoder / FP64 table evaluator, input parsing and exact enumeration primitives |
| `legacy_score_api.py` | Exact function extraction of original stability and PPI score APIs, avoiding unrelated training CLI imports |
| `a1_resident.py` | Strict checkpoint/source SHA gates, resident model loading, dependency and state receipts |
| `request_helpers.py` | Synchronized stage timing, candidate materialisation and output receipts |
| `paired_controller.py` | Adjacent same-GPU exhaustive/accelerated scheduling; reference inspection only after both requests exit |

The algorithm does **not** treat surrogate bounds as native-score bounds, and it does not discard native candidates using such bounds. The complete candidate assignments for retained position sets are evaluated under their actual target-hidden contexts and reranked with the original score. PPI in this timing protocol subtracts independently regraphed partner scores. This differs from the unrelaxed-coordinate, stored-common-g1 PPI benchmark used in Result 3; the contracts must not be interchanged.

This is a source-tree reference layer. The release's `src/` supplies the matching model/data/features/graph implementation and vendored ProteinMPNN code. `a1_resident.py` uses the released `weights/necto.pt` by default, checks SHA256 `459726958d73ef27e472ae8046c1d94c9e03d4095d21376b1eac9d23fb282434`, and retains the three original source-hash checks. A custom checkpoint path can be supplied via `NECTO_CHECKPOINT`; a different weight identity is still rejected. Source paths and the vendored source directory were adapted; the mathematical kernels and budgets were preserved.

Reproducing the original measured requests additionally requires the **external** 40-background `roster20.json`, exact raw PDB bytes, canonical `.pt` input payloads for the after-timer audit, frozen 20-site mappings, a local GPU run protocol/source seal and compatible CUDA hardware. Those fixtures and the full 40 structures are not bundled here. The small 1UBQ example elsewhere in the release is a usage example and cannot establish reproduction of this 40-background benchmark. No new requests or timings were run when packaging these references.

Configuration is explicit: `NECTO_BENCHMARK_INPUTS` selects the external roster/input directory; `NECTO_BENCHMARK_RUN_DIR` selects a new run configuration/output directory; `NECTO_STRUCTURE_PANEL` is needed only by the historical preparation entry. `paired_controller.py` and the standalone benchmark preparation/pilot require `NECTO_ALLOW_BENCHMARK=1`; they never launch from the analysis/figure entry. The exact 40-background protocol must be supplied and reviewed before any future measurement. The copied source passed syntax checks; this parameterised reference has not been used to claim a new timing or numerical benchmark.
