# Explicit common-graph PPI API

The current manuscript is the 6 November version. Its main binding score and p53-MDM2 interpretation use the declared partner-reference construction; Figure 3f separately compares the intact-complex joint Potts log-ratio and rebuilt-graph C-A-B. Figure 3e raw-score addition is a saved-prediction analysis, not a change to this model API. See [the current protocol map](protocols.md) and [paper alignment](paper_alignment.md).

`necto.paper_scoring.score_fixed_graph` exposes the original fixed-graph C−A−B algorithm separately from the browser's regraphed-partner mode. It consumes a supplied frozen atom14 item, its exact one-item batch, saved neighbor/distance tensors and source provenance. It does not parse a PDB, construct a replacement graph, choose a structural view or run an evaluation cohort. The caller uses the sealed 150k model loader and supplies the corresponding identity.

```python
from necto.inference import Engine
from necto.paper_scoring import score_fixed_graph

engine = Engine("cpu", checkpoint="weights/necto.pt")
result = score_fixed_graph(
    engine.model, frozen_item, changes,
    frozen_batch=frozen_batch,
    distances=saved_distances, neighbors=saved_E_idx,
    model_identity=engine.identity,
    protocol={
        "protocol_id": frozen_protocol_id,
        "structural_view": frozen_structural_view,
        "graph_source": graph_asset_path,
        "graph_source_sha256": graph_asset_sha256,
        "input_source": input_asset_path,
        "input_source_sha256": input_asset_sha256,
        "graph_tensor_sha256": expected_graph_tensor_sha256,
        "batch_tensor_sha256": expected_batch_tensor_sha256,
    },
)
```

Here `changes` is a list of dictionaries from validated **global item index** to integer amino-acid state in `ACDEFGHIKLMNPQRSTVWYX`; mutation states must be among the standard 20. Validate author chain/number/insertion code and wild type against the frozen item mapping before creating these dictionaries. Empty dictionaries and identity substitutions score zero. Invalid or unobserved target positions raise an error.

`frozen_item` contains `S`, `X`, `X14`, `atom_mask`, `mask`, and `partner`. Partner labels are 0/1 with both present. `frozen_batch` is the corresponding explicit `[1,L,...]` batch with `residue_idx` and `chain_idx`. Those topology tensors are used exactly as supplied; the function does not import the browser's topology wrapper. In the inspected historical `source_reference/data.py`, collate used contiguous indices and chain index one; an item retaining author topology does not establish that this topology reached that historical encoder. The frozen batch contract resolves this distinction.

Saved `distances` and `E_idx` have matching `[1,L,K]` shapes, finite floating-point distances and int64 neighbor indices. The original graph/input file SHA values are retained as provenance. Optional expected tensor-content SHA values are verified using `tensor_digest`; computed tensor seals are always returned. Callers must verify source asset files before constructing the tensors. The API cannot infer a file's provenance from an arbitrary tensor supplied in memory.

The common graph accessor is used for C, A and B without neighbor refill. Isolated partners retain the complete global index space and mask absent residues. Their internal site descriptors are recalculated on the isolated subset and inserted into the full index space. Effective targets are grouped separately for each state. Model computation runs in FP32 with autocast disabled; the canonical field and undirected-pair readout uses FP64. The code checks exact neighbor retention, zero absent-residue fields and absence of isolated cross-partner edges. It returns C/A/B components and D/I/F/G with D=C−A−B=I+F+G, together with source and tensor identity.

Use an exclusive model instance. The historical graph method temporarily replaces `model.base.features._dist` and restores it in a `finally` block. Calls through this API are serialized, but external calls sharing the same model are not controlled by this lock.

This entry point implements the readout and its required asset contract. A call does **not** establish paper benchmark reproduction; the result explicitly records `paper_benchmark_reproduced=false`. R3's unrelaxed coordinates with stored common `g1` support must use the matching saved graph and mapping, including the declared treatment of distance tensors. A graph newly computed from the uploaded PDB is not a substitute. Existing paper prediction CSVs can be used to recompute metrics without invoking this API, and that is a separate operation from model inference.

Extraction references in the research workspace are `ops/ppi_A1_pure_fixed_graph_20261025.py` (`FixedGraph`, `partner_input`, state loop) and `ops/ppi_A1_source_snapshot/ppi.py` (`score_changes`, `component_scores`). The former records a 145k development experiment; its hard-coded paths, checkpoint identity, cohort selection and metrics were not transplanted into this release. The released API requires merged A1 seed42 step150000. The final binding-benchmark/p53-MDM2 graph/input asset locations must come from their source manifests; no path or asset format is guessed by this module.

Run `python -m unittest discover -s tests -p test_paper_scoring.py -v` for the CPU reconstruction/identity/graph-seal test. That fixture partitions 1UBQ artificially to test software isolation and is not a biological binding experiment or paper evaluation.
