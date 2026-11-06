"""Numerical/software fixture only; no R3/R4 structure or benchmark is rerun."""
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is required for the explicit-graph API test")

from necto.inference import Engine, build_item
from necto.structures import parse_pdb
from proteinpotts.data import collate
from necto.paper_scoring import score_fixed_graph, tensor_digest

ROOT = Path(__file__).resolve().parents[1]


class PaperScoringContract(unittest.TestCase):
    def test_explicit_synthetic_graph_contract_and_reconstruction(self):
        engine = Engine("cpu")
        structure = parse_pdb((ROOT / "examples/1UBQ.pdb").read_text())
        item, _ = build_item(structure, dict(task="ddg", left=["A"], right=[]))
        # Artificial partition tests software isolation; it is not a binding case.
        item["partner"] = torch.arange(len(item["S"])) >= 38
        item["partner"] = item["partner"].long()
        batch = collate([item])
        with torch.inference_mode():
            distances, neighbors = engine.model.base.features._dist(batch["X"][:, :, 1], batch["mask"].float())
        graph_sha = tensor_digest(dict(distances=distances, E_idx=neighbors))
        batch_sha = tensor_digest(batch)
        protocol = dict(protocol_id="synthetic_1ubq_partition_software_test",
                        structural_view="1UBQ coordinates with artificial partner labels; no paper benchmark",
                        graph_source="in-memory synthetic test tensors", graph_source_sha256=graph_sha,
                        input_source="in-memory synthetic test batch", input_source_sha256=batch_sha,
                        graph_tensor_sha256=graph_sha, batch_tensor_sha256=batch_sha)
        change = {2: (int(item["S"][2]) + 1) % 20, 50: (int(item["S"][50]) + 1) % 20}
        original = engine.model.base.features._dist
        result = score_fixed_graph(engine.model, item, [change, {}], frozen_batch=batch,
                                   distances=distances, neighbors=neighbors,
                                   model_identity=engine.identity, protocol=protocol)
        self.assertEqual(engine.model.base.features._dist, original)
        self.assertEqual(result["D"][1], 0.)
        self.assertLess(result["reconstruction_max_abs_error"], 1e-9)
        self.assertFalse(result["paper_benchmark_reproduced"])
        self.assertEqual(result["graph_tensor_sha256"], graph_sha)
        self.assertEqual(result["state_components"]["A"]["interface"], [0., 0.])
        self.assertEqual(result["state_components"]["B"]["interface"], [0., 0.])
        with self.assertRaisesRegex(ValueError, "identity"):
            score_fixed_graph(engine.model, item, [change], frozen_batch=batch,
                              distances=distances, neighbors=neighbors,
                              model_identity=dict(engine.identity, step=100000), protocol=protocol)
        with self.assertRaisesRegex(ValueError, "tensor SHA"):
            score_fixed_graph(engine.model, item, [change], frozen_batch=batch,
                              distances=distances, neighbors=neighbors,
                              model_identity=engine.identity, protocol=dict(protocol, graph_tensor_sha256="0" * 64))

if __name__ == "__main__":
    unittest.main()
