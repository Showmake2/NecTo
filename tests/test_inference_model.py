"""CPU checkpoint integration and scientific score invariants; no GPU needed."""
import unittest
from pathlib import Path
import tempfile
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is required for model integration tests")

from necto.identity import CHECKPOINT_SHA256, SOURCE_SHA256, sha256, load_checkpoint
from necto.inference import Engine, build_item, collate, make_context
from necto.structures import parse_pdb
from necto.cli import parse_changes

ROOT = Path(__file__).resolve().parents[1]

class ReleaseIdentity(unittest.TestCase):
    def test_source_seals(self):
        for relative, expected in SOURCE_SHA256.items():
            self.assertEqual(sha256(ROOT / "src" / relative), expected)

    def test_wrong_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.pt"
            path.write_bytes(b"not the released checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                load_checkpoint(path)

class FrozenModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine("cpu")
        cls.structure = parse_pdb((ROOT / "examples/1UBQ.pdb").read_text())
        cls.item, cls.residues = build_item(cls.structure, dict(task="ddg", left=["A"], right=[]))

    def test_identity(self):
        self.assertEqual(self.engine.identity["inference_checkpoint_sha256"], CHECKPOINT_SHA256)
        self.assertEqual(sum(p.numel() for p in self.engine.model.parameters()), 8150790)

    def test_noop_and_group_batch_invariance(self):
        a = parse_changes("A:K27R", self.residues)
        b = parse_changes("A:D52N", self.residues)
        noop_plus = {**a, 51: int(self.item["S"][51])}
        scores = self.engine.score(self.item, [a, b, a, {}, noop_plus], "ddg")
        self.assertEqual(scores[0], scores[2])
        self.assertEqual(scores[0], scores[4])
        self.assertEqual(scores[3], 0.)
        separate = self.engine.score(self.item, [b], "ddg")[0]
        self.assertAlmostEqual(scores[1], separate, places=6)

    def test_conditional_score_matches_energy_difference(self):
        change = parse_changes("A:K27R;A:D52N", self.residues)
        batch = collate([self.item]); targets = torch.zeros_like(batch["mask"])
        targets[0, list(change)] = True
        with torch.inference_mode():
            out = self.engine.model(make_context(batch, targets))
            mutant = self.item["S"].clone()
            for position, aa in change.items(): mutant[position] = aa
            expected = float(self.engine.model.energy(out, self.item["S"][None]) - self.engine.model.energy(out, mutant[None]))
        actual = self.engine.score(self.item, [change], "ddg")[0]
        self.assertAlmostEqual(actual, expected, delta=2e-5)

    def test_hidden_target_information_removed(self):
        batch = collate([self.item]); target = torch.zeros_like(batch["mask"])
        target[0, 26] = True
        first = make_context(batch, target)
        batch["S"][0, 26] = 0
        batch["X14"][0, 26, 4:] = 999
        batch["atom_mask"][0, 26, 4:] = False
        second = make_context(batch, target)
        for key in ("sequence", "sidechain_coordinates", "atom_visible", "elements"):
            self.assertTrue(torch.equal(first[key], second[key]), key)

    def test_topology_wrapper_preserves_item_mapping(self):
        item = dict(self.item, residue_idx=self.item["residue_idx"] + 10000, chain_idx=self.item["chain_idx"] + 1)
        batch = collate([item])
        self.assertTrue(torch.equal(batch["residue_idx"][0], item["residue_idx"]))
        self.assertTrue(torch.equal(batch["chain_idx"][0], item["chain_idx"]))

if __name__ == "__main__":
    unittest.main()
