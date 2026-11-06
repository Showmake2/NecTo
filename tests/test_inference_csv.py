import unittest
from pathlib import Path
from necto.cli import parse_changes
from necto.structures import parse_pdb

ROOT = Path(__file__).resolve().parents[1]

class CSVContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.residues = parse_pdb((ROOT / "examples/1UBQ.pdb").read_text())["residues"]

    def test_author_mapping_not_atom_serial(self):
        self.assertEqual(set(parse_changes("A:K27R", self.residues)), {26})

    def test_noop_does_not_hide_site(self):
        self.assertEqual(parse_changes("", self.residues), {})
        self.assertEqual(parse_changes("A:K27K", self.residues), {})
        self.assertEqual(parse_changes("A:K27K;A:D52N", self.residues), parse_changes("A:D52N", self.residues))

    def test_bad_rows_rejected(self):
        for text in ("K27R", "A:A27R", "B:K27R", "A:K999R", "A:K27R;A:K27A", "A:K27X"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_changes(text, self.residues)

    def test_blank_chain_insertion_code(self):
        residues = [dict(chain=" ", number=27, icode="A", aa="K", mutable=True)]
        self.assertEqual(set(parse_changes("_:K27AR", residues)), {0})
        with self.assertRaises(ValueError):
            parse_changes("_:K27R", residues)

    def test_incomplete_backbone_rejected(self):
        residue = dict(self.residues[26], mutable=False)
        with self.assertRaises(ValueError):
            parse_changes("A:K27R", [residue])

if __name__ == "__main__":
    unittest.main()
