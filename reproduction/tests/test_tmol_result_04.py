"""Identity, accounting and statistical-unit checks for TMol Figure 4."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from results import tmol_result_04 as analysis


def roster_and_scores():
    roster = pd.DataFrame({'contact_index': [0, 1], 'contact_id': ['one', 'two'],
                           'native_query': [100, 101], 'pdb': ['X', 'Y']})
    return roster, pd.concat([roster.assign(scope=scope) for scope in analysis.SCOPES], ignore_index=True)


def scalar():
    terms = {term: 0.0 for term in analysis.TERMS}
    terms.update(fa_elec=-2.0, hbond=1.0)
    return dict(key_signed_sum=-1.0, magnitude=1.0, share_numerator=3.0,
                share_denominator=4.0, share=0.75, share_percent=75.0,
                key_by_term_signed=terms)


class TMolContactChecks(unittest.TestCase):
    def test_missing_scope_does_not_shrink_the_cohort(self):
        roster, scores = roster_and_scores()
        with self.assertRaisesRegex(ValueError, 'two-scope'):
            analysis.validate_scope_identities(scores.iloc[:-1], roster)

    def test_duplicate_and_misidentified_contacts_are_rejected(self):
        roster, scores = roster_and_scores()
        duplicate = pd.concat([scores.iloc[:-1], scores.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            analysis.validate_scope_identities(duplicate, roster)
        scores.loc[0, 'contact_id'] = 'wrong-contact'
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            analysis.validate_scope_identities(scores, roster)

    def test_nested_weighting_is_not_a_pooled_contact_mean(self):
        data = pd.DataFrame({'class_id': ['one'] * 5, 'contact_index': range(5),
                             'cluster_id': ['A', 'A', 'A', 'A', 'B'],
                             'pdb': ['A1', 'A1', 'A1', 'A2', 'B1'],
                             'magnitude': [0.0, 0.0, 0.0, 4.0, 8.0],
                             'share_percent': [0.0, 0.0, 0.0, 40.0, 80.0]})
        _, clusters, summary = analysis.hierarchy(data, ['class_id'])
        self.assertEqual(clusters.magnitude.tolist(), [2.0, 8.0])
        self.assertEqual(summary.magnitude.iloc[0], 5.0)
        self.assertEqual(summary.share_percent.iloc[0], 50.0)
        self.assertNotEqual(summary.magnitude.iloc[0], data.magnitude.mean())

    def test_signed_magnitude_and_absolute_share_are_distinct(self):
        magnitude, share = analysis.validated_scalar(scalar())
        self.assertEqual(magnitude, 1.0)
        self.assertEqual(share, 75.0)
        bad = scalar()
        bad['magnitude'] = 3.0
        with self.assertRaisesRegex(ValueError, 'scalar disagrees'):
            analysis.validated_scalar(bad)

    def test_missing_terms_and_zero_share_denominator_are_rejected(self):
        bad = scalar()
        bad['key_by_term_signed'].pop('hbond')
        with self.assertRaisesRegex(ValueError, 'Nine-term'):
            analysis.validated_scalar(bad)
        bad = scalar()
        bad['share_denominator'] = 0.0
        with self.assertRaisesRegex(ValueError, 'denominator'):
            analysis.validated_scalar(bad)

    def test_average_rank_ties_and_constant_missingness(self):
        data = pd.DataFrame({'a': [1.0, 1.0, 2.0, 3.0], 'b': [1.0, 2.0, 2.0, 3.0]})
        pearson, spearman = analysis.paired_correlations(data, 'a', 'b')
        self.assertAlmostEqual(pearson, 2 / math.sqrt(5.5))
        self.assertAlmostEqual(spearman, 5 / 6)
        data['a'] = 1.0
        self.assertEqual(analysis.paired_correlations(data, 'a', 'b'), (None, None))

    def test_portable_manifest_accepts_metadata_but_detects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset = root / 'scalar.txt'
            asset.write_text('frozen')
            manifest = {'scalar.txt': {'bytes': asset.stat().st_size,
                        'sha256': hashlib.sha256(asset.read_bytes()).hexdigest(),
                        'normalization_note': 'Extra provenance metadata is retained.'}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(analysis.validate_manifest(root), manifest)
            asset.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'hash/size'):
                analysis.validate_manifest(root)

    def test_original_pin_alias_is_limited_to_portable_prose_and_locators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'inputs').mkdir()
            asset = root / 'inputs/structures.csv'
            asset.write_text('portable-coordinate-path')
            original = hashlib.sha256(b'original-coordinate-path').hexdigest()
            entry = {'sha256': hashlib.sha256(asset.read_bytes()).hexdigest(),
                     'original_source_sha256': original}
            analysis._pin(root, {'inputs/structures.csv': entry}, 'inputs/structures.csv', original)
            score = root / 'inputs/scores.csv'
            score.write_bytes(asset.read_bytes())
            with self.assertRaisesRegex(ValueError, 'source pin'):
                analysis._pin(root, {'inputs/scores.csv': entry}, 'inputs/scores.csv', original)


if __name__ == '__main__':
    unittest.main()
