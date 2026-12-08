"""TMol replay must preserve frozen identities, denominators and score semantics."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from reproduction.results import tmol_result_02 as tmol


class TMolReanalysisChecks(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(observation_id=[11, 12, 13, 14, 15, 16, 17],
                                      prediction_id=['same', 'same', 'c', 'd', 'e', 'f', 'g'],
                                      background=['a']*3+['b']*4,
                                      y=[0., 1., 2., 0., 1., 2., 3.],
                                      NecTo=[0., 1., 2., 0., 1., 2., 3.],
                                      FoldX=[0., 1., 2., 0., 1., 2., 3.]))
        self.scores = self.frame.copy()
        self.scores[tmol.METHOD] = [0., 1., 2., 3., 2., 1., 0.]

    def attach(self, scores=None):
        return tmol.attach_scores(self.frame, self.scores if scores is None else scores,
                                  'observation_id', 'background', 'y')

    def test_reordering_joins_by_observation_identity(self):
        result = self.attach(self.scores.iloc[::-1])
        self.assertEqual(result.observation_id.tolist(), self.frame.observation_id.tolist())
        self.assertEqual(result[tmol.METHOD].tolist(), self.scores[tmol.METHOD].tolist())

    def test_repeated_prediction_measurements_are_preserved(self):
        result = self.attach()
        self.assertEqual(len(result), 7)
        self.assertEqual(result.prediction_id.eq('same').sum(), 2)

    def test_missing_row_is_not_silently_removed(self):
        with self.assertRaisesRegex(ValueError, 'coverage differs'):
            self.attach(self.scores.iloc[:-1])

    def test_same_count_wrong_id_is_rejected(self):
        scores = self.scores.copy()
        scores.loc[0, 'observation_id'] = 900
        with self.assertRaisesRegex(ValueError, 'coverage differs'):
            self.attach(scores)

    def test_duplicate_id_is_not_averaged(self):
        scores = self.scores.copy()
        scores.loc[0, 'observation_id'] = scores.loc[1, 'observation_id']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.attach(scores)

    def test_background_change_is_rejected(self):
        scores = self.scores.copy()
        scores.loc[0, 'background'] = 'b'
        with self.assertRaisesRegex(ValueError, 'background mapping'):
            self.attach(scores)

    def test_experimental_label_change_is_rejected(self):
        scores = self.scores.copy()
        scores.loc[0, 'y'] += .01
        with self.assertRaisesRegex(ValueError, 'label/reference'):
            self.attach(scores)

    def test_original_reference_score_change_is_rejected(self):
        scores = self.scores.copy()
        scores.loc[0, 'NecTo'] += .01
        with self.assertRaisesRegex(ValueError, 'label/reference'):
            self.attach(scores)

    def test_observation_prediction_identity_change_is_rejected(self):
        scores = self.scores.copy()
        scores.loc[0, 'prediction_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'observation-to-prediction'):
            self.attach(scores)

    def test_nonfinite_score_cannot_shrink_cohort(self):
        scores = self.scores.copy()
        scores.loc[0, tmol.METHOD] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.attach(scores)

    def test_constant_new_method_fails_on_original_background(self):
        frame = self.attach()
        frame.loc[frame.background.eq('a'), tmol.METHOD] = 0.
        with self.assertRaisesRegex(ValueError, 'Undefined rank correlation'):
            tmol.strict_metrics(frame, ['NecTo', 'FoldX', tmol.METHOD], 'background', 'y')

    def test_observation_weighting_and_population_pcc(self):
        table, summary = tmol.strict_metrics(self.attach(), ['NecTo', 'FoldX', tmol.METHOD], 'background', 'y')
        result = summary.set_index('method').loc[tmol.METHOD]
        self.assertAlmostEqual(result.weighted_SPCC, -1/7)
        self.assertAlmostEqual(result.PCC_z, -1/7)
        self.assertEqual(result.backgrounds, 2)
        self.assertEqual(result.observations, 7)
        self.assertEqual(table[table.method.eq(tmol.METHOD)].n.tolist(), [3, 4])

    def test_average_rank_ties(self):
        self.assertAlmostEqual(tmol.spcc([0, 0, 1], [0, 1, 2]), np.sqrt(3)/2)

    @staticmethod
    def coverage():
        return dict(task='folding', status='complete', full_cohort=True, full_prediction_coverage=True,
                    expected_prediction_ids=370451, successful_prediction_ids=370451,
                    missing_prediction_ids=0, evaluated_observations=366334, evaluated_backgrounds=664,
                    ranked_backgrounds_retained=True,
                    protocols=[dict(protocol_sha256='fixture', contract=dict(
                        name='TMol-1.0-local-FastRelax-ddG-v1', tmol_version='1.0.0',
                        independent_trajectories=3, shell_angstrom=10., score_units='TMol score units', labels_used=False))])

    def test_complete_coverage_receipt_has_full_original_counts(self):
        self.assertEqual(tmol.verify_coverage(self.coverage(), 'folding')['source_predictions'], 370451)

    def test_partial_coverage_receipt_fails(self):
        coverage = self.coverage()
        coverage['successful_prediction_ids'] -= 1
        with self.assertRaisesRegex(ValueError, 'coverage differs'):
            tmol.verify_coverage(coverage, 'folding')

    def test_binding_repair_ids_do_not_replace_original_successes(self):
        coverage = self.coverage()
        coverage.update(task='binding', expected_prediction_ids=4697, successful_prediction_ids=4697,
                        evaluated_observations=5089, evaluated_backgrounds=255,
                        base_complete_prediction_ids=4676, base_failed_prediction_ids=21, base_files_unchanged=True,
                        repair=dict(expected_prediction_ids=21, successful_prediction_ids=21))
        self.assertEqual(tmol.verify_coverage(coverage, 'binding')['source_predictions'], 4697)
        coverage['base_files_unchanged'] = False
        with self.assertRaisesRegex(ValueError, 'base/repair coverage'):
            tmol.verify_coverage(coverage, 'binding')

    def test_units_or_protocol_cannot_be_relabelled(self):
        for field, value in [('name', 'flex_ddG'), ('score_units', 'kcal/mol'), ('independent_trajectories', 1)]:
            coverage = self.coverage()
            coverage['protocols'][0]['contract'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'protocol/version/units'):
                tmol.verify_coverage(coverage, 'folding')

    def test_manifest_catches_changed_prediction_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = dict(files={})
            for task in tmol.COUNTS:
                for name in ('comparison.csv', 'per_background.csv', 'metrics.json', 'coverage.json', 'scored_units.csv.gz'):
                    path = root/task/name
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(b'frozen')
                    manifest['files'][task+'/'+name] = dict(size=6, sha256=hashlib.sha256(b'frozen').hexdigest())
            (root/'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(tmol.verify_manifest(root)['files'], 10)
            (root/'folding/scored_units.csv.gz').write_bytes(b'edited')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                tmol.verify_manifest(root)

    def test_manifest_path_cannot_escape_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = {f'{task}/{name}': {} for task in tmol.COUNTS for name in
                     ('comparison.csv', 'per_background.csv', 'metrics.json', 'coverage.json', 'scored_units.csv.gz')}
            # Traversal comes first, so rejection happens before accessing assets.
            (root/'manifest.json').write_text(json.dumps(dict(files={'../outside': {}, **names})))
            with self.assertRaisesRegex(ValueError, 'escapes'):
                tmol.verify_manifest(root)

    def test_archived_locator_uses_repository_data_not_cluster_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root/'paper/result_02/sample.csv'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'frozen')
            source = '/cluster/data/hushantong/NecTo-main/data/paper/result_02/sample.csv'
            result = tmol.verify_sources(root, {source: hashlib.sha256(b'frozen').hexdigest()})
            self.assertEqual(result[0]['path'], 'paper/result_02/sample.csv')


if __name__ == '__main__':
    unittest.main()
