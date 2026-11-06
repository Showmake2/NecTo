import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('training_protocol',ROOT/'training/protocol.py')
protocol=importlib.util.module_from_spec(spec);spec.loader.exec_module(protocol)

class TrainingScheduleTests(unittest.TestCase):
    def test_warmup_and_continuation_do_not_restart_cosine(self):
        self.assertAlmostEqual(protocol.learning_rate(0),3e-7)
        self.assertAlmostEqual(protocol.learning_rate(999),3e-4)
        self.assertAlmostEqual(protocol.learning_rate(1000),3e-4)
        for step in [100000,100001,125000,149999,150000]:
            self.assertAlmostEqual(protocol.learning_rate(step),3e-5,places=15)
        self.assertGreater(protocol.learning_rate(99999),3e-5)
        self.assertEqual(protocol.stage(99999),'base_100k')
        self.assertEqual(protocol.stage(100000),'continuation_100k_to_150k')

    def test_protocol_drift_is_rejected(self):
        import json
        config=json.loads((ROOT/'training/main_model.example.json').read_text())
        protocol.validate_settings(config)
        for field,value in [('effective_batch',8),('seed',101),('learning_rate_horizon',150000),('sampling_arm','A0')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                protocol.validate_settings(dict(config,**{field:value}))

if __name__=='__main__':unittest.main()
