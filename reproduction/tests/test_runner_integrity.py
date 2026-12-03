"""Reproduction must not silently accept an unsealed or modified release."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec=importlib.util.spec_from_file_location('NecToRunner',Path(__file__).resolve().parents[1]/'run.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class RunnerIntegrityChecks(unittest.TestCase):
    def test_unsealed_run_stops_before_creating_output(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'result'
            with patch.object(runner,'integrity',return_value={'status':'unsealed'}), patch.object(runner.sys,'argv',['NecTo-reproduce','--result','5','--output',str(output)]):
                self.assertEqual(runner.main(),2)
            self.assertFalse(output.exists())

    def test_development_flag_cannot_bypass_failed_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'result'
            with patch.object(runner,'integrity',return_value={'status':'failed','failures':[{'path':'raw.csv'}]}), patch.object(runner.sys,'argv',['NecTo-reproduce','--result','5','--output',str(output),'--allow-unsealed']):
                self.assertEqual(runner.main(),2)
            self.assertFalse(output.exists())


if __name__=='__main__':
    unittest.main()
