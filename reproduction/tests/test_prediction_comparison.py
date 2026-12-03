"""Unknown or unsupported fresh scores must not disappear from comparison coverage."""
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec=importlib.util.spec_from_file_location('NecToComparison',Path(__file__).resolve().parents[1]/'compare_predictions.py')
comparison=importlib.util.module_from_spec(spec);spec.loader.exec_module(comparison)


def predictions(path,rows):
    with gzip.open(path,'wt',encoding='utf-8') as stream:
        for value in rows:stream.write(json.dumps(value)+'\n')


class PredictionComparisonChecks(unittest.TestCase):
    def test_binding_rejects_unknown_and_unsupported_records(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data/paper/result_02/binding';data.mkdir(parents=True)
            (data/'component.csv').write_text('id,I_atom\na,1\nb,2\n')
            for label,rows,status in [
                ('unknown',[{'id':'a','score':1},{'id':'b','score':2},{'id':'extra','score':9}],'unknown_prediction_ids'),
                ('unsupported',[{'id':'a','score':1},{'id':'b','score':None}],'unsupported_predictions')]:
                path=root/(label+'.jsonl.gz');predictions(path,rows)
                for full in [False,True]:
                    output=root/(label+str(full))
                    argv=['NecTo-compare','--binding',str(path),'--output',str(output)]+(['--require-full'] if full else [])
                    with patch.object(comparison,'ROOT',root),patch.object(comparison.sys,'argv',argv):
                        self.assertEqual(comparison.main(),1)
                    result=json.loads((output/'receipt.json').read_text())
                    self.assertFalse(result['all_passed']);self.assertEqual(result['tasks']['binding']['status'],status)

    def test_folding_finite_subset_has_explicit_incomplete_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data/paper/result_02'
            (data/'inference/stability').mkdir(parents=True);(data/'folding').mkdir()
            with gzip.open(data/'inference/stability/source_row_membership.csv.gz','wt') as stream:
                stream.write('id,unit_id\na,u1\nb,u1\nc,u2\n')
            with gzip.open(data/'folding/interaction_unit_predictions.csv.gz','wt') as stream:
                stream.write('unit_id,method,score\nu1,Full_interaction,1.5\nu2,Full_interaction,3\n')
            fresh=root/'fresh.jsonl.gz';predictions(fresh,[{'id':'c','score':3}])
            for full in [False,True]:
                output=root/('subset'+str(full))
                argv=['NecTo-compare','--stability',str(fresh),'--output',str(output)]+(['--require-full'] if full else [])
                with patch.object(comparison,'ROOT',root),patch.object(comparison.sys,'argv',argv):
                    self.assertEqual(comparison.main(),1 if full else 0)
                result=json.loads((output/'receipt.json').read_text())['tasks']['stability']
                self.assertFalse(result['full_cohort']);self.assertEqual(result['coverage']['missing_prediction_ids'],2)
            predictions(fresh,[{'id':'a','score':1},{'id':'b','score':None},{'id':'c','score':3}])
            output=root/'unsupported-folding'
            with patch.object(comparison,'ROOT',root),patch.object(comparison.sys,'argv',['NecTo-compare','--stability',str(fresh),'--output',str(output)]):
                self.assertEqual(comparison.main(),1)
            result=json.loads((output/'receipt.json').read_text())['tasks']['stability']
            self.assertEqual(result['status'],'unsupported_predictions')


if __name__=='__main__':unittest.main()
