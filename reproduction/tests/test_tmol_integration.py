"""TMol additions retain legacy downloads and automatic result routing."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[2]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
data=module('NecToTMolArchiveGroups',ROOT/'data/manage.py')
download=module('NecToTMolLegacyDownload',ROOT/'data/download.py')
runner=module('NecToTMolRunnerIntegration',ROOT/'reproduction/run.py')

class TMolIntegration(unittest.TestCase):
    def test_tmol_group_does_not_change_legacy_paper_data(self):
        self.assertEqual(data.archive_group('data/paper/result_02/tmol/folding/scored_units.csv.gz'),'tmol-data')
        self.assertEqual(data.archive_group('data/paper/result_04/tmol/outputs/tmol_contacts.jsonl.gz'),'tmol-data')
        self.assertEqual(data.archive_group('data/paper/result_02/folding/raw_units_scores.csv.gz'),'paper-data')
        self.assertEqual(data.archive_group('reproduction/tmol/README.md'),'software')

    def test_tmol_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'data/paper/result_04/tmol/outputs/raw.csv'
            p.parent.mkdir(parents=True);p.write_text('original')
            data.seal(root)
            self.assertEqual(data.verify(root,groups=['tmol-data'])['status'],'passed')
            p.write_text('modified')
            self.assertEqual(data.verify(root,groups=['tmol-data'])['status'],'failed')

    def test_published_paper_archive_preserves_git_tracked_tmol_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'NecTo-main';root.mkdir()
            legacy='data/paper/result_02/folding/raw.csv';addition='data/paper/result_02/tmol/folding/new.csv'
            payloads={legacy:b'old\n',addition:b'tmol\n'}
            p=root/addition;p.parent.mkdir(parents=True);p.write_bytes(payloads[addition])
            manifest={'files':[dict(path=name,bytes=len(content),sha256=hashlib.sha256(content).hexdigest()) for name,content in payloads.items()]}
            (root/'release_manifest.json').write_text(json.dumps(manifest))
            archive=Path(tmp)/'old-paper.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('NecTo-main/'+legacy,payloads[legacy])
            item=dict(group='paper-data',bytes=archive.stat().st_size,sha256=download.sha256(archive))
            result=download.install(archive,item,root)
            self.assertEqual(result['verified_files'],1)
            self.assertEqual((root/addition).read_bytes(),payloads[addition])

    def test_all_runs_both_tmol_additions_without_changing_result_order(self):
        calls=[]
        def imported(name):
            def run(data_root,output,**kwargs):
                calls.append((name,Path(output).name))
                return dict(all_paper_panels_reproduced=not name.split('.')[-1].startswith('tmol'),numerical_panel_coverage=[name])
            return SimpleNamespace(run=run)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'review'
            with patch.object(runner,'integrity',return_value={'status':'passed'}),patch.object(runner.importlib,'import_module',side_effect=imported),patch.object(runner.sys,'argv',['NecToReproduce','--result','all','--output',str(output)]):
                self.assertEqual(runner.main(),0)
            report=json.loads((output/'reproduction_receipt.json').read_text())
            self.assertEqual([r['result'] for r in report['results']],[2,3,4,5])
            self.assertEqual([name for name,_ in calls if '.tmol_' in name],['reproduction.results.tmol_result_02','reproduction.results.tmol_result_04'])
            self.assertIn('tmol',report['results'][0]['receipt'])
            self.assertIn('tmol',report['results'][2]['receipt'])

if __name__=='__main__':unittest.main()
