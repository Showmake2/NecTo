import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile

spec=importlib.util.spec_from_file_location('NecToData',Path(__file__).resolve().parents[2]/'data/manage.py')
data=importlib.util.module_from_spec(spec);spec.loader.exec_module(data)

class ArchiveChecks(unittest.TestCase):
    def test_traversal_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);archive=root/'bad.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('NecTo-main/../../escape.txt','bad')
            with self.assertRaises(ValueError):data.unpack(archive,root/'target',data.sha256(archive))
            self.assertFalse((root/'target').exists())

    def test_round_trip_and_changed_file_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);archive=root/'ok.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('NecTo-main/data/sample.csv','x\n1\n')
            data.unpack(archive,root/'target',data.sha256(archive))
            output=root/'target/NecTo-main/data/sample.csv'
            self.assertEqual(output.read_text(),'x\n1\n')
            data.unpack(archive,root/'target',data.sha256(archive))
            output.write_text('changed')
            with self.assertRaises(FileExistsError):data.unpack(archive,root/'target',data.sha256(archive))

    def test_input_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'sample.csv';p.write_text('1')
            data.seal(root)
            self.assertEqual(data.verify(root)['status'],'passed')
            p.write_text('2')
            self.assertEqual(data.verify(root)['status'],'failed')

    def test_partial_download_checks_only_declared_groups(self):
        """Optional model archives must not block software/paper-data reanalysis."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for relative in ['README.md','data/paper/result_05/raw.csv','code/weights/model.pt','data/model/trajectory/step0.pt']:
                p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(relative)
            data.seal(root)
            (root/'code/weights/model.pt').unlink()
            (root/'data/model/trajectory/step0.pt').unlink()
            full=data.verify(root)
            partial=data.verify(root,groups=['software','paper-data'])
            self.assertEqual(full['status'],'failed')
            self.assertEqual(partial['status'],'passed')
            self.assertEqual(partial['files'],2)
            self.assertEqual(partial['total_sealed_files'],4)
            (root/'data/paper/result_05/raw.csv').write_text('modified')
            self.assertEqual(data.verify(root,groups=['software','paper-data'])['status'],'failed')

    def test_empty_group_does_not_claim_verified_model(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'README.md').write_text('software only');data.seal(root)
            result=data.verify(root,groups=['model'])
            self.assertEqual(result['status'],'failed')
            self.assertEqual(result['files'],0)

if __name__=='__main__':unittest.main()
