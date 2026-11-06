"""Portable export must respect final-continuation multi-pack offsets."""
import importlib.util,sqlite3,tempfile,unittest,hashlib
from pathlib import Path
from types import SimpleNamespace

@unittest.skipUnless(importlib.util.find_spec('numpy') is not None,'NumPy required for frozen schedule arrays')
class TrainingExportTests(unittest.TestCase):
    def test_final_index_uses_each_pack_pointer_without_renumbering(self):
        import numpy as np
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('portable_export',root/'training/export_data.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);a=p/'initial.pack';b=p/'appended.pack'
            a.write_bytes(b'padFIRST');b.write_bytes(b'otherSECOND')
            db=sqlite3.connect(p/'final.sqlite')
            db.execute('CREATE TABLE samples(id,sample_id,source,length,valid_residues,chain_count,nbytes,blob_sha,content_sha,split,cell,offset,pack_path)')
            for i,raw,path,offset in [(73,b'FIRST',a,3),(99,b'SECOND',b,5)]:
                db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(i,str(i),'pdb',32,32,1,len(raw),hashlib.sha256(raw).hexdigest(),'content','train',0,offset,str(path)))
            db.commit();db.close()
            np.save(p/'draws.npy',np.array([99,73,99]));np.save(p/'schedule.npy',np.zeros((3,3),dtype=np.int64))
            module.main(SimpleNamespace(index=str(p/'final.sqlite'),index_sha256=module.sha(p/'final.sqlite'),schedule=str(p/'schedule.npy'),schedule_sha256=module.sha(p/'schedule.npy'),draws=str(p/'draws.npy'),draws_sha256=module.sha(p/'draws.npy'),output=str(p/'portable'),panel=[],source_pack=None))
            self.assertEqual((p/'portable/inputs.pack').read_bytes(),b'FIRSTSECOND')
            db=sqlite3.connect(p/'portable/index.sqlite')
            self.assertEqual(db.execute('SELECT id,offset FROM samples ORDER BY id').fetchall(),[(73,0),(99,5)])
            self.assertNotIn('pack_path',[r[1] for r in db.execute('PRAGMA table_info(samples)')]);db.close()

if __name__=='__main__':unittest.main()
