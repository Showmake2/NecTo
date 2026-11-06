import importlib.util,unittest

HAVE_TORCH=importlib.util.find_spec('torch') is not None

@unittest.skipUnless(HAVE_TORCH,'PyTorch is required for training tensor tests')
class TrainingTensorTests(unittest.TestCase):
    def test_complete_multichain_input_and_tampering(self):
        import tempfile,sqlite3,hashlib,io
        from pathlib import Path
        import torch
        from necto.training import normalize,content_hash,PackedDataset
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);n=32
            payload=normalize(dict(seq='A'*n,xyz=torch.arange(n*14*3).reshape(n,14,3).float(),mask=torch.ones(n,14,dtype=torch.bool),chain_idx=[1]*16+[2]*16,residue_idx=list(range(1,17))*2))
            memory=io.BytesIO();torch.save(payload,memory);raw=memory.getvalue();(root/'inputs.pack').write_bytes(raw)
            db=sqlite3.connect(root/'index.sqlite');db.execute('CREATE TABLE samples(id,sample_id,source,length,valid_residues,chain_count,nbytes,blob_sha,content_sha,split,cell,offset)')
            db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(73,'fixture','pdb',n,n,2,len(raw),hashlib.sha256(raw).hexdigest(),content_hash(payload),'train',0,0));db.commit();db.close()
            data=PackedDataset(root)
            self.assertEqual(data.load(73)['chain_idx'][16].item(),2)
            self.assertEqual(data.load(73)['residue_idx'][16].item(),1);data.close()
            damaged=bytearray(raw);damaged[-1]^=1;(root/'inputs.pack').write_bytes(damaged)
            data=PackedDataset(root)
            try:
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):data.load(73)
            finally:data.close()

    def test_targets_hide_sidechain_and_model_only_cannot_resume(self):
        import torch
        from necto.training import normalize,collate,noisy_context,restore
        n=32;p=normalize(dict(seq='A'*n,xyz=torch.arange(n*14*3).reshape(n,14,3).float(),mask=torch.ones(n,14,dtype=torch.bool)))
        item=dict(X=p['xyz'][:,:4],X14=p['xyz'],S=torch.zeros(n,dtype=torch.long),atom_mask=p['mask'],mask=p['mask'][:,:4].all(-1),residue_idx=p['residue_idx'],chain_idx=p['chain_idx'],chain_breaks=p['chain_breaks'],chain_id='fixture',source_sha256='fixture',source='pdb',group_id='fixture')
        batch=collate([item]);targets=torch.zeros(1,n,dtype=torch.bool);targets[0,3]=True
        ctx=noisy_context(batch,targets,.2,123)
        self.assertFalse(ctx['atom_visible'][0,3].any());self.assertFalse(ctx['sidechain_coordinates'][0,3].any())
        with self.assertRaisesRegex(ValueError,'complete training recovery'):restore({'model':{},'step':150000},None,None)

if __name__=='__main__':unittest.main()
