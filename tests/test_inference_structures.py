import unittest
from pathlib import Path
from necto_web.structures import parse_pdb,validate_request
ROOT=Path(__file__).resolve().parents[1]
class Structures(unittest.TestCase):
 def setUp(self):self.raw=(ROOT/'examples/1UBQ.pdb').read_text();self.s=parse_pdb(self.raw)
 def request(self,**kw):return dict(task='ddg',mutation_count=1,left=['A'],right=[],region='all',**kw)
 def test_original_atom_serial_maps_to_residue(self):
  a=next(a for a in self.s['atoms'] if a['serial']==42)
  self.assertNotEqual(a['number'],42);self.assertIn(42,next(r for r in self.s['residues'] if r['id']==a['residue_id'])['atoms'])
 def test_exact_counts_and_first_model(self):
  self.assertEqual(len(self.s['residues']),76)
  both='MODEL        1\n'+self.raw+'\nENDMDL\nMODEL        2\n'+self.raw+'\nENDMDL\n'
  self.assertEqual(len(parse_pdb(both)['atoms']),len(self.s['atoms']))
 def test_duplicate_serial_rejected(self):
  lines=self.s['pdb'].splitlines();lines[1]=lines[1][:6]+lines[0][6:11]+lines[1][11:]
  with self.assertRaisesRegex(ValueError,'Duplicate'):parse_pdb('\n'.join(lines))
 def test_atom_index_is_not_region_id(self):
  r=self.request();r.update(region='selected',selected=['42'])
  with self.assertRaises(ValueError):validate_request(self.s,r)
 def test_insufficient_region_rejected(self):
  r=self.request();r.update(region='selected',selected=['A:1'],mutation_count=2)
  with self.assertRaises(ValueError):validate_request(self.s,r)
 def test_ppi_overlap_rejected(self):
  r=self.request();r.update(task='ppi',right=['A'])
  with self.assertRaises(ValueError):validate_request(self.s,r)
 def test_unknown_task_and_fractional_count(self):
  for update in [{'task':'other'},{'mutation_count':1.5},{'mutation_count':True},{'mutation_count':4}]:
   r=self.request();r.update(update)
   with self.assertRaises(ValueError):validate_request(self.s,r)
 def test_alphabet_wt_only_site_excluded(self):
  r=self.request();r.update(region='selected',selected=['A:1'],alphabet='M')
  with self.assertRaises(ValueError):validate_request(self.s,r)
 def test_experimental_candidate_count(self):
  for n in (1,8,24,96,384,1000):self.assertEqual(validate_request(self.s,self.request(top_k=n))['top_k'],n)
  for n in (0,-1,1001,2.5,True):
   with self.assertRaises(ValueError):validate_request(self.s,self.request(top_k=n))
 def test_nan_coordinate_rejected(self):
  line=self.s['pdb'].splitlines()[0];line=line[:30]+'     nan'+line[38:]
  with self.assertRaises(ValueError):parse_pdb(line)
 def test_insertion_codes_and_blank_chain(self):
  lines=[]
  for line in self.s['pdb'].splitlines():
   if line.startswith('ATOM') and line[22:26].strip()=='1':lines.append(line[:21]+' '+line[22:26]+'A'+line[27:])
  s=parse_pdb('\n'.join(lines));self.assertEqual(s['residues'][0]['id'],' :1A');self.assertEqual(s['chains'],[' '])
 def test_missing_backbone_not_mutable(self):
  raw='\n'.join(l for l in self.s['pdb'].splitlines() if not(l.startswith('ATOM') and l[22:26].strip()=='1' and l[12:16].strip()=='O'))
  s=parse_pdb(raw);self.assertFalse(s['residues'][0]['mutable']);self.assertTrue(s['warnings'])
if __name__=='__main__':unittest.main()
