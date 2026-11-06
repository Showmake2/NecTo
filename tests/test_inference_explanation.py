import unittest
import math
import torch
from necto_web.explanation import allocate,table_terms

class ExplanationTests(unittest.TestCase):
    def test_endpoint_allocation(self):
        total,pair=allocate([2.,-1.,0.],[(0,1,6.),(1,2,-4.)])
        self.assertEqual(pair,[3.,1.,-2.])
        self.assertEqual(total,[5.,0.,-2.])
        self.assertEqual(sum(total),2-1+6-4)
    def test_reciprocal_edges_once_and_multimutant(self):
        from pottsenergy.cim.pottsenergy_adapter import _helmert_basis
        torch.manual_seed(2)
        k=torch.randn(20,20,dtype=torch.float64)
        f=torch.randn(2,21,dtype=torch.float64)
        out=dict(field=f[None],K=torch.stack([k,k.T])[None,:,None],
            E_idx=torch.tensor([[[1],[0]]]),slot=torch.zeros(1,2,1,dtype=torch.long),
            edge_keep=torch.ones(1,2,1,dtype=torch.bool),mask=torch.ones(1,2))
        q=torch.from_numpy(_helmert_basis(21));j=q@k@q.T
        wt=torch.tensor([0,1])
        for mt in (torch.tensor([2,1]),torch.tensor([2,3]),wt):
            fields,edges,score=table_terms(out,wt,mt,torch.tensor([0,1]))
            expected=float(f[0,mt[0]]-f[0,0]+f[1,mt[1]]-f[1,1]+j[mt[0],mt[1]]-j[0,1])
            self.assertAlmostEqual(score,expected,places=10)
            self.assertEqual(len(edges),0 if torch.equal(mt,wt) else 1)
            self.assertAlmostEqual(math.fsum(allocate(fields,edges)[0]),expected,places=10)
    def test_no_edges(self):
        out=dict(field=torch.zeros(1,1,21),K=torch.zeros(1,1,1,20,20),
            E_idx=torch.zeros(1,1,1,dtype=torch.long),slot=torch.zeros(1,1,1,dtype=torch.long),
            edge_keep=torch.zeros(1,1,1,dtype=torch.bool),mask=torch.ones(1,1))
        out['field'][0,0,2]=3
        fields,edges,score=table_terms(out,[0],[2],[0])
        self.assertEqual((fields,edges,score),([3.],[],3.))
if __name__=='__main__':unittest.main()
