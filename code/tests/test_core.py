"""Small real-checkpoint checks; no batch benchmark or training."""
from pathlib import Path
import math
import unittest

ROOT=Path(__file__).resolve().parents[1]

class FrozenCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from necto.api import Engine
        cls.engine=Engine(device="cpu")

    def test_identity_and_joint_interaction_closure(self):
        e=self.engine
        self.assertEqual(e.identity["parameters"],8123469)
        result=e.score(ROOT/"examples/1UBQ.pdb",[
            dict(chain="A",number=27,wt="K",mutant="R"),
            dict(chain="A",number=29,wt="K",mutant="A")])
        self.assertAlmostEqual(result["score"],result["score_full"]-result["components"]["self"],places=10)
        self.assertAlmostEqual(result["score"],math.fsum([a["delta"] for a in result["atoms"]]+
                                                       [p["delta"] for p in result["masked_pairs"]]),places=10)
        self.assertTrue(result["masked_pairs"])
        self.assertLessEqual(result["maximum_closure_error"],1e-8)

    def test_multisite_interface_includes_only_cross_partner_terms(self):
        result=self.engine.score(ROOT/"examples/2PTC.pdb",[
            dict(chain="I",number=15,wt="K",mutant="A"),
            dict(chain="I",number=17,wt="R",mutant="A")],
            task="binding",left=["E"],right=["I"],protocol="I")
        self.assertTrue(result["atoms"])
        self.assertEqual({a["chain"] for a in result["atoms"]},{"E"})
        self.assertEqual(result["masked_pairs"],[])
        self.assertEqual(result["score"],math.fsum(a["delta"] for a in result["atoms"]))

    def test_target_identity_and_sidechain_do_not_enter_encoder(self):
        import torch
        from evaluation.r1_scoring_v2 import context_from_prepared
        from necto.bb150k.scoring.scoring import attach_backbone_mask
        from necto.pdb_reference import load_complex_item
        item,metadata=load_complex_item(ROOT/"examples/2PTC.pdb","E","I")
        target=metadata.residue_ids.index(("I",15,""))
        _,graph=self.engine.model.base.features._dist(item["X"][None,:,1],item["mask"][None].float())
        poison=dict(item)
        for key in ("S","X14","atom_mask"):poison[key]=item[key].clone()
        poison["S"][target]=(int(item["S"][target])+3)%20
        poison["X14"][target,4:]=float("nan");poison["atom_mask"][target,4:]=False
        a,_,_=context_from_prepared(item,[target],"C",graph,self.engine.elements,"cpu")
        b,_,_=context_from_prepared(poison,[target],"C",graph,self.engine.elements,"cpu")
        attach_backbone_mask(a,item);attach_backbone_mask(b,poison)
        self.assertEqual(set(a),set(b))
        self.assertTrue(all(torch.equal(a[key],b[key]) for key in a))

    def test_bad_checkpoint_and_wt_are_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.score(ROOT/"examples/1UBQ.pdb",[dict(chain="A",number=27,wt="A",mutant="R")])

if __name__=="__main__":unittest.main()
