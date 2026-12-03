"""One shared conditional Potts table per fixed context and target set.

The full table's interactions with fixed visible sequence are folded into
fields. Only target-target couplings remain variable. Thus canonical energy
differences and conditionals are preserved exactly when adapters are zero.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from proteinpotts.upstream import load_upstream
from proteinpotts.features import ContextFeatures, gather


class PreparedContextPotts(nn.Module):
    def __init__(self,config,mode="sidechain",atom_width=32,*,couplings_enabled=True,feature_factory=None):
        super().__init__()
        if mode not in {"backbone","sequence","sidechain"}: raise ValueError(mode)
        if config.augment_eps != 0:
            raise ValueError("Augment full input consistently outside model; set augment_eps=0")
        self.mode=mode
        self.base=load_upstream().PottsEnergy(config)
        self.context_features=ContextFeatures(config.hidden_dim,atom_width) if feature_factory is None else feature_factory(config.hidden_dim,atom_width)
        self.couplings_enabled=bool(couplings_enabled)

    def forward(self,context,*,return_full=False):
        from pottsenergy.graph import reciprocal_slot,edge_mask
        arch=load_upstream()
        base=self.base
        x,valid=context["backbone"],context["valid"].float()
        edges,neighbors=base.features(x,valid,context["residue_idx"],context["chain_idx"])
        added_node,added_edge=self.context_features(context,neighbors,self.mode)
        node=base.node_init.to(edges.dtype)[None,None].expand(*valid.shape,-1)*valid[...,None]+added_node.to(edges.dtype)
        edge=base.W_e(edges)+added_edge.to(edges.dtype)
        attend=valid[...,None]*gather(valid,neighbors)
        for layer in base.layers:
            if base.config.grad_checkpoint and self.training:
                node,edge=checkpoint(layer,node,edge,neighbors,valid,attend,use_reentrant=False)
            else: node,edge=layer(node,edge,neighbors,valid,attend)
        reciprocal=reciprocal_slot(neighbors)
        keep=edge_mask(neighbors,reciprocal,valid)
        keep=arch.coupling_support(x,neighbors,keep,base.config.coupling_cutoff)
        field=base.field_head(node,valid)
        if base.physics_field is not None:
            site=context.get("site")
            if site is None: site=arch.site_descriptors(x,valid)
            field=field+base.physics_field(site.to(field.dtype))*valid[...,None]
        full=dict(field=field,K=base.coupling_head.tables(edge,neighbors,reciprocal,keep),
                  E_idx=neighbors,slot=reciprocal,edge_keep=keep,mask=valid)
        # Gate full J before BOTH visible-environment folding and regularization.
        if not self.couplings_enabled: full["K"]=full["K"]*0.0
        fixed=base.pairwise_term(full,context["sequence"],context["visible"].float())
        targets=context["targets"]
        target_edges=keep & targets[...,None] & gather(targets,neighbors)
        result=dict(field=(field+fixed)*targets[...,None],
                    K=full["K"]*target_edges[...,None,None],E_idx=neighbors,slot=reciprocal,
                    edge_keep=target_edges,mask=targets.float(),targets=targets,
                    # Regularize all active generated couplings, including those
                    # folded into fields, identically in every context mode.
                    reg=base.reg_term(full))

        if return_full: result['full']=full
        return result

    def logits(self,output,sequence):
        return self.base.pl_logits(output,sequence)

    def energy(self,output,sequence):
        """Comparable only with other sequences using THIS same output table."""
        return self.base.energy(output,sequence)

