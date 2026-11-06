"""Local atom messages into existing residue node and directed-edge features."""
import torch
from torch import nn
from .upstream import load_upstream


def gather(value, neighbors):
    b,n,k=neighbors.shape
    return value[torch.arange(b,device=neighbors.device)[:,None,None],neighbors]


class ContextFeatures(nn.Module):
    def __init__(self,width,atom_width=32,cutoff=12.):
        super().__init__()
        self.cutoff=cutoff
        self.sequence_embedding=nn.Embedding(21,atom_width,padding_idx=20)
        self.sequence_node_output=nn.Linear(atom_width,width,bias=False)
        self.sequence_edge_output=nn.Linear(2*atom_width,width,bias=False)
        self.register_buffer("centers",torch.linspace(0,cutoff,16))
        self.atom_mlp=nn.Sequential(nn.Linear(23,atom_width),nn.SiLU(),nn.Linear(atom_width,atom_width),nn.SiLU())
        self.atom_node_output=nn.Linear(atom_width,width,bias=False)
        self.atom_edge_output=nn.Linear(atom_width,width,bias=False)
        for name,module in self.named_modules():
            if "output" in name and isinstance(module,nn.Linear): nn.init.zeros_(module.weight)

    def forward(self,context,neighbors,mode):
        b,n,k=neighbors.shape
        width=self.sequence_node_output.out_features
        node=context["backbone"].new_zeros(b,n,width)
        edge=node.new_zeros(b,n,k,width)
        if mode=="backbone": return node,edge
        visible=context["visible"]
        seq=self.sequence_embedding(context["sequence"]) * visible[...,None]
        other=gather(seq,neighbors)
        source=seq[:,:,None].expand(-1,-1,k,-1)
        node=node+self.sequence_node_output(seq)
        edge=edge+self.sequence_edge_output(torch.cat([source,other],-1))
        valid=context["valid"][:,:,None] & gather(context["valid"],neighbors)
        if mode=="sidechain":
            frames=load_upstream().residue_frames(context["backbone"])
            xyz=gather(context["sidechain_coordinates"],neighbors)
            delta=xyz-context["backbone"][:,:,None,1,None,:]
            local=torch.einsum("blkac,blcd->blkad",delta,frames)
            distance=delta.square().sum(-1).clamp_min(1e-8).sqrt()
            present=gather(context["atom_visible"],neighbors) & valid[...,None] & (distance<self.cutoff)
            types=gather(context["elements"],neighbors)
            chemical=torch.nn.functional.one_hot(types,5)[...,1:].to(local.dtype)
            radial=torch.exp(-((distance[...,None]-self.centers)/(self.cutoff/16))**2)
            atom_input=torch.cat([local/self.cutoff,radial,chemical],-1)
            atom_input=torch.where(present[...,None],atom_input,torch.zeros_like(atom_input))
            messages=self.atom_mlp(atom_input)*present[...,None]
            count=present.sum(-1).clamp_min(1).sqrt()[...,None]
            pair=messages.sum(-2)/count
            edge=edge+self.atom_edge_output(pair)
            pooled=messages.sum((2,3))/present.sum((2,3)).clamp_min(1).sqrt()[...,None]
            node=node+self.atom_node_output(pooled)
        return node*context["valid"][...,None],edge*valid[...,None]
