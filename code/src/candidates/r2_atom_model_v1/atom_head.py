"""Direct per-record atom energies. No pooled residue output or query-only head.

Engineering candidate, not a frozen scientific R2 architecture. Each observed
atom receives its own 20-state output before any scatter/sum and before loss.
The visible residue AA + RF atom14 slot identifies a learned chemical role;
this is a categorical representation, not measured atom-energy supervision.
"""
import math
import torch
from torch import nn


class DirectAtomHead(nn.Module):
    def __init__(self, hidden=320, width=128, *, seed=72001):
        super().__init__()
        self.hidden,self.width=hidden,width
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.element=nn.Embedding(5,8,padding_idx=0)
            self.role=nn.Embedding(20*10,16)
            self.mlp=nn.Sequential(nn.Linear(2*hidden+8+16+3+16,width),nn.SiLU(),
                nn.Linear(width,width),nn.SiLU(),nn.Linear(width,19,bias=False))
        # Explicit native20 Helmert basis; no inherited 21-state axis truncation.
        gauge=torch.zeros(20,19,dtype=torch.float32)
        for k in range(1,20):
            gauge[:k,k-1]=1/math.sqrt(k*(k+1));gauge[k,k-1]=-k/math.sqrt(k*(k+1))
        self.register_buffer('gauge',gauge)
        self.register_buffer('rbf_centers',torch.linspace(0,10,16))

    @staticmethod
    def support(distance):
        """Versioned engineering candidate: exact zero at/outside10 A, flat<=8."""
        return torch.where(distance<=8,torch.ones_like(distance),
            torch.where(distance<10,.5*(1+torch.cos(math.pi*(distance-8)/2)),torch.zeros_like(distance)))

    def forward(self, query_node,neighbor_node,element,visible_aa,sc_slot,local_displacement,distance):
        r=len(distance)
        if query_node.shape!=(r,self.hidden) or neighbor_node.shape!=(r,self.hidden):raise ValueError('Per-record nodes required')
        if local_displacement.shape!=(r,3):raise ValueError('Per-record target-frame coordinates required')
        if any(x.shape!=(r,) for x in (element,visible_aa,sc_slot)):raise ValueError('Per-record chemical categories required')
        if bool(((element<1)|(element>4)|(visible_aa<0)|(visible_aa>=20)|(sc_slot<0)|(sc_slot>=10)).any()):raise ValueError('Actual standard-AA observed sidechain atom required')
        if not bool(torch.isfinite(distance).all() and torch.isfinite(local_displacement).all()):raise ValueError('Finite atom geometry required')
        rbf=torch.exp(-((distance[:,None]-self.rbf_centers)/.75)**2)
        features=torch.cat((query_node.float(),neighbor_node.float(),self.element(element),
            self.role(visible_aa*10+sc_slot),local_displacement.float()/10,rbf.float()),-1)
        # Every output is computed for a specific atom record; no atom-count
        # division, attention/softmax over atoms, degree normalization or broadcast.
        energy=self.mlp(features)@self.gauge.T
        return energy*self.support(distance).to(energy.dtype)[:,None]


def scatter_atom_energy(atom_energy,batch,target,shape):
    if atom_energy.ndim!=2 or atom_energy.shape[1]!=20:raise ValueError('Direct atom20 records required')
    if batch.shape!=target.shape or batch.shape!=(len(atom_energy),):raise ValueError('Record index shapes differ')
    b,l=shape
    if bool(((batch<0)|(batch>=b)|(target<0)|(target>=l)).any()):raise ValueError('Record index outside batch')
    return atom_energy.new_zeros(b*l,20).index_add(0,batch*l+target,atom_energy).reshape(b,l,20)
