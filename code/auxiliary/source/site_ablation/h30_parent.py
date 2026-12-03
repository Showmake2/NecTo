"""H30 target-free accessibility in the A10 SelfNet branch."""

import hashlib
import math
from pathlib import Path
import struct

import torch
from torch.utils.checkpoint import checkpoint

from candidates.r2_atom_model_v1.atom_head import scatter_atom_energy
from candidates.r2_atom_model_v1.model import R2AtomModel
from models.common_graph import features_on_common_graph
from models.geometry import R_REF, SOLVENT_PROBE, query_frames
from models.r1_bridge import _environment_atoms, _gather

from .proxy_bmm import accessibility_bmm


DIRECTIONS_SHA256 = '1243626c33f3f95ee81c1518f15190a1140aa090acedcc6b89db27a92b39c0d1'


def load_frozen_directions(path):
    raw = Path(path).read_bytes()
    if len(raw) != 960 * 3 * 8 or hashlib.sha256(raw).hexdigest() != DIRECTIONS_SHA256:
        raise ValueError('Expected the original H30 CPU FP64 960-direction asset')
    return torch.tensor(struct.unpack('<2880d', raw), dtype=torch.float64, device='cpu').reshape(960, 3)


def h30_self_site(site, backbone, targets, context, frozen_directions):
    environment, radii, visible = _environment_atoms(context)
    fraction, _ = accessibility_bmm(
        backbone, targets, environment, radii, visible, frozen_directions=frozen_directions,
    )
    area = fraction.float() * (4.0 * math.pi * (R_REF + SOLVENT_PROBE) ** 2)
    self_site = site.clone()
    self_site[..., 3] = area / 60.0
    self_site[..., 4] = area / 30.0
    return self_site


class H30AtomModel(R2AtomModel):
    """A10 with H30 exposure channels for the independent SelfNet."""

    def __init__(self, r1_parent, expected_sc_elements, *, frozen_directions,
                 seed=42, head_width=128, record_chunk=4096):
        if r1_parent.variant != 'H20':
            raise ValueError('Use the same fresh H20 parent as the A10 control')
        if (frozen_directions.device.type != 'cpu' or frozen_directions.dtype != torch.float64
                or frozen_directions.shape != (960, 3) or not bool(torch.isfinite(frozen_directions).all())):
            raise ValueError('H30 requires finite CPU FP64 directions[960,3]')
        super().__init__(r1_parent, expected_sc_elements, seed=seed, head_width=head_width,
                         record_chunk=record_chunk)
        self._frozen_directions = frozen_directions.detach().clone()
        self.architecture_contract['self_site'] = 'H30 bmm/AABB replaces SelfNet channels 3 and 4'

    # The frozen A10 forward body is reproduced to route the proxy only to SelfNet.
    # The inherited forward wrapper, initialization, logits and energy keep the A10 API.
    def _forward(self,ctx,export_membership):
        from proteinpotts.upstream import load_upstream
        from pottsenergy.graph import reciprocal_slot,edge_mask
        arch=load_upstream();base=self.base
        valid=ctx['valid'].bool();targets=ctx['targets'].bool();sequence=ctx['sequence']
        if ctx['sidechain_coordinates'].shape[2]!=10:raise ValueError('Owning RF atom14 SC slots expected')
        if bool((targets&~valid).any()) or bool((ctx['visible']&targets).any()):raise ValueError('Illegal target/visible mask')
        if bool((sequence[targets]!=20).any() or ctx['atom_visible'][targets].any()
                or (ctx['elements'][targets]!=0).any() or (ctx['sidechain_coordinates'][targets]!=0).any()):raise ValueError('Target native identity/sidechain leaked before encoder')
        known=(sequence>=0)&(sequence<20);chemical_visible=valid&~targets&known;unknown=valid&~targets&~known
        if bool(ctx['atom_visible'][unknown].any() or (ctx['elements'][unknown]!=0).any()
                or (ctx['sidechain_coordinates'][unknown]!=0).any()):raise ValueError('Unknown residue sidechain not cleared')
        if not torch.equal(ctx['visible'].bool()&known,chemical_visible):raise ValueError('Visible chemistry mask differs')
        observed=ctx['atom_visible'].bool()
        expected_all=self.expected_sc_elements[sequence.clamp(0,20)]
        if bool((observed&~chemical_visible[...,None]).any()):raise ValueError('Observed atom belongs to a hidden/invalid/unknown residue')
        if bool((observed&((expected_all<=0)|(ctx['elements']!=expected_all))).any()):raise ValueError('Observed atom/element mapping differs before encoder')
        if not bool(torch.isfinite(ctx['sidechain_coordinates'][observed]).all()):raise ValueError('Nonfinite observed sidechain geometry before encoder')
        if bool((ctx['elements'][~observed]!=0).any() or (ctx['sidechain_coordinates'][~observed]!=0).any()):raise ValueError('Unobserved atom derived inputs not cleared before encoder')
        context=dict(ctx);context['visible']=chemical_visible
        x=ctx['backbone'].float();site=arch.site_descriptors(x,valid.float()).float();context['site']=site
        if 'common_E_idx' in ctx:
            if 'common_geometry_mask' not in ctx:raise ValueError('Frozen common graph geometry mask required')
            raw_edge,neighbors=features_on_common_graph(base.features,x,valid,ctx['residue_idx'],ctx['chain_idx'],ctx['common_E_idx'],ctx['common_geometry_mask'])
            if not torch.equal(neighbors,ctx['common_E_idx']):raise ValueError('Common graph changed')
        else:raw_edge,neighbors=base.features(x,valid.float(),ctx['residue_idx'],ctx['chain_idx'])
        # Padding/removed nodes may repeat; actual valid non-self neighbors may not.
        position=torch.arange(valid.shape[1],device=x.device)[None,:,None]
        active_neighbor=valid[...,None]&_gather(valid,neighbors)&(neighbors!=position)
        ordered=torch.where(active_neighbor,neighbors,-torch.ones_like(neighbors)).sort(-1).values
        if bool(((ordered[...,1:]==ordered[...,:-1])&(ordered[...,1:]>=0)).any()):raise ValueError('Duplicate valid neighbor would duplicate atom/HH terms')
        add_node,add_edge=self.context_features(context,neighbors,self.mode)
        node=base.node_init[None,None].expand(*valid.shape,-1)*valid[...,None]+add_node.float()
        edge=base.W_e(raw_edge.float())+add_edge.float()
        attend=valid[...,None].float()*_gather(valid.float(),neighbors)
        for layer in base.layers:
            if base.config.grad_checkpoint and self.training:node,edge=checkpoint(layer,node,edge,neighbors,valid.float(),attend,use_reentrant=False)
            else:node,edge=layer(node,edge,neighbors,valid.float(),attend)
        reciprocal=reciprocal_slot(neighbors)
        keep=arch.coupling_support(x,neighbors,edge_mask(neighbors,reciprocal,valid.float()),base.config.coupling_cutoff)
        reduced=base.coupling_head.tables(edge,neighbors,reciprocal,keep)
        HH=keep&targets[...,None]&_gather(targets,neighbors)
        # No native visible label folding or old visible-residue J contribution.
        self_site = h30_self_site(site, x, targets, context, self._frozen_directions)
        h=-self.self_net(self_site)*targets[...,None]
        q,frames=query_frames(x,targets)
        residue_positions=torch.arange(valid.shape[1],device=x.device)[None,:,None]
        candidates=targets[...,None]&_gather(chemical_visible,neighbors)&(neighbors!=residue_positions)
        candidate_expected=self.expected_sc_elements[_gather(sequence,neighbors).clamp(0,20)]>0
        full=candidates[...,None]&candidate_expected
        fb,fi,fk,fs=full.nonzero(as_tuple=True);fj=neighbors[fb,fi,fk]
        present=ctx['atom_visible'][fb,fj,fs]
        # Missing coordinates are never interpreted as zero-distance measurements.
        displacement=ctx['sidechain_coordinates'][fb,fj,fs].double()-q[fb,fi]
        distance=displacement.square().sum(-1).sqrt()
        support=present&torch.isfinite(distance)&(distance<10)
        b,i,j,s=fb[support],fi[support],fj[support],fs[support]
        delta=displacement[support];d=distance[support]
        if len(b):
            role_elements=ctx['elements'][b,j,s]
            expected=self.expected_sc_elements[sequence[b,j],s]
            if not torch.equal(role_elements,expected):raise ValueError('Visible atom mapping differs from owning element table')
        chunks=[]
        for start in range(0,len(b),self.record_chunk):
            sl=slice(start,start+self.record_chunk);cb,ci,cj,cs=b[sl],i[sl],j[sl],s[sl]
            local=torch.einsum('ri,rji->rj',delta[sl],frames[cb,ci]).float()
            args=(node[cb,ci],node[cb,cj],ctx['elements'][cb,cj,cs],sequence[cb,cj],cs,local,d[sl].float())
            if base.config.grad_checkpoint and self.training:values=checkpoint(self.atom_head,*args,use_reentrant=False)
            else:values=self.atom_head(*args)
            chunks.append(values)
        c=torch.cat(chunks) if chunks else node.new_empty(0,20)
        atom_sum=scatter_atom_energy(c,b,i,valid.shape)
        numerator=(reduced.square()*HH[...,None,None]).sum();denominator=HH.sum()*19**2
        out=dict(self_energy=h,atom_energy=c,atom_batch=b,atom_target=i,atom_residue=j,atom_slot=s,
            atom_distance=d,atom_sum=atom_sum,field_energy=h+atom_sum,K_energy=-reduced*HH[...,None,None],
            targets=targets,E_idx=neighbors,slot=reciprocal,edge_keep=HH,
            reg_numerator=numerator,reg_denominator=denominator,reg=numerator/denominator.clamp_min(1),
            site_descriptors=site,self_site_descriptors=self_site,atom_membership_scope='common48_neighbor_expected_RF14_sidechain_slots',
            old_visible_residue_J_in_energy=False)
        if export_membership:
            out['membership']=dict(batch=fb,target=fi,residue=fj,slot=fs,present=present,missing=~present,
                out_of_support=present&~support,in_support=support,
                distance=torch.where(present,distance,torch.full_like(distance,float('nan'))))
        return out
