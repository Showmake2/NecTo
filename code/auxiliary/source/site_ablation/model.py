"""Direct N/CA/C/O couplings in the original H30 atom model."""

import torch
from torch.utils.checkpoint import checkpoint

from candidates.r2_atom_model_v1.atom_head import scatter_atom_energy
from models.common_graph import features_on_common_graph
from models.geometry import query_frames
from models.r1_bridge import _gather

from .atom_head import BACKBONE_NAMES, FIRST_BACKBONE_SLOT, BackboneAtomHead
from .h30_parent import H30AtomModel, h30_self_site, load_frozen_directions


ATOM_MEMBERSHIP_SCOPE = 'common48_neighbor_expected_RF14_sidechain_and_backbone_slots'


class H30AtomBBModel(H30AtomModel):
    def __init__(self, r1_parent, expected_sc_elements, *, frozen_directions,
                 seed=42, head_width=128, record_chunk=4096):
        super().__init__(r1_parent, expected_sc_elements, frozen_directions=frozen_directions,
                         seed=seed, head_width=head_width, record_chunk=record_chunk)
        self.atom_head = BackboneAtomHead(hidden=320, width=head_width, seed=seed + 72001).to(self.base.node_init)
        self.architecture_contract['backbone_records'] = 'Observed visible N/CA/C/O, slots 10–13, shared atom MLP'

    def _backbone_terms(self, backbone, observed, candidates, neighbors, query, frames, nodes, export_membership):
        expected = candidates[..., None].expand(*candidates.shape, len(BACKBONE_NAMES))
        batch, target, neighbor_slot, backbone_slot = expected.nonzero(as_tuple=True)
        residue = neighbors[batch, target, neighbor_slot]
        present = observed[batch, residue, backbone_slot]
        displacement = backbone[batch, residue, backbone_slot].double() - query[batch, target]
        distance = displacement.square().sum(-1).sqrt()
        finite = torch.isfinite(distance)
        if bool((present & ~finite).any()):
            raise ValueError('Observed visible backbone atom has nonfinite geometry')
        support = present & finite & (distance < 10)
        slot = backbone_slot + FIRST_BACKBONE_SLOT
        b, i, j, s = (index[support] for index in (batch, target, residue, slot))
        delta, supported_distance = displacement[support], distance[support]

        chunks = []
        for start in range(0, len(b), self.record_chunk):
            section = slice(start, start + self.record_chunk)
            cb, ci, cj, cs = b[section], i[section], j[section], s[section]
            local = torch.einsum('ri,rji->rj', delta[section], frames[cb, ci]).float()
            args = (nodes[cb, ci], nodes[cb, cj], cs, local, supported_distance[section].float())
            if self.base.config.grad_checkpoint and self.training:
                values = checkpoint(self.atom_head.forward_backbone, *args, use_reentrant=False)
            else:
                values = self.atom_head.forward_backbone(*args)
            chunks.append(values)
        energies = torch.cat(chunks) if chunks else nodes.new_empty(0, 20)
        membership = None
        if export_membership:
            membership = dict(batch=batch, target=target, residue=residue, slot=slot, present=present,
                              missing=~present, out_of_support=present & ~support, in_support=support,
                              distance=torch.where(present, distance, torch.full_like(distance, float('nan'))))
        return (b, i, j, s), energies, supported_distance, membership

    # Preserve the original SC record ordering and score backbone records separately.
    # Both paths call the same element embedding, MLP, gauge and distance envelope.
    def _forward(self,ctx,export_membership):
        from proteinpotts.upstream import load_upstream
        from pottsenergy.graph import reciprocal_slot,edge_mask
        arch=load_upstream();base=self.base
        valid=ctx['valid'].bool();targets=ctx['targets'].bool();sequence=ctx['sequence']
        backbone_mask = ctx['backbone_mask']
        if backbone_mask.shape != (*valid.shape, 4) or backbone_mask.dtype != torch.bool:
            raise ValueError('backbone_mask must be the observed N/CA/C/O boolean tensor [B,L,4]')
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
        site_energy_kind = getattr(self, 'necto_site_energy_kind', 'original')
        if site_energy_kind == 'node':
            self_site = site
            h = self.node_site_energy_head(node) * targets[..., None]
        elif site_energy_kind == 'none':
            self_site = site
            h = node.new_zeros((*targets.shape, 20))
        else:
            self_site = h30_self_site(site, x, targets, context, self._frozen_directions)
            h = -self.self_net(self_site) * targets[..., None]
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
        bb_indices, bb_c, bb_distance, bb_membership = self._backbone_terms(
            x, backbone_mask, candidates, neighbors, q, frames, node, export_membership,
        )
        if len(bb_c):
            b, i, j, s = tuple(torch.cat((sc, bb)) for sc, bb in zip((b, i, j, s), bb_indices))
            c = torch.cat((c, bb_c))
            d = torch.cat((d, bb_distance))
        atom_sum=scatter_atom_energy(c,b,i,valid.shape)
        numerator=(reduced.square()*HH[...,None,None]).sum();denominator=HH.sum()*19**2
        out=dict(self_energy=h,atom_energy=c,atom_batch=b,atom_target=i,atom_residue=j,atom_slot=s,
            atom_distance=d,atom_sum=atom_sum,field_energy=h+atom_sum,K_energy=-reduced*HH[...,None,None],
            targets=targets,E_idx=neighbors,slot=reciprocal,edge_keep=HH,
            reg_numerator=numerator,reg_denominator=denominator,reg=numerator/denominator.clamp_min(1),
            site_descriptors=site,self_site_descriptors=self_site,atom_membership_scope=ATOM_MEMBERSHIP_SCOPE,
            old_visible_residue_J_in_energy=False)
        if export_membership:
            out['membership']=dict(batch=fb,target=fi,residue=fj,slot=fs,present=present,missing=~present,
                out_of_support=present&~support,in_support=support,
                distance=torch.where(present,distance,torch.full_like(distance,float('nan'))))
            out['membership'] = {
                key: torch.cat((value, bb_membership[key])) for key, value in out['membership'].items()
            }
        return out
