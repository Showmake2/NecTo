"""Unadopted direct-atom MPNN candidate, isolated from frozen R1 code.

This is an engineering implementation, not permission to start R2 training.
An R2 contract must first pin parameter counts/support/initialization and the
regularizer comparison. Actual model/data/evaluation gates remain required.
"""
import copy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from models.r1_bridge import _gather
from models.geometry import query_frames
from models.common_graph import features_on_common_graph
from candidates.r2_atom_model_v1.atom_head import DirectAtomHead,scatter_atom_energy


class R2AtomModel(nn.Module):
    def __init__(self,r1_parent,expected_sc_elements,*,seed=42,head_width=128,record_chunk=4096):
        super().__init__()
        if r1_parent.variant not in ('H10','H20'):raise ValueError('Audited independent-self R1 parent H10/H20 required')
        if r1_parent.base.field_head is not None or r1_parent.base.physics_field is not None:raise ValueError('No free MPNN h permitted')
        if expected_sc_elements.shape!=(21,10):raise ValueError('Owning RF atom14 sidechain element table required')
        if record_chunk<1:raise ValueError('Positive direct-head record chunk required')
        self.base=copy.deepcopy(r1_parent.base)
        self.context_features=copy.deepcopy(r1_parent.context_features)
        self.self_net=copy.deepcopy(r1_parent.self_net)
        self.mode=r1_parent.mode;self.parent_variant=r1_parent.variant;self.record_chunk=record_chunk
        self.atom_head=DirectAtomHead(hidden=320,width=head_width,seed=seed+72001).to(self.base.node_init)
        self.register_buffer('expected_sc_elements',expected_sc_elements.clone().long())
        self.architecture_contract=dict(state='engineering_candidate_not_training_ready',parent=self.parent_variant,
            new_head='per-atom [query320,neighbor320,element8,visibleAA_RFSCslot16,local_xyz3,RBF16]->128->128->19->Q20',
            direct_energy_sign='atom head directly outputs E; inherited self/HH E=-compatibility',
            atom_support='common48 outbound neighbors; full observed sidechain atoms; cosine8_to10_A; exact zero>=10_A',
            HH='inherited rank12 native20 reduced19 reciprocal coupling, only target-target used',
            self='exact deep copy of one selected parent; no MPNN hidden input',
            candidate_regularizer='HH-only directed reduced19 squares / actual HH_directed*19^2; batch zero-HH=>zero',
            old_target_visible_J_added=False,query_only_20_head=False,training_started=False)

    def forward(self,context,*,export_membership=False):
        with torch.autocast(device_type=context['backbone'].device.type,enabled=False):
            return self._forward(context,export_membership)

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
        h=-self.self_net(site)*targets[...,None]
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
            site_descriptors=site,atom_membership_scope='common48_neighbor_expected_RF14_sidechain_slots',
            old_visible_residue_J_in_energy=False)
        if export_membership:
            out['membership']=dict(batch=fb,target=fi,residue=fj,slot=fs,present=present,missing=~present,
                out_of_support=present&~support,in_support=support,
                distance=torch.where(present,distance,torch.full_like(distance,float('nan'))))
        return out

    def logits(self,out,native):
        if bool(((native[out['targets']]<0)|(native[out['targets']]>=20)).any()):raise ValueError('Native20 labels outside encoder required')
        neighboring=_gather(native,out['E_idx']).clamp(0,19)
        hidden=self.base.gauge.couple_at(out['K_energy'],neighboring)
        return -(out['field_energy']+(hidden*out['edge_keep'][...,None]).sum(2))

    def energy(self,out,endpoint):
        if bool(((endpoint[out['targets']]<0)|(endpoint[out['targets']]>=20)).any()):raise ValueError('Native20 endpoint required')
        labels=endpoint.clamp(0,19)
        self_part=(out['self_energy'].double().gather(-1,labels[...,None]).squeeze(-1)*out['targets']).sum(-1)
        c=out['atom_energy'].double().gather(-1,labels[out['atom_batch'],out['atom_target'],None]).squeeze(-1)
        atom_part=self_part.new_zeros(len(labels)).index_add(0,out['atom_batch'],c)
        # Explicit i<j selection: each reciprocal HH pair is counted once.
        b,i,k=out['edge_keep'].nonzero(as_tuple=True);j=out['E_idx'][b,i,k];unique=i<j
        b,i,k,j=b[unique],i[unique],k[unique],j[unique]
        q=self.base.gauge.Q.double()
        value=torch.einsum('ra,rac,rc->r',q[labels[b,i]],out['K_energy'][b,i,k].double(),q[labels[b,j]])
        HH_part=self_part.new_zeros(len(labels)).index_add(0,b,value)
        return dict(total=self_part+atom_part+HH_part,self=self_part,atom=atom_part,HH=HH_part)
