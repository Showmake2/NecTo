"""Point builder only changes; original v3 AABB/classification/fraction reused."""
import os
import torch
from models import geometry
from .proxy_aabb_v3 import (retained_atoms_aabb,squared_sum_in_slow_order,
    canonical_fraction_from_count,FRACTION_CONTRACT)

VERSION='NecTo_H30_bmm_T64_AABB_FP64_candidate_v1'
TARGET_CHUNK=64


def require_runtime(device):
    if torch.compiler.is_compiling():raise ValueError('Eager FP64 only; no compile/fusion')
    if device.type=='cuda':
        if not torch.are_deterministic_algorithms_enabled() or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
            raise ValueError('CUDA requires deterministic=True and launcher CUBLAS_WORKSPACE_CONFIG=:4096:8')
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:raise ValueError('TF32 must be disabled')


def bmm_points(centers,frames,directions):
    if centers.shape!=(len(centers),3) or frames.shape!=(len(centers),3,3) or directions.shape!=(960,3):
        raise ValueError('centers[T,3],frames[T,3,3],directions[960,3] required')
    if any(x.dtype!=torch.float64 or x.device!=centers.device for x in (centers,frames,directions)):raise ValueError('Same-device FP64 required')
    require_runtime(centers.device)
    chunks=[]
    for start in range(0,len(centers),TARGET_CHUNK):
        q=centers[start:start+TARGET_CHUNK];f=frames[start:start+TARGET_CHUNK]
        chunks.append(q[:,None,:]+(geometry.R_REF+geometry.SOLVENT_PROBE)*torch.bmm(directions[None].expand(len(q),-1,-1),f))
    return torch.cat(chunks) if chunks else centers.new_empty((0,960,3))


@torch.no_grad()
def accessibility_bmm(backbone,targets,environment_xyz,atom_radii,visible,*,frozen_directions,
    point_chunk=120,atom_chunk=256,prune=True,return_classifications=False,return_points=False):
    """Same v3 fractions/optional classes; extra raw points are diagnostic only.

    return_points=True requires classifications, returns (output,classes,audit,
    all_points). all_points[T,960,3] follows targets.nonzero() row-major order.
    Stores ~90.3 MB FP64 points for3921 targets; never silently crops targets.
    """
    if point_chunk<1 or atom_chunk<1:raise ValueError('Positive chunks required')
    if type(return_classifications) is not bool or type(return_points) is not bool:raise TypeError('Explicit bool flags required')
    if return_points and not return_classifications:raise ValueError('Diagnostic points require classifications')
    if frozen_directions.device.type!='cpu' or frozen_directions.dtype!=torch.float64 or frozen_directions.shape!=(960,3) or not bool(torch.isfinite(frozen_directions).all()):
        raise ValueError('Explicit finite frozen CPU FP64 960 directions required')
    geometry._validate_environment(environment_xyz,atom_radii,visible)
    q,frames=geometry.query_frames(backbone,targets);require_runtime(q.device)
    positions=targets.nonzero().tolist()
    points_all=bmm_points(q[targets],frames[targets],frozen_directions.to(q.device))
    output=torch.zeros(targets.shape,dtype=torch.float64,device=q.device);classifications={}
    audit=dict(version=VERSION,targets=len(positions),directions_per_target=960,target_chunk=TARGET_CHUNK,
        visible_atom_target_pairs=0,retained_atom_target_pairs=0,proved_AABB_targets=0,fallback_targets=0,
        approximate_geometry=False,pruning_slack=None,training_authorized=False,automatic_adoption=False,global_equivalence_proven=False,
        fraction_contract=FRACTION_CONTRACT,accessible_count_dtype='int64',
        fraction_arithmetic='Python int(accessible.item())/960 copied into FP64 output',
        classifications_returned=return_classifications,point_buffer_bytes=points_all.numel()*8)
    for ordinal,(b,i) in enumerate(positions):
        points=points_all[ordinal]
        environment=environment_xyz[b,visible[b]].double()
        radii2=(atom_radii[b,visible[b]].double()+geometry.SOLVENT_PROBE)**2
        audit['visible_atom_target_pairs']+=len(environment)
        if prune:keep,_,proved=retained_atoms_aabb(points,environment,radii2)
        else:keep=torch.ones(len(environment),dtype=torch.bool,device=q.device);proved=False
        audit['proved_AABB_targets']+=int(proved);audit['fallback_targets']+=int(not proved)
        audit['retained_atom_target_pairs']+=int(keep.sum())
        environment=environment[keep];radii2=radii2[keep]
        accessible=torch.zeros((),dtype=torch.int64,device=q.device)
        site_blocked=torch.empty(960,dtype=torch.bool,device=q.device) if return_classifications else None
        for p0 in range(0,960,point_chunk):
            subset=points[p0:p0+point_chunk];blocked=torch.zeros(len(subset),dtype=torch.bool,device=q.device)
            for a0 in range(0,len(environment),atom_chunk):
                delta=subset[:,None]-environment[None,a0:a0+atom_chunk]
                distance2=squared_sum_in_slow_order(delta)
                blocked|=(distance2<=radii2[None,a0:a0+atom_chunk]).any(-1)
            accessible+=(~blocked).sum()
            if return_classifications:site_blocked[p0:p0+len(subset)]=blocked
        output[b,i]=canonical_fraction_from_count(int(accessible.item()))
        if return_classifications:classifications[b,i]=site_blocked
    if return_points:return output,classifications,audit,points_all
    return (output,classifications,audit) if return_classifications else (output,audit)
