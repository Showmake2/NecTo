"""Unadopted H30 v3: unchanged v2 AABB geometry; canonical integer fraction.

Canonical fraction is Python binary64 int(accessible.item()) / 960, then copied
exactly into the same-device FP64 output. CUDA tensor division is not the oracle.
Optional classifications expose the actual ordered960 blocked booleans/site.
No training integration; v2, owning geometry and frozen directions are unchanged.
"""
import torch
from models import geometry

VERSION='NecTo_H30_canonical_point_AABB_FP64_monotone_v3'
FRACTION_CONTRACT='NecTo_Python_binary64_correctly_rounded_integer_division_by960_v1'


def canonical_fraction_from_count(count):
    """Python correctly-rounded binary64 fraction for exact integer0..960.

    Under the ordinary Python/IEEE round-to-nearest environment, small integers
    and960 are exactly representable. Do not substitute a CUDA division/reciprocal
    or a count rounded back from a floating fraction.
    """
    if type(count) is not int or not 0<=count<=960:
        raise ValueError('Exact Python integer accessible count0..960 required')
    return count/960


def squared_sum_in_slow_order(delta):
    x2=delta[...,0]**2
    y2=delta[...,1]**2
    z2=delta[...,2]**2
    xy=x2+y2
    return xy+z2


def aabb_lower_bound(points,environment):
    """Same v2 monotone FP64 bound; actual stored points and slow axis order."""
    if torch.compiler.is_compiling():raise RuntimeError('AABB proof contract requires eager FP64, no compilation/fusion')
    if points.ndim!=2 or points.shape[-1]!=3 or len(points)<1 or environment.ndim!=2 or environment.shape[-1]!=3:
        raise ValueError('Nonempty points[P,3] and environment[A,3] required')
    if points.dtype!=torch.float64 or environment.dtype!=torch.float64 or points.device!=environment.device:
        raise ValueError('Same-device FP64 points/environment required')
    if not bool(torch.isfinite(environment).all()):raise ValueError('Visible environment must be finite')
    if not bool(torch.isfinite(points).all()):
        return torch.zeros(len(environment),dtype=torch.float64,device=environment.device),False
    lo=points.min(dim=0).values
    hi=points.max(dim=0).values
    nearest=torch.where(environment<lo,lo,torch.where(environment>hi,hi,environment))
    difference=nearest-environment
    return squared_sum_in_slow_order(difference),True


def retained_atoms_aabb(points,environment,radii2):
    if radii2.dtype!=torch.float64 or radii2.shape!=(len(environment),) or radii2.device!=environment.device:
        raise ValueError('Same-device FP64 actual squared radii[A] required')
    if bool(torch.isnan(radii2).any() or (radii2<0).any()):raise ValueError('Squared radius must be nonnegative/non-NaN; +inf permitted')
    lower,proved=aabb_lower_bound(points,environment)
    if not proved:return torch.ones_like(radii2,dtype=torch.bool),lower,False
    return ~(lower>radii2),lower,True


@torch.no_grad()
def accessibility_aabb(backbone,targets,environment_xyz,atom_radii,visible,*,frozen_directions,
                       point_chunk=120,atom_chunk=256,prune=True,return_classifications=False):
    """Canonical960 operator; default(output,audit), optional(output,classes,audit).

    classes[(batch,site)] is same-device bool[960], true means blocked, in the
    exact frozen direction order. It is never reconstructed from a summed count.
    """
    if torch.compiler.is_compiling():raise RuntimeError('AABB proof contract requires eager FP64, no compilation/fusion')
    if point_chunk<1 or atom_chunk<1:raise ValueError('Positive chunks required')
    if type(return_classifications) is not bool:raise TypeError('return_classifications must be bool')
    if frozen_directions.device.type!='cpu' or frozen_directions.dtype!=torch.float64 or frozen_directions.shape!=(960,3):
        raise ValueError('Explicit frozen CPU FP64 960 directions required')
    if not bool(torch.isfinite(frozen_directions).all()):raise ValueError('Frozen directions must be finite')
    geometry._validate_environment(environment_xyz,atom_radii,visible)
    q,frame=geometry.query_frames(backbone,targets)
    directions=frozen_directions.to(q.device)
    output=torch.zeros(targets.shape,dtype=torch.float64,device=q.device)
    classifications={}
    audit=dict(version=VERSION,targets=int(targets.sum()),directions_per_target=960,
        visible_atom_target_pairs=0,retained_atom_target_pairs=0,proved_AABB_targets=0,
        fallback_targets=0,pruning_slack=None,approximate_geometry=False,
        operation_contract='FP64 eager; no compile/fusion/reassociation/fast-math',training_authorized=False,
        fraction_contract=FRACTION_CONTRACT,accessible_count_dtype='int64',
        fraction_arithmetic='Python int(accessible.item())/960, exact scalar copy into FP64 device output',
        classifications_returned=return_classifications)
    for b,i in targets.nonzero().tolist():
        points=torch.stack([q[b,i]+(geometry.R_REF+geometry.SOLVENT_PROBE)*
            torch.einsum('i,ij->j',direction,frame[b,i]) for direction in directions])
        environment=environment_xyz[b,visible[b]].double()
        radii2=(atom_radii[b,visible[b]].double()+geometry.SOLVENT_PROBE)**2
        audit['visible_atom_target_pairs']+=len(environment)
        if prune:
            keep,_,proved=retained_atoms_aabb(points,environment,radii2)
        else:
            keep=torch.ones(len(environment),dtype=torch.bool,device=q.device);proved=False
        audit['proved_AABB_targets']+=int(proved);audit['fallback_targets']+=int(not proved)
        audit['retained_atom_target_pairs']+=int(keep.sum())
        environment=environment[keep];radii2=radii2[keep]
        accessible=torch.zeros((),dtype=torch.int64,device=q.device)
        site_blocked=torch.empty(960,dtype=torch.bool,device=q.device) if return_classifications else None
        for p0 in range(0,960,point_chunk):
            subset=points[p0:p0+point_chunk]
            blocked=torch.zeros(len(subset),dtype=torch.bool,device=q.device)
            for a0 in range(0,len(environment),atom_chunk):
                delta=subset[:,None]-environment[None,a0:a0+atom_chunk]
                distance2=squared_sum_in_slow_order(delta)
                blocked|=(distance2<=radii2[None,a0:a0+atom_chunk]).any(-1)
            accessible+=(~blocked).sum()
            if return_classifications:site_blocked[p0:p0+len(subset)]=blocked
        output[b,i]=canonical_fraction_from_count(int(accessible.item()))
        if return_classifications:classifications[b,i]=site_blocked
    return (output,classifications,audit) if return_classifications else (output,audit)
