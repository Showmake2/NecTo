"""Exact atom-branch factorisation used by the original trajectory calculation.

The checked-in BB model is the only source of the compiled functions. Geometry is
invariant to a single target's identity mask. Self/hidden-pair readouts are unused
by this native atom-contribution experiment. A full-forward check is mandatory
before the first batch of each structure/checkpoint.
"""
import inspect
import textwrap


def atom_branch(model):
    original=model._forward
    source=textwrap.dedent(inspect.getsource(original))
    start=source.index('    x=ctx[')
    end=source.index('    add_node,add_edge=')
    block=source[start:end]
    geometry=('def geometry(self,ctx):\n    from proteinpotts.upstream import load_upstream\n'
              '    arch=load_upstream();base=self.base;valid=ctx["valid"].bool();context=dict(ctx)\n'
              +block+'    return site,raw_edge,neighbors\n')
    source=source[:start]+'''    x=ctx["backbone"].float()
    B=x.shape[0]
    site,raw_edge,neighbors=(t.expand(B,*t.shape[1:]) for t in cached)
    context["site"]=site
'''+source[end:]
    start,end=source.index('    reciprocal=reciprocal_slot('),source.index('    q,frames=query_frames')
    source=source[:start]+source[end:]
    source=source[:source.index('    atom_sum=scatter_atom_energy')]+'    return b,i,j,s,c\n'
    source=source.replace('def _forward(self,ctx,export_membership):','def head(self,ctx,cached,export_membership=False):')
    scope=dict(original.__globals__)
    exec(compile(geometry+'\n'+source,'<NecTo frozen atom branch>','exec'),scope)
    return scope['geometry'],scope['head']
