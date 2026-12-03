"""NecTo D0 adapter: frozen RF atom14, exact blob/content verification, no split edits."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import io
import sys
from pathlib import Path
import sqlite3
import torch

AA = 'ACDEFGHIKLMNPQRSTVWY'
LEGACY_SHA = 'cb0cc1676db2e5369aab016cf760ba53dac98642e65ba14c0330f7217cb32b34'
ATOMS_SHA = '39ff09f59a98a31a4541729a4aedd3b2d42e9779683bf3943d37b2e5b59429b1'
SCHEMA = 'NecTo_D0_backbone_preserved_adapter_v1'


class D0Error(ValueError):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def immutable_uri(path):
    return Path(path).resolve().as_uri() + '?mode=ro&immutable=1'


def open_readonly(path):
    db = sqlite3.connect(immutable_uri(path), uri=True)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('PRAGMA query_only=ON')
    return db


def source_module(path, expected, name):
    if sha(path) != expected:
        raise D0Error('Owning source SHA mismatch: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        # Local .source.txt copies can be inspected/tested without renaming them.
        from importlib.machinery import SourceFileLoader
        spec = importlib.util.spec_from_loader(name, SourceFileLoader(name, str(path)))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dependencies(legacy_path, atoms_path):
    legacy = source_module(legacy_path, LEGACY_SHA, 'NecTo_D0_legacy_pack')
    atoms = source_module(atoms_path, ATOMS_SHA, 'NecTo_D0_atoms')
    if legacy.ALPHABET != AA+'X' or atoms.ALPHABET != AA+'X':
        raise D0Error('Legacy alphabet differs')
    if atoms.ATOM_NAMES['W'].split()[10] != 'NE1':
        raise D0Error('Expected RoseTTAFold TRP order with NE1 slot10')
    return legacy, atoms


def eligible_mask(payload):
    x = payload['xyz'][:, :4].to(dtype=torch.float64)
    observed = payload['mask'][:, :4].bool()
    a, b = x[:,0]-x[:,1], x[:,2]-x[:,1]
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    sine = torch.linalg.cross(a,b).norm(dim=-1)/(na*nb).clamp_min(1e-30)
    valid = observed.all(-1) & x.isfinite().all(-1).all(-1) & (na>1e-6) & (nb>1e-6) & (sine>1e-6)
    known = torch.tensor([a in AA for a in payload['seq']], dtype=torch.bool)
    return valid & known, valid


def adapt(payload, targets, atoms):
    """Payload is normalized raw data; target indices are original residue indices.

    Returns a singleton-batched upstream-compatible context, labels separately.
    Context sequence uses upstream unknown/mask code20 only as INPUT; output/loss
    remains20 classes. Native atoms/counts, metadata, labels and cached site are absent.
    """
    eligible, valid = eligible_mask(payload)
    n = len(payload['seq'])
    indices = torch.as_tensor(targets)
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise D0Error('targets must be integer residue indices')
    if len(indices) and ((indices<0).any() or (indices>=n).any()):
        raise D0Error('Target index outside payload')
    if len(indices.unique()) != len(indices):
        raise D0Error('Duplicate target')
    target = torch.zeros(n,dtype=torch.bool)
    target[indices] = True
    if (target & ~eligible).any():
        raise D0Error('Unknown AA or invalid N/CA/C/O/frame cannot be target')
    labels = torch.tensor([AA.index(a) if a in AA else -1 for a in payload['seq']], dtype=torch.long)
    sequence = torch.where(valid & ~target & (labels>=0), labels, torch.full_like(labels,20))
    element = atoms.element_table()[sequence][:,4:].clone()
    visible = valid & ~target
    observed = payload['mask'][:,4:].bool() & visible[:,None] & (element>0)
    raw_xyz = payload['xyz'][:,4:]
    observed &= raw_xyz.isfinite().all(-1)
    coordinates = torch.where(observed[...,None],raw_xyz,torch.zeros_like(raw_xyz))
    element = torch.where(observed,element,torch.zeros_like(element))
    backbone = payload['xyz'][:,:4].clone()
    backbone = torch.where(payload['mask'][:,:4,None],backbone,torch.zeros_like(backbone))
    context = dict(backbone=backbone[None], valid=valid[None], targets=target[None],
        visible=visible[None], sequence=sequence[None], sidechain_coordinates=coordinates[None],
        atom_visible=observed[None], elements=element[None],
        residue_idx=payload['residue_idx'].clone()[None], chain_idx=payload['chain_idx'].clone()[None],
        chain_breaks=payload['chain_breaks'].clone()[None],
        backbone_mask=payload['mask'][:,:4].clone()[None])
    supervision=torch.where(target,labels,torch.full_like(labels,-1))[None]
    return dict(schema=SCHEMA, context=context, targets=supervision,
        eligible_target_mask=eligible[None], labels=labels[None],
        provenance=dict(insertion_code=copy.deepcopy(payload['insertion_code']),
            chain_id_map=copy.deepcopy(payload['chain_id_map'])),
        audit=dict(length=n, standard_AA_targets=int(eligible.sum()),
            unknown_AA=int((labels<0).sum()), invalid_backbone=int((~valid).sum()),
            legacy_full_backbone_valid=int(payload['mask'][:,:4].all(-1).sum())))


def collate_contexts(items):
    """Pad adapter outputs, preserving chain topology and separate supervision."""
    if not items:
        raise D0Error('Empty batch')
    b=len(items);n=max(x['context']['sequence'].shape[1] for x in items)
    contexts={}
    for key,value in items[0]['context'].items():
        shape=(b,n,*value.shape[2:])
        contexts[key]=torch.full(shape,20 if key=='sequence' else 0,dtype=value.dtype,device=value.device)
    targets=torch.full((b,n),-1,dtype=torch.long)
    labels=torch.full((b,n),-1,dtype=torch.long)
    eligible=torch.zeros((b,n),dtype=torch.bool)
    for row,item in enumerate(items):
        size=item['context']['sequence'].shape[1]
        for key in contexts:
            contexts[key][row,:size]=item['context'][key][0]
        targets[row,:size]=item['targets'][0]
        labels[row,:size]=item['labels'][0]
        eligible[row,:size]=item['eligible_target_mask'][0]
    return dict(context=contexts,targets=targets,labels=labels,eligible_target_mask=eligible,
        provenance=[x['provenance'] for x in items])


def equal_context(a,b):
    if set(a)!=set(b):
        raise D0Error('Context schema changed')
    for k in a:
        if not torch.equal(a[k],b[k]):
            raise D0Error('Native target poisoning changed context: '+k)


def qa(payload, atoms):
    eligible,_=eligible_mask(payload)
    selected=eligible.nonzero().flatten()[:3]
    if not len(selected):
        raise D0Error('No valid standard AA target; shared exclusion/remap required')
    original=adapt(payload,selected,atoms)
    poison=copy.deepcopy(payload)
    chars=list(poison['seq'])
    for i in selected.tolist():
        chars[i]=AA[(AA.index(chars[i])+7)%20]
    poison['seq']=''.join(chars)
    poison['xyz'][selected,4:]=float('nan')
    poison['mask'][selected,4:]=True
    poison['site']=torch.full((len(chars),10),999.)
    poison['residue_annotations']=['secret']*len(chars)
    equal_context(original['context'],adapt(poison,selected,atoms)['context'])
    # Changing hidden native atom count/existence must also be irrelevant.
    poison['mask'][selected,4:]=False
    equal_context(original['context'],adapt(poison,selected,atoms)['context'])
    for mode in ('missing','degenerate'):
        bad=copy.deepcopy(payload)
        if mode=='missing': bad['mask'][selected[0],0]=False
        else: bad['xyz'][selected[0],0]=bad['xyz'][selected[0],1]
        try: adapt(bad,selected,atoms)
        except D0Error: pass
        else: raise D0Error('Bad target backbone accepted: '+mode)
    context=original['context']
    if context['atom_visible'][context['targets']].any():
        raise D0Error('Target native sidechain remained visible')
    if not torch.equal(context['backbone'][0,selected],payload['xyz'][selected,:4]):
        raise D0Error('Allowed N/CA/C/O not retained')
    return original['audit']


class D0Dataset:
    """Read-only pool provenance, exported packs preferred, raw pool fallback.

    A failure never substitutes another sample. Both blob SHA and legacy normalized
    content SHA must match. Owning torch payloads are trusted only AFTER blob SHA.
    """
    def __init__(self,pool_path,index_path,legacy,atoms):
        self.pool=open_readonly(pool_path)
        self.index=open_readonly(index_path)
        self.legacy,self.atoms=legacy,atoms

    def rows(self,input_id):
        p=self.pool.execute('SELECT * FROM samples WHERE id=?',(int(input_id),)).fetchone()
        if p is None or p['split'] not in ('train','monitor'):
            raise D0Error('Input absent from frozen train/monitor pool')
        e=self.index.execute('SELECT * FROM samples WHERE id=?',(int(input_id),)).fetchone()
        if e is not None:
            if any(e[k]!=p[k] for k in ('sample_id','split','blob_sha','content_sha','nbytes')):
                raise D0Error('Exported index and parent pool identity differ')
        return dict(p),dict(e) if e is not None else None

    def load(self,input_id):
        p,e=self.rows(input_id)
        candidates=[]
        if e is not None:
            candidates.append(('exported_pack',e['pack_path'],e['offset']))
        candidates.append(('parent_pool',p['path'],p['offset']))
        errors=[]
        for role,path,offset in candidates:
            try:
                file=Path(path)
                before=file.stat()
                if int(offset)<0 or not 0<int(p['nbytes'])<=128*1024**2 or int(offset)+int(p['nbytes'])>before.st_size:
                    raise D0Error('Record locator outside file')
                with file.open('rb') as f:
                    f.seek(int(offset)); raw=f.read(int(p['nbytes']))
                after=file.stat()
                if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                    raise D0Error('Source file changed during record read')
                if hashlib.sha256(raw).hexdigest()!=p['blob_sha']:
                    raise D0Error('Blob SHA mismatch')
                payload=self.legacy.normalize(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
                if self.legacy.content_hash(payload)!=p['content_sha']:
                    raise D0Error('Normalized content SHA mismatch')
                if len(payload['seq'])!=p['length']:
                    raise D0Error('Raw residue length differs from frozen pool')
                if int(payload['mask'][:,:4].all(-1).sum())!=p['valid_residues']:
                    raise D0Error('Original valid_residues differs from frozen pool')
                return payload,dict(pool=p, selected_locator=dict(role=role,path=path,offset=offset),
                    fallback_errors=errors)
            except Exception as exc:
                errors.append(dict(role=role,path=str(path),error=type(exc).__name__+': '+str(exc)))
        raise D0Error('No verified locator for original sample: '+repr(errors))

    def masked(self,input_id,target_indices):
        payload,provenance=self.load(input_id)
        result=adapt(payload,target_indices,self.atoms)
        result['provenance']['source']=provenance
        return result

    def metadata(self,input_id):
        p,_=self.rows(input_id)
        return dict(pool=p,
            parents=[dict(r) for r in self.pool.execute('SELECT * FROM parents WHERE input_id=?',(int(input_id),))],
            chains=[dict(r) for r in self.pool.execute('SELECT * FROM chains WHERE input_id=?',(int(input_id),))],
            aliases=[dict(r) for r in self.pool.execute('SELECT * FROM aliases WHERE input_id=?',(int(input_id),))])

    def close(self):
        self.pool.close();self.index.close()
