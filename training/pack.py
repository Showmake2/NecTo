#!/usr/bin/env python3
"""Auditable protein-only, multichain RoseTTAFold atom14 pack for NecTo.

JSONL: sample_id, source (afdb/teddymer/pdb/plinder/canonical), structure_path,
format (cif/pdb/atom14_pt), group_id, parent_afdb_ids, provenance; optional
chain_ids selects author chain IDs. Coordinates must already describe the intended
assembly: this script does not guess crystallographic assembly operators.
--base-pack imports a prior pack by immutable references; --canonical-pack imports
only the frozen train split. V2 exclusions require typed source-local groups and explicit identity edges;
flat group/chain-sequence exclusions are forbidden. Coverage remains a
coverage object documenting canonical_validation/downstream identities.

Pack completion means every row of THIS manifest was accounted for, never that an
entire external database was obtained. Failed rows remain failed and block train.
No labels, ligands or task scores enter the model tensors. Ligand provenance is
retained in the membership table, outside the tensors.
"""
import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import gzip
import io
import json
import os
import re
from pathlib import Path
import sqlite3
import sys
import time

import torch

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
ATOM_NAMES = {
    'A':'N CA C O CB','R':'N CA C O CB CG CD NE CZ NH1 NH2',
    'N':'N CA C O CB CG OD1 ND2','D':'N CA C O CB CG OD1 OD2',
    'C':'N CA C O CB SG','Q':'N CA C O CB CG CD OE1 NE2',
    'E':'N CA C O CB CG CD OE1 OE2','G':'N CA C O',
    'H':'N CA C O CB CG ND1 CD2 CE1 NE2','I':'N CA C O CB CG1 CG2 CD1',
    'L':'N CA C O CB CG CD1 CD2','K':'N CA C O CB CG CD CE NZ',
    'M':'N CA C O CB CG SD CE','F':'N CA C O CB CG CD1 CD2 CE1 CE2 CZ',
    'P':'N CA C O CB CG CD','S':'N CA C O CB OG','T':'N CA C O CB OG1 CG2',
    'W':'N CA C O CB CG CD1 CD2 CE2 CE3 NE1 CZ2 CZ3 CH2',
    'Y':'N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH','V':'N CA C O CB CG1 CG2',
    'X':'N CA C O'}
THREE = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
                 'ARNDCQEGHILKMFPSTWYV'))
SCHEMA = 2


class ExcludedRecord(Exception):
    pass


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);pending=path.with_suffix(path.suffix+'.pending')
    with pending.open('w',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    pending.replace(path)


def normalize(payload):
    """Preserve observed atoms, author numbering, insertion IDs and chain breaks."""
    seq=str(payload['seq']);n=len(seq)
    x=torch.as_tensor(payload['xyz'],dtype=torch.float32).contiguous()
    mask=torch.as_tensor(payload['mask'],dtype=torch.bool).contiguous()
    if x.shape!=(n,14,3) or mask.shape!=(n,14):raise ValueError('Expected RoseTTAFold atom14 [L,14,3]')
    chemical=torch.zeros(n,14,dtype=torch.bool)
    for i,a in enumerate(seq):chemical[i,:len(ATOM_NAMES.get(a,ATOM_NAMES['X']).split())]=True
    mask=mask & chemical & x.isfinite().all(-1)
    x=torch.where(mask[...,None],x,torch.zeros_like(x))
    ci=torch.as_tensor(payload.get('chain_idx',torch.ones(n)),dtype=torch.long).contiguous()
    ri=torch.as_tensor(payload.get('residue_idx',torch.arange(n)),dtype=torch.long).contiguous()
    if ci.shape!=(n,) or ri.shape!=(n,):raise ValueError('Invalid residue/chain index shape')
    insertion=list(payload.get('insertion_code',['']*n))
    if len(insertion)!=n:raise ValueError('Invalid insertion-code length')
    # chain_breaks marks starts, nonconsecutive author numbering, or explicit gaps.
    breaks=torch.zeros(n,dtype=torch.bool)
    if n:breaks[0]=True
    if n>1:
        for i in range(1,n):
            consecutive_number=bool(ri[i]==ri[i-1]+1)
            consecutive_insertion=bool(ri[i]==ri[i-1]) and bool(insertion[i]) and (
                not insertion[i-1] or (len(insertion[i])==len(insertion[i-1])==1 and ord(insertion[i])==ord(insertion[i-1])+1))
            breaks[i]=ci[i]!=ci[i-1] or not(consecutive_number or consecutive_insertion)
    if 'chain_breaks' in payload:breaks |= torch.as_tensor(payload['chain_breaks'],dtype=torch.bool)
    return dict(seq=seq,xyz=x,mask=mask,chain_idx=ci,residue_idx=ri,
                insertion_code=insertion,chain_breaks=breaks,
                chain_id_map=payload.get('chain_id_map',{'1':'single_chain_payload'}),
                residue_annotations=payload.get('residue_annotations',[]),
                atom_order='RoseTTAFold_atom14_TRP_NE1_index10')


def content_hash(p):
    # Sequence/topology/observed coordinates, independent of serialization metadata.
    # Frozen F11 maps non-alphabet symbols such as O/U to X21. Raw source symbols
    # remain in payload/provenance, but cannot make identical model inputs distinct.
    model_seq=''.join(a if a in ALPHABET else 'X' for a in p['seq'])
    h=hashlib.sha256(model_seq.encode())
    for k in ['xyz','mask','chain_idx','residue_idx','chain_breaks']:
        h.update(k.encode());h.update(p[k].contiguous().numpy().tobytes())
    h.update(json.dumps(p['insertion_code'],separators=(',',':')).encode())
    return h.hexdigest()


def chain_sequence_hashes(p):
    ci=p['chain_idx'].tolist();groups=OrderedDict()
    for c,a in zip(ci,p['seq']):groups.setdefault(c,[]).append(a if a in ALPHABET else 'X')
    return [hashlib.sha256(''.join(v).encode()).hexdigest() for v in groups.values()]


def parse_structure(path,fmt,chain_ids=None):
    """Bio.PDB handles author numbering and atom alternate locations explicitly."""
    from Bio.PDB import MMCIFParser,PDBParser
    parser=MMCIFParser(QUIET=True,auth_chains=True,auth_residues=True) if fmt in ('cif','mmcif') else PDBParser(QUIET=True)
    if str(path).lower().endswith('.gz'):
        with gzip.open(path,'rt') as handle:structure=parser.get_structure('protein',handle)
    else:structure=parser.get_structure('protein',str(path))
    model=next(structure.get_models())
    polymer_keys=None
    if fmt in ('cif','mmcif'):
        cif=parser._mmcif_dict
        def values(key):
            value=cif.get(key,[]);return value if isinstance(value,list) else [value]
        entities=values('_entity_poly.entity_id');types=values('_entity_poly.type')
        protein_entities={e for e,t in zip(entities,types) if str(t).lower().startswith('polypeptide')}
        keys=('_atom_site.auth_asym_id','_atom_site.auth_seq_id','_atom_site.pdbx_PDB_ins_code','_atom_site.label_seq_id','_atom_site.label_entity_id')
        arrays=[values(key) for key in keys]
        if all(arrays):
            polymer_keys=set()
            for chain,number,icode,label_seq,entity in zip(*arrays):
                if label_seq in ('.','?','') or (protein_entities and entity not in protein_entities):continue
                try:polymer_keys.add((str(chain),int(number),'' if icode in ('.','?') else str(icode).strip()))
                except ValueError:continue
    seq=[];coords=[];masks=[];ci=[];ri=[];ins=[];chain_map={};annotations=[]
    selected=set(chain_ids) if chain_ids is not None else None
    for chain in model:
        if selected is not None and str(chain.id) not in selected:continue
        rows=[]
        for residue in chain:
            resname=residue.resname.upper().strip()
            key=(str(chain.id),int(residue.id[1]),str(residue.id[2]).strip())
            if polymer_keys is not None and key not in polymer_keys:continue
            # F11 retains unknown polymer identity X. Modified atoms never get
            # relabelled into a different chemical element (e.g. MSE SE != S).
            # With PDB (no entity/label_seq table), an unknown HET residue needs
            # an observed protein-like backbone; the inference is recorded.
            has_backbone=all(k in residue for k in ('N','CA','C'))
            if resname not in THREE and polymer_keys is None and residue.id[0]!=' ' and not has_backbone:continue
            aa=THREE.get(resname,'X');xyz=torch.zeros(14,3);observed=torch.zeros(14,dtype=torch.bool)
            for j,atom_name in enumerate(ATOM_NAMES[aa].split()):
                if atom_name not in residue:continue
                atom=residue[atom_name]
                if atom.is_disordered():
                    choices=list(atom.child_dict.values())
                    atom=sorted(choices,key=lambda a:(-(a.occupancy or 0),str(a.altloc)))[0]
                if atom.occupancy is not None and atom.occupancy<=0:continue
                xyz[j]=torch.tensor(atom.coord.tolist());observed[j]=True
            annotation=None
            if resname not in THREE:
                annotation=dict(source_resname=resname,model_identity='X',author_chain=str(chain.id),author_residue=int(residue.id[1]),
                    insertion_code=str(residue.id[2]).strip(),polymer_assignment='CIF_polymer_label_seq' if polymer_keys is not None else 'PDB_observed_backbone_heuristic',
                    observed_atoms=[dict(name=str(a.name),element=str(a.element),occupancy=a.occupancy) for a in residue.get_unpacked_list()],
                    model_atom_policy='X_backbone_only; source_sidechain_chemistry_retained_in_provenance_not_relabelled')
            rows.append((aa,xyz,observed,int(residue.id[1]),str(residue.id[2]).strip(),annotation))
        if not rows:continue
        code=len(chain_map)+1;chain_map[str(code)]=str(chain.id)
        for aa,xyz,observed,number,icode,annotation in rows:
            if annotation is not None:annotation['residue_position']=len(seq);annotations.append(annotation)
            seq.append(aa);coords.append(xyz);masks.append(observed);ci.append(code);ri.append(number);ins.append(icode)
    if selected is not None and selected-set(chain_map.values()):raise ValueError('Requested chain absent/nonprotein')
    if not seq:raise ValueError('No protein residues')
    return normalize(dict(seq=''.join(seq),xyz=torch.stack(coords),mask=torch.stack(masks),chain_idx=ci,residue_idx=ri,insertion_code=ins,chain_id_map=chain_map,residue_annotations=annotations))


def read_blob(storage_path,offset,nbytes,digest):
    with open(storage_path,'rb') as f:f.seek(offset);raw=f.read(nbytes)
    if len(raw)!=nbytes or hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Blob SHA256/size mismatch')
    return raw


def read_record(r):
    inferred=Path(r.get('structure_path','')).suffix.lstrip('.').lower()
    if inferred=='gz':inferred=Path(Path(r.get('structure_path','')).stem).suffix.lstrip('.').lower()
    fmt=r.get('format',inferred).lower().removesuffix('.gz');raw=None
    if fmt!='pack_ref' and r.get('structure_path'):
        expected=r.get('structure_sha256',r.get('sha256'))
        if expected and sha(r['structure_path'])!=expected:raise ValueError('Input structure SHA256 mismatch')
        if r.get('bytes') is not None and Path(r['structure_path']).stat().st_size!=r['bytes']:raise ValueError('Input structure size mismatch')
    if fmt=='pack_ref':
        raw=read_blob(r['storage_path'],r['offset'],r['nbytes'],r['sha256'])
        p=normalize(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
    elif fmt in ('pt','atom14_pt'):p=normalize(torch.load(r['structure_path'],map_location='cpu',weights_only=False))
    elif fmt in ('cif','mmcif','pdb'):p=parse_structure(r['structure_path'],fmt,r.get('chain_ids'))
    else:raise ValueError('Unsupported structure format '+str(fmt))
    return p,raw


def rows_from_pack(root,canonical=False):
    root=Path(root).resolve();m=json.loads((root/'manifest.json').read_text())
    if m['status']!='complete':raise ValueError('Referenced pack incomplete: '+str(root))
    if m.get('index_sha256')!=sha(root/'index.sqlite'):raise ValueError('Referenced pack index changed')
    db=sqlite3.connect(root/'index.sqlite');db.row_factory=sqlite3.Row
    if canonical:
        for row in db.execute("SELECT * FROM chains WHERE split='train' ORDER BY chain_id"):
            r=dict(row)
            yield dict(sample_id='canonical:'+r['chain_id'],source='canonical',group_id='canonical:'+str(r['cluster_id']),parent_afdb_ids=[],
                       format='pack_ref',storage_path=str(root/'chains.pack'),offset=r['offset'],nbytes=r['nbytes'],sha256=r['sha256'],
                       provenance=dict(canonical_chain_id=r['chain_id'],canonical_cluster_id=r['cluster_id'],canonical_manifest_sha256=sha(root/'manifest.json')))
    else:
        # Import aliases too, so source provenance and parent grouping survive.
        for row in db.execute('SELECT m.record_json,c.storage_path,c.offset,c.nbytes,c.sha256 FROM memberships m JOIN chains c ON c.sample_id=m.representative ORDER BY m.sample_id'):
            r=json.loads(row[0]);r.update(format='pack_ref',storage_path=row[1],offset=row[2],nbytes=row[3],sha256=row[4]);yield r
    db.close()


CLOSURE_POLICY = 'typed_identity_closure_v2'
SOURCES = {'afdb', 'teddymer', 'pdb', 'plinder', 'canonical'}


def identity_nodes(row):
    """Only documented identity edges, never constituent sequence equality."""
    source, group = row['source'], row['group_id']
    if source not in SOURCES or not isinstance(group, str) or not group:
        raise ValueError('Recognized source and explicit source-local group required')
    pids = row['parent_afdb_ids']
    if not isinstance(pids, list) or any(not isinstance(p, str) or not p for p in pids):
        raise ValueError('Explicit parent IDs required')
    nodes = [('group', source, group)] + [('afdb_parent', p) for p in pids]
    tokens = row.get('canonical_identity_tokens', [])
    if not isinstance(tokens, list): raise ValueError('Identity tokens must be an explicit list')
    for token in tokens:
        if (not isinstance(token, dict) or token.get('namespace') != 'pdb_entry'
            or source not in {'pdb', 'plinder'}
            or not isinstance(token.get('value'), str)
            or not re.fullmatch(r'[0-9][A-Za-z0-9]{3}', token['value'])
            or not isinstance(token.get('evidence_sha256'), str)
            or not re.fullmatch(r'[a-f0-9]{64}', token['evidence_sha256'])):
            raise ValueError('PDB entry token requires pdb/plinder source, exact entry and source-evidence SHA')
        nodes.append(('canonical_identity', 'pdb_entry', token['value'].lower()))
    return nodes


def validate_training_role(row):
    if row.get('not_for_training') is True or row.get('role') == 'parent_identity_audit_only':
        raise ValueError('Audit-only auxiliary chains must never enter a training pack')
    if row.get('role') not in (None, 'training_member'):
        raise ValueError('Unknown training input role')
    identity_nodes(row)


def exclusion_sets_v2(excludes):
    if excludes.get('schema') != 2 or excludes.get('closure_policy') != CLOSURE_POLICY:
        raise ValueError('Explicit v2 typed closure candidate required; no silent v1 upgrade')
    if excludes.get('group_ids') or excludes.get('sequence_sha256'):
        raise ValueError('V2 forbids raw group IDs or flat chain-sequence exclusions')
    result = {k:set(excludes.get(k,[])) for k in ('sample_ids','parent_afdb_ids','content_sha256')}
    result['group_ids'] = set(); result['sequence_sha256'] = set()
    result['scoped_group_ids'] = set()
    for item in excludes.get('scoped_group_ids',[]):
        if not isinstance(item,list) or len(item)!=2 or item[0] not in SOURCES or not isinstance(item[1],str) or not item[1]:
            raise ValueError('Invalid source-local exclusion group')
        result['scoped_group_ids'].add(tuple(item))
    result['canonical_identity_keys'] = set()
    for item in excludes.get('canonical_identity_keys',[]):
        if not isinstance(item,list) or len(item)!=2 or item[0]!='pdb_entry' or not isinstance(item[1],str) or not re.fullmatch(r'[0-9][a-z0-9]{3}',item[1]):
            raise ValueError('Invalid explicit canonical identity key')
        result['canonical_identity_keys'].add(tuple(item))
    return result


def row_is_excluded_v2(row, sets):
    nodes=identity_nodes(row)
    return (row['sample_id'] in sets['sample_ids'] or (row['source'],row['group_id']) in sets['scoped_group_ids']
        or bool(sets['parent_afdb_ids'].intersection(row['parent_afdb_ids']))
        or any(n[0]=='canonical_identity' and n[1:] in sets['canonical_identity_keys'] for n in nodes))


def union_groups(db):
    # Full payload aliases remain valid; no constituent chain sequence edges.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for sid,rep,record in db.execute('SELECT sample_id,representative,record_json FROM memberships'):
        row=json.loads(record);validate_training_role(row)
        for node in identity_nodes(row):union(('sample',rep),node)
    blocked=[]
    for sid,record in db.execute("SELECT sample_id,record_json FROM attempts WHERE status='excluded'"):
        row=json.loads(record);validate_training_role(row);anchor=('excluded',sid);blocked.append(anchor)
        for node in identity_nodes(row):union(anchor,node)
        if row.get('_content_sha256'):
            alias=db.execute('SELECT sample_id FROM chains WHERE content_sha256=?',(row['_content_sha256'],)).fetchone()
            if alias:union(anchor,('sample',alias[0]))
    blocked_roots={find(x) for x in blocked};remove=[]
    for (sid,) in db.execute('SELECT sample_id FROM chains').fetchall():
        cluster=find(('sample',sid))
        if cluster in blocked_roots:remove.append(sid)
        else:db.execute('UPDATE chains SET cluster_id=? WHERE sample_id=?',(json.dumps(cluster,separators=(',',':')),sid))
    for sid in remove:
        db.execute("UPDATE attempts SET status='excluded',reason='connected_group_exclusion_v2' WHERE sample_id IN (SELECT sample_id FROM memberships WHERE representative=?)",(sid,))
        db.execute('DELETE FROM memberships WHERE representative=?',(sid,));db.execute('DELETE FROM chains WHERE sample_id=?',(sid,))
    db.commit()


def build(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    # The operating lock is never copied into the data identity.
    import fcntl
    lock=(out/'pack.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    excludes=json.loads(Path(args.exclusions).read_text());sets=exclusion_sets_v2(excludes)
    identity=dict(schema=SCHEMA,closure_policy=CLOSURE_POLICY,packer_sha256=sha(__file__),manifest_sha256=sha(args.manifest) if args.manifest else None,
                  exclusions_sha256=sha(args.exclusions),base_packs=[dict(path=str(Path(p).resolve()),sha256=sha(Path(p)/'manifest.json')) for p in args.base_pack],
                  canonical_pack=dict(path=str(Path(args.canonical_pack).resolve()),sha256=sha(Path(args.canonical_pack)/'manifest.json')) if args.canonical_pack else None)
    if (out/'input_identity.json').exists():
        if json.loads((out/'input_identity.json').read_text())!=identity:raise ValueError('Input identity changed; use a new output directory')
    else:atomic_json(out/'input_identity.json',identity)
    db=sqlite3.connect(out/'index.sqlite');db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA synchronous=FULL')
    db.executescript('''CREATE TABLE IF NOT EXISTS chains(sample_id TEXT PRIMARY KEY,cluster_id TEXT,length INTEGER,valid_residues INTEGER,storage_path TEXT,offset INTEGER,nbytes INTEGER,sha256 TEXT,content_sha256 TEXT UNIQUE,source TEXT,split TEXT,chain_count INTEGER);
    CREATE TABLE IF NOT EXISTS memberships(sample_id TEXT PRIMARY KEY,representative TEXT,source TEXT,group_id TEXT,parent_ids TEXT,record_json TEXT);
    CREATE TABLE IF NOT EXISTS attempts(sample_id TEXT PRIMARY KEY,record_sha256 TEXT,status TEXT,reason TEXT,record_json TEXT);''')
    pack=out/'chains.pack'
    # fsync happens before the SQL commit. Any uncommitted tail can be removed.
    committed=db.execute('SELECT COALESCE(MAX(offset+nbytes),0) FROM chains WHERE storage_path=?',(str(pack),)).fetchone()[0]
    with pack.open('ab') as f:f.truncate(committed)
    def records():
        for p in args.base_pack:yield from rows_from_pack(p)
        if args.canonical_pack:yield from rows_from_pack(args.canonical_pack,True)
        if args.manifest:
            with open(args.manifest,encoding='utf8') as f:
                for line in f:
                    if line.strip():yield json.loads(line)
    seen=set();planned=Counter()
    with pack.open('ab') as stream:
        for number,r in enumerate(records(),1):
            sid=r.get('sample_id');source=r.get('source');planned[str(source)]+=1
            if not sid or not isinstance(sid,str):raise ValueError('Every row needs stable string sample_id')
            if sid in seen:raise ValueError('Duplicate manifest sample_id: '+sid)
            seen.add(sid);record_json=json.dumps(r,sort_keys=True,separators=(',',':'));rh=hashlib.sha256(record_json.encode()).hexdigest()
            prior=db.execute('SELECT record_sha256,status FROM attempts WHERE sample_id=?',(sid,)).fetchone()
            if prior and prior[0]!=rh:raise ValueError('Manifest row changed: '+sid)
            if prior and prior[1]!='failed':continue
            try:
                validate_training_role(r)
                if source not in {'afdb','teddymer','pdb','plinder','canonical'}:raise ValueError('Unrecognized source')
                if r.get('split','train')!='train':raise ValueError('Only train records accepted')
                if not r.get('group_id') or 'parent_afdb_ids' not in r or not isinstance(r['parent_afdb_ids'],list):raise ValueError('Explicit group_id and parent_afdb_ids required')
                if not isinstance(r.get('provenance'),dict):raise ValueError('Explicit provenance object required')
                if r.get('training_ready') is False or r['provenance'].get('training_ready') is False:
                    raise ValueError('Input is cached but explicitly not training_ready')
                scope=r.get('structure_scope',r['provenance'].get('structure_scope'))
                policy=r.get('assembly_policy',r['provenance'].get('assembly_policy'))
                if scope=='asymmetric_unit' and not(policy=='official_csv_ASU_protein_context' and r.get('training_ready') is True):
                    raise ValueError('Raw ASU requires validated official_csv_ASU_protein_context policy before training')
                original_sequence_hashes=r['provenance'].get('source_original_chain_sequence_sha256',[])
                if not isinstance(original_sequence_hashes,list):raise ValueError('Original chain sequence hashes must be an explicit list')
                if row_is_excluded_v2(r,sets):
                    # If present, hash excluded content too: another source can
                    # otherwise reintroduce the same payload under an alias.
                    try:r['_content_sha256']=content_hash(read_record(r)[0])
                    except Exception:pass
                    record_json=json.dumps(r,sort_keys=True,separators=(',',':'))
                    status,reason='excluded','identity_exclusion';raise ExcludedRecord(reason)
                p,raw=read_record(r)
                digest=content_hash(p)
                if digest in sets['content_sha256'] or sets['sequence_sha256'].intersection(chain_sequence_hashes(p)):
                    r['_content_sha256']=digest;record_json=json.dumps(r,sort_keys=True,separators=(',',':'))
                    status,reason='excluded','sequence_or_structure_exclusion';raise ExcludedRecord(reason)
                valid=int(p['mask'][:,:4].all(-1).sum())
                if valid<30:raise ValueError('Fewer than 30 complete-backbone residues')
                if len(p['seq'])>6000:raise ValueError('Length exceeds fixed 6000 token budget; no silent crop')
                existing=db.execute('SELECT sample_id FROM chains WHERE content_sha256=?',(digest,)).fetchone()
                if existing:rep=existing[0];status='duplicate'
                else:
                    if raw is None:
                        buffer=io.BytesIO();torch.save(p,buffer);raw=buffer.getvalue();storage_path=str(pack);offset=stream.tell();stream.write(raw);stream.flush();os.fsync(stream.fileno())
                    else:storage_path=str(Path(r['storage_path']).resolve());offset=r['offset']
                    rep=sid;status='packed'
                    db.execute('INSERT INTO chains VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(sid,r['group_id'],len(p['seq']),valid,storage_path,offset,len(raw),hashlib.sha256(raw).hexdigest(),digest,source,'train',len(set(p['chain_idx'].tolist()))))
                db.execute('INSERT OR REPLACE INTO memberships VALUES(?,?,?,?,?,?)',(sid,rep,source,r['group_id'],json.dumps(r['parent_afdb_ids']),record_json));reason=''
            except ExcludedRecord:pass
            except Exception as exc:status,reason='failed',repr(exc)
            db.execute('INSERT OR REPLACE INTO attempts VALUES(?,?,?,?,?)',(sid,rh,status,reason,record_json));db.commit()
            if number%1000==0:print(json.dumps(dict(rows=number,last=sid,status=status)),flush=True)
    union_groups(db)
    counts=dict(db.execute('SELECT status,COUNT(*) FROM attempts GROUP BY status'));sources=dict(db.execute('SELECT source,COUNT(*) FROM memberships GROUP BY source'))
    n,groups,residues=db.execute('SELECT COUNT(*),COUNT(DISTINCT cluster_id),COALESCE(SUM(valid_residues),0) FROM chains').fetchone()
    failures=[dict(sample_id=r[0],reason=r[1]) for r in db.execute("SELECT sample_id,reason FROM attempts WHERE status='failed'")]
    with (out/'failed.jsonl').open('w') as f:
        for r in failures:f.write(json.dumps(r)+'\n')
    db.close()
    result=dict(status='partial' if failures else 'complete',schema=SCHEMA,closure_policy=CLOSURE_POLICY,scope='accounting_for_supplied_manifest_only',identity=identity,
                planned_by_source=dict(planned),membership_by_source=sources,counts=counts,unique_samples=n,sampling_groups=groups,
                valid_residues=residues,exclusion_coverage=excludes.get('coverage',{}),index_sha256=sha(out/'index.sqlite'),
                created_unix=time.time(),packer_sha256=sha(__file__),atom_order='RoseTTAFold_atom14_TRP_NE1_index10',ligands='provenance_only_protein_tensors',
                sampling='one_uniform_member_per_connected_parent_group_per_epoch; length_packed_then_batch_shuffled')
    atomic_json(out/'manifest.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
    return 2 if failures else 0


@dataclass(frozen=True)
class Member:
    chain_id:str
    cluster_id:str
    residue_count:int
    storage_path:str
    offset:int
    nbytes:int
    sha256:str
    content_sha256:str
    source:str


class ComplexDataset:
    def __init__(self,root):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['status']!='complete':raise ValueError('Incomplete supplied manifest; failed inputs cannot be trained silently')
        if sha(self.root/'index.sqlite')!=self.manifest['index_sha256']:raise ValueError('Index hash mismatch')
        db=sqlite3.connect(self.root/'index.sqlite');self.members=tuple(Member(*r) for r in db.execute('SELECT sample_id,cluster_id,length,storage_path,offset,nbytes,sha256,content_sha256,source FROM chains ORDER BY sample_id'));db.close()
        self.clusters={};self.cache=OrderedDict()
        for i,m in enumerate(self.members):self.clusters.setdefault(m.cluster_id,[]).append(i)
        self.cluster_ids=tuple(sorted(self.clusters))

    def load(self,index):
        if index in self.cache:self.cache.move_to_end(index);return self.cache[index]
        m=self.members[index];raw=read_blob(m.storage_path,m.offset,m.nbytes,m.sha256)
        p=normalize(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
        if content_hash(p)!=m.content_sha256:raise ValueError('Content changed')
        x=p['xyz'];observed=p['mask'];s=torch.tensor([ALPHABET.index(a) if a in ALPHABET else 20 for a in p['seq']],dtype=torch.long)
        item=dict(X=x[:,:4].clone(),X14=x,S=s,atom_mask=observed,mask=observed[:,:4].all(-1),chain_id=m.chain_id,
                  residue_idx=p['residue_idx'],chain_idx=p['chain_idx'],chain_breaks=p['chain_breaks'],
                  source_sha256=m.content_sha256,source=m.source,group_id=m.cluster_id)
        self.cache[index]=item
        if len(self.cache)>32:self.cache.popitem(last=False)
        return item


def collate(items):
    """Frozen tensor contract plus actual multichain numbering; padding stays invalid."""
    b,n=len(items),max(len(x['S']) for x in items)
    result=dict(X=torch.zeros(b,n,4,3),X14=torch.zeros(b,n,14,3),S=torch.full((b,n),20,dtype=torch.long),
                atom_mask=torch.zeros(b,n,14,dtype=torch.bool),mask=torch.zeros(b,n,dtype=torch.bool),
                residue_idx=torch.zeros(b,n,dtype=torch.long),chain_idx=torch.zeros(b,n,dtype=torch.long),chain_breaks=torch.ones(b,n,dtype=torch.bool))
    for row,item in enumerate(items):
        for key in result:result[key][row,:len(item['S'])]=item[key]
    for key,name in [('chain_ids','chain_id'),('source_hashes','source_sha256'),('sources','source'),('group_ids','group_id')]:result[key]=[x[name] for x in items]
    result['lengths']=[len(x['S']) for x in items]
    return result


class ComplexBatches(torch.utils.data.Dataset):
    def __init__(self,dataset,batches):self.dataset,self.batches=dataset,batches
    def __len__(self):return len(self.batches)
    def __getitem__(self,index):return collate([self.dataset.load(i) for i in self.batches[index]])


def self_test():
    """Small CPU fixtures, no remote assets or scientific training."""
    import tempfile
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory(prefix='necto_pack_fixture_') as tmp:
        root=Path(tmp);length=36;seq='W'+'A'*(length-1)
        payload=normalize(dict(seq=seq,xyz=torch.arange(length*14*3).reshape(length,14,3).float()/20,
            mask=torch.ones(length,14,dtype=torch.bool),chain_idx=[1]*18+[2]*18,residue_idx=list(range(1,19))*2))
        assert ATOM_NAMES['W'].split()[10]=='NE1'
        payload['mask'][0,10]=False
        payload=normalize(payload)
        assert not payload['mask'][0,10] and not payload['xyz'][0,10].any()
        assert payload['chain_breaks'].nonzero().flatten().tolist()==[0,18]
        torch.save(payload,root/'one.pt')
        rows=[dict(sample_id='afdb:a',source='afdb',group_id='g1',parent_afdb_ids=['P1']),
              dict(sample_id='teddy:b',source='teddymer',group_id='g2',parent_afdb_ids=['P2']),
              dict(sample_id='pdb:c',source='pdb',group_id='g3',parent_afdb_ids=[])]
        for r in rows:r.update(structure_path=str(root/'one.pt'),format='atom14_pt',provenance={'fixture':True})
        (root/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        atomic_json(root/'exclude.json',dict(schema=2,closure_policy=CLOSURE_POLICY,coverage={'canonical_validation':{'status':'verified'},'downstream':{'status':'verified'}}))
        args=SimpleNamespace(output=str(root/'pack'),manifest=str(root/'rows.jsonl'),exclusions=str(root/'exclude.json'),base_pack=[],canonical_pack=None)
        assert build(args)==0
        ds=ComplexDataset(root/'pack');assert len(ds.members)==1 and len(ds.cluster_ids)==1
        item=ds.load(0);batch=collate([item,item]);assert batch['chain_idx'][0,18]==2 and batch['residue_idx'][0,18]==1
        assert not batch['atom_mask'][0,0,10] and batch['chain_breaks'][0,18]
        args.output=str(root/'copy');args.manifest=None;args.base_pack=[str(root/'pack')];assert build(args)==0
        copied=ComplexDataset(root/'copy');assert copied.members[0].content_sha256==ds.members[0].content_sha256
        lines=[];serial=1
        for residue in range(1,32):
            name='MSE' if residue==1 else ('TRP' if residue==2 else 'ALA')
            atom_names=('N','CA','C','O','SE') if residue==1 else ATOM_NAMES['W' if residue==2 else 'A'].split()
            for atom in atom_names:
                element='SE' if atom=='SE' else atom[0]
                lines.append(f"{'HETATM' if name=='MSE' else 'ATOM':6s}{serial:5d} {atom:^4s} {name:3s} A{residue:4d}    {float(serial):8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{20.:6.2f}          {element:>2s}\n");serial+=1
        with gzip.open(root/'modified.pdb.gz','wt') as stream:stream.writelines(lines)
        modified=parse_structure(root/'modified.pdb.gz','pdb')
        assert len(modified['seq'])==31 and modified['seq'][:2]=='XW'
        assert not modified['mask'][0,4:].any()
        assert len(modified['residue_annotations'])==1 and modified['residue_annotations'][0]['source_resname']=='MSE'
        assert any(a['element']=='SE' for a in modified['residue_annotations'][0]['observed_atoms'])
        raw_unknown=normalize(dict(payload,seq='O'+payload['seq'][1:]))
        model_unknown=normalize(dict(payload,seq='X'+payload['seq'][1:]))
        assert raw_unknown['seq'][0]=='O' and model_unknown['seq'][0]=='X'
        assert content_hash(raw_unknown)==content_hash(model_unknown)
        assert chain_sequence_hashes(raw_unknown)==chain_sequence_hashes(model_unknown)
        # Exclusion on an alias's parent propagates through exact-content dedup
        # and group connectivity, so the first source cannot leak it back.
        atomic_json(root/'blocked.json',dict(schema=2,closure_policy=CLOSURE_POLICY,parent_afdb_ids=['P2']))
        args.output=str(root/'blocked');args.exclusions=str(root/'blocked.json');args.base_pack=[];args.manifest=str(root/'rows.jsonl')
        assert build(args)==0
        db=sqlite3.connect(root/'blocked'/'index.sqlite');assert db.execute('SELECT COUNT(*) FROM chains').fetchone()[0]==0;db.close()
    print(json.dumps(dict(status='passed',fixtures=['RFatom14_TRP_NE1_10','observed_atom_mask','multichain_author_numbering','dedup_alias_provenance','base_pack_reference','connected_parent_exclusion','modified_MSE_retained_X_no_SE_to_S_relabel','PDB_gzip','nonalphabet_source_symbol_preserved_model_X21_hash_equivalence'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest');parser.add_argument('--exclusions');parser.add_argument('--output');parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--base-pack',action='append',default=[]);parser.add_argument('--canonical-pack')
    args=parser.parse_args()
    if args.self_test:self_test();sys.exit(0)
    if not(args.manifest or args.base_pack or args.canonical_pack):parser.error('At least one input required')
    if not(args.exclusions and args.output):parser.error('--exclusions and --output required')
    sys.exit(build(args))
