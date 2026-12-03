"""Input validation and observed-coordinate conversion; no prediction replay."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'code/src'))
AA = 'ACDEFGHIKLMNPQRSTVWY'
AA3 = dict(zip(AA, 'ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split()))


class MissingAsset(RuntimeError):
    pass


class Unsupported(ValueError):
    pass


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def asset(config, key, expected=None):
    value = config.get(key)
    if not value or not Path(value).exists():
        raise MissingAsset(f'{key} missing: {value}')
    path = Path(value).resolve()
    if expected and (not path.is_file() or sha(path) != expected):
        raise MissingAsset(f'{key} SHA256 differs from required checkpoint/source')
    return path


def file_pin(path):
    p = Path(path)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))


def load_request(row, scratch):
    """PDB uses the shipped first-model parser; RF14 uses its original atom order."""
    import numpy as np
    path = Path(row['input_path']).resolve()
    if not path.is_file():
        raise MissingAsset('input_path missing: '+str(path))
    if sha(path) != row['input_sha256']:
        raise Unsupported('input SHA256 mismatch')
    left, right = list(row.get('left', [])), list(row.get('right', []))
    if set(left) & set(right):
        raise Unsupported('partner chains overlap')
    if row['task'] == 'binding' and (not left or not right):
        raise Unsupported('binding requires explicit left and right chains')
    kind = row.get('input_kind', 'pdb')
    conversion = None
    if kind == 'pdb':
        from pottsenergy.ppi import load_complex
        if not left:
            left = list(dict.fromkeys(line[21] for line in path.read_text().splitlines()
                if line.startswith('ATOM  ') and len(line)>21))
        s = load_complex(path, ''.join(left), ''.join(right))
        # Filter selected chains and first model only, preserving atom coordinates.
        text = []
        lines = path.read_text(errors='replace').splitlines()
        for chain in left+right:
            for line in lines:
                if line.startswith('ENDMDL'):
                    break
                if line.startswith(('ATOM  ', 'HETATM')) and len(line)>54 and line[21]==chain:
                    text.append(line+'\n')
            text.append('TER\n')
        pdb = scratch/'selected.pdb'
        pdb.write_text(''.join(text)+'END\n')
    elif kind == 'rf14':
        import torch
        from proteinpotts.atoms import ATOM_NAMES
        p = torch.load(path, map_location='cpu', weights_only=False)
        seq = p['seq']; x = torch.as_tensor(p['xyz']).cpu().numpy()
        mask = torch.as_tensor(p['mask']).bool().cpu().numpy()
        if x.shape != (len(seq),14,3) or mask.shape != (len(seq),14):
            raise Unsupported('RF14 seq/xyz/mask shape mismatch')
        if row.get('reference_sequence') and row['reference_sequence'] != seq:
            raise Unsupported('RF14 reference_sequence mismatch')
        if len(left)>1 or right:
            raise Unsupported('RF14 payload has no author partner-chain mapping; cannot invent one')
        left = left or ['A']; chain = left[0]
        keys = tuple((chain,i+1,'') for i in range(len(seq)))
        valid = mask[:,:4].all(-1)&np.isfinite(x[:,:4]).all((1,2))&np.array([a in AA for a in seq])
        idx = np.asarray(p.get('residue_idx',np.arange(len(seq))), dtype=np.int64)
        s = SimpleNamespace(sequence=seq, coordinates=x[:,:4], mask=valid, residue_ids=keys,
            residue_index=idx, chain_index=np.ones(len(seq),dtype=np.int64),
            partner=np.zeros(len(seq),dtype=np.int64), left_chains=chain, right_chains='')
        lines=[]
        for i,a in enumerate(seq):
            if a not in AA:
                continue
            for j,name in enumerate(ATOM_NAMES[a].split()):
                if mask[i,j] and np.isfinite(x[i,j]).all():
                    xx,yy,zz=map(float,x[i,j]); serial=len(lines)+1
                    lines.append(f'ATOM  {serial:5d} {name:>4s} {AA3[a]:>3s} {chain}{i+1:4d}    {xx:8.3f}{yy:8.3f}{zz:8.3f}  1.00 90.00          {name[0]:>2s}\n')
        pdb=scratch/'rf14_observed.pdb';pdb.write_text(''.join(lines)+'TER\nEND\n')
        conversion='RF14 observed atoms only, rounded to PDB 0.001 Angstrom; no completion'
    else:
        raise Unsupported('unsupported input_kind: '+str(kind))
    changes=[]; seen=set()
    lookup={tuple(k):i for i,k in enumerate(s.residue_ids)}
    for m in row.get('mutations',[]):
        chain=m.get('chain') or (left[0] if len(left)==1 else None)
        if row.get('numbering','author')=='sequence':
            ids=[i for i,k in enumerate(s.residue_ids) if k[0]==chain]
            pos=int(m['number'])-1
            if pos<0 or pos>=len(ids):raise Unsupported('sequence mutation index out of range')
            i=ids[pos]
        else:
            key=(chain,int(m['number']),str(m.get('insertion') or ''))
            if key not in lookup:raise Unsupported('mutation residue absent: '+str(key))
            i=lookup[key]
        if i in seen:raise Unsupported('duplicate mutation target')
        seen.add(i)
        if s.sequence[i]!=m['wt']:raise Unsupported('WT identity mismatch')
        if m['wt'] not in AA or m['mutant'] not in AA:raise Unsupported('standard20 AA required')
        if not s.mask[i]:raise Unsupported('mutation target incomplete backbone')
        changes.append((i,AA.index(m['mutant'])))
    return s,changes,pdb,dict(input=file_pin(path),selected_chains=left+right,conversion=conversion)


def effective_changes(row, structure):
    return [(i,a) for i,a in row['genotype'] if AA[a]!=structure.sequence[i]]


def backbone_pdb(s, ids, path):
    """ProSST original single-chain sequential backbone-only representation."""
    lines=[]
    for j,i in enumerate(ids,1):
        for name,xyz in zip(('N','CA','C','O'),s.coordinates[i],strict=True):
            xx,yy,zz=map(float,xyz);serial=len(lines)+1
            lines.append(f'ATOM  {serial:5d} {name:>4s} {AA3[s.sequence[i]]:>3s} A{j:4d}    {xx:8.3f}{yy:8.3f}{zz:8.3f}  1.00 90.00          {name[0]:>2s}\n')
    Path(path).write_text(''.join(lines)+'TER\nEND\n')


def genuine_msa(path, sequence, provenance):
    """Validate query and homolog diversity; provenance must identify actual search."""
    if not provenance or provenance.get('synthetic'):
        raise MissingAsset('real MSA database/search provenance required; synthetic MSA prohibited')
    records={};header=None;parts=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):
            if header is not None:records[header]=''.join(parts)
            header=line;parts=[]
        elif line.strip():parts.append(line.strip())
    if header is not None:records[header]=''.join(parts)
    if not records:raise MissingAsset('empty MSA')
    # Alignment must already be genuine query-aligned A2M; do not invent alignments.
    seqs=[x.upper().replace('.','-') for x in records.values()]
    if seqs[0].replace('-','')!=sequence or len(seqs[0])!=len(sequence):
        raise Unsupported('MSA first query does not exactly match full observed chain')
    if any(len(x)!=len(sequence) for x in seqs):
        raise Unsupported('MSA must be supplied as exact query-aligned A2M (no insertions)')
    if len({x for x in seqs[1:] if x!=seqs[0]})<2:
        raise MissingAsset('need at least two distinct genuine non-WT homolog sequences')
    return dict(rows=len(records),distinct_non_WT=len({x for x in seqs[1:] if x!=seqs[0]}),provenance=provenance,**file_pin(path))
