"""Label-free PDB/RF14 input normalization for the recovered baseline kernels."""
from pathlib import Path
from collections import OrderedDict
import gzip
import hashlib
import json
import math
import sys

AA = 'ACDEFGHIKLMNPQRSTVWY'
THREE = 'ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split()
AA3 = dict(zip(AA, THREE))
ONE = dict(zip(THREE, AA)); ONE['MSE'] = 'M'
ATOMS = ('N', 'CA', 'C', 'O', 'CB')

class Unsupported(ValueError): pass
class MissingAsset(FileNotFoundError): pass

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''): h.update(block)
    return h.hexdigest()

def checked_asset(value, expected=None):
    if isinstance(value, dict):
        path = value.get('path')
        declared = value.get('sha256')
        if expected and declared and expected != declared: raise MissingAsset('Configuration pin conflicts with the frozen method identity')
        expected = expected or declared
    else: path = value
    if not path or not Path(path).is_file(): raise MissingAsset('Required asset is absent: ' + str(path))
    digest = sha(path)
    if expected and digest != expected: raise MissingAsset('Asset SHA256 mismatch: ' + str(path))
    return str(Path(path).resolve()), digest

def input_data(request):
    import numpy as np
    path = Path(request['input_path'])
    if not path.is_file(): raise Unsupported('Input file is absent: ' + str(path))
    digest = sha(path)
    if digest != request['input_sha256']: raise Unsupported('Input SHA256 mismatch')
    chains = OrderedDict()
    if request.get('input_kind') == 'rf14':
        import torch
        raw = torch.load(path, map_location='cpu', weights_only=False)
        sequence = raw['seq']; xyz = raw['xyz'].detach().cpu().numpy(); mask = raw['mask'].bool().cpu().numpy()
        if xyz.shape != (len(sequence),14,3) or mask.shape != (len(sequence),14): raise Unsupported('Invalid RF14 shape')
        if request.get('reference_sequence') not in (None, '', sequence): raise Unsupported('RF14 reference sequence mismatch')
        chain = str(request.get('left_chain') or (request.get('left') or [raw.get('chain','A')])[0])
        if len(request.get('left', [chain])) > 1 or request.get('right'): raise Unsupported('RF14 supports one declared physical chain')
        coords = np.asarray(xyz[:,:5], dtype=np.float64).copy()
        coords[~(mask[:,:5] & np.isfinite(coords).all(-1))] = np.nan
        chains[chain] = dict(sequence=sequence,coords=coords,keys=[(chain,i+1,'') for i in range(len(sequence))],positions=list(range(len(sequence))),observed_any=(mask & np.isfinite(xyz).all(-1)).any(-1))
    elif request.get('input_kind','pdb') == 'pdb':
        opener = gzip.open if str(path).endswith('.gz') else open
        selected = list(request.get('left') or []) + list(request.get('right') or [])
        if not selected or len(set(selected)) != len(selected): raise Unsupported('Chain selection must be nonempty and disjoint')
        residues, names = OrderedDict(), {}
        with opener(path,'rt',errors='replace') as stream:
            for line in stream:
                if line.startswith('ENDMDL'): break
                if not line.startswith(('ATOM  ','HETATM')) or len(line)<54: continue
                chain=line[21]; atom=line[12:16].strip(); res=line[17:20].strip().upper()
                if chain not in selected or line[16] not in (' ','A') or atom not in ATOMS: continue
                if line.startswith('HETATM') and res != 'MSE': continue
                key=(chain,int(line[22:26]),line[26].strip()); names[key]=ONE.get(res,'X')
                d=residues.setdefault(key,{})
                if atom not in d or line[16]==' ': d[atom]=[float(line[j:j+8]) for j in (30,38,46)]
        for chain in selected:
            # Original positional parser admits a residue when it has any NCACO record.
            keys=[k for k,a in residues.items() if k[0]==chain and any(n in a for n in ATOMS[:4])]
            if not keys: raise Unsupported('Selected chain has no backbone records: '+repr(chain))
            arr=np.full((len(keys),5,3),np.nan,dtype=np.float64); positions=[]; last=None
            for i,key in enumerate(keys):
                for slot,name in enumerate(ATOMS):
                    if name in residues[key]: arr[i,slot]=residues[key][name]
                pos=max(key[1], key[1] if last is None else last+1); positions.append(pos); last=pos
            chains[chain]=dict(sequence=''.join(names[k] for k in keys),coords=arr,keys=keys,positions=positions)
    else: raise Unsupported('Unsupported input_kind')
    mapped=[]
    for event in request.get('mutations',[]):
        chain=event['chain']
        if chain not in chains: raise Unsupported('Mutation outside selected chains')
        c=chains[chain]; key=(chain,int(event['number']),event.get('insertion',''))
        if request.get('input_kind')=='rf14': index=int(event.get('sequence_index',int(event['number'])-1))
        else:
            try: index=c['keys'].index(key)
            except ValueError: raise Unsupported('Mutation residue absent: '+str(key))
            # sequence_index is a validation hint, never an offset that overrides author keys.
            if event.get('sequence_index') is not None and int(event['sequence_index']) != index:
                raise Unsupported('sequence_index disagrees with author residue key')
        if not 0 <= index < len(c['sequence']): raise Unsupported('Mutation sequence index outside chain')
        if event['wt'] != c['sequence'][index] or event['wt'] not in AA or event['mutant'] not in AA:
            raise Unsupported('Mutation WT mismatch or nonstandard amino acid')
        mapped.append(dict(event, index=index))
    if not mapped: raise Unsupported('No declared substitutions')
    if len({(e['chain'],e['index']) for e in mapped}) != len(mapped): raise Unsupported('Duplicate/conflicting mutation positions')
    return chains, mapped

def pdb_text(chain, indices=None, *, only_backbone=False, preserve_indices=False):
    """Original per-chain canonical PDB representation; no atoms are generated."""
    import numpy as np
    ids=list(range(len(chain['sequence']))) if indices is None else list(indices)
    lines=[]
    for number,i in enumerate(ids,1):
        if preserve_indices: number=i+1
        aa=chain['sequence'][i]
        if aa not in AA: continue
        for slot,name in enumerate(ATOMS[:4] if only_backbone else ATOMS):
            xyz=chain['coords'][i,slot]
            if not np.isfinite(xyz).all(): continue
            if number > 9999: raise Unsupported('Canonical PDB residue count exceeds 9999')
            serial=len(lines)+1
            lines.append(f'ATOM  {serial:5d} {name:>4s} {AA3[aa]:>3s} A{number:4d}    '+''.join(f'{v:8.3f}' for v in xyz)+f'  1.00 90.00          {name[0]:>2s}\n')
    return ''.join(lines)+'TER\nEND\n'

def version_metadata():
    import importlib.metadata as m
    result={'python':sys.version.split()[0]}
    for package in ('torch','fair-esm','transformers','numpy','scipy','biopython','torch-geometric','torch-scatter'):
        try: result[package]=m.version(package)
        except m.PackageNotFoundError: pass
    return result

def require_finite(value):
    value=float(value)
    if not math.isfinite(value): raise RuntimeError('Nonfinite baseline score')
    return value
