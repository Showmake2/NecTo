"""Exact native helper functions extracted from the recorded historical adapters."""

from pathlib import Path

import hashlib, inspect

AA="ACDEFGHIKLMNPQRSTVWY"

POLICY="observed_source_atoms_standard_complete_backbone_contexts_blank_preferred_MSE_parent_v1"

def need(condition,message):
    if not condition: raise RuntimeError(message)

def native_patch(torch):
 import terminator.models.layers.utils as utils
 import terminator.models.layers.s2s_modules as nodes
 import terminator.models.layers.energies.s2s as energies
 audits=[]
 for name,target in [('merge_duplicate_edges',nodes),('merge_duplicate_pairE',energies)]:
  original=getattr(utils,name);src=inspect.getsource(original)
  old='edge_index_row.shape[0] // 30), 30)';assert src.count(old)==1
  fixed=src.replace(old,'edge_index_row.shape[0] // E_idx.shape[-1]), E_idx.shape[-1])')
  namespace=dict(vars(utils));exec(fixed,namespace);general=namespace[name]
  idx=torch.arange(30).repeat(1,30,1)
  values=torch.randn((1,30,30,4) if name=='merge_duplicate_edges' else (1,30,30,20,20))
  assert torch.equal(original(values.clone(),idx),general(values.clone(),idx))
  setattr(target,name,general)
  audits.append({'function':name,'native_K30_bitwise_equality':True,
   'original_function_sha256':hashlib.sha256(src.encode()).hexdigest(),
   'runtime_function_sha256':hashlib.sha256(fixed.encode()).hexdigest()})
 return audits

def energy_helpers(e,idx,wt,np):
 assert np.array_equal(idx[:,0],np.arange(len(wt))) and np.isfinite(e).all()
 seen={}
 for i in range(len(wt)):
  for k in range(1,idx.shape[1]):
   j=int(idx[i,k]);assert i!=j
   seen.setdefault(tuple(sorted((i,j))),[]).append((i,k))
 ii=[];kk=[];ww=[]
 for entries in seen.values():
  assert len(entries)<=2
  for i,k in entries:ii.append(i);kk.append(k);ww.append(1/len(entries))
 ii=np.asarray(ii,dtype=np.int64);kk=np.asarray(kk,dtype=np.int64)
 jj=idx[ii,kk];ww=np.asarray(ww,dtype=np.float64);pos=np.arange(len(wt))
 def energy(s):
  return np.sum(e[pos,0,s,s],dtype=np.float64)+np.sum(e[ii,kk,s[ii],s[jj]]*ww,dtype=np.float64)
 def difference(mut):
  z=np.sum(e[pos,0,wt,wt].astype('float64')-e[pos,0,mut,mut],dtype=np.float64)
  z+=np.sum((e[ii,kk,wt[ii],wt[jj]].astype('float64')-e[ii,kk,mut[ii],mut[jj]])*ww,dtype=np.float64)
  assert np.isclose(z,energy(wt)-energy(mut),atol=1e-8,rtol=0)
  return float(z)
 return energy,difference

def contexts(structure):
    """Expose every original position, and explicitly list native-context removals."""
    result = {}
    for kind, partner in (('complex', None), ('left', 0), ('right', 1)):
        original = [i for i in range(len(structure.sequence)) if partner is None or int(structure.partner[i]) == partner]
        keep = [i for i in original if bool(structure.mask[i]) and structure.sequence[i] in AA]
        kept = set(keep)
        removed = [{'original_index': i, 'reason': 'nonstandard_AA' if structure.sequence[i] not in AA else 'incomplete_or_nonfinite_NCACO'}
                   for i in original if i not in kept]
        result[kind] = {'original_indices': original, 'native_candidate_indices': keep,
                        'original_to_candidate': {i: j for j, i in enumerate(keep)},
                        'sequence': ''.join(structure.sequence[i] for i in keep),
                        'removed_context': removed, 'policy': POLICY, 'policy_kind': kind}
    return result

def effective_changes(row, structure):
    # Match current C0 score_changes: chemical no-ops remain part of the
    # original row/ID but never replace a WT protonation microstate.
    return [(site, aa) for site, aa in row['genotype'] if structure.sequence[site] != AA[aa]]

def source_atoms(path, structure):
    """Same blank-preferred admission and MSE parent mapping as current producer.

    Retain source lines for existing observed atoms only. Native algorithms may
    later remove or process them; this function adds no atom or coordinate.
    """
    lookup = {key: i for i, key in enumerate(structure.residue_ids)}
    atoms = {}
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.startswith('ENDMDL'):
            break
        if not line.startswith(('ATOM  ', 'HETATM')) or len(line) < 54 or line[16] not in (' ', 'A'):
            continue
        residue = line[17:20].strip().upper()
        if line.startswith('HETATM') and residue != 'MSE':
            continue
        key = (line[21], int(line[22:26]), line[26].strip())
        if key not in lookup:
            continue
        atom = line[12:16].strip()
        if residue == 'MSE':
            line = line[:17] + 'MET' + line[20:]
            if atom == 'SE':
                atom = 'SD'
                line = line[:12] + ' SD ' + line[16:]
                line = line.ljust(78)[:76] + ' S' + line.ljust(78)[78:]
        bucket = atoms.setdefault(lookup[key], {})
        if atom not in bucket or line[16] == ' ':
            bucket[atom] = line
    return atoms

def context_PDB_bytes(path, structure, context):
    """Candidate representation; caller must obtain the named policy acceptance."""
    atoms = source_atoms(path, structure)
    lines = []
    serial = 0
    previous_chain = None
    for original in context['native_candidate_indices']:
        need(original in atoms, 'original complete context residue lost')
        key = structure.residue_ids[original]
        if previous_chain is not None and key[0] != previous_chain:
            lines.append('TER')
        for line in atoms[original].values():
            serial += 1
            need(serial <= 99999, 'PDB atom serial range')
            # Preserve original residue number/icode and every coordinate byte.
            lines.append('ATOM  ' + f'{serial:5d}' + line[11:16] + ' ' + line[17:])
        previous_chain = key[0]
    lines.extend(['TER', 'END'])
    return ('\n'.join(lines) + '\n').encode('ascii')
