"""PDB identity mapping. Atom serials are never interpreted as residue indices."""
import hashlib
import math

AA = dict(zip('ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split(), 'ACDEFGHIKLMNPQRSTVWY'))
AA['MSE'] = 'M'
BACKBONE = {'N', 'CA', 'C', 'O'}

def parse_pdb(text):
    if not isinstance(text, str) or len(text.encode()) > 10_000_000:
        raise ValueError('Upload a PDB file smaller than 10 MB.')
    chosen = {}; seen_serials = set(); warnings = []
    model_count = sum(line.startswith('MODEL ') for line in text.splitlines())
    if model_count > 1: warnings.append('Only the first structural model is used.')
    alternate = False
    for line in text.splitlines():
        if line.startswith('ENDMDL'): break
        if not line.startswith(('ATOM  ', 'HETATM')): continue
        if len(line) < 54: raise ValueError('Truncated PDB atom record.')
        alt = line[16]
        if alt not in (' ', 'A'):
            alternate = True; continue
        try:
            serial = int(line[6:11]); number = int(line[22:26])
            xyz = [float(line[i:i+8]) for i in (30, 38, 46)]
        except ValueError: raise ValueError('Invalid atom serial, residue number or coordinate in PDB.') from None
        if not all(math.isfinite(x) and abs(x) < 100000 for x in xyz): raise ValueError('Non-finite or out-of-range coordinates.')
        chain = line[21]; icode = line[26].strip(); name = line[17:20].strip(); atom = line[12:16].strip()
        key = (chain, number, icode, atom)
        if key not in chosen or alt == ' ':
            chosen[key] = dict(serial=serial, chain=chain, number=number, icode=icode, name=name, atom=atom,
                xyz=xyz, element=(line[76:78].strip() or atom[0]).upper(), protein=line.startswith('ATOM  ') or name=='MSE', line=line[:16]+' '+line[17:])
    atoms = list(chosen.values())
    if not atoms: raise ValueError('No PDB ATOM or HETATM records found. This version accepts .pdb files.')
    if len(atoms) > 60000: raise ValueError('This version supports at most 60,000 atoms.')
    residues = {}; chains = []
    for a in atoms:
        if a['serial'] in seen_serials: raise ValueError('Duplicate atom serial numbers in the first model. Renumber atoms before upload.')
        seen_serials.add(a['serial'])
        rid = f"{a['chain'] or ' '}:{a['number']}{a['icode']}"; a['residue_id'] = rid
        if not a['protein']: continue
        if a['chain'] not in chains: chains.append(a['chain'])
        r = residues.setdefault(rid, dict(id=rid,chain=a['chain'],number=a['number'],icode=a['icode'],name=a['name'],aa=AA.get(a['name'],'X'),atoms=[],atom_names=[]))
        if r['name'] != a['name']: raise ValueError('Conflicting residue identities in the first model.')
        r['atoms'].append(a['serial']);r['atom_names'].append('SD' if a['name']=='MSE' and a['atom']=='SE' else a['atom'])
    if not residues: raise ValueError('No protein residues found.')
    for r in residues.values(): r['mutable'] = r['aa'] != 'X' and BACKBONE.issubset(r['atom_names'])
    if len(residues) > 1500: raise ValueError('This first release supports up to 1,500 protein residues per structure.')
    if alternate: warnings.append('Alternate locations other than blank/A were excluded; blank takes precedence.')
    invalid = sum(not r['mutable'] for r in residues.values())
    if invalid: warnings.append(f'{invalid} residues have unknown identity or incomplete backbone and cannot be selected for mutation.')
    if any(not a['protein'] for a in atoms): warnings.append('Ligands and waters are displayed but are not model inputs.')
    pdb = '\n'.join(a.pop('line') for a in atoms)+'\nEND\n'
    return dict(pdb=pdb,atoms=atoms,residues=list(residues.values()),chains=chains,warnings=warnings,sha256=hashlib.sha256(text.encode()).hexdigest())

def validate_request(structure, request):
    task = request.get('task')
    if task not in ('ddg','ppi'): raise ValueError('Select NecTo-ddG or NecTo-PPI.')
    order = request.get('mutation_count')
    if type(order) is not int or not 1 <= order <= 3: raise ValueError('Choose 1, 2 or 3 mutations per variant.')
    chains = structure['chains']
    left = request.get('left',[]); right = request.get('right',[])
    if not isinstance(left,list) or not isinstance(right,list): raise ValueError('Invalid chain selection.')
    if not left or any(c not in chains for c in left+right) or len(set(left+right)) != len(left+right): raise ValueError('Choose valid, non-overlapping chains.')
    if task=='ddg' and (len(left)!=1 or right): raise ValueError('NecTo-ddG requires one protein chain.')
    if task=='ppi' and not right: raise ValueError('NecTo-PPI requires two non-overlapping binding partners.')
    eligible = [r['id'] for r in structure['residues'] if r['chain'] in left+right and r['mutable']]
    mode=request.get('region','all')
    if mode not in ('all','selected'): raise ValueError('Invalid mutation region.')
    selected=request.get('selected',[])
    if not isinstance(selected,list) or any(s not in eligible for s in selected): raise ValueError('Selected residues must have complete backbone and belong to the chosen chain(s).')
    pool=eligible if mode=='all' else list(dict.fromkeys(selected))
    excluded=request.get('excluded',[])
    if not isinstance(excluded,list) or any(s not in eligible for s in excluded): raise ValueError('Invalid protected residue.')
    pool=[s for s in pool if s not in excluded]
    if len(pool)<order: raise ValueError(f'Choose at least {order} eligible residues for {order} mutations.')
    alphabet=request.get('alphabet','ACDEFGHIKLMNPQRSTVWY')
    if not isinstance(alphabet,str) or not alphabet or any(a not in 'ACDEFGHIKLMNPQRSTVWY' for a in alphabet): raise ValueError('Allowed amino acids must use the 20 standard one-letter codes.')
    alphabet=''.join(dict.fromkeys(alphabet))
    lookup={r['id']:r for r in structure['residues']}
    pool=[s for s in pool if any(a!=lookup[s]['aa'] for a in alphabet)]
    if len(pool)<order: raise ValueError('Too few residues allow a non-native substitution with this amino-acid alphabet.')
    direction=request.get('direction','increase')
    if direction not in ('increase','decrease'): raise ValueError('Invalid ranking direction.')
    top=request.get('top_k',20)
    if type(top) is not int or not 1<=top<=1000: raise ValueError('Choose between 1 and 1,000 variants to test.')
    return dict(task=task,mutation_count=order,left=left,right=right,region=mode,selected=pool,excluded=excluded,alphabet=alphabet,direction=direction,top_k=top)
