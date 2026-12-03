"""Label-free CSV contract. Scientific method-specific preprocessing stays in adapters."""
import csv
import hashlib
import json
from pathlib import Path
import re

AA = 'ACDEFGHIKLMNPQRSTVWY'
THREE = dict(zip('ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split(), AA))
TOKEN = re.compile(r'^([^:]):([ACDEFGHIKLMNPQRSTVWY])(-?\d+)([A-Za-z]?)([ACDEFGHIKLMNPQRSTVWY])$')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def chains(text):
    if not isinstance(text,str): raise ValueError('Chain groups must be CSV strings')
    values = json.loads(text) if text.strip().startswith('[') else text.split(',')
    if not isinstance(values,list) or any(not isinstance(v,str) for v in values):
        raise ValueError('Chain groups must be comma-separated IDs or a JSON list of strings')
    result = [' ' if v.strip() == '_' else v.strip() for v in values if v.strip()]
    if any(len(v) != 1 for v in result) or len(result) != len(set(result)):
        raise ValueError('Use distinct one-character PDB chain IDs; _ means blank chain')
    return result


def pdb_residues(path):
    """Observed canonical residues, first model; no inferred missing residues/atoms."""
    result = {}; model_seen = False
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('MODEL'):
            if model_seen: break
            model_seen = True
        if line.startswith('ENDMDL'): break
        if line[:6] not in ('ATOM  ','HETATM') or len(line) < 54 or line[16] not in ' A1': continue
        aa = 'M' if line[17:20] == 'MSE' else THREE.get(line[17:20])
        if aa is None: continue
        key = (line[21], int(line[22:26]), line[26].strip())
        if key in result and result[key] != aa: raise ValueError('Ambiguous PDB residue identity')
        result[key] = aa
    if not result: raise ValueError('No observed canonical PDB residues')
    return result


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)): raise ValueError('CSV requires unique headers')
        if not {'id', 'task', 'mutations'} <= set(fields): raise ValueError('Required columns: id,task,mutations,input_path (or pdb_path),left,right')
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows): raise ValueError('Malformed CSV field count')
    ids = [r.get('id', '') for r in rows]
    if any(not value.strip() for value in ids) or len(ids) != len(set(ids)):
        raise ValueError('Every CSV row needs a unique nonempty id; repeated genotypes may have different IDs')
    return fields, rows


def prepare_row(row, base, residue_cache=None):
    base = Path(base)
    def resolve(value):
        p = Path(value)
        return p.resolve() if p.is_absolute() else (base/p).resolve()
    task = row['task'].strip()
    if task not in ('folding', 'binding'): raise ValueError('task must be folding or binding')
    name = row.get('input_path') or row.get('pdb_path')
    if not name: raise ValueError('Missing input_path or pdb_path')
    path = resolve(name)
    if not path.is_file(): raise ValueError('Input file is missing: '+str(path))
    kind = row.get('input_kind') or ('pdb' if path.suffix.lower() == '.pdb' else '')
    if kind not in ('pdb', 'rf14'): raise ValueError('input_kind must be pdb or rf14')
    numbering = row.get('numbering') or 'author'
    if numbering not in ('author', 'sequence'): raise ValueError('numbering must be author or sequence')
    left, right = chains(row.get('left') or 'A'), chains(row.get('right') or '')
    if not left or set(left) & set(right): raise ValueError('Partner groups must be nonempty and disjoint')
    if task == 'binding' and not right: raise ValueError('Binding requires left and right groups')
    if task == 'folding' and (len(left) != 1 or right): raise ValueError('Folding requires one physical chain in left and no right')
    reference = row.get('reference_sequence', '').strip()
    if kind == 'rf14' and (numbering != 'sequence' or not reference or task != 'folding'):
        raise ValueError('RF14 input requires folding, sequence numbering and reference_sequence')
    cache = residue_cache if residue_cache is not None else {}
    cache_key = (path,kind)
    if cache_key not in cache:
        cache[cache_key] = (digest(path), pdb_residues(path) if kind == 'pdb' else None)
    file_sha, residues = cache[cache_key]
    by_chain = {}
    if residues:
        for key, aa in residues.items(): by_chain.setdefault(key[0], []).append((key, aa))
        if not set(left+right) <= set(by_chain): raise ValueError('Requested chain absent from PDB')
        if reference and task == 'folding' and reference != ''.join(a for _, a in by_chain[left[0]]):
            raise ValueError('PDB sequence differs from reference_sequence; use original mapped input, do not shift indices')
    mutations = []
    for token in row['mutations'].split(';'):
        match = TOKEN.fullmatch(token.strip())
        if not match: raise ValueError('Mutations use A:K27R;B:S146R, optional author insertion code')
        chain, wt, number, insertion, mt = match.groups()
        chain = ' ' if chain == '_' else chain
        number = int(number)
        if chain not in left+right: raise ValueError('Mutation chain outside selected input groups')
        if numbering == 'sequence':
            if insertion or number < 1: raise ValueError('Sequence positions are one-based with no insertion code')
            index = number-1
            if kind == 'pdb':
                if index >= len(by_chain[chain]): raise ValueError('Sequence position out of range')
                key, observed = by_chain[chain][index]
                number, insertion = key[1:]
            else:
                if index >= len(reference): raise ValueError('Sequence position out of range')
                observed = reference[index]
        else:
            if kind != 'pdb': raise ValueError('Author numbering requires PDB')
            key = (chain, number, insertion)
            if key not in residues: raise ValueError('Author residue is missing from PDB')
            observed = residues[key]
            index = [k for k, _ in by_chain[chain]].index(key)
        if observed != wt: raise ValueError(f'WT mismatch: {token} observes {observed}')
        mutations.append(dict(chain=chain, number=number, insertion=insertion, wt=wt, mutant=mt, sequence_index=index))
    keys = [(v['chain'], v['number'], v['insertion']) for v in mutations]
    if len(keys) != len(set(keys)): raise ValueError('Duplicate declared mutation position')
    request = dict(id=row['id'], task=task, input_path=str(path), pdb_path=str(path) if kind == 'pdb' else None,
        input_kind=kind, input_sha256=file_sha, left=left, right=right, mutations=mutations,
        numbering='author' if kind == 'pdb' else 'sequence', input_numbering=numbering)
    if reference: request['reference_sequence'] = reference
    if row.get('context_path'):
        context_path = resolve(row['context_path'])
        context = json.loads(context_path.read_text(encoding='utf-8-sig'))
        if not isinstance(context,dict): raise ValueError('context_path must contain a JSON object')
        if 'rows' in context or 'labels' in context: raise ValueError('context_path must be label-free and omit rows')
        request.update(context_path=str(context_path), context_sha256=digest(context_path), paper_context=context)
    request['request_sha256'] = hashlib.sha256(canonical(request).encode()).hexdigest()
    return request
