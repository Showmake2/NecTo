from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import torch
ALPHABET = 'ACDEFGHIKLMNPQRSTVWYX'
AA_INDEX = {aa: i for i, aa in enumerate(ALPHABET)}
BACKBONE = ('N', 'CA', 'C', 'O')
THREE_TO_ONE = dict(zip(('ALA', 'CYS', 'ASP', 'GLU', 'PHE', 'GLY', 'HIS', 'ILE', 'LYS', 'LEU', 'MET', 'ASN', 'PRO', 'GLN', 'ARG', 'SER', 'THR', 'VAL', 'TRP', 'TYR'), ALPHABET[:20]))
THREE_TO_ONE['MSE'] = 'M'
MUTATION = re.compile('^([ACDEFGHIKLMNPQRSTVWY])([A-Za-z0-9])(-?\\d+)([A-Za-z]?)([ACDEFGHIKLMNPQRSTVWY])$')
NUMBER = re.compile('^[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?$')

@dataclass(frozen=True)
class ComplexStructure:
    coordinates: np.ndarray
    mask: np.ndarray
    sequence: str
    chain_index: np.ndarray
    residue_index: np.ndarray
    partner: np.ndarray
    residue_ids: tuple[tuple[str, int, str], ...]
    left_chains: str
    right_chains: str

    @property
    def native(self):
        return np.array([AA_INDEX[x] for x in self.sequence], dtype=np.int64)

    def tensors(self, device='cpu'):
        return (torch.as_tensor(self.coordinates, device=device)[None], torch.as_tensor(self.mask, device=device)[None], torch.as_tensor(self.residue_index, device=device)[None], torch.as_tensor(self.chain_index, device=device)[None])

    def subunit(self, partner):
        ids = np.flatnonzero(self.partner == partner)
        return (ComplexStructure(self.coordinates[ids], self.mask[ids], ''.join((self.sequence[i] for i in ids)), self.chain_index[ids], self.residue_index[ids], self.partner[ids], tuple((self.residue_ids[i] for i in ids)), self.left_chains, self.right_chains), ids)

def load_complex(path: str | Path, left_chains: str, right_chains: str) -> ComplexStructure:
    """Keep first-model backbone residues, explicit chain IDs and PDB numbering.

    Incomplete residues remain in the positional mapping with mask=0. Only
    blank/A alternate locations are used; mutation sites must be complete.
    """
    left, right = (list(left_chains), list(right_chains))
    if not left or len(set(left + right)) != len(left + right):
        raise ValueError('selected chain lists must contain a left chain and be disjoint and unique')
    selected = left + right
    residues, names = ({}, {})
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.startswith('ENDMDL'):
            break
        if not line.startswith(('ATOM  ', 'HETATM')) or len(line) < 54:
            continue
        chain = line[21]
        if chain not in selected or line[16] not in (' ', 'A'):
            continue
        atom, residue = (line[12:16].strip(), line[17:20].strip().upper())
        if atom not in BACKBONE or (line.startswith('HETATM') and residue != 'MSE'):
            continue
        key = (chain, int(line[22:26]), line[26].strip())
        names[key] = THREE_TO_ONE.get(residue, 'X')
        residues.setdefault(key, {})
        if atom not in residues[key] or line[16] == ' ':
            residues[key][atom] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    keys = [key for chain in selected for key in residues if key[0] == chain]
    if any((not any((key[0] == chain for key in keys)) for chain in selected)):
        raise ValueError('one or more requested chains have no backbone records')
    xyz = np.zeros((len(keys), 4, 3), dtype=np.float32)
    mask = np.zeros(len(keys), dtype=np.float32)
    chain_index, residue_index, partner = ([], [], [])
    last_number = {}
    for i, key in enumerate(keys):
        chain, number, _ = key
        atoms = residues[key]
        if all((atom in atoms for atom in BACKBONE)):
            xyz[i] = [atoms[atom] for atom in BACKBONE]
            mask[i] = float(np.isfinite(xyz[i]).all())
        index = selected.index(chain) + 1
        position = max(number, last_number.get(chain, number - 1) + 1)
        last_number[chain] = position
        chain_index.append(index)
        residue_index.append(position + 10000 * index)
        partner.append(0 if chain in left else 1)
    if not mask.any():
        raise ValueError('complex has no complete backbone residues')
    return ComplexStructure(xyz, mask, ''.join((names[key] for key in keys)), np.array(chain_index, dtype=np.int64), np.array(residue_index, dtype=np.int64), np.array(partner, dtype=np.int64), tuple(keys), left_chains, right_chains)

def map_mutations(structure: ComplexStructure, mutation: str) -> dict[int, int]:
    lookup = {key: i for i, key in enumerate(structure.residue_ids)}
    changes = {}
    for raw in str(mutation).split(','):
        match = MUTATION.fullmatch(raw.strip())
        if match is None:
            raise ValueError(f'invalid mutation token: {raw}')
        wt, chain, number, insertion, mutant = match.groups()
        key = (chain, int(number), insertion)
        if key not in lookup:
            raise ValueError(f'mutation residue absent: {raw}')
        site = lookup[key]
        if structure.mask[site] == 0:
            raise ValueError(f'incomplete mutation backbone: {raw}')
        if structure.sequence[site] != wt:
            raise ValueError(f'WT identity mismatch: {raw}')
        if site in changes:
            raise ValueError(f'duplicate mutation site: {raw}')
        changes[site] = AA_INDEX[mutant]
    return changes
