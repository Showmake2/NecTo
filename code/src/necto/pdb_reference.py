from pathlib import Path
import torch
from proteinpotts.atoms import ATOM_NAMES,encode_sequence
from proteinpotts.upstream import load_upstream

def prepare_monomer(path, chain="A", topology="author"):
    """Single-chain RF14 parser; explicit topology prevents silently changing an experiment.

    The author mode preserves PDB gaps/insertion ordering as the atom-chemistry
    analyses do. The stability benchmark uses sequential topology instead.
    """
    item, metadata = load_complex_item(path, chain, "")
    if topology == "sequential":
        item["residue_idx"] = torch.arange(len(item["S"]))
        item["chain_idx"] = torch.ones(len(item["S"]),dtype=torch.long)
    elif topology != "author":
        raise ValueError("topology must be author or sequential")
    return item, metadata

def load_complex_item(path, left, right):
    load_upstream()
    from pottsenergy.ppi import load_complex
    structure = load_complex(path, left, right)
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
        if residue == 'MSE' and atom == 'SE':
            atom = 'SD'
        pair = (lookup[key], atom)
        if pair not in atoms or line[16] == ' ':
            atoms[pair] = [float(line[j:j + 8]) for j in [30, 38, 46]]
    length = len(structure.sequence)
    x = torch.zeros(length, 14, 3)
    observed = torch.zeros(length, 14, dtype=torch.bool)
    for i, aa in enumerate(structure.sequence):
        for j, atom in enumerate(ATOM_NAMES.get(aa, 'N CA C O').split()):
            if (i, atom) in atoms:
                coord = torch.tensor(atoms[i, atom])
                observed[i, j] = coord.isfinite().all()
                if observed[i, j]:
                    x[i, j] = coord
    backbone = torch.from_numpy(structure.coordinates.copy())
    x[:, :4] = backbone
    item = dict(X=backbone, X14=x, S=encode_sequence(structure.sequence), atom_mask=observed, mask=torch.from_numpy(structure.mask.copy()).bool(), chain_idx=torch.from_numpy(structure.chain_index.copy()), residue_idx=torch.from_numpy(structure.residue_index.copy()), partner=torch.from_numpy(structure.partner.copy()), chain_id=Path(path).stem + '_' + left + '_' + right)
    return (item, structure)
