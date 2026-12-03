"""RoseTTAFold atom14 ordering, NOT AlphaFold atom14 ordering (notably TRP).

Source: RosettaCommons/RoseTTAFold network/util.py, aa2long.
https://github.com/RosettaCommons/RoseTTAFold/blob/main/network/util.py
Only chemical atom-name definitions are transcribed; no upstream code is copied.
Elements 0/1/2/3/4 denote absent/C/N/O/S. Missing experimental atoms remain
separate from chemical nonexistence and from the training visibility mask.
"""
import torch

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
ATOM_NAMES = {
    "A": "N CA C O CB", "R": "N CA C O CB CG CD NE CZ NH1 NH2",
    "N": "N CA C O CB CG OD1 ND2", "D": "N CA C O CB CG OD1 OD2",
    "C": "N CA C O CB SG", "Q": "N CA C O CB CG CD OE1 NE2",
    "E": "N CA C O CB CG CD OE1 OE2", "G": "N CA C O",
    "H": "N CA C O CB CG ND1 CD2 CE1 NE2", "I": "N CA C O CB CG1 CG2 CD1",
    "L": "N CA C O CB CG CD1 CD2", "K": "N CA C O CB CG CD CE NZ",
    "M": "N CA C O CB CG SD CE", "F": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ",
    "P": "N CA C O CB CG CD", "S": "N CA C O CB OG",
    "T": "N CA C O CB OG1 CG2", "W": "N CA C O CB CG CD1 CD2 CE2 CE3 NE1 CZ2 CZ3 CH2",
    "Y": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH", "V": "N CA C O CB CG1 CG2",
    "X": "N CA C O",
}


def element_table():
    result = torch.zeros(21, 14, dtype=torch.long)
    for i, aa in enumerate(ALPHABET):
        for j, name in enumerate(ATOM_NAMES[aa].split()):
            result[i, j] = {"C": 1, "N": 2, "O": 3, "S": 4}[name[0]]
    return result


def encode_sequence(sequence):
    return torch.tensor([ALPHABET.find(a) if a in ALPHABET else 20 for a in sequence], dtype=torch.long)
