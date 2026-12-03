"""NecTo protein-only adapter v1. Raw reader is immutable; no common_anchor call.

Backbone order is N,CA,C,O. Native identities, raw atom arrays, source indices and
provenance never enter encoder inputs. Output atom14 contains observed atoms only;
unknown residues retain observed backbone but no sidechain and cannot be targets.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.util
from collections import OrderedDict
from pathlib import Path
import numpy as np

SCHEMA = 'NecTo_protein_adapter_v1'
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
MASK, UNK = 22, 21
BB = ('N', 'CA', 'C', 'O')
SIDECHAIN = {
 'A':'CB', 'C':'CB SG', 'D':'CB CG OD1 OD2', 'E':'CB CG CD OE1 OE2',
 'F':'CB CG CD1 CD2 CE1 CE2 CZ', 'G':'', 'H':'CB CG ND1 CD2 CE1 NE2',
 'I':'CB CG1 CG2 CD1', 'K':'CB CG CD CE NZ', 'L':'CB CG CD1 CD2',
 'M':'CB CG SD CE', 'N':'CB CG OD1 ND2', 'P':'CB CG CD',
 'Q':'CB CG CD OE1 NE2', 'R':'CB CG CD NE CZ NH1 NH2',
 'S':'CB OG', 'T':'CB OG1 CG2', 'V':'CB CG1 CG2',
 'W':'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2', 'Y':'CB CG CD1 CD2 CE1 CE2 CZ OH',
}
ATOM14_NAMES = {aa: BB + tuple(SIDECHAIN[aa].split()) for aa in ALPHABET}
INPUT_FIELDS = frozenset(('sequence', 'node_mask', 'target_mask', 'backbone_xyz',
 'backbone_mask', 'chain_idx', 'residue_idx', 'peptide_edge_index', 'atom14_xyz',
 'atom14_mask', 'atom14_z', 'atom14_charge', 'atom14_charge_known',
 'atom14_aromatic', 'atom14_aromatic_known'))
READER_SHA256 = '657c64ed6d59b6c358f17234dab549b2d8c56af9f955e075cd3192b05fdd321a'


class AdapterError(ValueError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load_reader(path, expected_sha=READER_SHA256):
    if sha256_file(path) != expected_sha:
        raise AdapterError('Frozen raw reader SHA differs')
    spec = importlib.util.spec_from_file_location('NecTo_frozen_raw_reader', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RawRecordLoader:
    """Reuse raw normalization/shared-assembly/SHA handling without eager manifests.

    __getitem__ is the frozen reader method. No masking API is called. The one-row
    object is deliberately constructed without JointDataset.__init__ (which loads
    an entire JSONL). Verified-file witnesses are bounded, never unverified reads.
    """
    def __init__(self, reader, manifest_path):
        self.reader = reader
        self.dataset = reader.JointDataset.__new__(reader.JointDataset)
        ds = self.dataset
        ds.manifest_path = Path(manifest_path).resolve()
        ds.base_dir = ds.manifest_path.parent
        ds.rows, ds.include_atoms, ds.verify, ds.cache_size = [], True, 'once', 0
        ds._verified, ds._cache = {}, OrderedDict()

    def read(self, row):
        for field in ('sample_id', 'bundle_path', 'bundle_sha256', 'source', 'split', 'group_id'):
            if row.get(field) in (None, ''):
                raise AdapterError('Missing raw manifest field: ' + field)
        if row['split'] not in ('train', 'validation'):
            raise AdapterError('Only original train/validation accepted')
        self.dataset.rows = [row]
        if len(self.dataset._verified) > 1024:
            self.dataset._verified.clear()
        return self.dataset[0]


def _frame_valid(backbone, observed, epsilon=1e-6):
    xyz = np.asarray(backbone, dtype=np.float64)
    a, b = xyz[:, 0] - xyz[:, 1], xyz[:, 2] - xyz[:, 1]
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    sine = np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(la * lb, 1e-30)
    return observed.all(axis=1) & np.isfinite(xyz).all(axis=(1, 2)) & (la > epsilon) & (lb > epsilon) & (sine > epsilon)


def protein_nodes_and_eligible(sample):
    nodes = np.flatnonzero(np.asarray(sample['node_kind']) == 0)
    labels = np.asarray(sample['labels'])[nodes]
    good_bb = _frame_valid(np.asarray(sample['backbone_xyz'])[nodes], np.asarray(sample['backbone_mask'])[nodes])
    eligible = np.asarray(sample['loss_mask'])[nodes] & (labels >= 0) & (labels < 20) & good_bb
    return nodes, eligible, good_bb


def adapt(sample, target_nodes):
    """target_nodes are original raw protein node indices; returned targets are separate.

    Nonfinite/missing/degenerate backbone means node_mask=False, never fabricated.
    Requested invalid target fails closed. Invalid context nodes remain in topology
    with node_mask=False and no atom endpoints; downstream must honor node_mask.
    """
    nodes, eligible, good_bb = protein_nodes_and_eligible(sample)
    if not len(nodes):
        raise AdapterError('No protein nodes')
    requested = np.asarray(target_nodes)
    if requested.ndim != 1 or requested.dtype.kind not in 'iu':
        raise AdapterError('target_nodes must be one-dimensional integer raw indices')
    if len(np.unique(requested)) != len(requested):
        raise AdapterError('Duplicate target node')
    lookup = {int(old): new for new, old in enumerate(nodes)}
    if any(int(t) not in lookup for t in requested):
        raise AdapterError('Target is not a protein node')
    target = np.zeros(len(nodes), bool)
    for t in requested:
        target[lookup[int(t)]] = True
    if np.any(target & ~eligible):
        raise AdapterError('Target has unknown label, disabled loss or invalid backbone/frame')
    labels = np.asarray(sample['labels'])[nodes].copy()
    sequence = np.where((labels >= 0) & (labels < 20), labels, UNK).astype(np.int16)
    sequence[target] = MASK
    backbone = np.asarray(sample['backbone_xyz'])[nodes].copy()
    backbone_mask = np.asarray(sample['backbone_mask'])[nodes].copy()
    backbone[~backbone_mask] = 0
    n = len(nodes)
    xyz = np.zeros((n, 14, 3), np.float32)
    mask = np.zeros((n, 14), bool)
    z = np.zeros((n, 14), np.int16)
    charge = np.zeros((n, 14), np.int16)
    charge_known = np.zeros((n, 14), bool)
    aromatic, aromatic_known = np.zeros((n, 14), bool), np.zeros((n, 14), bool)
    # Common observed backbone is independent of target native AA and raw atoms.
    xyz[:, :4] = backbone
    mask[:, :4] = backbone_mask & good_bb[:, None]
    z[:, :4] = np.where(mask[:, :4], np.array([7, 6, 6, 8]), 0)
    unknown_sc_removed = terminal_oxt_removed = 0
    atom_node = np.asarray(sample['atom_node'])
    observed = np.asarray(sample['atom_observed_mask'])
    atom_names = np.asarray(sample['atom_name']).astype('U')
    seen = set()
    for atom in np.flatnonzero(observed):
        old = int(atom_node[atom])
        new = lookup.get(old)
        # Crucially do not inspect or infer any target sidechain attributes.
        if new is None or target[new] or not good_bb[new]:
            continue
        name = str(atom_names[atom]).strip().upper()
        if not name:
            raise AdapterError('Observed visible protein atom has no reliable atom_name')
        if (new, name) in seen:
            raise AdapterError('Duplicate visible atom name at one node: ' + name)
        seen.add((new, name))
        if name in BB:
            slot = BB.index(name)
            if int(sample['atom_z'][atom]) != (7, 6, 6, 8)[slot] or not np.allclose(sample['atom_xyz'][atom], backbone[new, slot], atol=1e-3, rtol=0):
                raise AdapterError('Raw named backbone contradicts observed backbone array')
            continue
        if name == 'OXT':
            terminal_oxt_removed += 1
            continue
        if labels[new] < 0:
            unknown_sc_removed += 1
            continue
        names = ATOM14_NAMES[ALPHABET[int(labels[new])]]
        if name not in names:
            raise AdapterError('Visible atom name not in standard-AA atom14 template: ' + name)
        slot = names.index(name)
        expected_z = {'N': 7, 'O': 8, 'S': 16, 'C': 6}[name[0]]
        if int(sample['atom_z'][atom]) != expected_z or not np.isfinite(sample['atom_xyz'][atom]).all():
            raise AdapterError('Visible atom element/coordinate inconsistent with name')
        xyz[new, slot], mask[new, slot], z[new, slot] = sample['atom_xyz'][atom], True, expected_z
        for dest, source in ((charge, 'atom_formal_charge'), (charge_known, 'atom_charge_known'),
                             (aromatic, 'atom_aromatic'), (aromatic_known, 'atom_aromatic_known')):
            dest[new, slot] = sample[source][atom]
    xyz[~mask] = 0
    chain = np.asarray(sample['chain_idx'])[nodes].copy()
    residue = np.asarray(sample['residue_idx'])[nodes].copy()
    peptide = np.asarray(sample['peptide_edge_index'])
    edges = [(lookup[int(a)], lookup[int(b)]) for a, b in peptide
             if int(a) in lookup and int(b) in lookup and good_bb[lookup[int(a)]] and good_bb[lookup[int(b)]]]
    inputs = dict(sequence=sequence, node_mask=good_bb.copy(), target_mask=target,
        backbone_xyz=backbone, backbone_mask=backbone_mask, chain_idx=chain,
        residue_idx=residue, peptide_edge_index=np.asarray(edges, np.int64).reshape(-1, 2),
        atom14_xyz=xyz, atom14_mask=mask, atom14_z=z, atom14_charge=charge,
        atom14_charge_known=charge_known, atom14_aromatic=aromatic,
        atom14_aromatic_known=aromatic_known)
    supervision = np.full(n, -1, np.int16)
    supervision[target] = labels[target]
    audit = dict(protein_nodes=n, eligible_targets=int(eligible.sum()),
        invalid_backbone_nodes=int((~good_bb).sum()), removed_nonprotein_nodes=int(len(sample['labels'])-n),
        unknown_nodes=int((labels < 0).sum()), unknown_sidechain_atoms_removed=unknown_sc_removed,
        terminal_oxt_removed=terminal_oxt_removed, visible_sidechain_atoms=int(mask[:, 4:].sum()))
    return dict(schema=SCHEMA, inputs=inputs, targets=supervision,
                target_mask=target.copy(), eligible_target_mask=eligible,
                provenance=copy.deepcopy(sample.get('metadata', {})),
                raw_protein_node_indices=nodes, audit=audit)


def assert_same_inputs(a, b):
    if set(a) != INPUT_FIELDS or set(b) != INPUT_FIELDS:
        raise AdapterError('Encoder input allowlist differs')
    for key in INPUT_FIELDS:
        if not np.array_equal(a[key], b[key]):
            raise AdapterError('Target poisoning or permutation changed inputs: ' + key)


def qa_record(sample):
    """Real sample tests; poison labels/SC, permute atom order, reject bad frame."""
    nodes, eligible, _ = protein_nodes_and_eligible(sample)
    targets = nodes[np.flatnonzero(eligible)[:3]].astype(np.int64)
    if not len(targets):
        raise AdapterError('No valid standard-AA target for physical QA')
    original = adapt(sample, targets)
    poisoned = copy.deepcopy(sample)
    poisoned['labels'][targets] = (poisoned['labels'][targets] + 7) % 20
    own = np.isin(poisoned['atom_node'], targets)
    poisoned['atom_xyz'][own] = np.nan
    poisoned['atom_z'][own] = 118
    poisoned['atom_name'][own] = 'XX'
    for field in ('atom_formal_charge', 'atom_charge_known', 'atom_aromatic', 'atom_aromatic_known'):
        poisoned[field][own] = 1
    poisoned['metadata'] = {'private_native_atom_count': 9999}
    assert_same_inputs(original['inputs'], adapt(poisoned, targets)['inputs'])
    permuted = copy.deepcopy(sample)
    for key in ('atom_xyz', 'atom_z', 'atom_node', 'atom_name', 'atom_formal_charge',
                'atom_charge_known', 'atom_aromatic', 'atom_aromatic_known', 'atom_observed_mask'):
        permuted[key] = permuted[key][::-1].copy()
    # Adapter intentionally reads no raw bonds; changing their indices cannot leak.
    assert_same_inputs(original['inputs'], adapt(permuted, targets)['inputs'])
    for mode in ('missing', 'degenerate'):
        bad = copy.deepcopy(sample)
        if mode == 'missing':
            bad['backbone_mask'][targets[0], 0] = False
        else:
            bad['backbone_xyz'][targets[0], 0] = bad['backbone_xyz'][targets[0], 1]
        try:
            adapt(bad, targets)
        except AdapterError:
            pass
        else:
            raise AdapterError('Invalid target backbone was accepted: ' + mode)
    if np.any(original['inputs']['atom14_mask'][original['target_mask'], 4:]):
        raise AdapterError('Target sidechain remained visible')
    if not np.array_equal(original['inputs']['backbone_xyz'][original['target_mask']], sample['backbone_xyz'][targets]):
        raise AdapterError('Allowed target backbone was not preserved')
    return dict(state='complete', targets=len(targets), tests=['identity_SC_poison',
        'atom_permutation', 'missing_backbone_rejected', 'degenerate_backbone_rejected',
        'target_backbone_preserved', 'all_target_sidechains_removed'])
