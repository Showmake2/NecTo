"""Metadata-only helpers for frozen BB150k self export; no plotting."""
import math


AA = 'ACDEFGHIKLMNPQRSTVWY'


def cluster_components(records):
    identifiers = [str(row['input_id']) for row in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Duplicate panel input_id')
    parent = {key: key for key in identifiers}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def join(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b, key=int)] = min(a, b, key=int)
    owners = {}
    for row in records:
        key = str(row['input_id'])
        if not row.get('clusters70'):
            raise ValueError('Empty original cluster membership')
        for cluster in row['clusters70']:
            label = str(cluster)
            if label in owners:
                join(key, owners[label])
            else:
                owners[label] = key
    groups = {}
    for key in identifiers:
        groups.setdefault(find(key), []).append(key)
    mapping = {}
    for members in groups.values():
        name = 'c70cc:' + min(members, key=int)
        mapping.update({key: name for key in members})
    return mapping


def backbone_class(phi_rad, psi_rad):
    """Inclusive broad Ramachandran regions; these are not DSSP assignments."""
    if phi_rad is None or psi_rad is None:
        return 'missing'
    phi, psi = math.degrees(phi_rad), math.degrees(psi_rad)
    if -100 <= phi <= -30 and -80 <= psi <= -5:
        return 'alpha_like'
    if -180 <= phi <= -60 and (90 <= psi <= 180 or -180 <= psi <= -150):
        return 'beta_like'
    if phi > 0:
        return 'positive_phi'
    return 'other'


def chain_identity(raw, position):
    index = int(raw['chain_idx'][position])
    mapping = raw.get('chain_id_map')
    if not isinstance(mapping, dict):
        raise ValueError('Owning chain_id_map absent/non-dict')
    if str(index) in mapping:
        chain = mapping[str(index)]
    elif index in mapping:
        chain = mapping[index]
    else:
        raise ValueError('No owning chain identity for chain index '+str(index))
    insertions = raw.get('insertion_code')
    if not isinstance(insertions, (list, tuple)) or len(insertions) != len(raw['seq']):
        raise ValueError('Owning insertion_code inventory absent/differs')
    return index, str(chain), int(raw['residue_idx'][position]), str(insertions[position])


def backbone_angles(torch, raw, valid, minimum_peptide=0.8, maximum_peptide=1.8):
    """Independent analysis angles, honoring author topology and peptide distance.

    The frozen model's site descriptors are NOT replaced by these angles.
    chain_breaks[i] is the owning discontinuity between i-1 and i.
    """
    xyz = raw['xyz'][:, :4].double()
    n = len(xyz)
    chain = raw['chain_idx'].long()
    breaks = raw['chain_breaks'].bool()
    if breaks.shape != (n,):
        raise ValueError('Expected owning chain_breaks[L]')
    links = torch.zeros(max(n - 1, 0), dtype=torch.bool)
    if n > 1:
        distance = (xyz[:-1, 2] - xyz[1:, 0]).norm(dim=-1)
        links = (valid[:-1] & valid[1:] & (chain[:-1] == chain[1:]) & ~breaks[1:]
                 & torch.isfinite(distance) & (distance >= minimum_peptide)
                 & (distance <= maximum_peptide))
    def angle(points):
        p0, p1, p2, p3 = points
        b0, b1, b2 = -(p1 - p0), p2 - p1, p3 - p2
        norm = b1.norm(dim=-1, keepdim=True)
        unit = b1 / norm.clamp_min(1e-30)
        v = b0 - (b0 * unit).sum(-1, keepdim=True) * unit
        w = b2 - (b2 * unit).sum(-1, keepdim=True) * unit
        permitted = (torch.isfinite(torch.stack(points)).all(dim=0).all(-1)
                     & (norm[:, 0] > 1e-8) & (v.norm(dim=-1) > 1e-8) & (w.norm(dim=-1) > 1e-8))
        radians = torch.atan2((torch.cross(unit, v, dim=-1) * w).sum(-1), (v * w).sum(-1))
        return radians, permitted
    phi, psi = [None] * n, [None] * n
    if n > 1:
        pa, pv = angle((xyz[:-1, 2], xyz[1:, 0], xyz[1:, 1], xyz[1:, 2]))
        sa, sv = angle((xyz[:-1, 0], xyz[:-1, 1], xyz[:-1, 2], xyz[1:, 0]))
        for i in range(n - 1):
            if bool(links[i] & pv[i]):
                phi[i + 1] = float(pa[i])
            if bool(links[i] & sv[i]):
                psi[i] = float(sa[i])
    return phi, psi
