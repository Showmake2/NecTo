"""Share the H30 atom head while learning four backbone roles."""

import torch
from torch import nn

from candidates.r2_atom_model_v1.atom_head import DirectAtomHead


BACKBONE_NAMES = ('N', 'CA', 'C', 'O')
BACKBONE_ELEMENT_IDS = (2, 1, 1, 3)
FIRST_BACKBONE_SLOT = 10


class BackboneAtomHead(DirectAtomHead):
    def __init__(self, hidden=320, width=128, *, seed=72001):
        super().__init__(hidden=hidden, width=width, seed=seed)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 1)
            self.backbone_role = nn.Embedding(len(BACKBONE_NAMES), self.role.embedding_dim, device='cpu')

    def forward_backbone(self, query_node, neighbor_node, atom_slot, local_displacement, distance):
        records = len(distance)
        if query_node.shape != (records, self.hidden) or neighbor_node.shape != (records, self.hidden):
            raise ValueError('Per-record backbone coupling nodes required')
        if local_displacement.shape != (records, 3) or atom_slot.shape != (records,):
            raise ValueError('Per-record backbone slots and target-frame coordinates required')
        role = atom_slot - FIRST_BACKBONE_SLOT
        if bool(((role < 0) | (role >= len(BACKBONE_NAMES))).any()):
            raise ValueError('Backbone coupling slots must be 10=N, 11=CA, 12=C, 13=O')
        if not bool(torch.isfinite(distance).all() and torch.isfinite(local_displacement).all()):
            raise ValueError('Finite backbone atom geometry required')
        element = atom_slot.new_tensor(BACKBONE_ELEMENT_IDS)[role]
        rbf = torch.exp(-((distance[:, None] - self.rbf_centers) / .75)**2)
        features = torch.cat((query_node.float(), neighbor_node.float(), self.element(element),
                              self.backbone_role(role), local_displacement.float() / 10, rbf.float()), -1)
        energy = self.mlp(features) @ self.gauge.T
        return energy * self.support(distance).to(energy.dtype)[:, None]
