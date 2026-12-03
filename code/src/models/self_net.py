"""Independent self branch: fixed AA descriptors/graphs + audited site only."""
import torch
from torch import nn


class DescriptorEncoder(nn.Module):
    def __init__(self, descriptors, width=64):
        super().__init__()
        if descriptors.shape != (20, 2):
            raise ValueError("expected old standardized hydrophobicity/volume [20,2]")
        self.register_buffer("descriptors", descriptors.detach().float().clone())
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self):
        return self.net(self.descriptors)


class GraphChemEnc(nn.Module):
    """Distance/chemical graph encoder; no AA IDs, names or preparation energies.

    Raw graphs are immutable buffers. Trainable outputs recompute each forward.
    Common latent width64; 2 shared message updates, invariant atom pooling.
    """
    def __init__(self, graphs, width=64):
        super().__init__()
        if len(graphs) != 20:
            raise ValueError("20 pinned monomer graphs required")
        for i, graph in enumerate(graphs):
            if graph["x"].shape[-1] != 29 or graph["edge_attr"].shape[-1] != 23:
                raise ValueError("monomer_interface feature contract mismatch")
            for key in ("x", "edge_index", "edge_attr"):
                self.register_buffer(f"g{i}_{key}", graph[key].detach().clone())
        self.node_in = nn.Linear(29, width)
        self.message = nn.ModuleList([nn.Sequential(nn.Linear(2 * width + 23, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(2)])
        self.update = nn.ModuleList([nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(2)])
        self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self):
        pooled = []
        for i in range(20):
            x = getattr(self, f"g{i}_x").float()
            source, dest = getattr(self, f"g{i}_edge_index")
            attr = getattr(self, f"g{i}_edge_attr").float()
            state = self.node_in(x)
            for message, update in zip(self.message, self.update):
                values = message(torch.cat((state[source], state[dest], attr), dim=-1))
                total = torch.zeros_like(state).index_add(0, dest, values)
                degree = torch.zeros(len(state), device=state.device).index_add(0, dest, torch.ones(len(dest), device=state.device))
                total = total / degree.clamp_min(1).sqrt()[:, None]
                state = state + update(torch.cat((state, total), dim=-1))
            pooled.append(self.output(state.sum(0) / len(state) ** 0.5))
        return torch.stack(pooled)


class SelfNet(nn.Module):
    def __init__(self, aa_encoder, width=64):
        super().__init__()
        self.aa_encoder = aa_encoder
        self.fusion = nn.Sequential(nn.Linear(width + 13, 128), nn.SiLU(),
                                    nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.bias = nn.Parameter(torch.zeros(20))

    def forward(self, site):
        if site.shape[-1] != 13:
            raise ValueError("SelfNet only accepts 13 declared site descriptors")
        z = self.aa_encoder()  # once per forward, shared for all sites/batch
        shape = site.shape[:-1]
        chemistry = z.expand(*shape, 20, z.shape[-1])
        environment = site[..., None, :].expand(*shape, 20, 13)
        return self.fusion(torch.cat((chemistry, environment), dim=-1)).squeeze(-1) + self.bias
