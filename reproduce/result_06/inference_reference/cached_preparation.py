"""Request-local exact-context preparation; original weights and scoring algebra.

No global/cross-request caches, search policy changes or reference access.
Cache full per-atom messages, not their reductions, to retain original reduction
axes. Hidden neighbors are removed BEFORE aggregation and normalization.
"""
import itertools
import numpy as np
import torch
from proteinpotts.data import collate, make_context, to_device
from proteinpotts.atoms import element_table
from proteinpotts.features import gather
from proteinpotts.upstream import load_upstream
from pottsenergy.graph import reciprocal_slot, edge_mask


class StructureCache:
    def __init__(self, model, item, device, atoms=True, batch_size=1):
        if model.training or torch.is_grad_enabled():
            raise ValueError("Evaluation under torch.inference_mode is required")
        self.model, self.item, self.device = model, item, device
        # Match the original GEMM batch shape, including its final short batch.
        # A batch-one cache can otherwise select a different FP32 GEMM kernel.
        self.batch = to_device(collate([item] * batch_size), device)
        # Unmasked geometry is used ONLY to prepare separable messages; never
        # passed through the encoder. make_context intentionally forbids empty
        # target sets, so form this private static view explicitly.
        batch = self.batch
        valid = batch["mask"].bool()
        sequence = torch.where(valid, batch["S"], torch.full_like(batch["S"], 20))
        elements = element_table().to(device)[sequence][..., 4:]
        xyz = batch["X14"][..., 4:, :]
        present = batch["atom_mask"][..., 4:].bool() & valid[..., None] & (elements > 0) & xyz.isfinite().all(-1)
        ctx = dict(backbone=batch["X"], valid=valid, residue_idx=batch["residue_idx"],
                   chain_idx=batch["chain_idx"],
                   sidechain_coordinates=torch.where(present[..., None], xyz, 0.),
                   atom_visible=present, elements=torch.where(present, elements, 0))
        if "site" in batch:
            ctx["site"] = batch["site"]
        base, arch = model.base, load_upstream()
        x, valid = ctx["backbone"], ctx["valid"].float()
        edges, self.neighbors = base.features(x, valid, ctx["residue_idx"], ctx["chain_idx"])
        self.edge_projection = base.W_e(edges)
        self.edge_dtype = edges.dtype
        self.reciprocal = reciprocal_slot(self.neighbors)
        self.keep = arch.coupling_support(
            x, self.neighbors, edge_mask(self.neighbors, self.reciprocal, valid),
            base.config.coupling_cutoff)
        self.attend = valid[..., None] * gather(valid, self.neighbors)
        self.edge_valid = ctx["valid"][:, :, None] & gather(ctx["valid"], self.neighbors)
        self.physics = None
        if base.physics_field is not None:
            site = ctx.get("site")
            if site is None:
                site = arch.site_descriptors(x, valid)
            self.physics = base.physics_field(site.to(edges.dtype)) * valid[..., None]
        self.atom_messages = self.atom_present = None
        cf = model.context_features
        if atoms and model.mode == "sidechain":
            frames = arch.residue_frames(x)
            xyz = gather(ctx["sidechain_coordinates"], self.neighbors)
            delta = xyz - x[:, :, None, 1, None, :]
            local = torch.einsum("blkac,blcd->blkad", delta, frames)
            distance = delta.square().sum(-1).clamp_min(1e-8).sqrt()
            present = (gather(ctx["atom_visible"], self.neighbors)
                       & self.edge_valid[..., None] & (distance < cf.cutoff))
            chemical = torch.nn.functional.one_hot(
                gather(ctx["elements"], self.neighbors), 5)[..., 1:].to(local.dtype)
            radial = torch.exp(-((distance[..., None] - cf.centers) / (cf.cutoff / 16)) ** 2)
            inp = torch.cat([local / cf.cutoff, radial, chemical], -1)
            inp = torch.where(present[..., None], inp, torch.zeros_like(inp))
            self.atom_messages = cf.atom_mlp(inp) * present[..., None]
            self.atom_present = present
        # The graph is immutable for this request; read it once for extraction plans.
        neighbor = self.neighbors[0].cpu().numpy()
        keep = self.keep[0].cpu().numpy()
        self.canonical = [(i, int(neighbor[i, e]), e)
                          for i in range(len(neighbor)) for e in range(neighbor.shape[1])
                          if keep[i, e] and i < neighbor[i, e]]
        self.incident = [[] for _ in range(len(neighbor))]
        for index, (left, right, _) in enumerate(self.canonical):
            self.incident[left].append(index)
            self.incident[right].append(index)
        self.native = item["S"].numpy().copy()

    @staticmethod
    def expand(value, size):
        if value.shape[0] == size:
            return value
        if value.shape[0] != 1:
            raise ValueError("Static cache must match the forward batch shape")
        return value.expand(size, *value.shape[1:])

    def context(self, sites):
        size = len(sites)
        batch = {k: self.expand(v, size) if isinstance(v, torch.Tensor) else v
                 for k, v in self.batch.items()}
        targets = torch.zeros_like(batch["mask"])
        for r, selected in enumerate(sites):
            targets[r, list(selected)] = True
        return make_context(batch, targets)

    def features(self, ctx, neighbors):
        cf, model = self.model.context_features, self.model
        if self.atom_messages is None:
            return cf(ctx, neighbors, model.mode)
        size, n, k = neighbors.shape
        node = ctx["backbone"].new_zeros(size, n, cf.sequence_node_output.out_features)
        edge = node.new_zeros(size, n, k, node.shape[-1])
        seq = cf.sequence_embedding(ctx["sequence"]) * ctx["visible"][..., None]
        other = gather(seq, neighbors)
        source = seq[:, :, None].expand(-1, -1, k, -1)
        node = node + cf.sequence_node_output(seq)
        edge = edge + cf.sequence_edge_output(torch.cat([source, other], -1))
        visible = gather(ctx["visible"], neighbors)
        present = self.expand(self.atom_present, size) & visible[..., None]
        messages = self.expand(self.atom_messages, size) * visible[..., None, None]
        count = present.sum(-1).clamp_min(1).sqrt()[..., None]
        edge = edge + cf.atom_edge_output(messages.sum(-2) / count)
        pooled = messages.sum((2, 3)) / present.sum((2, 3)).clamp_min(1).sqrt()[..., None]
        node = node + cf.atom_node_output(pooled)
        return node * ctx["valid"][..., None], edge * self.expand(self.edge_valid, size)[..., None]

    def forward(self, sites, full=False, hidden=False):
        ctx = self.context(sites)
        size = len(sites)
        base = self.model.base
        valid = ctx["valid"].float()
        neighbors = self.expand(self.neighbors, size)
        reciprocal = self.expand(self.reciprocal, size)
        keep = self.expand(self.keep, size)
        added_node, added_edge = self.features(ctx, neighbors)
        node = (base.node_init.to(self.edge_dtype)[None, None].expand(*valid.shape, -1)
                * valid[..., None] + added_node.to(self.edge_dtype))
        edge = self.expand(self.edge_projection, size) + added_edge.to(self.edge_dtype)
        for layer in base.layers:
            node, edge = layer(node, edge, neighbors, valid, self.expand(self.attend, size))
        field = base.field_head(node, valid)
        if self.physics is not None:
            field = field + self.expand(self.physics, size)
        output = dict(field=field, K=base.coupling_head.tables(edge, neighbors, reciprocal, keep),
                      E_idx=neighbors, slot=reciprocal, edge_keep=keep, mask=valid)
        # Keep the original conditional/regularizer computations for the initial
        # implementation, including PPI. Their removal is a separate optimization.
        fixed = base.pairwise_term(output, ctx["sequence"], ctx["visible"].float())
        targets = ctx["targets"]
        target_edges = keep & targets[..., None] & gather(targets, neighbors)
        result = dict(field=(field + fixed) * targets[..., None],
                      K=output["K"] * target_edges[..., None, None],
                      E_idx=neighbors, slot=reciprocal, edge_keep=target_edges,
                      mask=targets.float(), targets=targets, reg=base.reg_term(output))
        if full:
            result["full"] = output
        if hidden:
            result["hidden_nodes"] = node
        return result

    def extract_batch(self, sites, out, full, basis):
        """FP64 readout; one packed result transfer per batch (no atomics).

        Reduction grouping can differ from sequential NumPy accumulation by
        FP64 roundoff; this is explicitly checked, not claimed bitwise equal.
        """
        size, k = len(sites), len(sites[0])
        if any(len(s) != k for s in sites):
            raise ValueError("Group extraction batches by target count")
        plans = []
        for selected in sites:
            pos = {p: j for j, p in enumerate(selected)}
            edges = sorted({e for p in selected for e in self.incident[p]})
            plans.append([(l, r, e, pos.get(l, -1), pos.get(r, -1))
                          for l, r, e in (self.canonical[index] for index in edges)
                          if (l in pos or r in pos) if full or (l in pos and r in pos)])
        ne = max(1, max(map(len, plans)))
        plan = np.zeros((size, ne, 5), dtype=np.int64)
        active = np.zeros((size, ne), dtype=bool)
        plan[..., 3:] = -1
        for row, values in enumerate(plans):
            if values:
                plan[row, :len(values)] = values
                active[row, :len(values)] = True
        indices = torch.as_tensor(plan, device=self.device)
        valid = torch.as_tensor(active, device=self.device)
        rows = torch.arange(size, device=self.device)[:, None]
        left, right, slot, li, ri = indices.unbind(-1)
        coupling = out["K"][rows, left, slot].double()
        if full:
            rev = out["slot"][rows, left, slot]
            coupling = .5 * (coupling + out["K"][rows, right, rev].double().transpose(-1, -2))
        matrices = torch.einsum("ai,beij,cj->beac", basis, coupling, basis)
        selected = torch.as_tensor(sites, device=self.device)
        fields = out["field"][rows, selected].double()
        native = torch.as_tensor(self.native, device=self.device)
        # Canonical edges in precisely the original orientation. Only visible
        # endpoints are folded; target-target terms remain pair tables.
        if full:
            ml = matrices.gather(3, native[right][..., None, None].expand(-1, -1, 21, 1))[..., 0]
            mr = matrices.gather(2, native[left][..., None, None].expand(-1, -1, 1, 21))[:, :, 0]
            for j in range(k):
                contribution = torch.where(((li == j) & (ri < 0) & valid)[..., None], ml, 0.)
                contribution = contribution + torch.where(((ri == j) & (li < 0) & valid)[..., None], mr, 0.)
                fields[:, j] = fields[:, j] + contribution.sum(1)
        pair_ids = list(itertools.combinations(range(k), 2))
        pairs = []
        for i, j in pair_ids:
            mask = (li == i) & (ri == j) & valid
            pairs.append(torch.where(mask[..., None, None], matrices, 0.).sum(1))
        packed = torch.cat([fields.flatten(1)] + [p.flatten(1) for p in pairs], 1).cpu().numpy()
        results = []
        for row, selected in enumerate(sites):
            nfield = k * 21
            present_pairs = [(l, r) for _, _, _, l, r in plans[row] if l >= 0 and r >= 0]
            result_pairs = []
            for i, j in present_pairs:
                z = pair_ids.index((i, j))
                result_pairs.append((i, j, packed[row, nfield + z * 441:nfield + (z + 1) * 441].reshape(21, 21).copy()))
            results.append(dict(sites=tuple(selected), native=self.native[list(selected)].copy(),
                                fields=packed[row, :nfield].reshape(k, 21).copy(), pairs=result_pairs))
        return results


def evaluator_class(benchmark):
    class CachedEvaluator(benchmark.Evaluator):
        def __init__(self, engine, item, task, atoms=True, batch_readout=True):
            super().__init__(engine, item, task)
            self.structures = {}
            self.atoms, self.batch_readout = atoms, batch_readout

        def ensure(self, sets):
            sets = sorted(set(tuple(sorted(s)) for s in sets if len(s)))
            groups = {"complex": sets}
            if self.task == "ppi":
                for p in (0, 1):
                    ids = (self.item["partner"] == p).nonzero().flatten().tolist()
                    inverse = {g: i for i, g in enumerate(ids)}
                    groups["p" + str(p)] = sorted({tuple(inverse[i] for i in s if i in inverse) for s in sets} - {()})
            for unit, requested in groups.items():
                needed = [s for s in requested if (unit, s) not in self.cache]
                if not needed:
                    continue
                item = self.units[unit]
                bsz = max(1, min(8, 2048 // len(item["S"])))
                # Preserve original context order and FP32 batch boundaries.
                for begin in range(0, len(needed), bsz):
                    part = needed[begin:begin + bsz]
                    cache_key = unit, len(part)
                    if cache_key not in self.structures:
                        self.structures[cache_key] = StructureCache(
                            self.model, item, self.device, self.atoms, batch_size=len(part))
                    structure = self.structures[cache_key]
                    full = self.task == "ppi"
                    outputs = structure.forward(part, full=full)
                    out = outputs["full"] if full else outputs
                    self.count += len(part)
                    if self.batch_readout:
                        basis = (torch.as_tensor(self.basis, device=self.device) if full
                                 else self.model.base.gauge.Q.double())
                        tables = [None] * len(part)
                        for k in sorted({len(s) for s in part}):
                            ids = [i for i, s in enumerate(part) if len(s) == k]
                            subset = {name: value[ids] for name, value in out.items()
                                      if isinstance(value, torch.Tensor) and value.ndim > 0}
                            values = structure.extract_batch([part[i] for i in ids], subset, full, basis)
                            for i, table in zip(ids, values):
                                tables[i] = table
                    else:
                        tables = [self.extract(item, s, out, row, full) for row, s in enumerate(part)]
                    for s, table in zip(part, tables):
                        self.cache[unit, s] = table
    return CachedEvaluator
