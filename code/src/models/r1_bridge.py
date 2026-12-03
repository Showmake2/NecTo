"""NecTo R1 native20 bridge: independent self + OLD residue coupling.

This is NOT the R2 atom head. Compatibility tables use an explicitly rebuilt
20-state Helmert gauge (19 reduced axes), and return E=-compatibility.
"""
import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .self_net import DescriptorEncoder, GraphChemEnc, SelfNet
from .geometry import R_REF, SOLVENT_PROBE, site_accessibility
from .common_graph import features_on_common_graph

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


def _gather(values, neighbors):
    return values[torch.arange(len(values), device=neighbors.device)[:, None, None], neighbors]


class Field20(nn.Module):
    def __init__(self, old, gauge):
        super().__init__()
        self.gauge = gauge
        self.net = copy.deepcopy(old.net)
        previous = old.net[-1]
        with torch.random.fork_rng(devices=[]):
            final = nn.Linear(previous.in_features, 19, bias=previous.bias is not None).to(previous.weight)
        with torch.no_grad():
            final.weight.copy_(previous.weight[:19])
            if final.bias is not None:
                final.bias.copy_(previous.bias[:19])
        self.net[-1] = final

    def forward(self, node, valid):
        return self.gauge.lift_field(self.net(node.float())) * valid[..., None]


class Physics20(nn.Module):
    def __init__(self, old):
        super().__init__()
        self.register_buffer("hydro", old.hydro[:20].clone())
        self.register_buffer("volume", old.volume[:20].clone())
        self.scale = nn.Parameter(old.scale.detach().clone())

    def forward(self, site):
        return self.scale[0] * self.hydro * site[..., 4, None] + self.scale[1] * self.volume * site[..., 1, None]


class Coupling20(nn.Module):
    def __init__(self, old, gauge):
        super().__init__()
        self.gauge = gauge
        self.rank, self.d_aa = old.rank, old.d_aa
        self.embedding = nn.Parameter(old.embedding[:19].detach().clone())
        self.left, self.right = copy.deepcopy(old.left), copy.deepcopy(old.right)

    def tables(self, edge, neighbors, reciprocal, keep):
        from pottsenergy.graph import gather_reverse
        shape = (*edge.shape[:3], self.rank, self.d_aa)
        left = torch.einsum("ad,blkrd->blkra", self.embedding.float(), self.left(edge.float()).view(shape))
        right = torch.einsum("ad,blkrd->blkra", self.embedding.float(), self.right(edge.float()).view(shape))
        reduced = torch.einsum("blkra,blkrc->blkac", left, right) / math.sqrt(self.rank)
        reverse = gather_reverse(reduced, neighbors, reciprocal, keep)
        return 0.5 * (reduced + reverse.transpose(-1, -2)) * keep[..., None, None]


def _environment_atoms(context):
    """Audited full target-free backbone + observed visible side-chain atoms.

    Radius table v1: C1.70 N1.55 O1.52 S1.80 A; IDs 1/2/3/4 were
    checked against owning proteinpotts.atoms.element_table.
    Unknown/padded element0 is never an occluder.
    """
    backbone = context["backbone"].float()
    b, l = backbone.shape[:2]
    main = backbone.reshape(b, l * 4, 3)
    main_visible = context["valid"][..., None].expand(-1, -1, 4).reshape(b, -1)
    radii = backbone.new_tensor([1.55, 1.70, 1.70, 1.52]).repeat(l)[None].expand(b, -1)
    sc = context["sidechain_coordinates"].float().reshape(b, -1, 3)
    types = context["elements"]
    if bool(((types < 0) | (types > 4)).any()):
        raise ValueError("unrecognized side-chain element ID")
    sc_radius = backbone.new_tensor([0., 1.70, 1.55, 1.52, 1.80])[types].reshape(b, -1)
    sc_visible = context["atom_visible"].reshape(b, -1)
    return torch.cat((main, sc), 1), torch.cat((radii, sc_radius), 1), torch.cat((main_visible, sc_visible), 1)


class R1Bridge(nn.Module):
    """Build from one canonical initial model; shared trunk values deep-copy.

    Caller must supply an already audited protein adapter context. H10/H20/H30
    remove old field/physics heads altogether, so no unused free-h parameters
    remain in their optimizers. Forward is FP32 reference, no AMP/TF32 policy
    changes hidden inside the module.
    """
    def __init__(self, initial_context_model, variant, *, monomer_graphs=None, seed=42):
        super().__init__()
        from proteinpotts.upstream import load_upstream
        from pottsenergy.gauge import ZeroSumGauge
        if variant not in ("H00", "H10", "H20", "H30"):
            raise ValueError("unknown R1 variant")
        cfg = initial_context_model.base.config
        if (cfg.hidden_dim, cfg.n_layers, cfg.rank, cfg.k_neighbors) != (320, 4, 12, 48):
            raise ValueError("R1 requires frozen 320x4/rank12/k48 trunk")
        if cfg.augment_eps != 0:
            raise ValueError("apply noise exactly once through noisy_context")
        self.variant = variant
        self.mode = initial_context_model.mode
        self.base = copy.deepcopy(initial_context_model.base)
        self.context_features = copy.deepcopy(initial_context_model.context_features)
        old = initial_context_model.base
        self.base.gauge = ZeroSumGauge(vocab=20).to(old.node_init.device)
        self.base.coupling_head = Coupling20(old.coupling_head, self.base.gauge)
        self.base.field_head = Field20(old.field_head, self.base.gauge) if variant == "H00" else None
        self.base.physics_field = Physics20(old.physics_field) if variant == "H00" and old.physics_field is not None else None
        self.self_net = None
        if variant != "H00":
            if old.physics_field is None:
                raise ValueError("descriptor source hydro/volume requires frozen PhysicsField")
            descriptor = torch.stack((old.physics_field.hydro[:20], old.physics_field.volume[:20]), -1).cpu()
            # Distinct encoder init cannot perturb the common fusion init.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 71001)
                encoder = DescriptorEncoder(descriptor) if variant == "H10" else GraphChemEnc(monomer_graphs)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 71002)
                self.self_net = SelfNet(encoder).to(old.node_init.device)
        self.initialization_contract = {
            "trunk": "exact deep copy of owning initial context model",
            "20_gauge": "owning ZeroSumGauge(vocab=20), Helmert20x19",
            "new_shapes": "field final 19 rows and embedding19 copied from first19 reduced coordinates; not claimed identical21 initialization",
            "coupling": "native20 zero-sum reparameterization, not a lossless21 submatrix or posthoc gauge transform",
            "self": "H10/H20/H30 same fusion seed; H20/H30 same ChemEnc seed",
        }

    def forward(self, context):
        with torch.autocast(device_type=context["backbone"].device.type, enabled=False):
            return self._forward_fp32(context)

    def _forward_fp32(self, context):
        from proteinpotts.upstream import load_upstream
        from pottsenergy.graph import reciprocal_slot, edge_mask
        arch = load_upstream()
        valid = context["valid"].bool()
        targets = context["targets"].bool()
        if bool((targets & ~valid).any()) or bool((context["visible"] & targets).any()):
            raise ValueError("invalid target/visible overlap")
        if bool(context["atom_visible"][targets].any()) or bool((context["sequence"][targets] != 20).any()):
            raise ValueError("hidden side chain/identity leaked into R1 context")
        if bool((context["elements"][targets] != 0).any()) or bool((context["sidechain_coordinates"][targets] != 0).any()):
            raise ValueError("hidden target side-chain coordinates/derived chemistry not cleared")
        known = (context["sequence"] >= 0) & (context["sequence"] < 20)
        chemical_visible = valid & ~targets & known
        unknown = valid & ~targets & ~known
        if bool(context["atom_visible"][unknown].any()) or bool((context["elements"][unknown] != 0).any()) or bool((context["sidechain_coordinates"][unknown] != 0).any()):
            raise ValueError("unknown residue must have no visible native chemistry/sidechain")
        if not torch.equal(context["visible"].bool() & known, chemical_visible):
            raise ValueError("known visible residues must equal valid non-target standard AA")
        # Ignore old clean-context 'site' cache: same noisy backbone feeds BOTH.
        ctx = dict(context)
        # D0 historical 'visible' can include unknown backbone-only residues.
        # Retain their backbone in valid but never fold state20 as another AA.
        ctx["visible"] = chemical_visible
        x = context["backbone"].float()
        site = arch.site_descriptors(x, valid.float()).float()
        ctx["site"] = site
        base = self.base
        if "common_E_idx" in ctx:
            if "common_geometry_mask" not in ctx:
                raise ValueError("common_E_idx requires explicit common_geometry_mask")
            edges, neighbors = features_on_common_graph(base.features, x, valid, ctx["residue_idx"],
                                                        ctx["chain_idx"], ctx["common_E_idx"],
                                                        ctx["common_geometry_mask"])
            if not torch.equal(neighbors, ctx["common_E_idx"]):
                raise AssertionError("common g1 changed")
        else:
            edges, neighbors = base.features(x, valid.float(), ctx["residue_idx"], ctx["chain_idx"])
        add_node, add_edge = self.context_features(ctx, neighbors, self.mode)
        node = base.node_init[None, None].expand(*valid.shape, -1) * valid[..., None] + add_node.float()
        edge = base.W_e(edges.float()) + add_edge.float()
        attend = valid[..., None].float() * _gather(valid.float(), neighbors)
        for layer in base.layers:
            if base.config.grad_checkpoint and self.training:
                node, edge = checkpoint(layer, node, edge, neighbors, valid.float(), attend, use_reentrant=False)
            else:
                node, edge = layer(node, edge, neighbors, valid.float(), attend)
        reciprocal = reciprocal_slot(neighbors)
        keep = arch.coupling_support(x, neighbors, edge_mask(neighbors, reciprocal, valid.float()), base.config.coupling_cutoff)
        k_compat = base.coupling_head.tables(edge, neighbors, reciprocal, keep)
        neighbor_seq = _gather(ctx["sequence"], neighbors)
        neighbor_visible = _gather(ctx["visible"], neighbors)
        # Invisible labels replaced only for safe indexing; then exactly masked.
        folded_compat = base.gauge.couple_at(k_compat, neighbor_seq.clamp_max(19))
        visible_compat = (folded_compat * (keep & neighbor_visible)[..., None]).sum(2)
        self_site = site
        if self.variant == "H00":
            h_compat = base.field_head(node, valid.float())
            if base.physics_field is not None:
                h_compat = h_compat + base.physics_field(site) * valid[..., None]
        else:
            if self.variant == "H30":
                env, radii, alive = _environment_atoms(ctx)
                fraction = site_accessibility(x, targets, env, radii, alive).float()
                proxy_area = fraction * (4.0 * math.pi * (R_REF + SOLVENT_PROBE) ** 2)
                self_site = site.clone()
                self_site[..., 3] = proxy_area / 60.0
                self_site[..., 4] = proxy_area / 30.0
            # SelfNet has no access to node/edge hidden, sequence or SC chemistry.
            h_compat = self.self_net(self_site) * valid[..., None]
        target_edges = keep & targets[..., None] & _gather(targets, neighbors)
        # Owning norm is mean squared reduced coupling; native20 denominator19².
        reg_numerator = (k_compat.square() * keep[..., None, None]).sum()
        reg_denominator = keep.sum().clamp_min(1) * 19 ** 2
        return dict(self_energy=-h_compat * targets[..., None],
                    visible_energy=-visible_compat * targets[..., None],
                    field_energy=-(h_compat + visible_compat) * targets[..., None],
                    K_energy=-k_compat * target_edges[..., None, None],
                    E_idx=neighbors, slot=reciprocal, edge_keep=target_edges,
                    targets=targets, mask=targets.float(),
                    reg=reg_numerator / reg_denominator,
                    reg_numerator=reg_numerator, reg_denominator=reg_denominator,
                    site_descriptors=site, self_site_descriptors=self_site)

    def logits(self, output, native):
        """20-state fixed-M conditionals; native hidden labels enter here only."""
        if bool(((native[output["targets"]] < 0) | (native[output["targets"]] >= 20)).any()):
            raise ValueError("native20 hidden labels required")
        neighbors = output["E_idx"]
        neighbor_states = _gather(native, neighbors)
        hidden = self.base.gauge.couple_at(output["K_energy"], neighbor_states.clamp(0, 19))
        conditional = output["field_energy"] + (hidden * output["edge_keep"][..., None]).sum(2)
        return -conditional

    def energy(self, output, native):
        """FP64 canonical endpoint from the SAME fixed condition output."""
        if bool(((native[output["targets"]] < 0) | (native[output["targets"]] >= 20)).any()):
            raise ValueError("native20 labels required")
        labels = native.clamp(0, 19)
        # FP32 forward components must be converted BEFORE addition. The fused
        # FP32 conditional field is retained for logits only; promoting it after
        # h+visible has rounded cannot reproduce canonical component endpoints.
        self_values = output["self_energy"].double().gather(-1, labels[..., None]).squeeze(-1)
        visible_values = output["visible_energy"].double().gather(-1, labels[..., None]).squeeze(-1)
        self_endpoint = (self_values * output["targets"]).sum(-1)
        visible_endpoint = (visible_values * output["targets"]).sum(-1)
        neighbor = _gather(labels, output["E_idx"])
        # Full 20x20 lift is intentionally restricted to readout/export, FP64.
        q = self.base.gauge.Q.double()
        reduced = output["K_energy"].double()
        coupling = torch.einsum("blka,blkac,blkc->blk", q[labels][:, :, None].expand(*neighbor.shape, 19), reduced, q[neighbor])
        hh_endpoint = 0.5 * (coupling * output["edge_keep"]).sum((1, 2))
        return self_endpoint + visible_endpoint + hh_endpoint


def conditional_loss20(model, output, native, regularizer=1e-4):
    valid = output["targets"]
    if bool(((native[valid] < 0) | (native[valid] >= 20)).any()) or bool((valid.sum(-1) == 0).any()):
        raise ValueError("nonempty20-AA targets required")
    logits = model.logits(output, native)
    per_site = torch.nn.functional.cross_entropy(logits.transpose(1, 2), native.clamp(0, 19), reduction="none")
    per_structure = (per_site * valid).sum(-1) / valid.sum(-1)
    nll = per_structure.mean()
    return dict(loss=nll + regularizer * output["reg"], nll=nll,
                per_structure_nll=per_structure,
                correct=((logits.argmax(-1) == native) & valid).sum(), count=valid.sum())
