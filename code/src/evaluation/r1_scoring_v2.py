"""v2 R1 separate-FP64 readout audit; never blends residuals into components."""
import hashlib
import math
import torch


class EndpointClosureError(ValueError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__("independent self/residue/HH endpoint closure failure; see structured endpoint_closure_failure.json")


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def context_from_prepared(item, mutations, environment, common_g1, element_table, device):
    """Hide native target SC/identity before featurization; no cached site input."""
    if environment not in ("C", "A", "B"):
        raise ValueError("unknown PPI environment")
    valid_full = item["mask"].to(device).bool()
    partners = item["partner"].to(device)
    presence = torch.ones_like(valid_full) if environment == "C" else partners == (0 if environment == "A" else 1)
    valid = valid_full & presence
    native = item["S"].to(device).long()
    requested = torch.zeros_like(valid_full)
    for pos in mutations:
        if not 0 <= int(pos) < len(requested) or not bool(valid_full[pos]) or not 0 <= int(native[pos]) < 20:
            raise ValueError("effective mutation is not a valid standard-AA target")
        requested[pos] = True
    targets = requested & presence
    visible = valid & ~requested & (native < 20) & (native >= 0)
    sequence = torch.where(visible, native, torch.full_like(native, 20))
    elements = element_table.to(device)[sequence][:, 4:].clone()
    observed = item["atom_mask"].to(device)[:, 4:].bool() & visible[:, None] & (elements > 0)
    raw_xyz = item["X14"].to(device=device, dtype=torch.float32)[:, 4:]
    observed &= raw_xyz.isfinite().all(-1)
    coordinates = torch.where(observed[..., None], raw_xyz, torch.zeros_like(raw_xyz))
    elements = torch.where(observed, elements, torch.zeros_like(elements))
    context = dict(backbone=item["X"].to(device=device, dtype=torch.float32)[None], valid=valid[None], targets=targets[None],
                   visible=visible[None], sequence=sequence[None], sidechain_coordinates=coordinates[None],
                   atom_visible=observed[None], elements=elements[None], residue_idx=item["residue_idx"].to(device)[None],
                   chain_idx=item["chain_idx"].to(device)[None], common_E_idx=common_g1.to(device), common_geometry_mask=valid_full[None])
    if bool(context["atom_visible"][context["targets"]].any()) or bool((context["sequence"][context["targets"]] != 20).any()):
        raise AssertionError("target sidechain or identity leaked")
    if environment != "C" and bool(context["atom_visible"][0, ~presence].any()):
        raise AssertionError("absent partner atoms remain visible")
    return context, native[None], presence


def canonical_parts(model, output, states, tolerance=1e-8, diagnostic_context=None):
    """Independent undirected HH readout versus model.energy's directed sum."""
    if states.shape[0] != 1:
        raise ValueError("singleton fixed table required")
    labels = states.clamp(0, 19)
    target = output["targets"]
    h = (output["self_energy"].double().gather(-1, labels[..., None]).squeeze(-1) * target).sum()
    visible = (output["visible_energy"].double().gather(-1, labels[..., None]).squeeze(-1) * target).sum()
    neighbors = output["E_idx"][0]
    source = torch.arange(neighbors.shape[0], device=neighbors.device)[:, None].expand_as(neighbors)
    keep = output["edge_keep"][0] & (source < neighbors)
    hh = h.new_zeros(())
    if bool(keep.any()):
        left, right = source[keep], neighbors[keep]
        reverse = output["slot"][0][keep]
        if bool((reverse < 0).any()):
            raise ValueError("HH reciprocal edge absent")
        k = 0.5 * (output["K_energy"][0][keep].double() + output["K_energy"][0, right, reverse].double().transpose(-1, -2))
        q = model.base.gauge.Q.double()
        hh = torch.einsum("pi,pij,pj->p", q[labels[0, left]], k, q[labels[0, right]]).sum()
    total = model.energy(output, states).double().reshape(())
    error = float((total - h - visible - hh).abs())
    if error > tolerance or not all(bool(torch.isfinite(v)) for v in (h, visible, hh, total)):
        fused = (output["field_energy"].double().gather(-1, labels[..., None]).squeeze(-1) * target).sum()
        safe = lambda value: float(value) if math.isfinite(float(value)) else str(float(value))
        diagnostic = dict(schema="NecTo_R1_endpoint_closure_diagnostic_v2", tolerance=tolerance,
            self_energy_FP64=safe(h), visible_residue_energy_FP64=safe(visible), HH_energy_FP64=safe(hh),
            independent_total_FP64=safe(h + visible + hh), model_energy_FP64=safe(total),
            model_minus_independent=safe(total - h - visible - hh), maximum_absolute_error=safe(error),
            FP32_fused_field_then_FP64_sum=safe(fused), separate_self_plus_visible_FP64=safe(h + visible),
            fused_minus_separate_field=safe(fused - h - visible),
            target_positions=target[0].nonzero().flatten().detach().cpu().tolist(),
            target_states=labels[target].detach().cpu().tolist(),
            source_dtypes={key: str(output[key].dtype) for key in ("self_energy", "visible_energy", "field_energy", "K_energy")},
            no_residual_redistribution=True, context=diagnostic_context or {})
        raise EndpointClosureError(diagnostic)
    return {"self": float(h), "visible_residue": float(visible), "HH": float(hh), "total": float(total), "closure_error": error}


@torch.inference_mode()
def score_context(model, prepared, element_table, device, tolerance=1e-8):
    """One encoding per complete effective target-set/environment, all endpoints."""
    groups = {}
    for prediction_id, change in zip(prepared.prediction_ids, prepared.changes):
        if not change:
            raise ValueError("empty effective mutation")
        key = tuple(sorted(int(i) for i in change))
        groups.setdefault(key, []).append((prediction_id, change))
    predictions, mask_receipts = [], []
    all_g1 = prepared.common_g1.to(device)
    calls = 0
    maximum_error = 0.
    for positions, variants in sorted(groups.items()):
        outputs, natives, wt_values, environment_receipts = {}, {}, {}, {}
        for env in ("C", "A", "B"):
            ctx, native, presence = context_from_prepared(prepared.x0, positions, env, all_g1, element_table, device)
            natives[env] = native
            if not bool(ctx["targets"].any()):
                outputs[env] = None
                wt_values[env] = {"self": 0., "visible_residue": 0., "HH": 0., "total": 0., "closure_error": 0.}
                environment_receipts[env] = dict(empty_target_partner=True, targets=0, forward_calls=0)
                continue
            output = model(ctx)
            calls += 1
            if not torch.equal(output["E_idx"], all_g1):
                raise ValueError("R1 changed common g1")
            if any(output[k].dtype != torch.float32 for k in ("self_energy", "visible_energy", "K_energy")):
                raise ValueError("R1 PPI forward must be FP32")
            if not torch.equal(output["targets"], ctx["targets"]):
                raise ValueError("R1 target-set changed")
            edge_presence = presence[None, :, None] & presence[output["E_idx"]]
            if bool((output["edge_keep"] & ~edge_presence).any()):
                raise ValueError("absent partner retained an active HH edge")
            outputs[env] = output
            wt_values[env] = canonical_parts(model, output, native, tolerance, dict(context=prepared.context,
                environment=env, endpoint="WT", target_positions=list(positions)))
            maximum_error = max(maximum_error, wt_values[env]["closure_error"])
            environment_receipts[env] = dict(targets=int(ctx["targets"].sum()), forward_calls=1,
                target_mask_sha256=tensor_sha(ctx["targets"]), presence_sha256=tensor_sha(presence), common_g1_sha256=tensor_sha(output["E_idx"]))
        for prediction_id, change in variants:
            deltas, endpoints = {}, {}
            for env in ("C", "A", "B"):
                if outputs[env] is None:
                    mut_values = wt_values[env]
                else:
                    mutant = natives[env].clone()
                    for pos, aa in change.items():
                        if not 0 <= int(aa) < 20:
                            raise ValueError("nonstandard mutant state")
                        mutant[0, int(pos)] = int(aa)
                    mut_values = canonical_parts(model, outputs[env], mutant, tolerance, dict(context=prepared.context,
                        prediction_id=prediction_id, environment=env, endpoint="MUT", target_positions=list(positions)))
                    maximum_error = max(maximum_error, mut_values["closure_error"])
                deltas[env] = {key: mut_values[key] - wt_values[env][key] for key in ("self", "visible_residue", "HH", "total")}
                endpoints[env] = dict(WT=wt_values[env], MUT=mut_values, delta_E=deltas[env])
            score_parts = {key: -(deltas["C"][key] - deltas["A"][key] - deltas["B"][key]) for key in ("self", "visible_residue", "HH", "total")}
            closure = abs(score_parts["total"] - math.fsum(score_parts[k] for k in ("self", "visible_residue", "HH")))
            maximum_error = max(maximum_error, closure)
            if closure > tolerance or any(not math.isfinite(v) for v in score_parts.values()):
                raise ValueError("PPI self/visible-residue/HH decomposition failed")
            predictions.append(dict(id=prediction_id, context=prepared.context, mutation_order=len(change), score=score_parts["total"],
                S_self=score_parts["self"], S_visible_residue=score_parts["visible_residue"], S_HH=score_parts["HH"],
                endpoints=endpoints, closure_error=closure, target_positions=list(positions)))
        mask_receipts.append(dict(target_positions=list(positions), predictions=len(variants), environments=environment_receipts))
        del outputs
    return predictions, dict(forward_calls=calls, target_mask_groups=len(groups), maximum_closure_error=maximum_error,
        common_g1_sha256=tensor_sha(all_g1), masks=mask_receipts, decomposition="self/old_visible_residue/HH; not atom-level",
        canonical_readout_schema="NecTo_R1_separate_FP64_components_v2")
