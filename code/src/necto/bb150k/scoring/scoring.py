"""R2 C/A/B scoring for H30 atom with observed backbone neighbor atoms.

Torch/owning modules import only inside actual model functions. No CLI, factory,
checkpoint loading, subprocess, queue, training, promotion or artifact writes.
"""
import hashlib
import ast
import inspect
import math
from pathlib import Path

from .readout import AtomRecord, FrozenTables, canonical_parts, need, score_endpoints
from .selection import digest

PINNED = {
    "model": "422bfcf9845310d3b272701ef86d85c54550f5791c738564bdac64c3dfd83042",
    "head": "64cdc68c444ea168141ab92a3989343d0b0a0e0ff68f209f4bb65d9589fbf0eb",
    "production_inputs": "61825bd6a5997698f4dcbe39e586844406288b3380a6d320621cd0e0fe967861",
    "r1_scoring_v2": "da74eba6d7390228a98025ac4ed32627423eba26558dd32b2f28bcabcaab796c",
}
BACKBONE_NAMES = ('N', 'CA', 'C', 'O')
BACKBONE_SCOPE = 'common48_neighbor_expected_RF14_sidechain_and_backbone_slots'
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
ELEMENT_IDS = {'C': 1, 'N': 2, 'O': 3, 'S': 4}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_pins(model):
    from evaluation import production_inputs, r1_scoring_v2
    paths = dict(model=inspect.getfile(type(model)), head=inspect.getfile(type(model.atom_head)),
                 production_inputs=production_inputs.__file__, r1_scoring_v2=r1_scoring_v2.__file__)
    for name, path in paths.items():
        need(sha(path) == PINNED[name], "frozen R2 PPI source mismatch: "+name)
    paths.update({"candidate_"+p.name:str(p) for p in Path(__file__).parent.glob("*.py") if not p.name.startswith("test_")})
    return {name:dict(path=str(Path(path).resolve()), sha256=sha(path)) for name,path in paths.items()}


def model_state_sha(model):
    from evaluation.r1_scoring_v2 import tensor_sha
    h = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
        h.update(tensor_sha(value).encode())
    return h.hexdigest()


def validate_atom_source(atom_names, element_table, pin):
    """Read owning literal map; don't accept an unrelated mapping with a SHA label."""
    import torch
    need(sha(pin["path"]) == pin["sha256"], "owning atom-name source changed")
    tree = ast.parse(Path(pin["path"]).read_text(encoding="utf-8"))
    maps = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id == "ATOM_NAMES" for t in node.targets)]
    need(len(maps) == 1 and atom_names == maps[0], "provided atom names differ from owning literal map")
    expected = torch.zeros((21,14),dtype=torch.long)
    for a,aa in enumerate("ACDEFGHIKLMNPQRSTVWYX"):
        names = atom_names[aa].split()
        need(names[:4] == ["N","CA","C","O"] and len(names) <= 14, "owning RF14 name map differs")
        for j,name in enumerate(names):
            expected[a,j] = {"C":1,"N":2,"O":3,"S":4}[name[0]]
    need(torch.equal(element_table.detach().cpu(),expected), "element table differs from owning atom names")


def canonical_atom(atom_names, amino_acid, slot):
    names = atom_names[amino_acid].split()
    need(tuple(names[:4]) == BACKBONE_NAMES and 4 <= len(names) <= 14, 'owning RF14 atom names differ')
    if 0 <= slot < len(names) - 4:
        return names[slot + 4], 'sidechain'
    need(10 <= slot <= 13, 'atom slot is outside the canonical residue atom map')
    return BACKBONE_NAMES[slot - 10], 'backbone'


def attach_backbone_mask(ctx, item):
    """Bind backbone visibility to prepared atom14 observations in this environment."""
    import torch

    xyz = ctx['backbone'][0]
    observed = item['atom_mask'][:, :4].to(device=xyz.device, dtype=torch.bool)
    mask = observed & ctx['valid'][0, :, None]
    raw = item['X14'][:, :4].to(device=xyz.device, dtype=xyz.dtype)
    need(torch.isfinite(raw[mask]).all().item(), 'nonfinite observed prepared backbone atom')
    need(torch.equal(xyz[mask], raw[mask]), 'backbone c geometry differs from observed prepared atom14')
    ctx['backbone_mask'] = mask[None]


def verify_backbone_distances(ctx, members):
    """Recompute the virtual-CB to observed-backbone distances from input geometry."""
    import torch

    rows = (members['slot'] >= 10) & members['present']
    xyz = ctx['backbone'][0].double()
    n, ca, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    b, direction = ca - n, c - ca
    query = ca - 0.58273431 * torch.cross(b, direction, dim=-1) + 0.56802827 * b - 0.54067466 * direction
    atoms = xyz[members['residue'][rows], members['slot'][rows] - 10]
    displacement = atoms - query[members['target'][rows]]
    expected = displacement.square().sum(-1).sqrt()
    measured = members['distance'][rows]
    need(torch.isfinite(expected).all().item() and torch.allclose(expected, measured, atol=1e-10, rtol=0),
         'backbone c membership distance differs from prepared geometry')
    need(torch.equal(members['in_support'][rows], expected < 10.), 'backbone c support differs from prepared geometry')


def _freeze(model, out, ctx, prepared, positions, presence, atom_names):
    import torch
    from evaluation.r1_scoring_v2 import tensor_sha
    need("visible_energy" not in out and out.get("old_visible_residue_J_in_energy") is False,
         "R1 visible energy cannot be relabeled as R2 atom c")
    need(out.get("atom_membership_scope") == BACKBONE_SCOPE and "membership" in out,
         "actual R2 export_membership snapshot required")
    need(all(out[k].dtype == torch.float32 for k in ("self_energy", "atom_energy", "K_energy")), "FP32 network output required")
    need(all(bool(torch.isfinite(out[k]).all()) for k in ("self_energy","atom_energy","K_energy")), "nonfinite R2 forward table")
    need(out["self_energy"].shape == (*ctx["targets"].shape,20) and out["atom_energy"].ndim == 2 and
         out["atom_energy"].shape[1] == 20 and out["K_energy"].shape[-2:] == (19,19), "R2 raw table shapes differ")
    need(all(out[k].dtype == torch.long and out[k].shape == (len(out["atom_energy"]),) for k in
             ("atom_batch","atom_target","atom_residue","atom_slot")), "sparse c index shape/dtype differs")
    need(torch.equal(out["E_idx"],ctx["common_E_idx"]) and torch.equal(out["targets"],ctx["targets"]),
         "R2 changed common48 graph or target mask")
    edge_presence = presence[None,:,None] & presence[out["E_idx"]]
    need(not bool((out["edge_keep"] & ~edge_presence).any()), "absent partner retained HH edge")
    targets = tuple(out["targets"][0].nonzero().flatten().cpu().tolist())
    h = tuple(tuple(out["self_energy"][0,i].double().cpu().tolist()) for i in targets)
    raw = list(zip(*(out[k].detach().cpu().tolist() for k in ("atom_batch","atom_target","atom_residue","atom_slot"))))
    need(len(set(raw)) == len(raw), "duplicate sparse c tuple")
    members = out["membership"]
    fields = ("batch","target","residue","slot","present","missing","in_support","out_of_support","distance")
    need(all(members[k].dtype == torch.long for k in fields[:4]) and
         all(members[k].dtype == torch.bool for k in fields[4:8]), "membership index/status dtype differs")
    arrays = {k:members[k].detach().cpu().tolist() for k in fields}
    n = len(arrays["batch"])
    need(all(len(v) == n for v in arrays.values()), "membership array lengths differ")
    membership, supported, member_distances = [], set(), {}
    ids = prepared.structure_metadata.residue_ids
    need(len(ids) == ctx["valid"].shape[1] and len({tuple(item) for item in ids}) == len(ids),
         "owning residue identity length or uniqueness differs")
    visible = ctx['visible'][0].detach().cpu().tolist()
    present_residues = presence.detach().cpu().tolist()
    residues = prepared.x0['S'].detach().cpu().tolist()
    graph = out['E_idx'][0].detach().cpu().tolist()
    sidechain_mask = ctx['atom_visible'][0].detach().cpu().tolist()
    backbone_mask = ctx['backbone_mask'][0].detach().cpu().tolist()
    sidechain_elements = ctx['elements'][0].detach().cpu().tolist()
    expected = set()
    for i in targets:
        for j in graph[i]:
            if i == j or not visible[j]:
                continue
            aa = residues[j]
            need(0 <= aa < 20, 'visible residue identity is outside native20')
            count = len(atom_names[ALPHABET[aa]].split()) - 4
            expected.update((0, i, j, slot) for slot in (*range(count), 10, 11, 12, 13))

    def identity(i,j,s):
        need(i in targets and 0 <= j < len(ids) and j not in positions and visible[j] and present_residues[j],
             "hidden/unknown/absent atom endpoint")
        need(i != j and j in graph[i], "atom outside fixed common graph")
        aa = residues[j]
        need(0 <= aa < 20, "unknown residue atom record")
        name, atom_kind = canonical_atom(atom_names, ALPHABET[aa], s)
        chain,residue,insertion = ids[j]
        tchain,tresidue,tinsertion = ids[i]
        return dict(context=prepared.context, chain=str(chain), residue=str(residue), insertion_code=str(insertion),
                    atom_name=name, element=name[0], atom_kind=atom_kind, neighbor_aa=ALPHABET[aa], target_position=i,
                    target_residue=[str(tchain),str(tresidue),str(tinsertion)], atom_slot=s)
    seen = set()
    for k in range(n):
        b,i,j,s = (int(arrays[name][k]) for name in fields[:4])
        key = (b,i,j,s)
        need(b == 0 and key not in seen, "singleton/unique membership required"); seen.add(key)
        row = identity(i,j,s)
        observed,missing,inside,outside = (arrays[name][k] for name in fields[4:8])
        need(all(type(v) is bool for v in (observed,missing,inside,outside)) and missing == (not observed) and
             outside == (observed and not inside), "contradictory membership status")
        actual_observed = backbone_mask[j][s - 10] if s >= 10 else sidechain_mask[j][s]
        need(observed == actual_observed, "prepared observed mask differs")
        distance = arrays["distance"][k]
        if observed:
            need(math.isfinite(distance) and inside == (distance < 10.), "frozen R2 distance/support differs")
            if s < 10:
                need(sidechain_elements[j][s] == ELEMENT_IDS[row['element']], "owning atom element differs")
        else:
            need(math.isnan(distance) and not inside, "missing coordinate was represented as measurement")
        if inside:
            supported.add(key)
            member_distances[key] = distance
        row.update(present=observed, missing=missing, out_of_support=outside, in_support=inside,
                   distance=distance if observed else None)
        membership.append(row)
    need(seen == expected, 'exported sidechain/backbone membership differs from visible common48 atom roster')
    verify_backbone_distances(ctx, members)
    need(set(raw) == supported, "sparse c does not exactly match supported membership")
    distances = out["atom_distance"].detach().double().cpu().tolist()
    need(len(distances) == len(raw) and all(math.isfinite(d) and abs(d-member_distances[key]) <= 1e-10
                                         for key,d in zip(raw,distances)), "sparse c/membership distance differs")
    atoms = []
    atom_rows = []
    for n,(b,i,j,s) in enumerate(raw):
        need(b == 0, "singleton sparse table required")
        row = identity(i,j,s)
        values = tuple(out["atom_energy"][n].double().cpu().tolist())
        atoms.append(AtomRecord(i,j,s,values)); row["c20"] = values; atom_rows.append(row)
    pairs = []
    q = model.base.gauge.Q.detach().double()
    need(q.shape == (20,19), "native20 HH gauge required")
    need(float((q.T@q-torch.eye(19,device=q.device,dtype=q.dtype)).abs().max()) <= 1e-6 and
         float(q.sum(0).abs().max()) <= 1e-6, "native20 gauge not orthonormal/centered")
    directed = {}
    for b,i,k in out["edge_keep"].nonzero().cpu().tolist():
        j = int(out["E_idx"][b,i,k])
        need(b == 0 and i in targets and j in targets and i != j and (i,j) not in directed, "non-HH/duplicate edge")
        directed[i,j] = k
    for (i,j),k in directed.items():
        need((j,i) in directed and int(out["slot"][0,i,k]) == directed[j,i], "HH reciprocal slot differs")
        matrix = out["K_energy"][0,i,k].detach().double()
        reverse = out["K_energy"][0,j,directed[j,i]].detach().double().T
        need(bool(torch.isfinite(matrix).all()) and float((matrix-reverse).abs().max()) <= 1e-6, "HH reciprocal matrix differs")
        if i < j:
            lifted = q @ matrix @ q.T
            pairs.append((i,j,tuple(tuple(row) for row in lifted.cpu().tolist())))
    tables = FrozenTables(ctx["valid"].shape[1],tuple(positions),targets,h,tuple(atoms),tuple(pairs))
    receipt = dict(targets=len(targets),forward_calls=1,target_mask_sha256=tensor_sha(ctx["targets"]),
        presence_sha256=tensor_sha(presence), common_g1_sha256=tensor_sha(out["E_idx"]),
        target_positions_actual=list(targets),presence=presence.cpu().tolist(),valid_mask_sha256=tensor_sha(ctx["valid"]),
        table_sha256={k:tensor_sha(out[k]) for k in ("self_energy","atom_energy","K_energy")},
        unique_HH_pairs=len(pairs), membership=membership, atom_tables=atom_rows,
        native_target_SC_excluded=True,native_target_atom_c_excluded=True,h_HH_not_distributed=True,
        backbone_mask_sha256=tensor_sha(ctx['backbone_mask']), backbone_records=sum(key[3] >= 10 for key in raw),
        structural_absence_from_explicit_presence=True)
    return tables, receipt


def score_context(model, prepared, element_table, atom_names, device="cuda:0", tolerance=1e-8):
    import torch
    from evaluation.production_inputs import owning_chain_sequences
    from evaluation.r1_scoring_v2 import context_from_prepared,tensor_sha
    pins = source_pins(model)
    need(not model.training, "engineering scoring requires eval-mode")
    need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "TF32 must be disabled before scoring")
    chains = owning_chain_sequences(prepared.reference,prepared.structure_metadata)
    need(len(prepared.prediction_ids) == len(set(prepared.prediction_ids)) == len(prepared.changes), "prediction/changes roster differs")
    graph = prepared.common_g1.to(device)
    length = len(prepared.x0["S"])
    need(graph.shape == (1,length,min(48,length)), "one fixed common48 g1 required")
    groups = {}
    for pid, change in zip(prepared.prediction_ids,prepared.changes):
        need(change, "empty effective mutation")
        positions = tuple(sorted(int(i) for i in change))
        groups.setdefault(positions,[]).append((pid,change))
    predictions, receipts = [], []
    calls, maximum = 0,0.
    with torch.inference_mode():
        for positions, variants in sorted(groups.items()):
            outputs,tables,natives,wt,env_receipts = {},{},{},{},{}
            for env in ("C","A","B"):
                ctx,native,presence = context_from_prepared(prepared.x0,positions,env,graph,element_table,device)
                attach_backbone_mask(ctx, prepared.x0)
                natives[env] = native
                need(tensor_sha(ctx["backbone"][0]) == tensor_sha(prepared.x0["X"].to(device=device,dtype=torch.float32)), "protein-mask x0 BB changed")
                if not bool(ctx["targets"].any()):
                    outputs[env] = None
                    tables[env] = FrozenTables(length,positions,(),(),(),())
                    wt[env] = canonical_parts(tables[env],native[0].cpu().tolist(),dict(self=0.,atom=0.,HH=0.,total=0.))
                    env_receipts[env] = dict(empty_target_partner=True,targets=0,forward_calls=0,
                        target_mask_sha256=tensor_sha(ctx["targets"]),presence_sha256=tensor_sha(presence),
                        target_positions_actual=[],presence=presence.cpu().tolist(),valid_mask_sha256=tensor_sha(ctx["valid"]),
                        common_g1_sha256=tensor_sha(graph),membership=[],atom_tables=[])
                    continue
                out = model(ctx,export_membership=True); calls += 1
                outputs[env] = out
                tables[env],env_receipts[env] = _freeze(model,out,ctx,prepared,positions,presence,atom_names)
                actual = model.energy(out,native)
                parts = {k:float(actual[k].reshape(())) for k in ("self","atom","HH","total")}
                wt[env] = canonical_parts(tables[env],native[0].cpu().tolist(),parts,tolerance=tolerance,
                                         context=dict(context=prepared.context,environment=env,endpoint="WT",mask=positions))
                maximum = max(maximum,wt[env]["closure_error"])
            for pid,change in variants:
                mutant, atom_deltas = {},{}
                for env in ("C","A","B"):
                    labels = natives[env].clone()
                    for pos,aa in change.items():
                        need(type(aa) is int and 0 <= aa < 20, "nonstandard mutant AA")
                        labels[0,int(pos)] = aa
                    actual = dict(self=0.,atom=0.,HH=0.,total=0.) if outputs[env] is None else {
                        k:float(v.reshape(())) for k,v in model.energy(outputs[env],labels).items()}
                    mutant[env] = canonical_parts(tables[env],labels[0].cpu().tolist(),actual,tolerance=tolerance,
                        context=dict(context=prepared.context,prediction_id=pid,environment=env,endpoint="MUT",mask=positions))
                    maximum = max(maximum,mutant[env]["closure_error"])
                    native_labels = natives[env][0].cpu().tolist(); mut_labels = labels[0].cpu().tolist()
                    atom_deltas[env] = [dict(target_position=r.target, residue_position=r.residue,atom_slot=r.slot,
                        delta_c=r.values[mut_labels[r.target]]-r.values[native_labels[r.target]]) for r in tables[env].atoms]
                score = score_endpoints(wt,mutant,tolerance=tolerance)
                maximum = max(maximum,score["closure_error"])
                predictions.append(dict(id=pid,context=prepared.context,mutation_order=len(change),target_positions=list(positions),
                    wt_states={int(p):int(prepared.x0["S"][int(p)]) for p in positions},
                    mutant_states={int(p):int(aa) for p,aa in change.items()},
                    **score,endpoints={e:dict(WT=wt[e],MUT=mutant[e]) for e in wt},atom_WTref=atom_deltas,
                    ranking_eligible=False,accuracy_metrics_computed=False))
            receipts.append(dict(target_positions=list(positions),predictions=len(variants),environments=env_receipts))
    need(source_pins(model) == pins, "source changed while scoring context")
    return predictions,dict(schema="NecTo_R2_PPI_engineering_context_v1",source_pins=pins,prepared_pins=prepared.pins,
        context=prepared.context,common_g1_sha256=tensor_sha(graph),chains=chains,masks=receipts,
        forward_calls=calls,maximum_closure_error=maximum,canonical_readout="separate_FP64_self_raw_sparse_c_unique_HH",
        aa_order="ACDEFGHIKLMNPQRSTVWY",atom_name_source_verified_by_context_function=False,
        x0_backbone_policy="protein_mask_retains_prepared_BB_not_common_anchor",empty_target_zero=True,
        ranking_eligible=False,accuracy_metrics_computed=False,training_authorized=False)


def prepared_loader_from_assets(model,pc2,parser_backend,jobs,views,device="cuda:0"):
    """Owning production reader and same-device relaxed-WT graph parity, no scores."""
    import torch
    from evaluation.production_inputs import common_g1_from_relaxed_wt,read_prepared_context
    source_pins(model)
    def common_graph(x1):
        graph = common_g1_from_relaxed_wt(x1,device)
        owning = model.base.features._dist(x1["X"][None,:,1].to(device),x1["mask"][None].float().to(device))[1]
        need(torch.equal(graph,owning), "prepared relaxed-WT common g1 lacks owning _dist parity")
        return graph
    def load(context,ids):
        return read_prepared_context(pc2,parser_backend,jobs[context],views[context],ids,common_graph)
    return load


def run_prepared_qa(model,selection,loader,element_table,atom_names,atoms_source_pin,model_origin,device="cuda:0"):
    """Actual prepared QA entry API; caller must initialize NecTo/GPU identity.

    Does not load weights or create a formal completion. Frozen selection must
    come from the complete structural roster before calling this entry.
    """
    from evaluation.production_inputs import PreparedContext
    need(model_origin.get("schema") == "NecTo_R2_engineering_identity_v1" and
         model_origin.get("ranking_eligible") is False and model_origin.get("engineering_pilot") is True and
         model_origin.get("scientific_training_authorized") is False, "explicit private engineering model origin required")
    need(selection["schema"] == "NecTo_R2_PPI_engineering_selection_v1" and selection["paper_roster_validated"] is True and
         selection["fixture_only"] is False and selection["roster_contexts"] == 264 and selection["roster_predictions"] == 4697,
         "actual predeclared paper5400/4697/264 structural selection required")
    need(digest({k:v for k,v in selection.items() if k != "selection_sha256"}) == selection["selection_sha256"], "selection changed")
    validate_atom_source(atom_names,element_table,atoms_source_pin)
    pins = source_pins(model); before = model_state_sha(model)
    prepared = {}
    planned = {(r["context"],r["id"]):r for r in selection["selected_structural_rows"]}
    for context,ids in sorted(selection["wanted"].items()):
        item = loader(context,ids)
        need(isinstance(item,PreparedContext) and item.context == context and set(item.prediction_ids) == set(ids), "prepared selected roster differs")
        for pid,change in zip(item.prediction_ids,item.changes):
            row = planned[context,pid]
            actual = sorted((int(p),int(aa)) for p,aa in change.items())
            need(actual == sorted(tuple(v) for v in row["changes"]), "predeclared structural mutation changed")
            partners = {int(p):int(item.x0["partner"][int(p)]) for p in change}
            need(all(partners[int(p)] == int(partner) for (p,_),partner in zip(row["changes"],row["partners"])), "predeclared owning partner mapping changed")
        prepared[context] = item
    predictions,contexts = [],[]
    for context,item in sorted(prepared.items()):
        scored,receipt = score_context(model,item,element_table,atom_names,device)
        predictions.extend(scored); contexts.append(receipt)
    need(before == model_state_sha(model), "engineering scorer changed model parameters/buffers")
    need(source_pins(model) == pins, "source changed during prepared QA")
    need(len(predictions) == len({r["id"] for r in predictions}) == sum(map(len,selection["wanted"].values())), "selected prediction coverage differs")
    return dict(schema="NecTo_R2_PPI_prepared_engineering_QA_v1",state="passed_selected_engineering_only",
        selection=selection,source_pins=pins,atoms_source_pin=atoms_source_pin,provided_model_origin=model_origin,
        owning_atom_name_source_verified=True,
        model_state_sha256=before,checkpoint_loading_verified=False,predictions=predictions,contexts=contexts,
        maximum_closure_error=max(r["maximum_closure_error"] for r in contexts),full_paper_coverage=False,
        paper_observations=5400,paper_predictions=4697,paper_contexts=264,quality_correlations_computed=False,
        ranking_eligible=False,scientific_training_authorized=False,no_formal_completion_written=True)
