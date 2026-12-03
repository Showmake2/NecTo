"""Recompute Figure 3 six-case c20 tables and the 763-input self-energy panel.

The checkpoint is loaded by the portable shared core. Reference tables are used
only for independent comparisons after new forward passes have completed.
"""
from __future__ import annotations
import argparse
import csv
import ctypes
import gzip
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/paper/result_03/inference"
AA = "ACDEFGHIKLMNPQRSTVWY"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def identify(device):
    value = dict(host=socket.gethostname(), pid=os.getpid(), argv=sys.argv)
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(15, b"NecTo-R3", 0, 0, 0)
        proc = Path("/proc/self")
        value.update(comm=(proc / "comm").read_text().strip(),
            argv=(proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0"),
            start_ticks=int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19]))
        if str(device).startswith("cuda"):
            rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"], text=True)
            own = [row for row in rows.splitlines() if row.split(",", 1)[0].strip() == str(os.getpid())]
            if not own or not all(Path(row.split(",", 1)[1].strip()).name.startswith("NecTo") for row in own):
                raise RuntimeError("Actual GPU process name lacks the required NecTo identity.")
            value["gpu_process_rows"] = own
    return value


def load_deposited(path, groups):
    """Original multichain parser, permitting an explicitly registered monomer."""
    from necto.pdb_reference import load_complex_item
    if groups[1]:
        return load_complex_item(path, *groups)
    from proteinpotts.upstream import load_upstream
    load_upstream()
    from pottsenergy import ppi
    original = ppi.load_complex
    source = textwrap.dedent(inspect.getsource(original))
    guard = "if not left or not right or len(set(left + right))"
    # Some portable core versions already permit an empty second group.
    if guard not in source:
        return load_complex_item(path, *groups)
    if source.count(guard) != 1:
        raise ValueError("The pinned monomer parser guard differs.")
    scope = dict(vars(ppi))
    exec(compile(source.replace(guard, "if not left or len(set(left + right))"), ppi.__file__, "exec"), scope)
    try:
        ppi.load_complex = scope["load_complex"]
        return load_complex_item(path, *groups)
    finally:
        ppi.load_complex = original


def contacts(engine, output, tolerance):
    contract = json.loads((DATA / "six_cases.json").read_text(encoding="utf-8"))
    records, comparisons = [], []
    for case in contract["cases"]:
        path = DATA / case["pdb_path"]
        if sha(path) != case["pdb_sha256"]:
            raise ValueError("Frozen six-case PDB differs: " + case["pdb"])
        item, metadata = load_deposited(path, case["groups"])
        position = list(metadata.residue_ids).index(tuple(case["target"][:2]) + ("",))
        if metadata.sequence[position] != case["target"][2]:
            raise ValueError("Registered six-case target identity differs.")
        fresh = engine.score_prepared(item, {position: AA.index(case["target"][2])}, metadata=metadata,
            task="stability", protocol="interaction_only", export_tables=True)
        table = fresh["raw_tables"]["C"]
        rows = [row for row in table["atom_tables"] if row["target_position"] == position
                and row["chain"] == case["partner"][0] and int(row["residue"]) == case["partner"][1]
                and row["insertion_code"] == ""]
        named = {row["atom_name"]: row for row in rows}
        if len(named) != len(rows) or any(name not in named for name in case["partner_atoms"]):
            raise ValueError("Registered atom/group lacks complete model support: " + case["pdb"])
        indices = [AA.index(a) for a in case["states"]]
        selected = [named[name] for name in case["partner_atoms"]]
        values = [math.fsum(row["c20"][index] for row in selected) for index in indices]
        partner = [math.fsum(row["c20"][index] for row in rows) for index in indices]
        denominator = math.fsum(abs(row["c20"][indices[1]] - row["c20"][indices[2]]) for row in rows)
        numerator = math.fsum(abs(row["c20"][indices[1]] - row["c20"][indices[2]]) for row in selected)
        result = dict(pdb=case["pdb"], category=case["category"], target=case["target"], partner=case["partner"],
            states=case["states"], partner_atoms=case["partner_atoms"], atom_or_group=values, partner_total=partner,
            loss_minus_retain=values[1] - values[2], localization_share=numerator / denominator,
            n_partner_supported=len(rows), graph_sha256=fresh["graph_sha256"],
            maximum_closure_error=fresh["maximum_closure_error"])
        with gzip.open(output / f"{case['pdb']}_c20.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(dict(model=engine.identity, target_position=position, table=table), stream, allow_nan=False)
        errors = [abs(a-b) for a,b in zip(values,case["expected"]["atom_or_group"])]
        errors += [abs(a-b) for a,b in zip(partner,case["expected"]["partner_total"])]
        errors += [abs(result["localization_share"] - case["expected"]["localization_share"])]
        comparison = dict(pdb=case["pdb"], max_abs_error=max(errors), atol=tolerance,
            passed=max(errors) <= tolerance, source=case["reference_source"])
        records.append(result)
        comparisons.append(comparison)
        print(json.dumps(comparison), flush=True)
    write(output / "six_cases.json", dict(model=engine.identity, new_model_forwards=True, cases=records, comparisons=comparisons))
    with (output / "six_cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pdb", "category", "state", "atom_or_group", "partner_total", "localization_share"])
        for row in records:
            for state, atom, partner in zip(row["states"], row["atom_or_group"], row["partner_total"]):
                writer.writerow([row["pdb"], row["category"], state, atom, partner, row["localization_share"]])
    return dict(cases=len(records), comparisons=comparisons, all_passed=all(c["passed"] for c in comparisons))


def calculate_self(torch, model, adapter, atoms, raw, positions, helpers, device):
    """Exact query-batched self path from the archived worker, with configurable device."""
    from proteinpotts.upstream import load_upstream
    item = adapter.adapt(raw, torch.empty(0, dtype=torch.long), atoms)
    context = {key: value.to(device) for key, value in item["context"].items()}
    h30 = model._forward.__func__.__globals__["h30_self_site"]
    canonical = h30.__globals__["accessibility_bmm"]
    science = inspect.unwrap(canonical).__globals__
    xyz, radii, visible = h30.__globals__["_environment_atoms"](context)
    n = len(raw["seq"])
    owner = torch.cat((torch.arange(n, device=device).repeat_interleave(4), torch.arange(n, device=device).repeat_interleave(10)))
    sidechain = torch.cat((torch.zeros(n*4, dtype=torch.bool, device=device), torch.ones(n*10, dtype=torch.bool, device=device)))
    site = load_upstream().site_descriptors(context["backbone"].float(), context["valid"].float()).float()
    fraction, counts, _, audit = helpers.batched_exposure(torch,
        backbone=context["backbone"], valid_targets=item["eligible_target_mask"].to(device), target_positions=positions,
        environment_xyz=xyz[0], atom_radii=radii[0], environment_visible=visible[0], environment_residue=owner,
        environment_sidechain=sidechain, frozen_directions=model._frozen_directions,
        query_frames=science["geometry"].query_frames, bmm_points=science["bmm_points"],
        squared_sum=science["squared_sum_in_slow_order"], canonical_fraction=science["canonical_fraction_from_count"],
        target_chunk=32, point_chunk=120, atom_chunk=256)
    descriptors = helpers.apply_h30_exposure(torch, site, positions, fraction)
    energies = -model.self_net(descriptors)
    if not bool(energies[0, positions].isfinite().all()):
        raise ValueError("Non-finite self energy.")
    return energies[0, positions].cpu().tolist(), descriptors[0, positions].cpu().tolist(), fraction.cpu().tolist(), counts.cpu().tolist(), audit


def self_panel(engine, output, limit, tolerance, with_rsa):
    import torch
    from proteinpotts import atoms
    source = DATA / "source"
    adapter = module(source / "d0_adapter.py", "NecToR3Adapter")
    legacy = module(source / "legacy_pack.py", "NecToR3Legacy")
    helpers = module(source / "self_energy_20261115_v1/code/worker_v3/self_exposure.py", "NecToR3Exposure")
    metadata = module(source / "self_energy_20261115_v1/code/worker_v3/self_metadata.py", "NecToR3Metadata")
    panel = DATA / "self_panel"
    pins = json.loads((panel / "contract.json").read_text(encoding="utf-8"))["files_sha256"]
    for name in ("inputs.pack", "monitor.jsonl"):
        if sha(panel / name) != pins[name]:
            raise ValueError("Frozen self-panel SHA differs: " + name)
    records = [json.loads(line) for line in (panel / "monitor.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != 763 or sum(r["length"] for r in records) != 246158:
        raise ValueError("Frozen self-panel coverage differs.")
    clusters = metadata.cluster_components(records)
    selected = sorted(records, key=lambda row:(row["length"], int(row["input_id"])))
    if limit is not None:
        selected = selected[:limit]
    rsa_module = module(source / "NecTo_extract_native_rsa.py", "NecToR3RSA") if with_rsa else None
    fields = (["protein_id", "cluster_id", "sample_id", "source", "position", "chain_index", "chain_id", "residue_index", "insertion_code", "native_aa", "exposure_fraction", "accessible_count", "phi_rad", "psi_rad", "phi_valid", "psi_valid", "backbone_class"]
        + ["h_"+aa for aa in AA] + ["self_input_"+str(i).zfill(2) for i in range(13)])
    selected_ids = {str(row["input_id"]) for row in selected}
    reference = {}
    with gzip.open(panel / "reference_sites.csv.gz", "rt", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["protein_id"] in selected_ids:
                reference[(row["protein_id"], int(row["position"]))] = ([float(row["h_"+a]) for a in AA], [float(row["self_input_"+str(i).zfill(2)]) for i in range(13)])
    summaries, count, maximum_h, maximum_input = [], 0, 0., 0.
    rsa_stream = gzip.open(output / "native_rsa.csv.gz", "wt", encoding="utf-8", newline="") if with_rsa else None
    rsa_writer = csv.writer(rsa_stream) if rsa_stream else None
    if rsa_writer:
        rsa_writer.writerow(rsa_module.HEADER)
    try:
        with (panel / "inputs.pack").open("rb") as packed, gzip.open(output / "self_sites.csv.gz", "wt", encoding="utf-8", newline="") as stream, torch.inference_mode():
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in selected:
                packed.seek(record["offset"])
                blob = packed.read(record["nbytes"])
                if hashlib.sha256(blob).hexdigest() != record["blob_sha"]:
                    raise ValueError("Frozen self-panel blob differs.")
                raw = legacy.normalize(torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False))
                if legacy.content_hash(raw) != record["content_sha"]:
                    raise ValueError("Normalized self-panel coordinate content differs.")
                eligible, valid = adapter.eligible_mask(raw)
                positions = eligible.nonzero().flatten().tolist()
                h, descriptors, fractions, counts, audit = calculate_self(torch,engine.model,adapter,atoms,raw,positions,helpers,engine.device)
                phi, psi = metadata.backbone_angles(torch, raw, valid)
                errors_h, errors_input = [], []
                for ordinal, position in enumerate(positions):
                    ci, chain, residue, insertion = metadata.chain_identity(raw, position)
                    row = dict(protein_id=str(record["input_id"]),cluster_id=clusters[str(record["input_id"])],sample_id=record["sample_id"],source=record["source"],position=position,chain_index=ci,chain_id=chain,residue_index=residue,insertion_code=insertion,native_aa=raw["seq"][position],exposure_fraction=fractions[ordinal],accessible_count=counts[ordinal],phi_rad="" if phi[position] is None else phi[position],psi_rad="" if psi[position] is None else psi[position],phi_valid=phi[position] is not None,psi_valid=psi[position] is not None,backbone_class=metadata.backbone_class(phi[position],psi[position]))
                    row.update({"h_"+a:h[ordinal][i] for i,a in enumerate(AA)})
                    row.update({"self_input_"+str(i).zfill(2):descriptors[ordinal][i] for i in range(13)})
                    expected_h, expected_input = reference[(row["protein_id"],position)]
                    errors_h.extend(abs(a-b) for a,b in zip(h[ordinal],expected_h))
                    errors_input.extend(abs(a-b) for a,b in zip(descriptors[ordinal],expected_input))
                    writer.writerow(row)
                    count += 1
                if rsa_writer:
                    lookup = rsa_module.atom_table(atoms.ATOM_NAMES)
                    area = rsa_module.site_areas(raw,lookup,rsa_module.unit_sphere(960),rsa_module.visible_counts_numpy)
                    rsa_module.write_sites(rsa_writer,raw,record,eligible.tolist(),area)
                maximum_h=max(maximum_h,max(errors_h,default=0.))
                maximum_input=max(maximum_input,max(errors_input,default=0.))
                summary=dict(protein_id=str(record["input_id"]),eligible_positions=len(positions),raw_positions=record["length"],max_h_error=max(errors_h,default=0.),max_input_error=max(errors_input,default=0.),exposure_audit=audit)
                summaries.append(summary)
                write(output / "self_progress.json",dict(completed_structures=len(summaries),requested_structures=len(selected),eligible_positions=count))
                print(json.dumps({k:v for k,v in summary.items() if k!="exposure_audit"}),flush=True)
    finally:
        if rsa_stream:
            rsa_stream.close()
    complete = limit is None or limit >= 763
    if complete and count != 246095:
        raise ValueError("Full self-panel eligible denominator differs.")
    rsa_comparison=None
    if with_rsa:
        with gzip.open(output/"native_rsa.csv.gz","rt",encoding="utf-8") as stream:
            fresh_rsa={(row["protein_id"],int(row["position"])):row for row in csv.DictReader(stream)}
        with gzip.open(panel/"reference_native_rsa.csv.gz","rt",encoding="utf-8") as stream:
            old_rsa={(row["protein_id"],int(row["position"])):row for row in csv.DictReader(stream) if row["protein_id"] in selected_ids}
        if fresh_rsa.keys()!=old_rsa.keys():raise ValueError("Fresh RSA row identities differ")
        numeric=("sasa_A2","rsa","expected_atoms","observed_atoms","native_complete","model_eligible")
        rsa_error=0.;finite_mask_equal=True
        for key,row in fresh_rsa.items():
            for field in numeric:
                new,old=row[field],old_rsa[key][field]
                finite_mask_equal &= bool(new)==bool(old)
                if new and old:rsa_error=max(rsa_error,abs(float(new)-float(old)))
        rsa_comparison=dict(rows=len(fresh_rsa),max_abs_error=rsa_error,finite_mask_equal=finite_mask_equal,atol=1e-9,passed=finite_mask_equal and rsa_error<=1e-9)
    result=dict(structures=len(summaries),eligible_positions=count,full_panel=complete,
        max_h_error=maximum_h,max_self_input_error=maximum_input,atol=tolerance,
        all_passed=maximum_h<=tolerance and maximum_input<=tolerance and (rsa_comparison is None or rsa_comparison["passed"]),
        native_rsa_recomputed=with_rsa,rsa_comparison=rsa_comparison,per_structure=summaries)
    write(output / "self_receipt.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--mode",choices=("contacts","self","all"),default="contacts")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--limit-structures",type=int,help="Explicit subset for a self-panel smoke; never reported as full reproduction")
    parser.add_argument("--with-rsa",action="store_true",help="Also recompute independent native heavy-atom RSA from coordinates (CPU-intensive)")
    parser.add_argument("--atol",type=float,default=3e-5)
    args=parser.parse_args()
    if args.limit_structures is not None and args.limit_structures<1:
        raise ValueError("limit-structures must be positive")
    args.output=args.output.resolve()
    if args.output.is_relative_to(ROOT/"data"):
        raise ValueError("Fresh outputs must remain separate from frozen data")
    args.output.mkdir(parents=True,exist_ok=False)
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(15,b"NecTo-R3",0,0,0)
    sys.path.insert(0,str(ROOT/"code/src"))
    import torch
    from necto.api import Engine
    torch.use_deterministic_algorithms(True)
    started=time.monotonic()
    engine=Engine(args.checkpoint,args.device)
    process=identify(args.device)
    write(args.output/"startup.json",process)
    output=dict(schema="NecTo-Result3-forward-v1",model=engine.identity,process=process,new_model_forwards=True)
    with torch.inference_mode():
        if args.mode in ("contacts","all"):
            directory=args.output/"contacts";directory.mkdir()
            output["contacts"]=contacts(engine,directory,args.atol)
        if args.mode in ("self","all"):
            directory=args.output/"self";directory.mkdir()
            output["self"]=self_panel(engine,directory,args.limit_structures,args.atol,args.with_rsa)
    output["elapsed_seconds"]=time.monotonic()-started
    output["all_requested_checks_passed"]=all(v["all_passed"] for k,v in output.items() if k in ("contacts","self"))
    write(args.output/"receipt.json",output)
    return 0 if output["all_requested_checks_passed"] else 1


if __name__=="__main__":
    if sys.platform.startswith("linux") and not os.environ.get("NECTO_R3_PROCESS_NAMED"):
        environment=dict(os.environ,NECTO_R3_PROCESS_NAMED="1")
        environment["NECTO_R3_PYTHON"]=sys.executable
        search=[str(ROOT),str(ROOT/"code/src")]+[str(Path(p).resolve()) for p in sys.path if p]
        environment["PYTHONPATH"]=os.pathsep.join(dict.fromkeys(search))
        os.execve(sys.executable,["NecTo-R3","-m","reproduction.infer_result03",*sys.argv[1:]],environment)
    if os.environ.get("NECTO_R3_PYTHON"):
        sys.executable=os.environ["NECTO_R3_PYTHON"]
    raise SystemExit(main())
