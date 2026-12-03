"""NecTo R1 gated worker: one selected variant, shared frozen150k schedule.

Modes: seal monitor masks; validate a checkpoint; finite whole16 pilot;
or formal training gated by the exact R0 passed bindings. No SSH or scheduler.
"""
import argparse
import collections
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.factory import (BuildSpec, CHECKPOINT_SCHEMA, IDENTITY_SCHEMA, build_model,
                              code_pins, load_checkpoint, owning_paths, sha, validate_payload)

KINDS = ("single", "pair", "block", "all")
CODE_ROOT = Path(__file__).resolve().parents[1]


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".pending")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".pending")
    with temp.open("wb") as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def state_digest(value):
    h = hashlib.sha256()
    def walk(x):
        if torch.is_tensor(x):
            h.update(str(x.dtype).encode()); h.update(str(tuple(x.shape)).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, np.ndarray):
            h.update(str(x.dtype).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str): h.update(str(k).encode()); walk(x[k])
        elif isinstance(x, (tuple, list)):
            for item in x: walk(item)
        else: h.update(repr(x).encode())
    walk(value)
    return h.hexdigest()


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(value):
    random.setstate(value["python"]); np.random.set_state(value["numpy"])
    torch.set_rng_state(value["cpu"].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in value["cuda"]])


def learning_rate(step, contract):
    cfg = contract["learning_rate"]
    warmup, end, peak, floor = cfg["warmup_updates"], cfg["cosine_end_update"], cfg["peak"], cfg["floor"]
    if step < warmup: return peak * (step + 1) / warmup
    if step >= end: return floor
    return floor + (peak - floor) * .5 * (1 + math.cos(math.pi * (step - warmup) / (end - warmup)))


def microbatch_objective(nll, reg_numerator, structures, total_reg_denominator, coefficient):
    """Structure-weighted ID loss + wholebatch-denominator K regularization."""
    need(0 < structures <= 16 and total_reg_denominator > 0, "invalid wholebatch loss denominator")
    return nll * (structures / 16.) + coefficient * reg_numerator / total_reg_denominator


def verify_gate(gate_path, expected):
    gate_path = Path(gate_path)
    gate = json.loads(gate_path.read_text())
    need(gate.get("schema") == "NecTo_R0_gate_v1" and gate.get("state") == "passed", "R0 gate is not explicitly passed")
    need(gate.get("bindings") == expected, "R0 gate bindings do not exactly match this run")
    entries = gate.get("gates", {})
    need(bool(entries), "R0 gate has no constituent checks")
    for name, entry in entries.items():
        need(entry.get("passed") is True, "R0 constituent not passed: " + name)
        need(bool(entry.get("receipt_path")) and bool(entry.get("receipt_sha256")), "R0 constituent receipt absent: " + name)
        receipt = Path(entry["receipt_path"])
        if not receipt.is_absolute(): receipt = gate_path.parent / receipt
        need(sha(receipt) == entry["receipt_sha256"], "R0 receipt SHA mismatch: " + name)
    return gate


def identity_check(path):
    need(path is not None, "approved NecTo_entry --gpu-check identity receipt required")
    receipt = json.loads(Path(path).read_text())
    need(receipt.get("pid") == os.getpid(), "launcher identity PID differs")
    need(receipt.get("comm", "").startswith("NecTo"), "launcher comm is not NecTo")
    actual = [s.decode() for s in Path("/proc/self/cmdline").read_bytes().split(b"\0") if s]
    need(actual and Path(actual[0].strip()).name.startswith("NecTo"), "actual argv0 not NecTo")
    live_ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    need(str(receipt.get("start_ticks")) == live_ticks, "launcher PID identity stale")
    need(Path("/proc/self/comm").read_text().strip().startswith("NecTo"), "actual comm not NecTo")
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"], text=True, timeout=20)
    own = [line.split(",", 1)[1].strip() for line in output.splitlines() if line.split(",", 1)[0].strip() == str(os.getpid())]
    need(own and all(Path(x.strip()).name.startswith("NecTo") for x in own), "actual GPU process not clearly NecTo")
    return dict(receipt, nvidia_smi_reverified_names=own)


def group_ids(dataset, ids, token_limit=3000):
    groups, current, longest = [], [], 0
    for value in ids:
        input_id = int(value)
        row, _ = dataset.rows(input_id)
        length = row["length"]
        if current and (len(current) + 1) * max(longest, length) > token_limit:
            groups.append(current); current, longest = [], 0
        current.append(input_id); longest = max(longest, length)
    if current: groups.append(current)
    return groups


def collate_contexts(items):
    contexts = [x["context"] for x in items]
    n = max(x["valid"].shape[1] for x in contexts)
    context = {}
    for key in contexts[0]:
        example = contexts[0][key]
        shape = (len(items), n, *example.shape[2:])
        result = torch.full(shape, 20 if key == "sequence" else 0, dtype=example.dtype)
        for row, item in enumerate(contexts):
            length = item[key].shape[1]
            result[row, :length] = item[key][0]
        context[key] = result
    labels = torch.zeros(len(items), n, dtype=torch.long)
    for row, item in enumerate(items):
        length = item["labels"].shape[1]
        labels[row, :length] = item["labels"][0].clamp_min(0)
    return context, labels


def to_device(value, device):
    return {k: v.to(device) for k, v in value.items()}


def add_noise(context, eps, seed):
    # Owning noisy_context generator/draw order, on the final padded microbatch.
    generator = torch.Generator(device=context["backbone"].device).manual_seed(seed)
    x = context["backbone"]
    context["backbone"] = x + eps * torch.randn(x.shape, device=x.device, generator=generator)
    sc = context["sidechain_coordinates"]
    noise = torch.randn(sc.shape, device=sc.device, generator=generator)
    context["sidechain_coordinates"] = torch.where(context["atom_visible"][..., None], sc + eps * noise, torch.zeros_like(sc))
    return context


class Data:
    def __init__(self, args):
        from adapter.d0_adapter import D0Dataset, dependencies, open_readonly
        legacy, atoms = dependencies(args.legacy, args.atoms)
        self.source = D0Dataset(args.pool, args.draw_index, legacy, atoms)
        self.manifest = open_readonly(args.data_manifest)
        counts = {r[0]: r[1] for r in self.manifest.execute("SELECT split,count(*) FROM samples GROUP BY split")}
        need(counts == {"train": 1281209, "monitor": 1280}, "frozen D0 manifest denominator differs")
        need(self.manifest.execute("SELECT count(*) FROM excluded").fetchone()[0] == 0, "manifest exclusions require preregistered shared draw remap")
        binding = {r[0]: json.loads(r[1]) for r in self.manifest.execute("SELECT key,value FROM contract")}
        for field, value in (("pool", args.pool), ("draw_index", args.draw_index), ("draws", args.draws), ("schedule", args.schedule)):
            need(Path(binding[field]).resolve() == Path(value).resolve(), "manifest source path differs: " + field)
        self.atoms = atoms
        self.cache = collections.OrderedDict()

    def load(self, input_id):
        if input_id not in self.cache:
            frozen = self.manifest.execute("SELECT * FROM samples WHERE id=?", (int(input_id),)).fetchone()
            need(frozen is not None, "ID absent from pinned D0 manifest")
            source, _ = self.source.rows(input_id)
            for field in ("sample_id", "split", "length", "blob_sha", "content_sha", "nbytes", "valid_residues"):
                need(source[field] == frozen[field], "pool row differs from pinned manifest: " + field)
            payload, provenance = self.source.load(input_id)
            self.cache[input_id] = payload
            if len(self.cache) > 64: self.cache.popitem(last=False)
        else: self.cache.move_to_end(input_id)
        return self.cache[input_id]

    def close(self): self.source.close(); self.manifest.close()


def sampler_batch(payloads):
    from adapter.d0_adapter import eligible_mask
    n = max(len(p["seq"]) for p in payloads)
    x = torch.zeros(len(payloads), n, 4, 3)
    eligible = torch.zeros(len(payloads), n, dtype=torch.bool)
    for row, payload in enumerate(payloads):
        length = len(payload["seq"])
        x[row, :length] = payload["xyz"][:, :4]
        eligible[row, :length] = eligible_mask(payload)[0]
    return dict(X=x, mask=eligible)


def prepare(model, data, ids, kind, seed, step, contract, device):
    from adapter.d0_adapter import adapt
    from proteinpotts.full_data import sample_targets
    from proteinpotts.upstream import load_upstream
    from pottsenergy.graph import reciprocal_slot, edge_mask
    groups = group_ids(data.source, ids, contract["training"]["microbatch_token_limit"])
    prepared, denominator = [], 0
    mask_hash, noise_hash = hashlib.sha256(), hashlib.sha256()
    for j, group in enumerate(groups):
        payloads = [data.load(i) for i in group]
        sampler = sampler_batch(payloads)
        draw_seed = seed * 1000000 + step * 32 + j
        targets = sample_targets(sampler, kind, draw_seed, 48)
        need(not bool((targets & ~sampler["mask"]).any()), "sampler selected unknown/invalid target")
        mask_hash.update(targets.numpy().tobytes())
        items = [adapt(payload, targets[row, :len(payload["seq"])].nonzero().flatten(), data.atoms) for row, payload in enumerate(payloads)]
        context, labels = collate_contexts(items)
        context = add_noise(to_device(context, device), contract["training"]["coordinate_noise_std_angstrom"], draw_seed + 100000000)
        labels = labels.to(device)
        noise_hash.update(context["backbone"].detach().cpu().numpy().tobytes())
        noise_hash.update(context["sidechain_coordinates"].detach().cpu().numpy().tobytes())
        with torch.no_grad():
            index = model.base.features._dist(context["backbone"][:, :, 1].float(), context["valid"].float())[1]
            keep = edge_mask(index, reciprocal_slot(index), context["valid"].float())
            keep = load_upstream().coupling_support(context["backbone"], index, keep, model.base.config.coupling_cutoff)
            count = int(keep.sum()) * 19 ** 2
        denominator += count
        prepared.append((context, labels, len(group), index, count))
    need(denominator > 0, "whole effective batch has no active coupling regularizer denominator")
    return prepared, denominator, mask_hash.hexdigest(), noise_hash.hexdigest()


def update(model, optimizer, data, ids, kind, seed, step, contract, device):
    from models import conditional_loss20
    need(len(ids) == 16, "effective batch must contain exactly16 structures")
    prepared, denominator, mh, nh = prepare(model, data, ids, kind, seed, step, contract, device)
    model.train(); optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(seed * 1000000 + step)
    lr = learning_rate(step, contract)
    for group in optimizer.param_groups: group["lr"] = lr
    nll_sum, reg_sum, correct, targets = 0., 0., 0, 0
    started = time.monotonic()
    for context, labels, n, index, count in prepared:
        output = model(context)
        need(torch.equal(output["E_idx"], index), "regularizer/prepared graph differs from model graph")
        need(float(output["reg_denominator"].detach()) == max(count, 19 ** 2), "native20 regularizer count differs")
        metrics = conditional_loss20(model, output, labels, regularizer=0.)
        loss = microbatch_objective(metrics["nll"], output["reg_numerator"], n, denominator, contract["R1_regularization"]["coefficient"])
        need(torch.isfinite(loss), "nonfinite wholebatch micro loss")
        loss.backward()
        nll_sum += float(metrics["nll"].detach()) * n / 16.
        reg_sum += float(output["reg_numerator"].detach()) / denominator
        correct += int(metrics["correct"]); targets += int(metrics["count"])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), contract["optimizer"]["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    return dict(nll=nll_sum, reg=reg_sum, loss=nll_sum + contract["R1_regularization"]["coefficient"] * reg_sum,
                grad_norm=float(norm), lr=lr, correct=correct, targets=targets,
                effective_structures=16, microbatches=len(prepared), regularizer_denominator=denominator,
                target_sha256=mh, noise_sha256=nh, seconds=time.monotonic() - started)


def freeze_monitor(args, data, manifest_sha):
    from proteinpotts.full_data import sample_targets
    ids = [int(r[0]) for r in data.source.pool.execute("SELECT id FROM samples WHERE split='monitor' ORDER BY id")]
    need(len(ids) == 1280, "monitor denominator must be original1280")
    rows = []
    for index, input_id in enumerate(ids):
        payload = data.load(input_id)
        masks = {}
        for k, kind in enumerate(KINDS):
            seed = 7303 * 100000 + k * 10000 + index
            masks[kind] = sample_targets(sampler_batch([payload]), kind, seed, 48)[0].nonzero().flatten().tolist()
        rows.append(dict(input_id=input_id, targets=masks))
    source = inspect.getsourcefile(sample_targets)
    from proteinpotts import data as original_data
    value = dict(schema="NecTo_R1_monitor_masks_v1", data_manifest_sha256=manifest_sha,
                 seed=7303, seed_rule="7303*100000+kind_index*10000+input_id_sorted_rank", kinds=list(KINDS),
                 sampler_sha256=sha(source), sampler_source=str(source),
                 delegated_sampler_sha256=sha(inspect.getsourcefile(original_data.sample_targets)), structures=1280, rows=rows)
    if args.monitor_masks.exists():
        need(json.loads(args.monitor_masks.read_text()) == value, "refusing to replace a different sealed monitor mask file")
    else: atomic_json(args.monitor_masks, value)
    return dict(path=str(args.monitor_masks), sha256=sha(args.monitor_masks), structures=1280, immutable_new_file=True)


def queue_analysis(out, checkpoint, payload, monitor_masks, monitor_sha):
    step = payload["step"]
    request = dict(schema="NecTo_R1_evaluation_request_v1", step=step, checkpoint=str(checkpoint),
                   checkpoint_sha256=sha(checkpoint), identity=payload["identity"], variant=payload["variant"], seed=payload["seed"],
                   monitor_masks=str(monitor_masks), monitor_masks_sha256=monitor_sha, tasks=["validation", "PPI_full"],
                   ranking_eligible=payload["identity"]["ranking_eligible"])
    path = out / "evaluation_queue" / f"step{step:06d}.json"
    if path.exists(): need(json.loads(path.read_text()) == request, "analysis queue request identity changed")
    else: atomic_json(path, request)


def wait_evaluation(out, step, checkpoint_sha, stop):
    path = out / "evaluation_results" / f"step{step:06d}" / "completion.json"
    while not stop[0]:
        if path.exists():
            value = json.loads(path.read_text())
            need(value.get("schema") == "NecTo_R1_evaluation_completion_v1" and value.get("step") == step, "evaluation completion schema/step differs")
            need(value.get("checkpoint_sha256") == checkpoint_sha, "evaluation completed against another checkpoint")
            for task in ("validation", "PPI_full"):
                if value.get(task, {}).get("state") == "failed": raise ValueError("checkpoint evaluation failed: " + task)
            if all(value.get(task, {}).get("state") == "passed" for task in ("validation", "PPI_full")): return True
        time.sleep(5)
    return False


def merge_validation(out, step, checkpoint_sha, validation):
    root = out / "evaluation_results" / f"step{step:06d}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "completion.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "completion.json"
        base = dict(schema="NecTo_R1_evaluation_completion_v1", step=step, checkpoint_sha256=checkpoint_sha)
        if path.exists():
            base = json.loads(path.read_text())
            need(base.get("step") == step and base.get("checkpoint_sha256") == checkpoint_sha, "concurrent evaluation identity differs")
        base["validation"] = validation
        atomic_json(path, base)


@torch.no_grad()
def validate_checkpoint(args, spec, data, manifest_sha):
    from adapter.d0_adapter import adapt
    from models import conditional_loss20
    model, payload = load_checkpoint(args.validate_checkpoint, spec, args.contract, CODE_ROOT, args.device)
    need(payload["identity"]["data_manifest_sha256"] == manifest_sha, "validation manifest differs")
    masks = json.loads(args.monitor_masks.read_text())
    monitor_sha = sha(args.monitor_masks)
    need(masks.get("schema") == "NecTo_R1_monitor_masks_v1" and masks["structures"] == 1280, "not frozen1280 monitor masks")
    need(masks["data_manifest_sha256"] == manifest_sha, "monitor mask manifest differs")
    need(payload["identity"].get("monitor_masks_sha256") == monitor_sha, "checkpoint monitor mask pin differs")
    ids = [int(r[0]) for r in data.source.pool.execute("SELECT id FROM samples WHERE split='monitor' ORDER BY id")]
    need([r["input_id"] for r in masks["rows"]] == ids, "monitor masks missing/reordered/extra IDs")
    fixed = {r["input_id"]: r for r in masks["rows"]}
    model.eval(); rows = []
    for kind in KINDS:
        for group in group_ids(data.source, ids):
            items = [adapt(data.load(i), fixed[i]["targets"][kind], data.atoms) for i in group]
            context, labels = collate_contexts(items)
            output = model(to_device(context, args.device)); labels = labels.to(args.device)
            metrics = conditional_loss20(model, output, labels, regularizer=0.)
            endpoints = model.energy(output, labels)
            for row, input_id in enumerate(group):
                positions = output["targets"][row].nonzero().flatten()
                result = dict(input_id=input_id, kind=kind, nll=float(metrics["per_structure_nll"][row]), targets=len(positions))
                if kind in ("single", "pair"):
                    self_field = output["self_energy"][row, positions].double()
                    visible_field = output["visible_energy"][row, positions].double()
                    if len(positions) == 1:
                        all_e = self_field[0] + visible_field[0]
                        label = int(labels[row, positions[0]])
                    else:
                        i, j = positions.tolist()
                        slots = ((output["E_idx"][row, i] == j) & output["edge_keep"][row, i]).nonzero().flatten()
                        need(len(slots) <= 1, "duplicate HH edge during validation")
                        coupling = self_field.new_zeros(20, 20)
                        if len(slots):
                            q = model.base.gauge.Q.double()
                            coupling = q @ output["K_energy"][row, i, slots[0]].double() @ q.T
                        all_e = ((self_field[0, :, None] + self_field[1, None, :]) +
                                 (visible_field[0, :, None] + visible_field[1, None, :]) + coupling).flatten()
                        label = int(labels[row, i]) * 20 + int(labels[row, j])
                    error = float((all_e[label] - endpoints[row]).abs())
                    need(error <= 1e-8, "independent validation20/400 native endpoint mismatch")
                    raw = all_e[label] + torch.logsumexp(-all_e, dim=0)
                    result.update(exact_raw_joint_nll=float(raw), exact_per_target_nll=float(raw / len(positions)),
                                  independently_enumerated_states=all_e.numel(), endpoint_error=error)
                rows.append(result)
    by_id = collections.defaultdict(list)
    for row in rows: by_id[row["input_id"]].append(row["nll"])
    need(len(rows) == 1280 * 4 and all(len(v) == 4 for v in by_id.values()), "validation denominator not1280x4")
    root = args.out / "evaluation_results" / f"step{payload['step']:06d}" / "validation"
    root.mkdir(parents=True, exist_ok=True)
    row_path = root / "per_structure.jsonl"
    with row_path.open("w") as stream:
        for row in rows: stream.write(json.dumps(row, allow_nan=False) + "\n")
    result = dict(schema="NecTo_R1_validation_result_v1", state="passed", step=payload["step"], structures=1280,
                  masks=5120, unknown_targets=0, monitor_masks_sha256=monitor_sha,
                  per_structure_four_task_mean_nll=sum(sum(v) / 4 for v in by_id.values()) / 1280,
                  per_task_nll={kind: sum(r["nll"] for r in rows if r["kind"] == kind) / 1280 for kind in KINDS},
                  exact_single_pair_independent=True, precision="FP32 forward; FP64 canonical exact", per_structure_path=str(row_path))
    path = root / "result.json"; atomic_json(path, result)
    merge_validation(args.out, payload["step"], sha(args.validate_checkpoint), dict(state="passed", result_path=str(path), result_sha256=sha(path), structures=1280, masks=5120))
    return result


def setup_runtime(args):
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    need(torch.device(args.device).type == "cuda" and torch.cuda.is_available(), "training/validation requires authorized server CUDA")
    torch.cuda.set_device(torch.device(args.device)); probe = torch.empty(1, device=args.device)
    runtime = identity_check(args.identity_receipt)
    del probe
    return runtime


def execute(args):
    spec = BuildSpec(str(args.base_worker), str(args.experiment), str(args.initial), str(args.monomer_root), args.monomer_ready_sha, tuple(args.code_path))
    owning_paths(spec)
    contract = json.loads(args.contract.read_text())
    need(contract.get("schema") == "NecTo_PPI_self_atom_implementation_R0_R1_v1", "unsupported scientific contract")
    manifest_sha = sha(args.data_manifest)
    data = Data(args)
    try:
        if args.freeze_monitor_only:
            result = freeze_monitor(args, data, manifest_sha)
            print(json.dumps(result), flush=True); return result
        args.out.mkdir(parents=True, exist_ok=True)
        runtime = setup_runtime(args)
        if args.validate_checkpoint:
            return validate_checkpoint(args, spec, data, manifest_sha)
        formal = args.engineering_pilot == 0
        if formal:
            need(args.variant in contract["bridge"]["variants"], "variant is outside this preregistered R1 round")
            need(args.gate is not None and args.monitor_masks is not None, "formal training needs R0 gate and frozen monitor masks")
        else:
            need(2 <= args.engineering_pilot <= 10, "engineering pilot must be2..10 finite logical updates")
            need(not args.resume, "pilot replay must begin in its own fresh output directory")
        need(0 < args.target_step <= 150000, "target-step outside frozen150k budget")
        draw_sha, schedule_sha = sha(args.draws), sha(args.schedule)
        need(draw_sha == contract["data"]["draw_sha256"] and schedule_sha == contract["data"]["schedule_sha256"], "shared150k draw/schedule pins differ")
        need(sha(args.initial) == contract["bridge"]["initial_sha256"], "initial source pin differs")
        monitor_sha = sha(args.monitor_masks) if args.monitor_masks else None
        pins = code_pins(CODE_ROOT)
        bindings = dict(scientific_contract_sha256=sha(args.contract), data_manifest_sha256=manifest_sha,
                        draws_sha256=draw_sha, schedule_sha256=schedule_sha, monomer_ready_sha256=args.monomer_ready_sha,
                        initial_sha256=sha(args.initial), code_sha256=pins, monitor_masks_sha256=monitor_sha)
        gate = verify_gate(args.gate, bindings) if formal else None
        identity = dict(schema=IDENTITY_SCHEMA, variant=args.variant, seed=args.seed, **bindings,
                        ranking_eligible=formal, engineering_pilot=not formal)
        draws, schedule = np.load(args.draws, mmap_mode="r"), np.load(args.schedule, mmap_mode="r")
        need(draws.dtype == np.int64 and draws.shape == (2400000,) and schedule.dtype == np.int64 and schedule.shape == (2400000, 3), "not the shared frozen150k arrays")
        model, base_config, dependencies = build_model(spec, args.variant, args.seed, args.device)
        opt = contract["optimizer"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=contract["learning_rate"]["peak"], betas=tuple(opt["betas"]), eps=opt["eps"], weight_decay=opt["weight_decay"])
        identity_path, trace = args.out / "identity.json", args.out / "training.jsonl"
        if identity_path.exists():
            need(args.resume and json.loads(identity_path.read_text()) == identity, "existing run identity differs or explicit --resume omitted")
        else:
            need(not args.resume and not (trace.exists() and trace.stat().st_size), "uncommitted existing training trace")
            atomic_json(identity_path, identity)
            atomic_json(args.out / "build_spec.json", dict(spec.__dict__, code_paths=list(spec.code_paths)))
            atomic_json(args.out / "launch.json", dict(runtime=runtime, base_config=base_config, dependency_sha256=dependencies, formal_gate=gate,
                                                        formal_training=formal, ranking_eligible=formal, variant=args.variant, seed=args.seed))
        step, generations = 0, []
        stop = [False]
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
        def payload(at_step):
            return dict(schema=CHECKPOINT_SCHEMA, step=at_step, variant=args.variant, seed=args.seed,
                        model=model.state_dict(), base_config=base_config, identity=identity)
        def save(at_step):
            nonlocal generations
            path = args.out / f"recovery_{at_step:06d}.pt"
            value = payload(at_step)
            value["recovery"] = dict(optimizer=optimizer.state_dict(), rng=capture_rng(), draw_offset=at_step * 16,
                                      trace_bytes=trace.stat().st_size if trace.exists() else 0)
            atomic_torch(path, value)
            record = dict(step=at_step, file=path.name, sha256=sha(path), bytes=path.stat().st_size)
            generations = ([g for g in generations if g["file"] != path.name] + [record])[-2:]
            atomic_json(args.out / "checkpoint_pointer.json", dict(generations=generations))
            # The pointer indexes the newest two committed generations only.
            # Keep every historical recovery file; this worker never deletes it.
            return path
        def restore(path):
            value = torch.load(path, map_location=args.device, weights_only=False)
            validate_payload(value)
            need(value["identity"] == identity and value["base_config"] == base_config, "recovery scientific identity differs")
            recovery = value["recovery"]
            need(recovery["draw_offset"] == value["step"] * 16, "recovery draw offset differs")
            model.load_state_dict(value["model"]); optimizer.load_state_dict(recovery["optimizer"]); restore_rng(recovery["rng"])
            with trace.open("a+b") as stream:
                need(stream.seek(0, 2) >= recovery["trace_bytes"], "trace shorter than committed recovery")
                stream.truncate(recovery["trace_bytes"])
            return value["step"]
        if args.resume:
            pointer = json.loads((args.out / "checkpoint_pointer.json").read_text())
            generations = pointer["generations"]
            recovered = False
            for item in reversed(generations):
                path = args.out / item["file"]
                if path.is_file() and sha(path) == item["sha256"]:
                    step = restore(path); recovered = True; break
            need(recovered, "no hash-verified committed recovery checkpoint")
        else:
            save(0)
        target = args.target_step if formal else args.engineering_pilot
        need(step <= target, "requested target precedes committed state")
        def state(stage, **extra):
            atomic_json(args.out / "state.json", dict(stage=stage, step=step, draw_offset=step * 16, ranking_eligible=formal,
                                                       runtime=runtime, identity_sha256=sha(identity_path), updated_unix=time.time(), **extra))
        def analysis(at_step):
            path = args.out / f"step{at_step:06d}.pt"
            if path.exists():
                value = torch.load(path, map_location="cpu", weights_only=False)
                need(value["step"] == at_step and value["identity"] == identity, "existing analysis node identity differs")
            else: atomic_torch(path, payload(at_step))
            queue_analysis(args.out, path, payload(at_step), args.monitor_masks, monitor_sha)
            state("waiting_evaluation", checkpoint=str(path), checkpoint_sha256=sha(path))
            return wait_evaluation(args.out, at_step, sha(path), stop)
        if formal and step and step % 5000 == 0:
            if not analysis(step): state("checkpointed_stopped"); return
        first_pilot = None
        expected = None
        replay = False
        last_save = time.monotonic()
        state("running_formal" if formal else "engineering_pilot_not_ranked")
        while step < target and not stop[0]:
            ids = draws[step * 16:(step + 1) * 16].tolist()
            kind_index = int(schedule[step * 16, 0]); need(0 <= kind_index < 4, "invalid frozen task index")
            metrics = update(model, optimizer, data, ids, KINDS[kind_index], args.seed, step, contract, args.device)
            step += 1
            row = dict(step=step, input_ids=ids, kind=KINDS[kind_index], ranking_eligible=formal, **metrics)
            with trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n"); stream.flush(); os.fsync(stream.fileno())
            print(json.dumps(dict(step=step, variant=args.variant, nll=metrics["nll"], reg=metrics["reg"], microbatches=metrics["microbatches"], engineering_pilot=not formal)), flush=True)
            if not formal and step == 1 and not replay: first_pilot = save(step)
            if not formal and step == 2:
                stable = {k: metrics[k] for k in ("nll", "reg", "loss", "grad_norm", "target_sha256", "noise_sha256", "regularizer_denominator")}
                dig = state_digest(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng()))
                if expected is None:
                    expected = (stable, dig)
                    step = restore(first_pilot); replay = True
                    continue
                need(stable == expected[0] and dig == expected[1], "whole16 effective-batch bitwise recovery gate failed")
                atomic_json(args.out / "whole16_recovery_gate.json", dict(schema="NecTo_R1_whole16_recovery_gate_v1", passed=True,
                            logical_updates=2, actual_second_update_replayed=True, effective_structures_per_update=16,
                            ranking_eligible=False, variant=args.variant, seed=args.seed, identity=identity,
                            state_sha256=dig, metrics=stable))
            if time.monotonic() - last_save >= 300 or step % 5000 == 0 or stop[0]: save(step); last_save = time.monotonic()
            if formal and step % 5000 == 0:
                if not analysis(step): break
            state("running_formal" if formal else "engineering_pilot_not_ranked", last_metrics=metrics)
        save(step)
        if stop[0]: state("checkpointed_stopped")
        else:
            state("fixed_budget_complete" if formal else "engineering_pilot_complete_not_ranked")
            atomic_json(args.out / "completion.json", dict(schema="NecTo_R1_training_completion_v1", state="passed", step=step,
                        variant=args.variant, seed=args.seed, ranking_eligible=formal, identity=identity,
                        fixed_budget_completed=step == target, prediction_improvement_claim=False))
        return dict(step=step, formal=formal)
    finally:
        data.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("contract", "data-manifest", "pool", "draw-index", "draws", "schedule", "legacy", "atoms", "base-worker", "experiment", "initial", "monomer-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--monomer-ready-sha", required=True)
    p.add_argument("--monitor-masks", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument("--identity-receipt", type=Path)
    p.add_argument("--variant", choices=("H00", "H10", "H20", "H30"), default="H00")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-step", type=int, default=20000)
    p.add_argument("--engineering-pilot", type=int, default=0)
    p.add_argument("--freeze-monitor-only", action="store_true")
    p.add_argument("--validate-checkpoint", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--code-path", action="append", default=[])
    p.add_argument("--device", default="cuda:0")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    need(not (args.freeze_monitor_only and args.validate_checkpoint), "choose one mode")
    need(not (args.freeze_monitor_only or args.validate_checkpoint) or args.monitor_masks is not None, "monitor mode requires new sealed mask path")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ("validation.worker.lock" if args.validate_checkpoint else "worker.lock")).open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        execute(args)
    except Exception as error:
        failure = dict(schema="NecTo_R1_worker_failure_v1", state="failed", error=repr(error), traceback=traceback.format_exc(), time=time.time())
        atomic_json(args.out / ("validation_failure.json" if args.validate_checkpoint else "failure.json"), failure)
        if args.validate_checkpoint:
            value = torch.load(args.validate_checkpoint, map_location="cpu", weights_only=False)
            merge_validation(args.out, value["step"], sha(args.validate_checkpoint), dict(state="failed", failure_path=str(args.out / "validation_failure.json")))
        raise
    finally:
        lock.close()
