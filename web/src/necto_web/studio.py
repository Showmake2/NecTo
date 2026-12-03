"""Mutation Studio compatibility over the current, hash-verified BB150k core.

Only the browser schema is retained from the former studio. All scores and
explanations below are computed from a fresh BB150k masked-context forward pass.
"""
import itertools
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

AA = "ACDEFGHIKLMNPQRSTVWY"


class Cancelled(Exception):
    pass


def validate_search(structure, request):
    task = request.get("task")
    if task not in ("ddg", "ppi"):
        raise ValueError("Select stability or binding.")
    order = request.get("mutation_count")
    if type(order) is not int or not 1 <= order <= 3:
        raise ValueError("Choose 1, 2 or 3 mutations per variant.")
    left, right = request.get("left", []), request.get("right", [])
    if (not isinstance(left, list) or not isinstance(right, list) or not left
            or any(c not in structure["chains"] for c in left + right)
            or len(set(left + right)) != len(left + right)):
        raise ValueError("Choose valid, non-overlapping partner chains.")
    if task == "ddg" and (len(left) != 1 or right):
        raise ValueError("Stability scoring requires one protein chain.")
    if task == "ppi" and not right:
        raise ValueError("Binding requires two non-overlapping partners.")
    lookup = {r["id"]: r for r in structure["residues"]}
    eligible = [r["id"] for r in structure["residues"] if r["chain"] in left + right and r["mutable"]]
    region = request.get("region", "all")
    selected, excluded = request.get("selected", []), request.get("excluded", [])
    if region not in ("all", "selected"):
        raise ValueError("Invalid mutation region.")
    if any(not isinstance(rows, list) or any(s not in eligible for s in rows) for rows in (selected, excluded)):
        raise ValueError("Selected and protected residues must have complete backbone in the selected chains.")
    pool = eligible if region == "all" else list(dict.fromkeys(selected))
    pool = [s for s in pool if s not in excluded]
    alphabet = request.get("alphabet", AA)
    if not isinstance(alphabet, str) or not alphabet or any(a not in AA for a in alphabet):
        raise ValueError("Use standard one-letter amino-acid codes.")
    alphabet = "".join(dict.fromkeys(alphabet))
    pool = [s for s in pool if any(a != lookup[s]["aa"] for a in alphabet)]
    if len(pool) < order:
        raise ValueError(f"Choose at least {order} residues allowing a non-native substitution.")
    direction, top = request.get("direction", "increase"), request.get("top_k", 20)
    if direction not in ("increase", "decrease"):
        raise ValueError("Invalid ranking direction.")
    if type(top) is not int or not 1 <= top <= 1000:
        raise ValueError("Choose between 1 and 1,000 variants.")
    return dict(task=task, mutation_count=order, left=left, right=right, region=region,
                selected=pool, excluded=excluded, alphabet=alphabet, direction=direction, top_k=top)


class Session:
    """One uploaded structure prepared by the core's own current-task parser."""
    def __init__(self, engine, structure, request):
        from necto.identity import sha256
        from necto import stability_reference
        from necto.pdb_reference import load_complex_item
        import torch
        from proteinpotts import atoms
        self.engine, self.structure, self.request = engine, structure, request
        self.task = "stability" if request["task"] in ("ddg", "stability") else "binding"
        self.protocol = "interaction_only" if self.task == "stability" else "I"
        with tempfile.TemporaryDirectory(prefix="NecTo-Studio-") as directory:
            path = Path(directory) / "input.pdb"
            path.write_text(structure["pdb"], encoding="utf-8", newline="\n")
            if self.task == "binding":
                self.item, self.metadata = load_complex_item(path, "".join(request["left"]), "".join(request["right"]))
            else:
                residues = [r for r in structure["residues"] if r["chain"] == request["left"][0]]
                sequence = "".join(r["aa"] for r in residues)
                self.item, _ = stability_reference.load_item(dict(kind="pdb", path=str(path), sha256=sha256(path),
                    reference=sequence, chain=request["left"][0]), atoms, torch)
                self.metadata = SimpleNamespace(sequence=sequence,
                    residue_ids=tuple((r["chain"], r["number"], r["icode"]) for r in residues))
        lookup = {(r["chain"], r["number"], r["icode"]): r for r in structure["residues"]}
        self.residues = [lookup[tuple(k)] for k in self.metadata.residue_ids]
        self.lookup = {r["id"]: i for i, r in enumerate(self.residues)}
        self.native = [int(v) for v in self.item["S"]]
        self.partners = [int(v) for v in self.item["partner"]]
        self.graph = None

    def tables(self, changes):
        raw = self.engine.score_prepared(self.item, changes, metadata=self.metadata, task=self.task,
            protocol=self.protocol, graph=self.graph, export_tables=True)
        table = raw["raw_tables"]["C"]
        # A single BB150k encoding covers the full alphabet for this exact joint
        # target set. Never reuse tables across different masks or structures.
        check = self.read(table, changes)
        if not math.isclose(check["score"], raw["score"], rel_tol=1e-10, abs_tol=1e-8):
            raise RuntimeError("The browser table readout differs from the current core score.")
        return table

    def read(self, table, changes, details=False):
        mutant = list(self.native)
        for i, aa in changes.items():
            mutant[i] = aa
        atom_values, hh_values, rows, pairs = [], [], [], []
        for term in table["atom_tables"]:
            target = term["target_position"]
            key = (term["chain"], int(term["residue"]), term["insertion_code"])
            neighbor = self.lookup[f"{key[0]}:{key[1]}{key[2]}"]
            if self.task == "binding" and self.partners[target] == self.partners[neighbor]:
                continue
            wt, mt = term["c20"][self.native[target]], term["c20"][mutant[target]]
            delta = wt - mt
            atom_values.append(delta)
            if details:
                rows.append(dict(chain=key[0], number=key[1], insertion=key[2], residue=term["neighbor_aa"],
                    atom_name=term["atom_name"], atom_kind=term["atom_kind"], target_position=target,
                    neighbor_position=neighbor, wt=wt, mutant=mt, delta=delta, contribution=delta))
        for i, j, matrix in table["hh"]:
            if self.task == "binding" and self.partners[i] == self.partners[j]:
                continue
            wt, mt = matrix[self.native[i]][self.native[j]], matrix[mutant[i]][mutant[j]]
            delta = wt - mt
            hh_values.append(delta)
            if details:
                pairs.append(dict(left_position=i, right_position=j, wt=wt, mutant=mt, delta=delta))
        return dict(score=math.fsum(atom_values + hh_values), atom_sum=math.fsum(atom_values),
                    pair_sum=math.fsum(hh_values), atoms=rows, masked_pairs=pairs)

    def score_group(self, changes, cancel=lambda: False):
        groups = {}
        for index, change in enumerate(changes):
            groups.setdefault(tuple(sorted(change)), []).append((index, change))
        values = [0.] * len(changes)
        for group in groups.values():
            if cancel():
                raise Cancelled()
            table = self.tables(group[0][1])
            for index, change in group:
                values[index] = self.read(table, change)["score"]
        return values

    def atom_report(self, residue_id, mutant):
        i = self.lookup[residue_id]
        changes = {i: AA.index(mutant)}
        table = self.tables(changes)
        result = self.read(table, changes, details=True)
        serials = {(a["chain"], a["number"], a["icode"], "SD" if a["name"] == "MSE" and a["atom"] == "SE" else a["atom"]): a
                   for a in self.structure["atoms"] if a["protein"]}
        rows = []
        for row in result["atoms"]:
            atom = serials.get((row["chain"], row["number"], row["insertion"], row["atom_name"]))
            if atom is None or atom["element"] in ("H", "D"):
                raise RuntimeError("A modeled atom cannot be mapped uniquely to the uploaded WT structure.")
            rows.append(dict(row, serial=atom["serial"], atom_name=atom["atom"], residue=atom["name"]))
        rows.sort(key=lambda row: (-abs(row["delta"]), row["serial"]))
        target = self.residues[i]
        alternatives = [dict(mutant=aa, score=self.read(table, {i: AA.index(aa)})["score"])
                        for aa in AA if aa != target["aa"]]
        alternatives.sort(key=lambda row: (-row["score"], row["mutant"]))
        return dict(model="BB150k", model_id=self.engine.identity["model_id"],
            checkpoint_sha256=self.engine.identity["checkpoint_sha256"], readout="I",
            target=dict(chain=target["chain"], number=target["number"], insertion=target["icode"], wt=target["aa"], mutant=mutant),
            score=result["score"], atom_sum=result["atom_sum"], pair_sum=result["pair_sum"], rows=rows,
            alternatives=alternatives, inference_source="frozen_model_forward_pass", reference_replay=False,
            structure_sha256=self.structure["sha256"], left=list(self.request["left"]), right=list(self.request["right"]),
            graph_policy="fixed common WT48; no partner refill")


def search(engine, structure, request, progress=lambda **kwargs: None, cancel=lambda: False):
    start = time.monotonic()
    session = Session(engine, structure, request)
    sites = [session.lookup[r] for r in request["selected"]]
    alphabet = [AA.index(a) for a in request["alphabet"]]
    single = [{p: a} for p in sites for a in alphabet if a != session.native[p]]
    sign = 1 if request["direction"] == "increase" else -1
    scored, count = [], 0
    progress(phase="Scanning single substitutions", done=0, total=len(single))
    for p in sites:
        part = [change for change in single if p in change]
        values = session.score_group(part, cancel)
        scored.extend(zip(part, values)); count += len(part)
        progress(done=count, total=len(single))
    sort = lambda values: values.sort(key=lambda row: (-sign * row[1], tuple(sorted(row[0].items()))))
    sort(scored)
    candidates, order = scored, request["mutation_count"]
    dp = [1] + [0] * order
    for p in sites:
        options = sum(a != session.native[p] for a in alphabet)
        for depth in range(order, 0, -1):
            dp[depth] += dp[depth - 1] * options
    space, exact = dp[order], order == 1 or dp[order] <= 12000
    def score_changes(changes, phase):
        nonlocal count
        progress(phase=phase, done=0, total=len(changes))
        groups = {}
        for change in changes:
            groups.setdefault(tuple(sorted(change)), []).append(change)
        output, done = [], 0
        for group in groups.values():
            values = session.score_group(group, cancel)
            output.extend(zip(group, values)); count += len(group); done += len(group)
            progress(done=done, total=len(changes))
        return output
    if order > 1 and exact:
        changes = [dict(zip(ps, aas)) for ps in itertools.combinations(sites, order)
                   for aas in itertools.product(*[[a for a in alphabet if a != session.native[p]] for p in ps])]
        candidates = score_changes(changes, "Scoring all joint combinations")
    elif order > 1:
        per_site = {}
        for change, value in scored:
            per_site.setdefault(next(iter(change)), []).append((change, value))
        ranked_sites = sorted(per_site, key=lambda p: -sign * per_site[p][0][1])[:max(order, 16)]
        proposals = [v for p in ranked_sites for v in per_site[p][:2]]
        beam_width = max(24, min(request["top_k"], 128))
        beam = scored[:beam_width]
        for depth in range(2, order + 1):
            unique = {}
            for old, _ in beam:
                for change, _ in proposals:
                    if not set(old) & set(change):
                        merged = {**old, **change}
                        unique[tuple(sorted(merged.items()))] = merged
            if not unique:
                raise ValueError("No distinct-site combinations remain. Expand the region or amino-acid alphabet.")
            candidates = score_changes(list(unique.values()), f"Scoring {depth}-mutation candidates")
            sort(candidates); beam = candidates[:beam_width]
    sort(candidates)
    rows = []
    for rank, (change, value) in enumerate(candidates[:request["top_k"]], 1):
        mutations = [dict(residue_id=session.residues[p]["id"], chain=session.residues[p]["chain"],
            number=session.residues[p]["number"], insertion=session.residues[p]["icode"],
            wild_type=AA[session.native[p]], mutant=AA[a]) for p, a in sorted(change.items())]
        text = " / ".join(f"{m['chain'].strip() or '_'}:{m['wild_type']}{m['number']}{m['insertion']}{m['mutant']}" for m in mutations)
        rows.append(dict(rank=rank, mutation=text, score=value, mutations=mutations))
    return dict(candidates=rows, requested_candidates=request["top_k"], returned_candidates=len(rows),
        candidate_shortfall=max(0, request["top_k"]-len(rows)), identity=engine.identity, request=request,
        structure_sha256=structure["sha256"], scoring_mode=session.protocol,
        elapsed_seconds=round(time.monotonic()-start, 3), evaluated=count, search_space=str(space),
        search_method="Exhaustive" if exact else "Bounded beam search", global_optimum_verified=exact,
        score_units="dimensionless model compatibility score", score_definition="WT minus mutant interaction terms",
        interpretation="Higher scores indicate greater model compatibility; values are not measured free energies or affinities.",
        search_note="All allowed combinations at the requested mutation count were scored." if exact else
            "Single-site-guided beam: 16 proposal sites, 2 substitutions/site. Combinations outside the bounded search may score better.",
        inference_source="frozen_model_forward_pass", reference_replay=False)


def explain(engine, structure, request, candidate):
    session = Session(engine, structure, request)
    changes = {session.lookup[m["residue_id"]]: AA.index(m["mutant"]) for m in candidate["mutations"]}
    result = session.read(session.tables(changes), changes, details=True)
    if not math.isclose(result["score"], candidate["score"], rel_tol=1e-8, abs_tol=1e-6):
        raise RuntimeError("The selected candidate did not reproduce under the current BB150k core.")
    n = len(session.residues)
    atoms, hh, edges = [[] for _ in range(n)], [[] for _ in range(n)], {}
    def edge(i, j, delta, kind):
        i, j = sorted((i, j))
        entry = edges.setdefault((i, j), dict(values=[], atom_terms=[], hh_terms=[]))
        entry["values"].append(delta); entry[kind].append(delta)
    for term in result["atoms"]:
        atoms[term["neighbor_position"]].append(term["delta"])
        edge(term["target_position"], term["neighbor_position"], term["delta"], "atom_terms")
    for term in result["masked_pairs"]:
        i, j, delta = term["left_position"], term["right_position"], term["delta"]
        hh[i].append(delta/2); hh[j].append(delta/2)
        edge(i, j, delta, "hh_terms")
    sign = 1 if request["direction"] == "increase" else -1
    residues, pairs = [], []
    for i, r in enumerate(session.residues):
        field, pair = math.fsum(atoms[i]), math.fsum(hh[i])
        total = math.fsum((field, pair))
        residues.append(dict(residue_id=r["id"], chain=r["chain"], number=r["number"], insertion=r["icode"],
            residue=r["aa"], label=f"{r['chain'].strip() or '_'}:{r['aa']}{r['number']}{r['icode']}",
            mutated=i in changes, mutant=AA[changes[i]] if i in changes else None, field=field, pair=pair,
            atom_terms=field, masked_pair_terms=pair, total=total, complex=total, partner_a=0., partner_b=0.,
            objective_contribution=sign*total))
    for (i, j), values in edges.items():
        total = math.fsum(values["values"])
        pairs.append(dict(left=session.residues[i]["id"], right=session.residues[j]["id"],
            left_label=residues[i]["label"], right_label=residues[j]["label"], total=total,
            atom_terms=math.fsum(values["atom_terms"]), masked_pair_terms=math.fsum(values["hh_terms"]),
            complex=total, partner_a=0., partner_b=0., objective_contribution=sign*total,
            cross_partner=session.partners[i] != session.partners[j]))
    total = math.fsum(r["total"] for r in residues)
    residual = result["score"]-total
    if abs(residual) > 1e-8:
        raise RuntimeError("The displayed BB150k contributions do not reconcile.")
    residues.sort(key=lambda r: (-abs(r["total"]), r["residue_id"]))
    pairs.sort(key=lambda r: -abs(r["total"]))
    return dict(candidate_rank=candidate["rank"], mutation=candidate["mutation"], task=request["task"],
        scoring_mode=session.protocol, direction=request["direction"], native_score=result["score"],
        recomputed_native_score=result["score"], decomposed_score=total, rounding_residual=residual,
        reconciled=True, reconciliation_tolerance=1e-8,
        positive_sum=math.fsum(max(0., r["total"]) for r in residues),
        negative_sum=math.fsum(min(0., r["total"]) for r in residues),
        components={"complex":dict(score=result["score"], coefficient=1.)}, residues=residues, pairs=pairs,
        atoms=result["atoms"], masked_pairs=result["masked_pairs"], atom_sum=result["atom_sum"], pair_sum=result["pair_sum"],
        structure_sha256=structure["sha256"], identity=engine.identity,
        method="Frozen BB150k raw atom c20 and masked-site HH deltas; WT minus mutant.",
        allocation="Atom terms belong to the visible atom's residue. Each masked-site HH term is split equally between its two endpoints.",
        sign_convention="Positive increases the NecTo compatibility score; negative decreases it.",
        limitations="Context-dependent model terms are not a causal mechanism or experimentally validated atom-pair energies. The input is the WT structure, not a relaxed mutant.",
        precision="Raw FP32 learned tables are read and summed in FP64. SelfNet terms are excluded.",
        inference_source="frozen_model_forward_pass", reference_replay=False)
