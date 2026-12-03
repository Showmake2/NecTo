"""Score-blind structural roster selection; no label values or metrics accepted."""
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def select_cases(rows, *, fixture_only=False):
    """Rows: {context,id,changes:[[position,mutAA],...],partners:[0|1,...]}.

    Exact fields only: caller must extract this structural roster before any
    scoring. partners aligns to changes and derives from owning prepared partner.
    """
    groups, all_ids = {}, set()
    for row in rows:
        if set(row) != {"context", "id", "changes", "partners"}:
            raise ValueError("only structural roster fields accepted; no affinity/score fields")
        if not isinstance(row["context"],str) or not row["context"] or row["id"] in all_ids:
            raise ValueError("invalid context/duplicate prediction ID")
        all_ids.add(row["id"])
        change = row["changes"]
        if not change or len({v[0] for v in change}) != len(change) or any(type(p) is not int or p < 0 or type(a) is not int or not 0 <= a < 20 for p,a in change):
            raise ValueError("nonempty distinct effective native20 changes required")
        if len(change) != len(row["partners"]) or any(type(p) is not int or p not in (0,1) for p in row["partners"]):
            raise ValueError("explicit owning partner mapping for every change required")
        groups.setdefault(row["context"],[]).append(row)
    contexts = sorted(groups)
    if not contexts or (not fixture_only and (len(contexts) != 264 or len(all_ids) != 4697)):
        raise ValueError("frozen264 context/4697 prediction structure roster required")
    selected = {contexts[0],contexts[len(contexts)//2],contexts[-1]}
    cross = sorted((r["context"],r["id"]) for r in rows if len(r["changes"]) > 1 and set(r["partners"]) == {0,1})
    if not cross:
        raise ValueError("predeclared engineering selection requires a both-partner multiple mutation")
    selected.add(cross[0][0])
    wanted = {}
    for context in sorted(selected):
        candidates = sorted(groups[context], key=lambda r:r["id"])
        ids = {candidates[0]["id"],candidates[len(candidates)//2]["id"],candidates[-1]["id"]}
        for predicate in (lambda r:len(r["changes"]) == 1, lambda r:len(r["changes"]) > 1,
                          lambda r:len(r["changes"]) > 1 and set(r["partners"]) == {0,1}):
            eligible = [r["id"] for r in candidates if predicate(r)]
            if eligible:
                ids.add(min(eligible))
        wanted[context] = sorted(ids)
    selected_rows = sorted((r for r in rows if r["context"] in wanted and r["id"] in wanted[r["context"]]),
                           key=lambda r:(r["context"],r["id"]))
    payload = dict(schema="NecTo_R2_PPI_engineering_selection_v1", wanted=wanted, selected_structural_rows=selected_rows,
        structure_roster_sha256=digest(sorted(rows,key=lambda r:(r["context"],r["id"]))),
        paper_observations=5400, roster_contexts=len(contexts), roster_predictions=len(all_ids),
        paper_roster_validated=not fixture_only, fixture_only=fixture_only,
        rule="sorted_context_first_middle_last_plus_first_cross_partner_multi; prediction first_middle_last plus first_single_multi_cross",
        ranking_eligible=False, accuracy_observed=False, training_authorized=False)
    return dict(**payload, selection_sha256=digest(payload))
