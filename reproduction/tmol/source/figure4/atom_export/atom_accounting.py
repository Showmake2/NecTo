"""Account exact TMol interaction events without inventing atom energies.

This module does not calculate physical energies. It consumes events emitted by
an official-kernel adapter, checks their sums against official block-pair scores,
and projects a declared interaction scope onto the partner's visible heavy atoms.
All absolute values are deferred until after signed partner-atom aggregation.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence


FROZEN_COMMIT = "17d2bc28066834bb970ab4fa1c74981e07d74445"
# Runtime score-type names MUST be supplied by the frozen ScoreFunction. Do not
# assume Rosetta aliases (fa_atr/fa_sol/etc.) match this TMol revision.


@dataclass(frozen=True)
class Atom:
    index: int
    block: int
    name: str
    element: str
    # For H: exactly one bonded heavy neighbor obtained from TMol topology.
    # For a heavy atom: itself. Never infer this field from atom-name spelling.
    heavy_owner: int
    is_sidechain: bool


@dataclass(frozen=True)
class Event:
    """One unreduced official-kernel energy and its real interaction endpoints.

    LJ/LK/elec endpoints are the evaluated atoms. Hbond endpoints are D and A;
    H, B and B0 remain in auxiliaries. LK-ball endpoints are its generating heavy
    atoms; virtual waters remain in auxiliaries, never in the heavy-atom mask.
    scoring_blocks must retain the original kernel's block-pair indices.
    """
    pose: int
    term: str
    atom_i: int
    atom_j: int
    energy: float
    scoring_blocks: tuple[int, int]
    auxiliaries: tuple[int, ...] = ()
    # A term-specific record can carry virtual-water coordinates separately.
    metadata: Mapping | None = None


def validate_atom_topology(atoms: Mapping[int, Atom], bonds: Iterable[tuple[int, int]]) -> None:
    neighbors: dict[int, set[int]] = defaultdict(set)
    for i, j in bonds:
        if i not in atoms or j not in atoms:
            raise ValueError("Bond refers to absent atom")
        neighbors[i].add(j)
        neighbors[j].add(i)
    for idx, atom in atoms.items():
        if idx != atom.index:
            raise ValueError("Atom mapping/index disagreement")
        if atom.heavy_owner not in atoms:
            raise ValueError(f"Atom {idx} lacks a valid heavy owner")
        if atom.element.upper() in ("H", "D", "T"):
            heavy = [j for j in neighbors[idx] if atoms[j].element.upper() not in ("H", "D", "T")]
            if len(heavy) != 1 or atom.heavy_owner != heavy[0]:
                raise ValueError(f"Hydrogen {idx} has no unique bonded heavy owner")
            if atoms[heavy[0]].block != atom.block:
                raise ValueError(f"Hydrogen {idx} crosses a block boundary")
        elif atom.heavy_owner != idx:
            raise ValueError(f"Heavy atom {idx} must own itself")


def check_blockpair_closure(
    events: Iterable[Event],
    reference: Mapping[tuple[int, str, int, int], float],
    *,
    required_pose_terms: Sequence[tuple[int, str]],
    required_blockpairs: Mapping[int, Sequence[tuple[int, int]]],
    atol: float = 1e-5,
    rtol: float = 2e-5,
) -> dict:
    """Check every pose/term/blockpair including absent or accidentally extra rows.

    Reference values are UNWEIGHTED upper-triangle official blockpair outputs.
    They must include all requested terms; do not compare a weighted total to an
    unweighted event. No normalisation, symmetrisation or half weighting occurs.
    """
    required = set(required_pose_terms)
    present = {(pose, term) for pose, term, _, _ in reference}
    if not required or present != required:
        raise ValueError(f"Official reference term coverage differs: required={required}, present={present}")
    universe = {(pose, term, b1, b2) for pose, term in required
                for b1, b2 in required_blockpairs[pose]}
    if not universe or set(reference) != universe:
        raise ValueError("Official reference does not cover the complete requested blockpair universe")
    if any(b1 > b2 for _, _, b1, b2 in reference):
        raise ValueError("Official reference must be the upper triangle, full pair energy")
    collected: dict[tuple[int, str, int, int], list[float]] = defaultdict(list)
    for event in events:
        if not math.isfinite(event.energy):
            raise ValueError("Non-finite event energy")
        b1, b2 = sorted(event.scoring_blocks)
        collected[event.pose, event.term, b1, b2].append(event.energy)
    keys = set(collected) | set(reference)
    failures = []
    max_error = 0.0
    term_sums = defaultdict(list)
    reference_sums = defaultdict(list)
    for key in sorted(keys):
        got = math.fsum(collected.get(key, ()))
        expected = float(reference.get(key, 0.0))
        error = abs(got - expected)
        max_error = max(max_error, error)
        if not math.isfinite(expected) or error > atol + rtol * abs(expected):
            failures.append({"key": list(key), "events": got, "reference": expected,
                             "absolute_error": error})
        term_sums[key[:2]].append(got)
        reference_sums[key[:2]].append(expected)
    return {"passed": not failures, "n_blockpairs_checked": len(keys),
            "max_absolute_error": max_error, "atol": atol, "rtol": rtol,
            "failures": failures,
            "term_totals": [{"pose": key[0], "term": key[1],
                             "events": math.fsum(term_sums[key]),
                             "reference": math.fsum(reference_sums[key])}
                            for key in sorted(term_sums)]}


def signed_partner_contributions(
    events: Iterable[Event],
    atoms: Mapping[int, Atom],
    *,
    pose: int,
    target_block: int,
    partner_block: int,
    visible_partner_atoms: Sequence[int],
    weights: Mapping[str, float],
    selected_terms: Sequence[str],
    target_scope: str,
) -> dict:
    """Project validated events to c_j for one target/partner contact.

    This is an endpoint accounting convention over the specified interaction
    terms, not a uniquely defined atomic decomposition of the TMol total. Every
    event between target and partner is counted exactly once. The partner mask
    is an explicit set of scored visible heavy atoms supplied by the frozen
    NecTo contact contract. H contributions move to bonded heavy atoms before
    that mask is applied. Excluded partner-heavy contributions are reported.
    """
    if target_scope not in ("full_residue", "sidechain_only"):
        raise ValueError("An explicit target_scope is required")
    if target_block == partner_block:
        raise ValueError("Target and partner must be different blocks")
    selected = frozenset(selected_terms)
    if not selected or any(term not in weights for term in selected):
        raise ValueError("Every selected term needs an explicit frozen weight")
    visible = set(visible_partner_atoms)
    if len(visible) != len(visible_partner_atoms):
        raise ValueError("Visible partner-heavy atom list contains duplicates")
    for j in visible:
        atom = atoms[j]
        if atom.block != partner_block or atom.heavy_owner != j:
            raise ValueError("Partner mask contains an atom outside this partner or a hydrogen")
    values: dict[tuple[int, str], list[float]] = defaultdict(list)
    excluded: dict[tuple[int, str], list[float]] = defaultdict(list)
    selected_scope_values = []
    n_events = 0
    for event in events:
        if event.pose != pose or event.term not in selected:
            continue
        i, j = atoms[event.atom_i].heavy_owner, atoms[event.atom_j].heavy_owner
        if atoms[i].block == partner_block and atoms[j].block == target_block:
            i, j = j, i
        if atoms[i].block != target_block or atoms[j].block != partner_block:
            continue
        if target_scope == "sidechain_only" and not atoms[i].is_sidechain:
            continue
        if not math.isfinite(event.energy) or not math.isfinite(float(weights[event.term])):
            raise ValueError("Non-finite event or weight")
        (values if j in visible else excluded)[j, event.term].append(
            event.energy * float(weights[event.term]))
        selected_scope_values.append(event.energy * float(weights[event.term]))
        n_events += 1
    per_atom = {}
    for j in sorted(visible):
        by_term = {term: math.fsum(values.get((j, term), ())) for term in sorted(selected)}
        per_atom[j] = {"name": atoms[j].name, "element": atoms[j].element, "by_term": by_term,
                       "signed": math.fsum(by_term.values())}
    outside = {j: math.fsum(v for (idx, _), row in excluded.items() if idx == j for v in row)
               for j in sorted({idx for idx, _ in excluded})}
    return {"pose": pose, "target_block": target_block, "partner_block": partner_block,
            "target_scope": target_scope, "terms": sorted(selected),
            "weights": {term: float(weights[term]) for term in sorted(selected)},
            "n_selected_events": n_events, "atoms": per_atom,
            "visible_signed_sum": math.fsum(row["signed"] for row in per_atom.values()),
            "visible_absolute_sum": math.fsum(abs(row["signed"]) for row in per_atom.values()),
            "excluded_partner_heavy_signed": outside,
            "excluded_signed_sum": math.fsum(outside.values()),
            "selected_scope_signed_sum": math.fsum(selected_scope_values)}


def contact_statistics(contributions: Mapping, key_atoms: Sequence[int], *, aromatic_ring: bool) -> dict:
    """Apply the declared Figure-4 numerator/denominator after signed aggregation.

    Magnitude: a singleton uses abs(c_j); an aromatic ring uses abs(sum_ring c_j).
    Share: sum_key abs(c_j) / sum_all_scored_visible_partner_heavy abs(c_j).
    A zero denominator remains undefined (None), never a fabricated zero share.
    """
    per_atom = contributions["atoms"]
    if len(set(key_atoms)) != len(key_atoms) or not key_atoms:
        raise ValueError("Key atoms must be a nonempty unique list")
    if any(j not in per_atom for j in key_atoms):
        raise ValueError("Key atom is absent from the scored partner-heavy mask")
    if not aromatic_ring and len(key_atoms) != 1:
        raise ValueError("Non-aromatic magnitude requires a single key atom")
    if aromatic_ring and (len(key_atoms) != 6 or
                          any(per_atom[j]["element"].upper() != "C" for j in key_atoms)):
        raise ValueError("Aromatic-ring magnitude requires exactly six specified ring carbon atoms")
    signed = [float(per_atom[j]["signed"]) for j in key_atoms]
    numerator = math.fsum(abs(v) for v in signed)
    denominator = math.fsum(abs(float(row["signed"])) for row in per_atom.values())
    return {"key_atoms": list(key_atoms), "key_signed_sum": math.fsum(signed),
            "magnitude": abs(math.fsum(signed)), "share_numerator": numerator,
            "share_denominator": denominator,
            "share": numerator / denominator if denominator > 0 else None,
            "aromatic_ring": aromatic_ring}
