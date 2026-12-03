"""Pure stdlib endpoint reference on raw self/c and unique native20 HH tables."""
from dataclasses import dataclass
import math


def need(value, message):
    if not value:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def fsum(values):
    result = math.fsum(values)
    need(finite(result), "nonfinite canonical sum")
    return result


def table20(values):
    need(len(values) == 20 and all(finite(v) for v in values), "finite native20 table required")


class EndpointClosureError(ValueError):
    def __init__(self, diagnostic):
        self.diagnostics = diagnostic
        super().__init__("R2 independent self/atom/HH endpoint closure failed")


@dataclass(frozen=True)
class AtomRecord:
    target: int
    residue: int
    slot: int
    values: tuple


@dataclass(frozen=True)
class FrozenTables:
    length: int
    masked_positions: tuple  # complete M, including absent-partner targets
    targets: tuple
    self_tables: tuple      # same order as targets
    atoms: tuple            # actual sparse generated c, no degree normalization
    hh: tuple               # (left,right,native20 matrix), each i<j once

    def __post_init__(self):
        need(type(self.length) is int and self.length >= 0, "invalid structure length")
        for positions in (self.masked_positions, self.targets):
            need(len(set(positions)) == len(positions) and all(type(i) is int and 0 <= i < self.length for i in positions),
                 "invalid/duplicate target positions")
        need(set(self.targets) <= set(self.masked_positions) and len(self.targets) == len(self.self_tables),
             "self/target table alignment differs")
        for row in self.self_tables:
            table20(row)
        seen = set()
        for atom in self.atoms:
            key = (atom.target, atom.residue, atom.slot)
            need(atom.target in self.targets and type(atom.residue) is int and 0 <= atom.residue < self.length and
                 atom.residue not in self.masked_positions and type(atom.slot) is int and atom.slot >= 0 and key not in seen,
                 "duplicate/invalid c or masked native SC in sparse table")
            seen.add(key); table20(atom.values)
        seen = set()
        for i, j, matrix in self.hh:
            need(i in self.targets and j in self.targets and i < j and (i,j) not in seen,
                 "HH must be unique unordered target pairs")
            seen.add((i,j))
            need(len(matrix) == 20, "native20 HH rows required")
            for row in matrix:
                table20(row)

    def endpoint(self, states):
        need(len(states) == self.length and all(type(states[i]) is int and 0 <= states[i] < 20 for i in self.targets),
             "standard20 labels required at actual targets")
        h = fsum(row[states[i]] for i, row in zip(self.targets, self.self_tables))
        c = fsum(atom.values[states[atom.target]] for atom in self.atoms)
        hh = fsum(matrix[states[i]][states[j]] for i, j, matrix in self.hh)
        return dict(self=h, atom=c, HH=hh, total=fsum((h,c,hh)))


def canonical_parts(tables, states, model_parts, *, tolerance=1e-8, context=None):
    need(finite(tolerance) and 0 <= tolerance <= 1e-8, "tolerance may not exceed1e-8")
    independent = tables.endpoint(states)
    need(set(model_parts) == {"self", "atom", "HH", "total"}, "R2 model.energy component dictionary required")
    errors = {k:abs(model_parts[k]-independent[k]) if finite(model_parts[k]) else float("inf") for k in independent}
    maximum = max(errors.values())
    if maximum > tolerance:
        safe = lambda value: value if finite(value) else str(value)
        raise EndpointClosureError(dict(schema="NecTo_R2_PPI_endpoint_closure_failure_v1",
            independent=independent, model={k:safe(v) for k,v in model_parts.items()},
            errors={k:safe(v) for k,v in errors.items()}, maximum_error=safe(maximum), tolerance=tolerance,
            context=context or {}, no_residual_redistribution=True))
    return dict(**independent, model_total=model_parts["total"], closure_error=maximum)


def score_endpoints(wt, mutant, *, tolerance=1e-8):
    need(set(wt) == set(mutant) == {"C", "A", "B"}, "full C/A/B endpoints required")
    deltas = {e:{k:mutant[e][k]-wt[e][k] for k in ("self", "atom", "HH", "total")} for e in wt}
    score = {k:-fsum((deltas["C"][k],-deltas["A"][k],-deltas["B"][k])) for k in deltas["C"]}
    error = abs(score["total"]-fsum(score[k] for k in ("self", "atom", "HH")))
    need(error <= tolerance, "R2 PPI decomposition closure failure")
    return dict(score=score["total"], S_self=score["self"], S_atom=score["atom"], S_HH=score["HH"],
                closure_error=error, delta_E=deltas)
