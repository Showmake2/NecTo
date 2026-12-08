"""Small deterministic validation of scientific bookkeeping, no protein scoring."""
from atom_accounting import (Atom, Event, validate_atom_topology, check_blockpair_closure,
                             signed_partner_contributions, contact_statistics)


def main():
    atoms = {0: Atom(0, 0, "CB", "C", 0, True), 1: Atom(1, 0, "HB", "H", 0, True),
             2: Atom(2, 1, "CG", "C", 2, True), 3: Atom(3, 1, "HG", "H", 2, True)}
    for i in range(4, 9):
        atoms[i] = Atom(i, 1, f"ring{i}", "C", i, True)
    atoms[9] = Atom(9, 1, "O", "O", 9, False)
    atoms[10] = Atom(10, 1, "OXT", "O", 10, False)
    validate_atom_topology(atoms, [(0, 1), (2, 3)])
    ring = [2, 4, 5, 6, 7, 8]
    energies = [-4, 3, 1, -2, 1, 1]
    events = [Event(0, "hbond", 1, 3 if j == 2 else j, energy, (0, 1))
              for j, energy in zip(ring, energies)]
    events += [Event(0, "hbond", 0, 9, 2, (0, 1)), Event(0, "hbond", 0, 10, -1, (0, 1))]
    closure = check_blockpair_closure(events, {(0, "hbond", 0, 1): 1.0},
                                      required_pose_terms=[(0, "hbond")],
                                      required_blockpairs={0: [(0, 1)]})
    assert closure["passed"]
    result = signed_partner_contributions(events, atoms, pose=0, target_block=0, partner_block=1,
                                           visible_partner_atoms=ring + [9], weights={"hbond": 1.0},
                                           selected_terms=["hbond"], target_scope="sidechain_only")
    assert result["visible_signed_sum"] == 2 and result["excluded_signed_sum"] == -1
    assert result["selected_scope_signed_sum"] == 1
    stats = contact_statistics(result, ring, aromatic_ring=True)
    assert stats["magnitude"] == 0 and stats["share_numerator"] == 12
    assert stats["share_denominator"] == 14 and stats["share"] == 12 / 14
    # The author's full upper-triangle pair is never silently halved.
    bad = check_blockpair_closure(events, {(0, "hbond", 0, 1): 0.5},
                                  required_pose_terms=[(0, "hbond")],
                                  required_blockpairs={0: [(0, 1)]})
    assert not bad["passed"]
    for kwargs in ({"required_pose_terms": [], "required_blockpairs": {}},
                   {"required_pose_terms": [(0, "hbond")], "required_blockpairs": {0: [(0, 1)]}}):
        try:
            check_blockpair_closure([], {}, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Empty/missing reference was accepted")
    print("passed: atom topology, complete pair closure, H ownership, signed ring cancellation, visible projection")


if __name__ == "__main__":
    main()
