# Result 4 — atom contributions during learning

Data: `data/paper/result_04/` and `data/model/trajectory/`.
Calculation: `reproduction/results/result_04.py`.

```bash
python reproduction/run.py --result 4
python reproduction/infer_contacts.py --steps 150000 --max-structures 1 --device cpu --output reproduction/output/result04-smoke
```

All 16 checkpoints (0,10k,…,150k) share the fixed 48,338 physical queries and paired contact registry.
Magnitude is `abs(sum(signed contact terms))`; share is `sum(abs(contact terms))/sum(abs(partner terms))`.
The six source cohorts contain 201, 521, 2,805, 9,223, **127**, and 30 directed contacts.
The manuscript's T-shaped denominator of 126 differs from the actual frozen source.

Fresh all-checkpoint evaluation and new-array analysis are documented in [INFERENCE.md](../INFERENCE.md).
The current independent forward validation covers all 198 structures at 150k. Saved raw arrays support
numerical replay of all 16 checkpoints.

## TMol atom comparison: Figure 4g,h

`run.py --result 4` also analyses `data/paper/result_04/tmol/` and writes
`result_04/tmol/`. Its final matched registry contains 12,906 directed contacts
in 197 structures / 195 sequence clusters, with class counts 201, 521, 2,805,
9,223, 126 and 30. The earlier 16-checkpoint trajectory registry is retained
separately.

Reanalysis starts from all 25,812 TMol contact records (side-chain and whole-residue
target scopes) and the matching NecTo native channels. It reconstructs
contact-to-structure-to-cluster means, signed magnitudes, absolute atom shares,
paired correlations and the 16-modeled-contact sensitivity table. The main
six-class Pearson correlations are 0.804861262471975 for magnitudes and
0.702939232959538 for shares.

This protocol preserves observed heavy atoms, completes missing atoms, optimizes
hydrogens and accounts for nine weighted beta2016 nonbonded terms. It uses no
Cartesian minimization or FastRelax. [TMol protocol and fresh scoring](../tmol/README.md).
