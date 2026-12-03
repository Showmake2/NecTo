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
