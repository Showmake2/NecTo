# Result 3 — self-energy and atom chemistry

Data: `data/paper/result_03/`. Calculation: `reproduction/results/result_03.py`.

```bash
python reproduction/run.py --result 3
python reproduction/infer_result03.py --mode all --limit-structures 1 --device cpu --output reproduction/output/result03-smoke
```

The full self panel has 763 inputs/246,095 eligible sites; 756 structures have the matched sites used
for the main environment comparison. Six illustrated contact cases have explicit atom c20 references.
The expanded contact cohort contains 198 structures/196 sequence clusters. Keep these distinct cohorts.

The numerical route rebuilds the five self matching analyses, 2,000 component bootstraps,
30 contact statistics with 5,000 cluster bootstraps, and atom-allocation fits. The fresh route
regenerates self and illustrated atom tables; optional `--with-rsa` recomputes coordinate-derived RSA.
See [INFERENCE.md](../INFERENCE.md) to feed fresh outputs back into the statistical analysis.
