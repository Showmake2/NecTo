# Result 2 — folding and binding predictions

Data: `data/paper/result_02/`. Calculation: `reproduction/results/result_02.py`.

```bash
python reproduction/run.py --result 2
python reproduction/infer.py --result 2 --scope smoke --device cpu --output reproduction/output/result02-smoke
```

The analysis recalculates current 14-method comparisons, eligibility, ED1 source/readout/weighting
sensitivities, ED2 original-filtered paired endpoints, ED3 homology strata and full-benchmark identity
composition, ED4 binding source/order statistics and all 90 ED8 curve points from per-background
correlations. Expected shared cohorts:
folding 366,334 observations/664 backgrounds, weighted SPCC 0.6667397800386716;
binding 5,089 observations/255 backgrounds, weighted SPCC 0.4306204625639219.

Fresh inference scores the 795 original folding jobs or 264 prepared PPI contexts. Follow [INFERENCE.md](../INFERENCE.md) to aggregate source predictions,
check raw-score differences or evaluate all 15 curve checkpoints. Training curves are recomputed
from each arm's 150,000 unaggregated optimizer-step `loss`, `nll` and `reg` records. The historical
NLL-labelled figure uses `loss = nll + 0.0001 * reg`; this original plotting field is preserved,
while pure NLL and the penalty are reported separately. Each 10k window weights global optimizer
steps equally after the original cross-rank merge.
