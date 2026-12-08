# Result 2 — folding and binding predictions

Data: `data/paper/result_02/`. Calculation: `reproduction/results/result_02.py`.

```bash
python reproduction/run.py --result 2
python reproduction/infer.py --result 2 --scope smoke --device cpu --output reproduction/output/result02-smoke
```

The original analysis preserves its 14-method eligibility definition. The TMol
addition then rebuilds the 15-method comparison on exactly those same members;
TMol scores never select a new cohort. Outputs are in `result_02/tmol/`.
The analysis also recalculates ED1 source/readout/weighting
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

## TMol comparison

The complete source predictions cover 370,451 folding IDs and 4,697 binding IDs.
TMol-local-FastRelax uses TMol 1.0.0, default beta2016 weights, a WT-defined
10-Angstrom local side-chain shell, fixed backbone/partner rigid-body coordinates
and three packing/FastRelax trajectories. Scores are favorable-oriented native
TMol energy differences. Weighted SPCC is 0.5827278447959513 for folding and
0.2936730728556496 for binding. [Protocol and fresh scoring](../tmol/README.md).
