# TMol additions

Read `reproduction/tmol/README.md` for the executable physical-scoring route.

## Numerical reproduction

Create the analysis environment with `reproduction/requirements.txt`. Obtain
the original common inputs with `python data/download.py --group paper-data`.
The TMol tables and raw contact records are already tracked in Git.

```bash
python data/manage.py verify --group software --group paper-data --group tmol-data
python reproduction/run.py --result 2 --output reproduction/output/tmol-result2
python reproduction/run.py --result 4 --output reproduction/output/tmol-result4
```

Use new output directories. Check the TMol receipts under `result_02/tmol/`
and `result_04/tmol/`. Required results:

| Analysis | Complete input | Expected result |
|---|---|---|
| Folding | 370,451 source predictions; 366,334 observations / 664 backgrounds | TMol weighted SPCC 0.5827278447959513 |
| Binding | 4,697 source predictions; 5,089 observations / 255 backgrounds | TMol weighted SPCC 0.2936730728556496 |
| Native contacts | 12,906 contacts in 197 structures / 195 clusters; two target scopes | 25,812 complete records |
| Six-class magnitude means | Side-chain target scope; matched native channels | Pearson 0.804861262471975 |
| Six-class share means | Same matched registry and weighting | Pearson 0.702939232959538 |

Keep the original 14-method selection fixed when adding TMol as the fifteenth
method. Preserve repeated measurements and source-to-unit multiplicities.
The final TMol contact registry has 126 T-shaped contacts; do not replace it
with the older 127-contact trajectory registry.

## Fresh physical scoring

Use a separate TMol environment and the version/commit recorded in the TMol
guide. Configure paths for the current machine and a new output directory.
Use the supplied input preparer and exact batch replay plan; batch keys and
recursive split paths determine the three trajectory seeds. Binding preserves
the original successful leaves and applies the registered repair only to its
21 failed singleton variants.

Figure 2 uses local packing and three local-FastRelax trajectories in native
TMol units. Figure 4 preserves observed heavy coordinates, prepares missing
atoms/hydrogens, performs OptH and scores nine nonbonded terms without
Cartesian minimization. Keep these protocols separate.

After scoring, run the supplied coverage checks before numerical aggregation.
Record the environment, source hashes, batch/seed identities, completed counts,
numerical differences and output receipts. Label saved-output reanalysis and
fresh force-field execution with their actual executed work.
