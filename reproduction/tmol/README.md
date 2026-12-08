# TMol reproduction

The numerical add-ons reproduce Figure 2c/d and Figure 4g/h from the complete
TMol outputs. The physical entry below rebuilds them with the frozen scientific
workers. TMol 1.0.0, commit `17d2bc28066834bb970ab4fa1c74981e07d74445`, uses
the original beta2016 weights.

| Analysis | Complete source coverage | Final comparison |
|---|---:|---:|
| Folding mutation scores | 370,451 predictions; 601 structures | 366,334 units; 664 backgrounds |
| Binding mutation scores | 4,697 predictions; 264 contexts | 5,089 observations; 255 backgrounds |
| Native atom contributions | 198 prepared structures; 197 with contacts | 12,906 contacts; 195 clusters; 25,812 scope rows |

## Numerical replay

Use the Result 2 and Result 4 TMol add-ons documented in the reproduction
directory. Their input tables are under `data/paper/result_02/tmol` and
`data/paper/result_04/tmol`. These operations use saved scores and need no TMol
installation.

## Physical environment

Use Linux (or WSL2) and a separate Python 3.12 environment. Print the installation plan, then create it:

```bash
python3.12 reproduction/tmol/setup.py --environment ../necto-tmol-env --backend cu13
python3.12 reproduction/tmol/setup.py --environment ../necto-tmol-env --backend cu13 --create
../necto-tmol-env/bin/python reproduction/tmol/setup.py --backend cu13 --check
```

The pinned stack is PyTorch 2.14.1, TMol/operator package 1.0.0, NumPy 2.2.6,
pandas 2.3.3, SciPy 1.13.1, AtomWorks 3.1.0 and Biotite 2.0.0. Figure 4 can use
`--backend cpu`. Its small official C++ potential bindings require a working C++
compiler; Ninja 1.13.0 is included in the installation plan. TMol and the copied
upstream excerpts use the [BSD 3-Clause license](source/TMol_LICENSE.txt).

## Fresh mutation scoring

Download the complete paper-data assets first. From the repository root:

```bash
../necto-tmol-env/bin/python reproduction/tmol/run.py verify-source
../necto-tmol-env/bin/python reproduction/tmol/run.py prepare2 --work ../necto-tmol-r2
CUDA_VISIBLE_DEVICES=0 ../necto-tmol-env/bin/python reproduction/tmol/run.py infer2 \
  --work ../necto-tmol-r2 --execution local --task all --device cuda:0 --threads 2
```

On a cluster, omit `--execution local` and run both tasks sequentially in one
single-GPU Slurm allocation. The driver names the actual Python executable,
argv0 and comm with `NecTo`, then checks its PID/name in `nvidia-smi` before
physical scoring. Keep at least 32 GiB host memory available for the full unit
manifest and endpoint batches. Select the job time limit using the complete
cohort and measured throughput on the allocated hardware.

The preparer rebuilds all context PDBs from the existing frozen structures and
checks their bytes against the original 601/264 coordinate fingerprints. Batch
membership/order is compared with the original layout SHA256. The original
54 failed binding branches are replayed explicitly: the base scorer handles
the original successful terminal batches, and the repair scorer handles only
the original 21 failed singletons. Their original split paths and three derived
trajectory seeds are retained. Folding uses the frozen repair-capable scorer
and its original unsplit 3,046 batches. Completed endpoint JSON files resume
under the same input and protocol identity.

Mutation scoring uses identity-restricted local packing and one four-stage
Cartesian FastRelax repeat in a WT-defined 10 Å side-chain shell, with three
trajectories. The score is the negative mean of `E_Mut-E_WT` for folding or
`(E_C,Mut-E_A,Mut-E_B,Mut)-(E_C,WT-E_A,WT-E_B,WT)` for binding. Coordinates outside
the shell, backbone and partner rigid-body placement remain fixed. Scores retain
native TMol units. This study-defined protocol is distinct from Rosetta flex ddG.
New complete predictions are checked and aggregated by the frozen final
evaluator into `../necto-tmol-r2/metrics/{folding,binding}`.

## Fresh native atom contributions

```bash
../necto-tmol-env/bin/python reproduction/tmol/run.py run4 \
  --work ../necto-tmol-r4 --execution local --workers 4
```

For cluster execution, omit `--execution local` and use one CPU-only Slurm
allocation. This analysis prepares the original 198 PDBs, retains observed
heavy-atom coordinates, completes missing atoms, applies the frozen proper
Kabsch Pro template procedure and hydrogen-only OptH, and scores 197 structures.
It performs no FastRelax or Cartesian minimization. Nine original nonbonded
terms are assigned to physical atom events, including hydrogen-to-heavy-owner
mapping; official block-pair closure precedes contact aggregation. The complete
raw event audit runs before `receipts/COMPLETE.json` is published.

The two target scopes are `sidechain_only` and `full_residue`. The designated
partner-atom magnitude is the absolute signed sum. Its percentage is the sum
of absolute designated-atom contributions divided by that of the original
supported partner-heavy-atom set. Aggregation follows contact → structure →
structures within cluster → equal clusters. The 16 contacts affected directly
by completed heavy atoms remain marked in the outputs.

Original scientific files in `source/` retain their frozen hashes. Only generated
work copies adapt private output paths and their locator-table fingerprints,
and, when explicitly requested, permit local execution instead of the
author-cluster guard. These changes and all
staged input/code hashes are recorded in `receipts/portable_path_adaptations.json`.

Metadata checks:

```bash
python -m unittest discover -s reproduction/tmol -p test_metadata.py -v
```
