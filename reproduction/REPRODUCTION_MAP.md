# Results 2–5 reproduction map

Use [manuscript_results.json](manuscript_results.json) for scope and [panel_sources.json](panel_sources.json) for panel-level sources. Numerical analysis uses `reproduction/run.py`; model evaluation uses [INFERENCE.md](INFERENCE.md).

| Result | Content | Analysis module | Data and inputs |
|---|---|---|---|
| 2 | Folding/binding free-energy comparisons and training curves | `results/result_02.py` | `data/paper/result_02/`: 369,093 registered folding units, current interaction scores, 5,400 binding labels (5,291 quantitative), method scores, raw I components and both 150k-step training traces. |
| 3 | Self-energy environments and six contact classes | `results/result_03.py` | `data/paper/result_03/`: 246,095 raw 20-state sites, independent RSA, 756 matched structure estimates, 8Q35 sites, six atom-channel examples and 198-structure contact/control records. |
| 4 | Atom magnitudes and shares during learning | `results/result_04.py` | `data/paper/result_04/`: 48,338 physical queries, paired registry and signed/num/den/share arrays at 16 checkpoints from 0 to 150k. |
| 5 | Website atom localization, CI2 D55G and PCNA–p21 T145R/S146R | `results/result_05.py` | `data/paper/result_05/`: 7A1H/7KQ1, candidate WT/Mut atom channels, measurements and current rankings. |

Each module exposes `run(data_root: pathlib.Path, output: pathlib.Path) -> dict`. The top-level runner writes tables, analysis plots and receipts to a new output directory.

## Supplementary numerical panels

| Panel | Recalculation and output |
|---|---|
| ED1 a–b | Source/readout strata, equal-protein weighting, paired block intervals and cross-source genotype exclusion; `ED1_*.csv`. |
| ED2 a–c | Raw-step original/filtered training objectives, fixed-cohort curves and paired endpoints; `training_trace_window_means.csv`, `homology_filtered_folding_paired.csv`, `ED2_binding_filtered_paired.json`. |
| ED3 a–e | Original/filtered background scatter, identity-stratum SPCC/intervals and composition of 556 folding references/264 binding contexts; `ED3*.csv`, `ED2_ED3_binding_backgrounds.csv`. |
| ED4 a–b | Binding source/order strata, observation/background weighting and 10,000 paired block intervals; `binding_source_order_paired_statistics.csv`. |
| ED5 a–b | All 756 structures, 190 candidate-pair contrasts, volume-associated means and Leu–Ile inset with component-bootstrap intervals; `ED5*.csv`. |
| ED6 a–c | Six classes in original 66, additional 132 and pooled 198 structures, 1 Å/2 Å controls and cluster bootstrap; `six_class_matched_control_statistics.csv`, `ED6_*.csv`. |
| ED7 a–b | Twenty-candidate atom/residue scatter and leave-one-candidate-out allocation errors; `ED7a_NovoTag657_20AA_atom_partner.csv`, `*atom_allocation_LOAO.csv`. |
| ED8 a–b | All 90 task/model/checkpoint values from background correlations and six paired endpoint contrasts; `ED8_three_model_*.csv`. |
| Supplementary Table 1 | Four signed direct-charge contact pairs, means and 20,000 paired cluster resamples; `Supplementary_Table_1_*.csv`. |

ED8 contains the two three-model learning curves. The current ED1–8 artwork has no timing or parameter-count panel.

## Numerical checks

| Panel | Expected value or operation |
|---|---|
| Figure 2c | Rebuild 30 non-overlapping 10k-window means from 300,000 optimizer-step rows; maximum difference 0. Logged global steps receive equal weight after the original cross-rank merge. |
| Figure 2d | 366,334 observations / 664 backgrounds; NecTo weighted SPCC 0.6667397800386713, PottsMPNN 0.6479647341119215; normalized Pearson 0.6643924667252452. |
| Figure 2e | 5,089 observations / 255 backgrounds; all-interface-I weighted SPCC 0.4306204625639219; normalized Pearson 0.4444402065703324. The full quantitative observation roster has 5,291 measurements and 4,697 prediction IDs. |
| Figure 3b / ED5 | Regroup 246,095 raw sites by RSA/dihedral bins, rebuild five matching analyses and 2,000 component bootstraps; compare with 756 structure estimates. |
| ED6 | Rebuild 30 class/metric/window statistics with the original 5,000 sequence-cluster bootstrap seeds. |
| ED7 | Refit equal/fixed/affine/train-mean allocation models from all 20 original atom channels in both cohorts. |
| Figure 4 | Fixed cohorts across 16 checkpoints. Directed-contact counts in panel order: 201, 521, 2,805, 9,223, 127, 30. |
| Figure 5b/c | WT−Mut atom differences and rankings. CI2 Asn56 OD1: 0.2012101598083973. PCNA peptide copies B/D use divisor 2, including single-copy atom support. |

Fresh Result 3 outputs can be analysed with `result_03.run(..., self_scores=Path(...), rsa_path=Path(...))`. For Figure 4, ring magnitude is `abs(sum(signed ring terms))`; ring share is `sum(abs(each ring term)) / sum(abs(all partner terms))`.

## Recorded source differences

| Item | Reproduction convention |
|---|---|
| Figure 2c label | The historical NLL-labelled curve selects `loss = nll + 0.0001 * reg`. Preserve that field and also report pure NLL/penalty. Original 1–10k means: plotted 2.363793795283948; pure NLL 2.3637922011871386. |
| Figure 4 T-shaped contacts | The input registry contains 127 contacts in 60 structures/clusters; the Methods text says 126. The runner retains the registered 127. |
| Figure 5 cases | Current legend and data use D55G and T145R/S146R. Caption-source updates are recorded in `validation/manuscript_drift.json`. |

NecTo outputs are dimensionless compatibility scores; atom readouts are their additive components.

## Execution routes

| Route | Entry and required assets |
|---|---|
| Tables, intervals and analysis plots | `run.py`; cloned code and the `paper-data` release asset. |
| Main-model predictions | `infer.py`; pinned checkpoint and prepared WT inputs, masks and graph. |
| Learning trajectories | `infer_learning_curve.py` / `infer_contacts.py`; registered checkpoint archives. |
| External methods | [Unified CSV pipeline](baselines/UNIFIED_CSV.md); per-method environments, weights and required MSA/licensed tools. |
| Training | [Training guide](../code/training/README.md); complete training archives, split ledger and optimizer recipe. |
| Geometric annotation, assays and Office artwork | Their recorded source tools and files in the panel index. |

Receipts record the route, executed counts, numerical differences and remaining stages.
