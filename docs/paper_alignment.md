# Current manuscript alignment

Version: **6 November 2026**. Word SHA256: `db31a09929fa33748c406059b66d271c51a55c38fe9b5608c942dfe2c7b39a96`.

The current document contains six Results sections, six main figures, ten supplements and Supplementary Table 1. Earlier five-main-figure review packages were intermediate states; the actual Word is authoritative. [The current figure map](../reproduce/FIGURE_MAP.md) identifies the exact inputs, calculations and outputs for each retained panel.

| Result | Current binding and important distinctions |
|---|---|
| 1 | 1,281,209 structural training inputs; 1N8Z target/coupling illustration; source abundance differs from sampling quotas |
| 2 | 369,093 endpoint units; 366,997 canonical genotypes / 597 proteins; NecTo SPCC 805 backgrounds / 368,275 eligible units |
| 3 | Main comparison SPCC 0.416 on 257 / 5,099; mutation-chain exposure in panel d; raw NecTo+FoldX sum and scoring readouts in e/f on common 256 / 5,092 |
| 4 | p53-MDM2 case: 12 x 85 matrix, 338 active model edges, top 20 / 14 receptor partners; inactive edges and experimental ND retained |
| 5 | Existing matched ablations plus favourable/unfavourable NDCG; NLL at 150k, with 762 plotted structures and declared cluster/source weighting |
| 6 | 480 requests / 240 pairs / 80 background-order groups; recorded same-GPU timing, not a new benchmark |

Supplement numbering is now: stability 1-2; binding/order/coverage/exposure/components 3-6; p53-MDM2 7; ablations 8-9; efficiency 10. The former Fab-HER2 standalone case, percentile-rank fusion and 50k reconstruction panel are historical material. Old physical/FoldX residue-allocation tables and older supplements are retained as provenance, not automatically current paper figures.

Figure 3e adds binding-oriented raw scores with unit coefficients and no rescaling: shared-cohort SPCC is 0.459, compared with NecTo 0.417 and FoldX 0.386. The 0.417 common-cohort NecTo summary differs from the broader method-specific 0.416. Figure 3f distinguishes joint intact-complex Potts log-ratio from sitewise pseudolikelihood, separately regraphed C-A-B from fixed-neighbour partner references, and I/I+F/full readouts. These are comparisons using the same frozen model weights and shared observations.

`data/results/manuscript_versions.json` seals the current embedded images; the final PNG assets match their selected Word media. `paper_contract.json` binds numerical claims to generated output columns and printed precision. Current `run.py --result all` plus `verify_paper.py` supplies the numerical gate. The new `current_manuscript.py` supplements unchanged saved-table calculations. Final-layout export is separate from data calculation and historical-builder execution.

Experimental observations, baseline/model predictions, target-state terms, exposure/homology metadata, training reconstruction measurements, timing records and molecular artwork are reused inputs. Their aggregation does not rerun model inference, training, upstream data harmonisation, experimental measurements or GPU timing. Retrospective exposure comparisons are not prospective unseen-interface tests. Missing/undefined values and source/measurement multiplicity remain explicit.

Read [validation records](validation.md) according to their actual dates and scope. Checks on the 1-2 November manuscript do not certify the changed Result 4, raw fusion, 150k NLL or new final figures. Use fresh current receipts for the present release.

## GitHub preparation binding

The [GitHub preparation record](validation/github_release_preparation_20261106.json) binds the current title, revised Methods and completed Data/Code availability statements. The Results text, 16 figure images, supplementary text and 800 table cells match the earlier validated manuscript. All 149 scientific input files retain their hashes. The previous full-replay receipt is retained with its original manuscript SHA; a new low-cost smoke checks this documentation binding.
