# Current numerical and figure calculation sources

The current 6 November manuscript has six main figures and ten supplements. [FIGURE_MAP.md](FIGURE_MAP.md) binds the displayed panels to inputs/outputs. Earlier source scripts and tables remain archived with their own identities.

| Result | Public calculation entry | Current executable scope |
|---|---|---|
| 1 | `run.py:result1`; `training/`; training metadata | Source/split count conservation; full training requires external tensor packs |
| 2 | `run.py:result2`; `genotype_inventory.py`; raw prediction export references | All endpoint units/genotype mapping and saved-label/score metrics, matched coverage, weighting and bootstrap |
| 3 | `run.py:result3`; `current_paper.py`; `current_manuscript.py` | Binding metrics/exposure plus current raw-score addition and readout comparisons; saved predictions retained |
| 4 | `current_manuscript.py` called by `run.py:result4` | p53-MDM2 edge, anchor-state and field decomposition from saved terms; preserves distances, graph support and literature observations |
| 5 | `run.py:result5`; `current_manuscript.py`; historical ablation references | Matched background/ranking and checkpoint summaries; 150k NLL aggregation from saved reconstruction measurements |
| 6 | `run.py:result6`; `result_06/inference_reference/` | Saved request/pair/stage/Top10 statistics; original accelerator sources retained, new timings require external fixtures/hardware |

`data/results/manifest.json` seals numerical inputs and `calculation_source_manifest.json` identifies retained historical calculation code. The current addendum's own source/input records identify the newly selected terms and tables. Source presence or syntax validation alone does not establish execution of an upstream GPU workflow.

`figures.py --reference-only` verifies/exports the current final layouts. Archived original generators require `--legacy-generators` and retain old layouts and numbering. Their source manifest seals illustrations/templates/code independently of the numerical inputs. Native PPT construction is distinct from fresh Office rendering.
