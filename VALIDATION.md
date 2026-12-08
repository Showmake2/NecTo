# Validation

| Check | Result | Evidence |
|---|---|---|
| Main model | Seed 42, step 150,000, 8,123,469 parameters | [Core](code/validation/core_smoke.json) |
| Loader parity | 209 state and 19 forward tensors match the original CPU factory | [Parity](code/validation/portable_parity.json) |
| Scoring | WT maps, joint closure, interface I and mask checks pass | [Tests](code/validation/tests.json) |
| Website | Real S146R score +0.9228; His44 O +0.0774; 74 atom rows | [Studio](web/validation/ui_restoration_20261201.json) |
| Results 2–5 | Statistical panels recomputed from supplied data | [Coverage](reproduction/validation/numerical_coverage_20261201.json) |
| External methods | 16 methods passed real small-example inference | [Inference](reproduction/baselines/validation/unified_inference_20261201.json) |
| Unified CSV | 3 rows, 7 methods, 20 applicable scores; 13 control-flow tests | [Pipeline](reproduction/baselines/validation/pipeline_qa.json) |
| Reviewer skill | 15 local setup/configuration tests | [Skill](.agents/skills/necto-reproduce/validation/reviewer_skill_validation.json) |
| English release | Zero Chinese characters in release text, archives and serialized text metadata | [Language audit](reproduction/validation/english_release.json) |
| Result 3 | Full self panel and six atom cases recalculated | [Self](reproduction/validation/R3_full_self.json), [cases](reproduction/validation/R3_six_cases.json) |
| Result 4 | 198 structures and 48,338 queries at step 150,000 | [Contacts](reproduction/validation/contacts_198_forward.json) |
| Result 5 | CI2 and PCNA atom-score checks | [Cases](reproduction/validation/R5_new_forward.json) |
| TMol performance | Full 370,451 folding and 4,697 binding source predictions; 15-method fixed-cohort statistics reproduced | [TMol validation](reproduction/validation/tmol/validation.json) |
| TMol atom contributions | All 25,812 scope/contact rows; six-class means and correlations reproduced | [TMol validation](reproduction/validation/tmol/validation.json) |

Analysis environment: Python 3.12, NumPy 2.3.5, pandas 3.0.1, Matplotlib 3.9.2.
Local inference: PyTorch 2.8.0+cpu and NumPy 1.26.4.

Figure 2 weighted SPCC: folding 0.6667397800386716; binding 0.4306204625639219.

Source details: the registered T-shaped contact count is 127; manuscript Methods lists
126. The separate final TMol comparison uses the matched 126-contact T-shaped
registry. Figure 2c's historical saved `loss` equals `nll + 0.0001 * reg`; its displayed label is NLL.

The TMol validation reanalyses complete saved predictions and native contact
channels; it does not execute new force-field trajectories. TMol weighted SPCC:
folding 0.5827278447959513; binding 0.2936730728556496. The main six-class
magnitude/share Pearson correlations are 0.804861262471975 / 0.702939232959538.
