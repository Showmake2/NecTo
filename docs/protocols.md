# Calculation protocols

The checkpoint, coordinates, hidden target set, residue indices, graph, partner reference and readout together define a calculation.

| Entry | Contract |
|---|---|
| CLI/browser stability | Target-set table and existing FP32 conditional readout; E(WT)-E(mutant) |
| CLI/browser PPI | Encode complex and isolated partners independently with rebuilt graphs; canonical FP64 contribution sum |
| Result 2 | Frozen canonical genotype/endpoint labels and score ledger; metric-specific eligibility and source membership |
| Result 3 main score | Fixed wild-type coordinates and neighbour indices; opposite-partner masking constructs references; I+F+G with unit coefficients |
| Figure 3e | Raw NecTo + binding-oriented FoldX scores with unit weights and no rescaling, using 256 backgrounds / 5,092 observations |
| Figure 3f | Same-model, shared-observation comparison of interface-only, intact-complex joint Potts log-ratio, regraphed C-A-B, I+F and I+F+G |
| Result 4 | Frozen p53-MDM2 state terms, active graph support and distances; Ala scan and F19/W23 state decomposition |
| Result 5 | Retrained ablations differ from fixed-weight descriptor interventions; fixed endpoint, checkpoint curves and 150k NLL use separate saved measurement contracts |
| Result 6 | Resident-model raw-PDB-to-Top10 timing; complex/partners independently regraphed; paired hardware and cache protocol |

The broad NecTo method comparison has SPCC 0.416 on its valid observations; the Figure 3e/f shared cohort gives 0.417. Do not replace one denominator with the other. The current raw-score fusion replaces the archived equal-weight percentile-rank fusion. Old rank-fusion and Fab-HER2 tables remain historical evidence.

An intact-complex joint Potts log-probability ratio cancels the same table's partition function between WT and mutant and retains joint coupling terms. It is not a sum of conditional sitewise pseudolikelihoods. Rebuilt C-A-B independently encodes each structural component with its own graph; the main partner-reference score retains the common neighbour support. [The fixed-graph API contract](paper_scoring.md) documents the required tensors for new research inference. Saved prediction replay does not invoke that API.

Target identities, side chains and atom-observation patterns are hidden before encoding. Field/coupling tables depend on that target-masking context. Fields and couplings are model terms in a declared gauge, not calibrated physical free-energy components. Scores are dimensionless statistical quantities; no absent prediction or inactive pair is replaced by a zero observation.

The browser keeps its original bounded search for large spaces. It does not execute the separately measured position-set accelerator merely because both use the same weights. Result 6 replay aggregates recorded measurements, whereas ordinary website use produces new predictions under its documented protocol.
