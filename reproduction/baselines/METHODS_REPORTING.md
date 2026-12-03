# Comparator methods and manuscript text

The current manuscript lists 13 folding and 13 binding comparators in “Comparators and common cohorts” (paragraph 74), with references for all 16 distinct methods. Paragraphs 69–81 cover data preparation, WT mapping, replicates, score direction, common cohorts and statistics. This document supplies a concise Methods addition and protocol table.

## Suggested Methods paragraph

We evaluated 13 comparator methods for folding and 13 for binding, comprising 16 distinct methods. Each method received its required sequence, structure or alignment input. Mutation identities were checked against the wild-type input, and scores were oriented so that larger values represented more favourable substitutions. We retained each method's mutation and multichain readout, including its treatment of multiple substitutions. Model identities, preprocessing, scoring settings and prediction coverage are recorded in the comparator protocol table and accompanying code. Missing and failed predictions were retained with explicit reasons. Shared cohorts and experimental-background statistics were constructed as described under “Comparators and common cohorts”.

## Protocol table

F/B denotes the manuscript folding/binding roster. Reference numbers refer to the current manuscript. Full hashes and configurations are in [methods.json](methods.json) and the adapter guides.

| Method | Task | Reference | Model and scoring protocol |
|---|---|---|---|
| PottsMPNN | F, B | 5 | `pottsmpnn_msa_20.pt`; native directed Potts energy, simultaneous substitutions. Folding WT−MUT; binding complex−left−right cycle. |
| ProteinMPNN | F, B | 17 | `v_48_020`, K48, coordinate noise 0. Current folding adapter: one coupled order, input-hash seed, full sum log likelihood. Binding: one coupled order, full-complex mean valid-residue log likelihood. Score MUT−WT. |
| ESM-IF1 | F, B | 33 | `esm_if1_gvp4_t16_142M_UR50`; changed chain first, native multichain geometry and NaN spacers; full target-chain MUT−WT log-likelihood differences. |
| FoldX | F, B | 14, 34 | RepairPDB then complete-genotype BuildModel, five paired runs; 298.15 K, pH 7, ionic strength 0.05 M. Negative MUT−WT ΔΔG; binding uses WT/MUT interaction energies for the selected partners. |
| COORDinator | F, B | 35 | Multichain `net_best.pt`, CPU reference, K=min(30,L), reciprocal averaging, self terms once. Direct-complex WT−MUT energy. |
| MIF | F, B | 36 | Original MIF, 3,442,338 parameters; physical-chain WT single-mask mutant/WT log odds, summed across substitutions. Current folding source branches select this additive readout. |
| SaProt | F, B | 37 | `SaProt-650M-PDB`; WT Foldseek 3Di tokens, joint AA masks, marginalization over 21 structure states, FP64 log-odds accumulation. |
| ProSST-4096 | F, B | 38 | Fixed model, AE and 4,096-state quantizer; exact AA/token alignment, physical-chain WT-visible input and additive mutation log odds. |
| ESM-2 | F, B | 39 | `esm2_t33_650M_UR50D`; FP32 WT single-site masked marginals, physical-chain focal windows up to 1,022 residues; additive log odds. |
| ESM-1v | F, B | 40 | All five UR90S members 1–5; the same site/window rule, with arithmetic-mean ensemble log odds. |
| Pythia | F | 41 | Original c and p models; native single-site MUT/WT log ratios, added across models and substitutions in the WT context. |
| VenusREM | F | 42 | ProSST-2048 plus genuine input-specific MSA retrieval profile; fixed α=0.8, WT-visible chain log odds. |
| StructureDCA | F | 43 | Per-input MSA Potts fit: 8 Å contacts, λh=λJ=1, λasymptotic=0.001, minimum identity 0.25, sequence-weighting threshold 0.8, maximum 2,000 PLM iterations. Negative native joint-genotype `eval_mutation`; RSA is a separate branch. |
| FAMPNN | B | 4 | `fampnn_0_3_cath.pt`; native single/multiple routines, sequence-only disabled, 50 linear side-chain diffusion steps, step scale 1.5. Default `native_complex_v5`; historical `binding_cycle_v1` remains separately named. |
| Caliby | B | 44 | `caliby.ckpt`; batch 1, no added conformers/noise, AF3 amino-acid IDs, native Potts parameters and FP64 energy accumulation. Direct-complex WT−MUT. |
| CarbonDesign | B | 45 | `carbondesign_default.ckpt` plus ESM-2; native MRF(MUT)−MRF(WT), summed over changed physical chains. |

The combined citation 41–43 corresponds to Pythia (41), VenusREM (42) and StructureDCA (43). Saved binding columns for VenusREM and StructureDCA [RSA] sit outside the main binding roster.

## Recorded validation

| Check | Result |
|---|---|
| Current 2OOB single/double binding scores | COORDinator and Caliby direct-complex scores match exactly; ProteinMPNN maximum difference 1.1921×10⁻⁷. |
| PottsMPNN native FP32 energy | Observed maximum difference 4.8828×10⁻⁴; native batch-size 1/2/8 audit reproduces the reference range. |
| Special-method tests | All five methods scored 1UBQ K27R; FAMPNN and CarbonDesign also scored a joint mutant and explicit no-op. |
| FoldX | Five paired runs; K27R favourable score −0.51248314 kcal/mol. |
| VenusREM | Genuine 21,576-row ColabFold env MSA; K27R score −1.7016570568084717. |
| StructureDCA | Fixed official source and original C++ PLM backend; K27R score −4.117576599121094. SHA-pinned fitted-parameter re-evaluation matches exactly. |

Coverage is indexed in [unified_inference_20261201.json](validation/unified_inference_20261201.json). Historical ProteinMPNN folding-order and FAMPNN direct/cycle branches retain separate identifiers; source-specific comparisons use the recorded input, seed and protocol. This proposed supplement leaves the Word manuscript unchanged.
