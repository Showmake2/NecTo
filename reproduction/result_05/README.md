# Result 5 — tracing mutation effects to atoms

Data: `data/paper/result_05/`. Calculation: `reproduction/results/result_05.py`.

```bash
python reproduction/run.py --result 5
python reproduction/infer_result05.py --device cpu --output reproduction/output/result05-forward
```

- Website S146R: independent 7KQ1 A/B input, interface score 0.9228486981863853;
  PCNA His44 O contribution 0.07738365745171905.
- CI2 D55G: 7A1H chain A, interaction-only score 0.2567558194242281.
- PCNA–p21 T145R/S146R: score peptide B and D separately against PCNA A/C/E, then average
  the two copies; mean interface score 1.4948506062134257.

The website and double-copy analyses use their separately registered contexts.
The raw atom WT/Mut values, 216-row current ranking and component/score closure are compared after
new forward passes. Experimental measurements are retained as source inputs.
