# Result 3 inputs for new model inference

These inputs support `reproduction/infer_result03.py`. The script loads the
separately packaged BB150k checkpoint and writes new outputs outside `data/`.
The source tables are independent numerical references, not inference output.

`six_cases.json` registers the current six Figure 3c cases, PDB hashes, author
residue numbering, candidate identities, atom groups and exact source-table
references. `six_cases_reference.csv` contains the 18 displayed candidate rows.
The six PDBs and complete archived 20-state atom tables are retained under
`source/`; old broad registration contracts remain provenance. In particular,
9N2Y Y/G/W is read from its original complete 20-state table, and 36BS R/M/K
uses the wave-3 record. The script evaluates each target on the full registered
WT context and generates new absolute atom c20 channels, partner sums and
localization shares.

`self_panel/inputs.pack` and `monitor.jsonl` are the complete frozen 763-input
coordinate panel (51,830,531 and 427,423 bytes). The contract pins both hashes.
Each record also pins its blob and normalized coordinate content. The panel
contains 246,158 raw positions; 246,095 valid standard-amino-acid positions have
20-state self outputs. All 763 records are retained, including the original
unknown and incomplete positions. Dataset-specific source and membership
metadata remain in the monitor; these data do not define a new split.

`reference_sites.csv.gz` is the frozen 246,095-row self table;
`reference_native_rsa.csv.gz` is the independent native heavy-atom RSA table.
They are used after new calculations for value, identity and finite-mask
comparisons. The original query-batched exposure implementation, D0 adapter,
coordinate normalization and metadata helpers are retained under `source/`.
Their relevant functions are imported without executing their historical
server-specific command-line entrypoints. The new entrypoint changes device
and path wiring, while preserving the checkpoint, 960-direction exposure,
13 input features and `h = -SelfNet(input13)`.

From the `NecTo-main` root:

```bash
# Current six Figure 3c cases, new CPU model forwards.
python reproduction/infer_result03.py --mode contacts --device cpu --output reproduction/output/my-F3-six

# All 763 self contexts; GPU is optional and markedly faster for this route.
CUBLAS_WORKSPACE_CONFIG=:4096:8 python reproduction/infer_result03.py --mode self --device cuda:0 --output reproduction/output/my-F3-self

# Small coordinate-to-RSA check. Install SciPy for --with-rsa.
python reproduction/infer_result03.py --mode self --device cpu --limit-structures 4 --with-rsa --output reproduction/output/my-F3-RSA-smoke
```

Remove `--limit-structures` to recalculate RSA for the complete coordinate panel.
This additional structural calculation is CPU-intensive and is separate from
model inference. Without `--with-rsa`, the model forward route uses the supplied
frozen native-RSA metadata for subsequent statistical analysis. The script
never reports a limited run as the complete panel.

Validation receipts are in `reproduction/output/`: all 763 new self contexts
matched the frozen 20-state h and 13-dimensional inputs exactly in 119.52 s on
the recorded GPU; the six CPU atom/partner candidate comparisons had maximum
absolute error below 9×10⁻⁷. An independent four-structure RSA smoke covered
184 raw positions with zero error and equal missing-value masks. The complete
763-structure RSA recomputation was not rerun in this release validation.

The self values and atom channels are model compatibility terms. Agreement with
a frozen calculation verifies implementation parity, not a physical mechanism
or an experimentally measured energy.
