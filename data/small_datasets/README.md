# Small datasets

`folding/` contains the six small folding benchmark families: GeoStab, PTMul,
ThermoMutDB, FireProt direct, FireProt author single and Cianferoni SH3. Each family
includes experimental observations, comparator scores, background identities and
source-row membership. CSV field strings and row order are retained from the frozen
Result 2 tables; `folding/manifest.json` records the exact selection and source hashes.

The large MegaScale table is obtained through the `paper-data` release asset and its
original measurements through the [author deposit](https://doi.org/10.5281/zenodo.7992926).
The small binding datasets are tracked in `data/paper/result_02/binding/`; structure
inputs, prepared tensors and case studies are under `data/paper/`.

To regenerate this export after installing the paper references:

```bash
python data/export_small_datasets.py --output .runtime/small-datasets-check
```
