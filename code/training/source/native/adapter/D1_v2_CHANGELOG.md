# D1 adapter v2: RF atom14 slots

`protein_adapter_v2.py` changes TRP from the v1 AF-style template (NE1 in slot
8) to the owning RoseTTAFold order, with NE1 in slot 10:

`N CA C O CB CG CD1 CD2 CE2 CE3 NE1 CZ2 CZ3 CH2`.

The schema and output source SHA identify v2. `NecTo_project_D1_v2.py` imports
v2, writes a separate output directory and commits/flushes all outputs every
50 records, updating `receipt.running.json`. QA criteria match v1.

Run `pytest test_protein_adapter_v2.py`, including the TRP slot-10 nitrogen
regression, followed by a separate real-data pilot. Historical v1 was a
data-only pilot. Sequential raw reading and QA remain the reference; profiling
identified CPU adaptation as the main cost. Parallel/vectorized versions use
the same raw records and complete byte comparisons.
