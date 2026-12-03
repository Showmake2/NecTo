# Unified CSV checks

[pipeline_qa.json](pipeline_qa.json) records the code audit, 13 fault/identity/missing-data/memory tests, and label-free folding and binding exports across three coordinate views. Source SHA256 values are included.

| Check | Implemented behaviour |
|---|---|
| Method receipt reuse | Requires the same mutation/input contract. |
| Failed invocation | Old uncommitted raw output is excluded. |
| Coverage | Runner-supplied `not_applicable` cannot hide an eligible request. |
| Missing returned IDs | An explicit error row is appended. |
| Metadata storage | Full JSONL streams to disk; the merge index holds score, status, reason and forward flag. |

A synthetic test with 64 records and 256 KiB metadata per record retained all output bytes and kept metadata out of the merge index. Python allocation peaks are recorded in the receipt. These checks used lightweight fixtures; model execution records are indexed in [unified_inference_20261201.json](unified_inference_20261201.json).
