# Reviewer workflow checks

This internal check followed the repository README, AGENTS and reproduction skill. Results are recorded in [reviewer_qa.json](reviewer_qa.json).

## Executed checks

| Check | Result |
|---|---|
| Result 5 analysis | Two new output directories; maximum atom-channel difference 0. |
| CI2 D55G | 0.2567558194242281. |
| PCNA double mutant, two-copy mean | 1.4948506062134257. |
| Website A/B S146R | Score 0.9228486981863853; His44 O contribution 0.07738365745171905. |
| Archive/comparator/integrity tests | 9 passed. |
| Documented Python commands | 50 argument sets matched their parsers. |
| CLI and syntax | 8 `--help` commands and 19 Python files passed. |
| Inference planning | Command paths and manifests checked by dry-run. |

The Result 5 checks used existing analysis dependencies. Development receipts record `--allow-unsealed`; the strict coverage invocation also used `--require-complete` and returned `supported_calculations_passed_with_gaps`. Full Result 2–4 bootstrap runs and a new environment installation were outside this historical check. Current execution records are indexed in [VALIDATION.md](../../VALIDATION.md).

## Fixes verified

| Issue | Implemented behaviour |
|---|---|
| Optional archives blocked lightweight review | `verify --group software --group paper-data` checks the numerical-review assets. |
| Unsealed runs appeared complete | Release integrity is required by default; the development option records unsealed status. |
| Unknown IDs/non-finite scores disappeared | Explicit failures and missing-ID counts are retained; incomplete results fail `--require-full`. |

Local links, result guides and the R3/R4/R5, 10k-checkpoint, benchmark-subset and contact-interface receipts were checked. The contact-interface record combines new 150k outputs with 15 saved steps; its receipt identifies that composition.
