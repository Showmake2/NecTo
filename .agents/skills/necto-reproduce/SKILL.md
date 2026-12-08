---
name: necto-reproduce
description: Set up NecTo on a reviewer machine, obtain pinned assets, generate local configurations, reproduce Results 2–5 and run verified one-CSV inference.
---

# NecTo reproduction

Locate `NecTo-main` and read `AGENTS.md` and `VALIDATION.md`. Prepare the reviewer's
local environment and configuration using the available terminal and network tools.

Example request:

> Use $necto-reproduce to set up this machine, reproduce Results 2–5 and run small
> inference checks for the requested methods. Obtain public dependencies and pinned
> assets, generate the local configuration, and deliver prediction CSVs and a report.

## Routes

- **Setup:** follow [reviewer_workflow.md](references/reviewer_workflow.md).
  Inventory resources, create environments, acquire assets and generate local paths.
- **Comparison methods:** follow [baseline_setup.md](references/baseline_setup.md).
  Use [prepare_review.py](scripts/prepare_review.py) to create a plan and convert the
  agent-prepared asset/environment manifests into a local configuration. Execute
  `reproduction/baselines/pipeline.py` on the requested CSV.
- **Numerical results:** install `reproduction/requirements.txt`, run
  `python data/download.py --group paper-data`, verify software and paper data, then
  run `reproduction/run.py --result all` or the requested section.
- **TMol additions:** follow [tmol.md](references/tmol.md) for the complete
  Figure 2c,d and Figure 4g,h data, numerical replay and fresh physical scoring.
  Results 2 and 4 include their TMol analyses automatically.
- **NecTo inference:** follow `reproduction/INFERENCE.md`; use the supplied checkpoint,
  input manifests and fixed graph for paper runs.
- **Website:** follow `web/README.md`, start `web/NecTo_web.py`, check `/healthz` and
  execute the requested example in Mutation Studio.

## Scoring contract

Use Results **2 → 3 → 4 → 5**. Main model: BB150k, seed 42, step 150,000; checkpoint SHA256:
`a51395cc5e4d4862c163e2ffb0e9a65422153b3e9f4ee16ffe896906a306d890`.
Folding uses atom+HH; binding uses cross-partner I for all mutation orders.
Keep each comparator's registered readout and full ensemble.

Preserve chain/author numbering, insertion codes, joint masks, declared no-ops,
atom support, graph membership, signs and experimental observation IDs.
Use new output directories and keep the supplied inputs fixed.

## Execute and check

Default inference scope: small real examples and correctness checks. Run the requested
scope, compare matching references and retain actual differences. Inspect status,
finite scores, row identity/order and model-forward records. Missing inputs receive
empty scores and explicit reasons. Record FoldX licence inputs and genuine MSA provenance.

Deliver the generated configuration, environment/asset records, commands, prediction
CSV and a report of checks and coverage. Keep numerical replay, real inference and
training results separately labelled.
