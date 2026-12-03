# R1 training worker and shared factory

`factory.BuildSpec` defines the owning initialization, model build and monomer
inputs. `build_model` constructs the native20 R1 architecture; `load_checkpoint`
checks schema, identity, contract, initialization/monomer/code pins and
`base_config`, then loads state strictly.

Checkpoints use `NecTo_R1_checkpoint_v1` with step/variant/seed/model/base_config/
identity. `NecTo_R1_training_identity_v1` binds the scientific contract, monomer
READY, initialization, new modules, D0 manifest, draws, schedule and monitor-mask
hashes. `ranking_eligible` and `engineering_pilot` identify the run's role.

## Modes

Launch `NecTo_train_R1.py` through the verified `NecTo_entry`:

- `--freeze-monitor-only --monitor-masks NEW.json` reads all 1,280 D0 monitor
  IDs in sorted order and creates fixed single/pair/block/all masks over eligible
  standard residues. Seed: `7303*100000+kind_index*10000+sorted_rank`. Existing
  differing files are retained. This mode uses no GPU/model.
- `--engineering-pilot 2 --variant H00 --out PRIVATE_PILOT --identity-receipt ...`
  runs 2 logical whole16 updates with 3,000-token grouping and the scientific
  loss/LR. The second update is replayed to compare model/AdamW/Python/NumPy/
  CPU/CUDA RNG, masks, noise and regularizer denominators bitwise. The result
  is `whole16_recovery_gate.json`. Pilot length is 2..10 logical updates.
- `--gate R0_GATE.json --variant H00 --target-step 20000 --out PRIVATE_RUN ...`
  runs one selected formal group. It requires `NecTo_R0_gate_v1/state=passed`,
  identical bindings and `passed=true` entries with matching real receipt SHAs.
  Other H10/H20/H30 groups are selected separately by the controller.
- `--validate-checkpoint step005000.pt --monitor-masks ... --out SAME_RUN ...`
  runs FP32 validation on 1,280 × 4 masks, averaging four tasks per structure
  and then structures. Single/pair diagnostics also enumerate 20/400 states
  with FP64 endpoint checks and report exact raw/per-target NLL separately.

`--help` lists `--contract --data-manifest --pool --draw-index --draws
--schedule --legacy --atoms --base-worker --experiment --initial --monomer-root
--monomer-ready-sha --out` and repeated `--code-path`. Formal/validation modes
also require `--identity-receipt`, checked against PID/start_ticks/actual
argv0/comm and the actual NecTo GPU process name from `nvidia-smi`. `--resume`
restores the exact identity of the same run; pilots use fresh directories.

## Training and recovery

Training inherits the common 150k schedule and 2.4m draws. Each update uses
16 structures in source-order groups of at most 3,000 tokens. The first read
checks each sample against the pinned manifest; the adapter checks blob/content
SHA. Masks use eligible standard amino acids. Mask seed is
`seed*1000000+step*32+micro_index`; noise seed adds 100000000. Self/coupling
branches share the noisy context, and dropout uses the owning per-step seed.

Loss averages targets within each structure, then the 16 structures. K
regularization divides the summed microbatch numerator by the summed active
directed-edge count × 19². Microbatch NLL is weighted by its structure count/16;
the K numerator uses the common complete-batch denominator. AdamW, clipping,
0.2 Å noise and warmup 1000→100k cosine→150k fixed floor follow the contract,
using FP32 with TF32 disabled.

Recovery points are saved every 300 seconds, every 5k updates and on exit,
including optimizer, four RNG classes, draw_offset and trace_bytes. Atomic
commit advances a pointer over the latest two generations; historical recovery
and 5k `stepXXXXXX.pt` analysis files are retained. Resume validates SHA,
identity and draw_offset, then rolls back uncommitted trace bytes.

Every 5k updates, `evaluation_queue/stepXXXXXX.json` uses
`NecTo_R1_evaluation_request_v1` with checkpoint/SHA, identity, monitor pin and
`tasks=['validation','PPI_full']`. Formal training waits for both passed tasks.
Completion is `evaluation_results/stepXXXXXX/completion.json`, schema
`NecTo_R1_evaluation_completion_v1`. Validation/PPI share `completion.lock`
and merge atomically. Failures stop further updates; recovery resumes the same
evaluation wait.

`pytest training/test_training_contracts.py -q` checks worker contracts,
unequal-microbatch reduction gradients, eligible inputs, mask-code padding and
concurrent completion merging. Whole16 CUDA pilot, R0, monitor validation and
full PPI runs each produce their own execution receipts.
