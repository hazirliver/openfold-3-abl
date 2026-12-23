# Evidence, resource use and recovery

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

The investigation used **105.16 H100-hours** including failed attempts, smoke checks and isolated replays. Clean controls accounted for 67.48. The initial estimate was 82 hours for controls. Partial diagnostics limited the additional cost to 37.68 hours. Each training allocation used one eight-GPU node. CPU-only work adds zero H100-hours.

![Allocation time](../figures/budget.svg)

## What was verified?

The staged pilot regenerated its reference report against the three CPU audits. The parent checkpoint digest matched, with all eight epoch-1 replay sidecars present. The isolated campaign source used upstream `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569` plus the checked local pilot helpers, including missing untracked helpers. Runtime and data checksums were checked on workers. The original parent, historical comparisons and validator code were left in place. All full controls resumed the local step-200 checkpoint with optimizer, EMA, scheduler and replay state, seed 42 and epoch length 1,600. They used eight native Slurm ranks, one H100 each, one crop and one nonpersistent loader worker per rank, no accumulation beyond one batch, 32 diffusion samples, sampled recycles, BF16 mixed precision, high FP32 matmul and Torch 2.10.0+cu128.

Each full control passed the stock checks, including the full checkpoint comparison and CPU audit. Warmup was 201–220. Only updates 221–400 count for throughput. Each timed run contributed 1,440 draws. M01 ran through 400 with markers and is excluded from controls. Diagnostics stopping earlier checked only their observed prefixes. No training optimization was applied or convergence claim tested.

Slurm recorded 45–49 s before the eight-rank step across clean runs, including staging, runtime unpack and configuration. After rank exit it recorded 35–42 s for summary, checkpoint checks and audit. Final checkpoints held about 6.25 GiB each. Rank execution includes restoration, startup, 200 updates, checkpoint writing and shutdown. Filesystem modification times do not isolate write duration. Each control note gives the first update and finer log boundaries. Task MaxRSS ranged from 33.5 to 34.5 GiB, with 19.9 and 20.6 GiB in R01 and R02. This sampled per-task accounting cannot establish total node pressure or peak queue memory.

All matched controls used the same ordered GPU identities within each group, as did R01/R02 and L03/L04. The historical 640 allocation shared no GPU identities with D1 despite a reused scheduler label. The historical 768 allocation matched E1 in all eight positions. Limits were 700 W. Caches under scratch were fresh per job. Filesystem caches, background traffic, thermal transients and NUMA page locality were uncontrolled. Core binding alone cannot prove local memory access.

## Failures and retained attempts

| Evidence | Outcome and recovery |
|---|---|
| smoke1–3 | The first test rejected a dedicated NCCL tracing option and could not import the Python CUPTI binding. CUDA/NVTX/OSRT capture succeeded. A compiled process-local collector passed its separate smoke test. |
| S01 | The original job failed after capture during path resolution for the audit. The recheck passed all 352 observed crops. The launcher now resolves relative audit locations. |
| perf1–2 | The worker lacked the executable on PATH and the first private binary lacked libraries. The second test succeeded after staging the dependencies. A dependent submission was cancelled and replaced by P01. |
| early-read | An extraction began before its counter CSV was complete. The completed export parsed successfully. |
| L01–04 | Short history missed the earlier peak. The first L03 reverse replay confused requested and rounded sizes. The retry tracked addresses, retained the failed output and reproduced the high-water mark. L04's earlier high predates its retained window. |
| dims-error | M01 lacked per-draw shapes. The dimension analysis uses audited S01/S06 replays with the limitation stated. |
| Resource export | Early-stop rank metrics retain a partial suffix. The first placement check missed them. The corrected extractor confirmed all eight ordered identities for both diagnostic pairs. |
| Event joins | Sentinel event IDs could masquerade as waits. The corrected join reconciles runtime counts and retains the rank 1 device mismatch as unresolved. |
| T01–02 | Synchronous trace export distorted the next update. Shape and stack collection moved to isolated replay. Key-average stacks were empty, while Python frames remained in Chrome. |
| Scope | No direct distributed HBM counters, per-link NCCL traffic, complete allocation ownership, exact template occupancy, physical storage latency or fully resolved autograd attribution. Nsight event drops are unknown. No collector result replaces uninstrumented timing. |

## Evidence map

The [run index](../run-index.csv) uses the timed bounds for clean controls, detailed marker bounds for diagnostics and original call steps for isolated replays. It covers GPU allocations and named supporting jobs. The [resource export](../exports/resources.json) retains allocation and rank-step totals. [The ledger](../ledger.csv) is chronological. The early C01 planning alias became A1. Private job IDs, node labels and paths are excluded. Use the public ID with the private artifacts-final mapping and jobs registry. Raw artifacts are not distributed with this report. The final checksum receipt is stored with the portable results after verification. No independent backup or retention guarantee was established. A quota utility was unavailable.

See the [reproduction guide](../../../../../scripts/openbind/profiling/README.md). Every individual report identifies its window or links the source replay. Relative times use monotonic clocks within one node. The first and replaychecks directories retain initial validated subsets used for the independent check and ready-batch comparison. The panel directory contains the full re-export.
