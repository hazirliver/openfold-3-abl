# Trainer cyclic garbage collection · 384 tokens, depth 8

Graph-loop markers cover 180 timed updates (221–400) on eight ranks. All 1,600 update boundaries including warmup matched the trainer traces. Times below sum over ranks. Process CPU includes concurrent threads.

| Gen | Collections | Over 500 ms | Wall s | CPU s | p50 ms | p95 ms | Max ms | Collected | Uncollectable |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 61920 | 0 | 15.885 | 16.335 | 0.189 | 0.675 | 3.782 | 2324260 | 0 |
| 1 | 5629 | 0 | 14.947 | 15.007 | 3.043 | 3.872 | 6.688 | 225700 | 0 |
| 2 | 104 | 104 | 76.081 | 76.172 | 742.880 | 842.361 | 904.033 | 6060 | 0 |

## Phase anomalies

Flag a rank when a phase runs over 500 ms longer than the eight-rank median on that update. Count overlap above 1 µs with any collection lasting over 500 ms. Cap the shared duration at each phase’s excess.

| Phase | Flags / 1,440 | With long GC | Excess s | Shared s |
|---|---:|---:|---:|---:|
| ema | 3 | 3 | 2.097 | 2.091 |
| run_trunk | 50 | 50 | 36.105 | 35.550 |
| _rollout | 3 | 3 | 2.311 | 2.285 |
| _train_diffusion | 22 | 22 | 16.410 | 16.368 |
| loss | 4 | 4 | 3.359 | 3.187 |
| clip_and_accumulate | 3 | 3 | 2.275 | 2.263 |
| adam | 3 | 3 | 2.356 | 2.353 |

Long collections overlapped 88/88 flagged phases and 12/9992 other phases in this selection. 88/104 long collections touched a flag. 75/80 consecutive gaps between flagged updates on the same rank were 13–15 updates apart.

## Hypothetical advance to the first gradient reduction

Mean milliseconds per update. Exclude Adam after reduction. Hold the original last rank fixed, then recompute the last rank independently on each update. Queue columns propagate earlier requests and refills and subtract the corresponding zero-saving schedule at each depth.

| Time removed | Fixed last | New last | Changed | Depth 8 | Depth 12 |
|---|---:|---:|---:|---:|---:|
| 50% of shared | 68.95 | 60.07 | 11/180 | 20.08 | 7.74 |
| All shared | 137.89 | 96.38 | 25/180 | 34.90 | 11.77 |
| All flagged excess | 140.12 | 97.89 | 26/180 | 36.35 | 12.24 |

Queue estimates keep worker service and residual gaps fixed, freeze pre-window work and apply EMA savings before the request. Only depth 8 was observed. Host markers include waits for prior GPU work. Coincidence cannot establish cause or device idle time. These scenarios assume removed work never returns and ignore memory effects. Confirm throughput with clean paired runs.
