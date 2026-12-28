# Trainer collections and the last GPU to reach gradient synchronization

Job 9956, one host with eight H100s, 768 tokens and depth-eight background delivery. Verified all 352 prefix draws and 11,264 compiled calls against 9310. Timed steps 221–244 only. No forced collection.

Across the eight ranks the observer counted 8,734, 796 and **16** collections in generations 0, 1 and 2 respectively. Generation 2 occupied **13.166 rank-seconds**. Of these, 13.166 fell before synchronization, 0.000 inside it and 0.000 after the last one.

The mean observed overlap per full collection was 822.9 ms, clipped at the window edges. During those intervals the corresponding GPUs averaged 30.8% activity and 219 W on the counters. Counts by innermost host phase at collection start were `pairformer_stack` 9, `ema` 2, `msa_module` 1, `sample_diffusion` 1, `_train_diffusion` 1, `clip_and_accumulate` 1, `aux_embedding` 1.

## How much earlier could the last rank arrive?

Each estimate subtracts a fraction of the measured interval from each rank's arrival time and reselects the latest rank. Steps with no collections count as zero. These are screening estimates over a short instrumented window. They assume all other work stays in place.

| Interval removed | Arrival clock | Half removed, ms/update | All removed, ms/update | Updates gaining ≥100 ms | Omit largest, ms/update |
|---|---|---:|---:|---:|---:|
| Pre-sync collection | Host | 71.5 | 98.0 | 5/24 | 64.2 |
| After prior stream exit | Stream | 71.5 | 98.0 | 5/24 | 64.2 |
| Estimated idle during that overlap | Stream | 57.8 | 94.1 | 5/24 | 62.9 |
| Activity one sample earlier | Stream | 52.9 | 85.1 | 5/24 | 54.6 |
| Activity one sample later | Stream | 62.7 | 96.6 | 5/24 | 64.2 |

A pre-sync window starts at the previous host sync exit, or at the initial clock calibration on step 221. The stream estimate also excludes time before the previous calibrated stream exit. It can include queued work. Idle uses the sampled activity complement integrated over that overlap. Each shifted estimate moves the activity window by one median sampling interval on that GPU.

Median sample periods spanned 104.8 to 105.0 ms. The largest absolute clock drift plus twice the calibration uncertainty was 1.95 ms. Other CPU threads may trigger collections. Their overlap with inactive GPU intervals cannot establish the cause of a stall.

## How much could a replacement schedule cost?

The [384-token schedule](zip-gc-schedule.json) added 14 common collection points per 180 timed updates, with the same warmup and final drains in both arms. If those costs and all other effects were confined to the 14 points, break-even added wall time per point would be **1260.5 ms** at the full stream estimate or **1210.3 ms** using only estimated idle overlap. This assumes the 24-step average persists for 180 updates and every modeled delay disappears. The estimates are alternatives. Neither predicts net throughput.

## Steps overlapping full collections

| Step | Ranks before sync | In sync | Latest host rank | Latest stream rank | Host estimate, ms | Stream estimate, ms | Idle estimate, ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 225 | 1 | 0 | 6 | 6 | 472.5 | 472.5 | 472.5 |
| 226 | 1 | 0 | 1 | 1 | 170.8 | 170.8 | 170.8 |
| 227 | 6 | 0 | 5 | 5 | 508.8 | 508.8 | 478.1 |
| 238 | 1 | 0 | 7 | 7 | 0.0 | 0.0 | 0.0 |
| 240 | 3 | 0 | 2 | 2 | 875.7 | 875.7 | 812.6 |
| 241 | 3 | 0 | 7 | 7 | 325.1 | 325.1 | 325.1 |
| 242 | 1 | 0 | 2 | 2 | 0.0 | 0.0 | 0.0 |

Rank IDs start at zero. Ties show the lowest ID. A collection crossing sync exit can appear on consecutive rows. The underlying time is partitioned across windows.
