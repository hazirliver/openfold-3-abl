# Host interval after rollout · 384 tokens, depth 8

Milliseconds from the end of `_rollout` to the start of `_train_diffusion`. The interval includes permutation alignment and may include waits for earlier GPU work. It cannot isolate alignment cost or GPU idle time.

The **All** columns cover 1,440 rank updates. **Last** selects the last rank entering the first gradient reduction on each of 180 updates (221–400). P95 uses the nearest rank. IPC runs include interprocess transfer timing. Additional runs follow command-line order.

| Run | All mean | All p50 | All p95 | Last mean | Last p50 | Last p95 | Advance at 25% | Advance at 50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock IPC | 134.78 | 138.69 | 180.73 | 180.70 | 152.63 | 269.92 | 44.62 | 85.67 |
| Packed IPC | 132.88 | 138.31 | 180.09 | 161.15 | 147.25 | 224.71 | 40.14 | 79.66 |
| Additional 1 | 133.15 | 138.31 | 180.47 | 166.07 | 148.30 | 224.19 | 41.46 | 82.23 |
| Additional 2 | 137.68 | 141.87 | 184.13 | 179.42 | 153.79 | 243.33 | 44.43 | 86.69 |

Advance is a sensitivity estimate. Shorten every rank’s interval by 25% or 50%, recompute the latest arrival on each update, then average the differences. Queue timing and all other work stay fixed. Actual training gains may differ.

## Median interval by estimated permutation group count

The proxy is stock descriptor receipts minus packed receipts plus one for the shared storage. This assumes only permutation storage packing changed the counts. The join checks update, rank, cycles and total valid tokens. These exports omit draw IDs, so matching inputs also relies on the original audits. Group size associations are descriptive.

| Proxy groups | Draws | Stock IPC ms | Packed IPC ms | Additional 1 ms | Additional 2 ms |
|---|---:|---:|---:|---:|---:|
| 1–127 | 81 | 42.45 | 41.47 | 42.31 | 42.29 |
| 128–255 | 198 | 83.27 | 83.03 | 82.69 | 85.53 |
| 256–349 | 397 | 127.78 | 127.16 | 127.18 | 130.25 |
| 350–384 | 764 | 147.21 | 146.43 | 146.20 | 150.04 |
