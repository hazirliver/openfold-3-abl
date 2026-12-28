# H100 activity and time by recycle count at 768 tokens

On eight H100s the combined trial ran before the installed control. Each row groups the same draws from updates 221–400 in both jobs. Read control → trial. A win means lower mean rank time for that update.

| Recycles | Wins | Mean rank s/update | Saved ms | Omit 30, ms | GPU active | Counter W | Full and ≥630 W | Estimated idle ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 40/49 | 8.542 → 8.429 | +112.3 | 65.0–157.8 | 89.60% → 90.52% | 481 → 476 | 0.7% → 0.7% | 889 → 799 |
| 1 | 39/48 | 9.592 → 9.381 | +211.2 | 173.2–238.3 | 91.02% → 90.43% | 495 → 490 | 4.8% → 4.4% | 862 → 898 |
| 2 | 38/43 | 10.451 → 10.212 | +238.8 | 212.8–271.6 | 93.06% → 91.18% | 505 → 501 | 9.7% → 8.8% | 725 → 901 |
| 3 | 38/40 | 11.469 → 11.129 | +340.0 | 312.3–374.8 | 92.24% → 92.12% | 515 → 511 | 12.1% → 11.2% | 891 → 877 |

The [board measurements](tpf-dual-768-power.json) reconcile with both [timing reports](tpf-dual-768-pair.json) and all [rank blocks](tpf-dual-768-pair-blocks.json). These means weight the eight ranks equally. Training throughput uses the slowest cumulative rank over all 180 updates. Per-update wins include ordinary synchronization jitter. The omission range drops two consecutive 15-update blocks at a time from both jobs, then recalculates the mean saving for that recycle count. Each group stayed faster across all 11 omissions.

Activity is time weighted. Idle time is the complement of sampled GPU activity. Collective waits can count as active. Counter W divides total energy by total board time. The joint fraction counts readings where a GPU was 100% active and drawing at least 630 W. The roughly two-second sampling interval limits how accurately activity can be assigned to a single update. The groups differ in input composition and repeat count. These measurements cannot isolate a specific kernel or Tensor Core use.
