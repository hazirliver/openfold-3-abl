# H100 activity and time by recycle count at 768 tokens

On eight H100s with training seed 43 the installed control ran first. Each row groups the same draws from updates 221–400 in both jobs. Read control → trial. A win means lower mean rank time for that update.

| Recycles | Wins | Mean rank s/update | Saved ms | Omit 30, ms | GPU active | Counter W | Full and ≥630 W | Estimated idle ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 42/49 | 8.601 → 8.388 | +212.6 | 159.5–242.5 | 90.42% → 90.07% | 481 → 479 | 0.7% → 0.3% | 824 → 833 |
| 1 | 35/39 | 9.594 → 9.344 | +250.0 | 212.3–273.1 | 91.05% → 90.69% | 491 → 488 | 4.9% → 4.1% | 859 → 870 |
| 2 | 36/39 | 10.522 → 10.185 | +336.9 | 309.5–373.1 | 91.14% → 91.92% | 506 → 504 | 9.9% → 8.4% | 932 → 823 |
| 3 | 44/53 | 11.507 → 11.184 | +322.9 | 251.7–362.0 | 92.22% → 91.94% | 515 → 512 | 14.4% → 10.6% | 895 → 901 |

The [board measurements](tpf-dual-seed43-768-power.json) reconcile with both [timing reports](tpf-dual-seed43-768-pair.json) and all [rank blocks](tpf-dual-seed43-768-pair-blocks.json). These means weight the eight ranks equally. Training throughput uses the slowest cumulative rank over all 180 updates. Per-update wins include ordinary synchronization jitter. The omission range drops two consecutive 15-update blocks at a time from both jobs, then recalculates the mean saving for that recycle count.

Activity is time weighted. Idle time is the complement of sampled GPU activity. Collective waits can count as active. Counter W divides total energy by total board time. The joint fraction counts readings where a GPU was 100% active and drawing at least 630 W. The roughly two-second sampling interval limits how accurately activity can be assigned to a single update. The groups differ in input composition and repeat count. These measurements cannot isolate a specific kernel or Tensor Core use.
