# Can earlier CPU submissions survive the next scalar read?

Skipping just the first wait projects **0.47 ms** earlier completion of the sampling marker. Preserving that wait and skipping the next 80 projects **14.01 ms**. With the first two waits intact the estimate drops to **1.01 ms**.

## What the trace establishes

The [five updates](stack-sampler-queue.json) on rank zero of job 9359 each have 81 reads on a single submission thread. Device operations inside the sampler were serialized on one stream. Each copy closes its group of submissions before a host synchronization. Earlier work ended by the first read. Every interval reconciles with the [copy and sync timings](stack-sampler-sync.md) and the full [trace](stack-compile-768-kernels.md).

## Estimated advance at the sampling boundary

These scenarios skip consecutive synchronization waits from marker entry. They retain the copies, GPU work, and all other host costs. The first read is followed by 20 groups of four reads. Values are milliseconds across five profiled updates.

| Initial waits skipped | Minimum | Mean | Maximum |
|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 0.00 |
| 1 | 0.44 | 0.47 | 0.50 |
| 2 | 3.13 | 3.41 | 3.68 |
| 5 | 22.57 | 28.30 | 31.07 |
| 9 | 42.54 | 54.36 | 59.14 |
| 13 | 66.08 | 80.94 | 87.94 |
| 17 | 88.16 | 107.26 | 117.92 |
| 21 | 107.79 | 117.93 | 120.74 |
| 25 | 120.09 | 120.60 | 121.00 |
| 81 | 120.55 | 121.34 | 122.81 |

The [newer timing reference](index-adds-768-pair.json) needs 92.73 ms saved for 1% more throughput. As a screening threshold this takes 17 consecutive waits on average or 21 in all five traces. The historical CPU schedule, profiler overhead and rank assignment limit transfer to a clean run. The model grants free access to data that the CPU may actually require. It ignores any cost before the marker and any waiting after it.

The model starts with zero advance on both host and device. Between copies the GPU can advance by the smaller of the host advance and its previous advance plus recorded gaps. At a skipped wait, the host advance increases by the recorded wait duration. A retained wait returns after a fixed delay from device completion and absorbs any excess host advance. The last interval includes the remaining device work and time to marker end.

Defer a change confined to one read or to the repeated reads alone. Before testing an uninterrupted prefix on hardware, establish which values are available without a host round trip. Include preparation time and any resulting wait at the next boundary in the decision.
