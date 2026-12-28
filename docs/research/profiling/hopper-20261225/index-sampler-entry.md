# Does sampling still start behind earlier GPU work?

A host marker begins immediately before it records a CUDA event. The entry delay measures how much later that event executes on the current stream. It can include queued GPU operations, waits and clock error. Each job covers 24 updates and eight ranks at 768 tokens.

| Job | Host ms | Stream ms | Entry mean ms | Entry median ms | Exit mean ms | Maximum absolute drift ms |
|---|---:|---:|---:|---:|---:|---:|
| [9718](index-sampler-entry-9718.json) | 885.40 | 779.02 | 106.39 | 106.67 | 0.010 | 0.957 |
| [9723](index-sampler-entry-9723.json) | 872.49 | 766.45 | 106.06 | 106.53 | 0.016 | 0.932 |
| [10007](index-sampler-entry-10007.json) | 871.38 | 765.38 | 106.01 | 106.61 | 0.010 | 0.876 |

## What if the host could submit work earlier?

Host duration minus stream duration equals the entry delay minus the exit delay for every recorded interval. That difference is timing headroom to investigate. It includes real device work which still has to run. Assume we overlap a fraction of the positive difference on each rank, then select the last arrival at gradient sync again. Everything else stays fixed. The table shows projected savings in ms/update for the 23 complete intervals ending at 222–244.

| Job | 50% | 75% | 100% | 100% omitting 240–241 | Needed for 1% |
|---|---:|---:|---:|---:|---:|
| 9718 | 53.41 | 80.11 | 106.82 | 106.83 | 86.8% |
| 9723 | 52.93 | 79.40 | 105.86 | 106.69 | 87.6% |
| 10007 | 53.36 | 80.05 | 106.73 | 106.73 | 86.9% |

The threshold uses 92.73 ms from the [clean 9981 reference](index-adds-768-pair.json). Only near-complete overlap qualifies in this scenario. Any extra wait consumes part of that saving. The [earlier submission model](stack-sampler-queue.md) highlights why eliminating one host check may merely move the wait. The two models address the same opportunity and cannot be added.

A trial should include preparation before the marker and monitor the following phase through gradient synchronization. Starting with a device-wide synchronization would erase the measured queue. Verify real inputs and replay before measuring throughput.
