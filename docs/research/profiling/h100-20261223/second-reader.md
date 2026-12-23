# Independent check of the OpenBind-0 pilot and fresh traces

The long 384-token intervals recur at the same updates on both cuEq nodes, but the
apparent cost relative to native reverses when we include the next interval.

## Repeated delays

Each value is the difference in cumulative host seconds at successive boundaries.
Both 236 and 237 had 2 recycles. The exports retain the maximum elapsed
time over eight ranks at each boundary, so they cannot identify the first late
rank.

| Arm | 236 | 237 | 242 | 329 |
|---|---:|---:|---:|---:|
| cueq-A | 14.99 | 4.79 | 15.63 | 14.16 |
| cueq-B | 12.97 | 5.05 | 15.21 | 14.59 |
| native | 11.54 | 7.23 | 16.39 | 14.96 |
| triton | 12.44 | 5.44 | 15.17 | 14.21 |
| cueq-640 | 14.79 | 14.36 | 14.02 | 13.45 |
| cueq-768 | 14.12 | 13.30 | 16.13 | 14.07 |

I subtracted each run’s median cadence for the observed recycle count. The Pearson
correlation between the cuEq A and B residuals is **0.974**
across 180 matched updates. Pairing A with the next B update gives
-0.086 and with the previous B update gives
-0.116 across 179 overlaps each. Recycle count alone
fails to explain the repeated pattern. Shared input order, other scheduled work
and synchronization remain plausible.

## Paired throughput and crop scaling

Each 384-token comparison covers one matched pair, updates 221–400, 1,440 crops
per run. Positive savings favor cuEq. Throughput gain equals seconds saved divided
by cuEq elapsed seconds.

| Pair | Saved s | Gain | Saved s on 83 updates with 2–3 recycles | Share |
|---|---:|---:|---:|---:|
| native − cueq-B | 155.35 | 12.70% | 116.76 | 75.2% |
| triton − cueq-A | 42.49 | 3.41% | 36.62 | 86.2% |

At 768 versus 640 tokens, the 97 updates with 0–1 recycle added
27.53 s and the remaining 83 removed
26.84 s. Net time rose 0.692 s and peak allocation rose
16.60 GiB per GPU. These runs used different nodes. Host group totals cannot
establish kernel scaling.

## Does the apparent penalty survive a wider window?

I marked intervals over 10 s using the cuEq run on the **other** node, then
evaluated the paired difference on the test node. I also took the union of the
marked updates and their immediate successors, counting each update once. The
final column varies the cutoff from 8 to 12 s in 1 s increments for the original
selection.

| Selector | Pair | n | Saved s | Other s | Union n | Union s | Range, s |
|---|---|---:|---:|---:|---:|---:|---:|
| cueq-A | native − cueq-B | 34 | -35.19 | 190.54 | 65 | 21.33 | -52.29 to -4.58 |
| cueq-B | triton − cueq-A | 29 | -10.08 | 52.56 | 56 | 1.20 | -17.82 to -1.64 |

The negative differences persist across thresholds. At the 10 s cutoff, they
change sign when we include the next update. Adjacent intervals may carry
asynchronous work or ordinary compute savings. These exploratory groups cannot
quantify recoverable stall time. Compare input completion, trainer waits and GPU
activity across the same boundaries to separate them.

## Reproduce

Run `python3 scripts/openbind/profiling/second_reader.py --check` in the checkout.
All six endpoints reconcile to the JSON within 0.5 microseconds of CSV rounding.
The preceding sections use historical exports only. It does not independently verify the
original checkpoint or rank logs.

- [Pilot timing CSV](../../figures/timing.csv) SHA-256 `8328c338d6dd9a56de939b4dcfbf6aab1d2bb5fead0423d5d555b741a7c7a354`
- [Pilot summary](../../pilot-results.json) SHA-256 `6933c99ee745adaefbf9cd8bc22b366c45156e7afd4d278dfd4f4d6441167f63`

## Fresh campaign check · cuEq 384

In all four traces, rank 0 was last to enter the first gradient reduction on
update 236. Its trainer was waiting while its loader was still creating MSA
features. On 237, that loader had completed MSA creation before the trainer
asked for the batch. Both updates had two recycles.

[Clean A1](exports/first/A1.json) and [marker M01](exports/first/M01.json) match
on the recycle sequence and 494,281 valid tokens over 180 updates. The final
cumulative time sets the throughput denominator. The last two columns subtract
successive cumulative maxima, so they can differ from maximum single-rank
intervals. M01 elapsed time differed from A1 by -2.60%. A single comparison
cannot isolate instrumentation overhead from placement and run variation.

| Run | Total s | s/update | Crops/s | Valid tokens/s | 236 s | 237 s |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 1246.899 | 6.927 | 1.155 | 396.41 | 14.692 | 4.779 |
| M01 | 1214.526 | 6.747 | 1.186 | 406.97 | 12.618 | 5.117 |

### Rank and worker evidence

Arrival spread is latest minus earliest host entry among eight ranks in ms.
The other four timings are rank 0 only in ms. MSA CPU is process time, and
overlap is the intersection of MSA processing with the trainer wait. MSA
creation includes feature work that can start several updates earlier.

| Run | Step | Last | Spread | Wait | MSA wall | MSA CPU | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| M01 | 236 | 0 | 8,126.1 | 7,590.3 | 11,764.2 | 11,731.1 | 7,180.5 |
| M01 | 237 | 0 | 945.9 | 149.1 | 137.7 | 132.2 | 0.0 |
| H01 | 236 | 0 | 8,286.4 | 7,782.4 | 11,977.4 | 11,987.7 | 7,369.8 |
| H01 | 237 | 7 | 793.3 | 99.0 | 145.2 | 140.2 | 0.0 |
| S01 | 236 | 0 | 8,370.5 | 6,340.1 | 12,822.0 | 12,824.9 | 5,854.3 |
| S01 | 237 | 0 | 2,130.6 | 84.1 | 156.5 | 152.0 | 0.0 |
| U01 | 236 | 0 | 9,933.4 | 8,041.9 | 12,462.5 | 12,455.4 | 7,611.7 |
| U01 | 237 | 0 | 1,638.3 | 103.6 | 161.8 | 156.5 | 0.0 |

Timelines from [M01](exports/panel/M01-timeline.json),
[H01](exports/panel/H01-timeline.json), [S01](exports/panel/S01-timeline.json)
and [U01](exports/panel/U01-timeline.json) use separate restarts.

### GPU cross-check

[Nsight Systems](exports/S01.json) measures rank 0 between consecutive EMA
starts. Quiet wait is the host wait without recorded GPU activity. Summing
phase-tagged operations issued on rank 0, including NCCL kernels, matches
[standalone CUPTI](exports/details/U01.json) on both steps. Issued counts
exclude untagged operations. Equal counts do not imply equal device duration.
CUPTI reported zero drops. The Nsight export has no drop count.

| Step | Wall ms | Busy union ms | Quiet wait ms | Kernels | Copies | Bytes | Sets |
|---|---:|---:|---:|---:|---:|---:|---:|
| 236 | 13039.0 | 3612.5 | 6340.3 | 122,913 | 9,821 | 3,605,592,737 | 6,377 |
| 237 | 6482.6 | 2995.1 | 84.2 | 122,927 | 9,821 | 3,061,807,201 | 6,301 |

### How much earlier could the last rank arrive?

For each M01 update I subtracted the specified fraction of each rank's wait
above 100 ms from that rank’s first reduction entry. I recomputed the latest
entry and averaged its advance across all 180 updates, including zero changes.
The last two columns vary the retained wait. All timing columns are ms/update.

| Removed | Mean at 100 ms | Earlier n | Last rank changed n | 50 ms | 200 ms |
|---|---:|---:|---:|---:|---:|
| 50% | 1,040.4 | 120 | 8 | 1,061.0 | 1,011.2 |
| 100% | 1,989.3 | 120 | 67 | 2,025.5 | 1,952.5 |

Restricting the removable wait to its overlap with MSA creation yields
1,787.9 ms/update at full removal above 100 ms. These
local shifts hold subsequent work and queue state fixed. Earlier requests
could drain prefetch buffers sooner. GPU dependencies or another rank can
also absorb the advance. The estimates cannot establish end-to-end savings.
Test a matched input replay with identical crops and synchronized endpoints.

The same `--check` command verifies all rows from the saved exports. It checks
derived fields against individual rank ranges within 0.003 ms for rounding.
