# Where the rest of the H100 allocation goes

The four 384-token jobs spent **21–22% of the allocation outside the 200 updates**. The seven compiled 768-token jobs spent roughly 10% there. A native 768 control took much longer per update, with similar fixed costs. Each figure measures allocation start to Slurm completion. Queue time is excluded.

| Phase in seconds, median by placement | 1×8, 9 jobs | 2×8, 3 jobs | What the clock covers |
|---|---:|---:|---|
| Setup | 29 | 49 | Input checks, software copy, verification, extraction |
| Before srun | 22 | 22 | Configuration, import and launcher work after setup |
| Inside srun outside the updates | 143.94 | 144.78 | All scheduled rank work minus the measured 200 updates |
| Checkpoint validation | 33 | 33 | Summary and verification in fresh processes |
| Final checks | 4 | 8 | Audit, comparison checks, scratch cleanup and job completion |
| **Total outside updates** | **230.94** | **258.74** | Median of each job’s total. Phase medians need not add up. |

## Measured comparisons

| Scenario | Jobs | All updates, s | Allocation, s | Allocation saved, s |
|---|---|---:|---:|---:|
| 384, retain the final 16 blocks | [9418 → 9419](job-overhead-9418-9419.json) | 851.94 → 828.95 | 1,083 → 1,063 | 20 |
| 384, wide decoder on two nodes | [9392 → 9393](job-overhead-9392-9393.json) | 927.26 → 886.86 | 1,186 → 1,143 | 43 |
| 768, batched optimizer | [9344 → 9343](job-overhead-9343-9344-9345.json) | 2,111.48 → 2,067.06 | 2,341 → 2,298 | 43 |
| 768, background delivery | [9357 → 9358](job-overhead-9357-9358.json) | 2,117.35 → 2,059.78 | 2,353 → 2,295 | 58 |
| 768, packed products | [9409 → 9410](job-overhead-9409-9410.json) | 2,109.20 → 2,085.09 | 2,340 → 2,315 | 25 |

Also included in the placement medians are native 9345 and [compiled two-node 9368](job-overhead-9368.json). All jobs completed 200 updates from the audited step-200 parent. Only compare the two arms of a row. The two-node workload used twice as many ranks.

## Which part deserves a closer look?

The 144 seconds outside the loop but inside srun split approximately into 100 seconds before the first update and 44 seconds after the last. The checkpoint target's final write falls about 10–11 seconds after the loop. Another 31–34 seconds pass before srun returns.

The [publication and shutdown check](../../../../scripts/openbind/profiling/job_boundaries.py) found the following in all 12 jobs.

- The checkpoint target timestamp precedes the creation of its `last.ckpt` link by 23–24 seconds. The local Lightning and fsspec implementations first write a temporary file. Moving it to a different filesystem can preserve that file’s modification time. The timestamp alone cannot identify the end of I/O or prove a slow symlink call.
- Link publication and the final metrics writes shared the same timestamp at filesystem resolution. All rank-local chains were ordered. The final metrics preceded srun return by 8–11 seconds.
- Only four jobs wrote resource receipts after the trainer returned. Those receipts followed final metrics by 4–5 seconds and preceded srun return by six seconds in each job.
- The interval between the metrics start clock and the epoch boundary was under 10 ms. Most startup cost lies earlier. Instrument imports, initialization and restore before changing them.

These are **estimates**. The [reader](../../../../scripts/openbind/profiling/job_overhead.py) reconciles the 201 timing boundaries per rank and anchors the final observer sample to its JSON modification time. It uses the same maximum-duration rank as the 200-update summary. Filesystem flush delay and clock error are unknown. The wall markers have one-second resolution. Avoid interpreting the subsecond differences across machines.

1. Measure rank imports, initialization, restore, checkpoint completion and teardown separately on a planned repeat. Saving even 20 seconds here would match the allocation saving on 9418 → 9419.
2. Test overlapping the two independent, verified host-local runtime copies. The 20-second setup difference is an upper estimate for planning. The current comparison mixes placements and workloads.
3. Measure the extra cold compilation time **inside** the first update separately. A warm cache cannot recover the 144 seconds outside the updates. Count cache preparation, transfer and verification in any restart claim.
