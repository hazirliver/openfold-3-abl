# Input · When prefetch fell behind

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

Cutting multiple sequence alignment (MSA) preparation time by 20% in a queue model advances the last rank’s entry to the first reduction by **650.9 ms per update** over the window. The hardware speedup remains unmeasured.

## What limited the slow updates?

[M01](../results/M01.md) followed all eight trainer and loader pairs on one H100 node after restoring step 200. It used stock cuEq at 384 tokens, batch one, one worker per rank and sampled recycles. Across updates 221–400, the last rank at the first reduction also had the longest trainer wait on 117 of 180 updates. On 91 updates the last rank requested input before its worker finished collation. Some waits continued even with a ready batch.

On 236 rank 0 waited 7.590 s, including 7.181 s during MSA creation. [H01](../results/H01.md) recorded 17.318 CPU seconds over 17.397 wall seconds of rank 0 feature work. [S01](../results/S01.md) found 6.340 s of rank 0 wait with no recorded GPU activity. [I01](../results/I01.md) repeated the expensive MSA processing without GPUs and localized 5.255 s to serialized array loading. Those separate runs support CPU-heavy input processing. File cache behavior, the cost of other samples and worker scheduling still matter.

On 237 the worker finished before the request. At 242 and 329 the delayed ranks changed to 2 and 7. In the faster 320–323 window collation was already complete on each last rank. The [eight-rank comparison](../results/M01.md) shows why one sample or one fixed rank gives a misleading estimate.

## Which intervention is worth testing?

![Projected savings when one phase takes 20 percent less time](../figures/model.svg)

The entries are projected ms saved per update. Each column removes the indicated fraction of one phase’s duration on every rank. The final column is a hypothetical limit under the model. Each row starts from the same observations. Savings from different rows overlap.

| Phase | 10% | 20% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|
| MSA features | 329.0 | 650.9 | 807.2 | 1,521.6 | 1,892.2 |
| Structure features | 168.4 | 328.8 | 407.8 | 772.8 | 1,392.6 |
| Backward | 57.2 | 114.1 | 142.6 | 272.9 | 493.9 |
| Trunk | 36.0 | 71.7 | 89.5 | 174.2 | 324.9 |
| Mini-rollout and heads | 26.2 | 52.4 | 65.4 | 130.5 | 250.8 |
| Template features | 8.9 | 17.7 | 22.2 | 44.3 | 86.0 |

The model reconstructs worker order, assumes two outstanding draws per worker, carries forward each trainer request and waits for the later of request and collation. It propagates the latest arrival at the first gradient reduction to the next update. Work before the opening boundary stays fixed. It preserves observed slack, handoff cost and other phase durations. With no changes it reproduces the original timing by construction. It cannot predict cache feedback, new contention, GPU overlap changes or the exact response of asynchronous prefetch. The input is a single marked run. The 20% scenario is a sensitivity test, with no fitted confidence interval.

Holding queues fixed instead and removing all wait above 100 ms projects 1,989.3 ms/update of earlier arrivals. That experiment assumes ready batches on demand. The [independent calculation](../second-reader.md) shows why this is optimistic. On the marked 6,747.4 ms/update baseline, the 20% MSA scenario would imply 1.107× throughput if every projected millisecond survived through the final callback. The 10–25% scenarios bracket 329–807 ms/update under the same assumptions.

## Decisive test

Start at `openfold3/core/data/framework/single_datasets/base_of3.py:260`. Replay identical ready batches and compare trainer waits, last reduction arrivals and full synchronized updates on matched GPUs. A large cut in worker service time with unchanged reduction entry and throughput would reject the projected benefit. Verify feature equality, random state and gradients before testing any persistent cache or data representation change.

[M01 rank ranges](../exports/first/M01-timeline.json) · [A1 control](../exports/first/A1.json) · [Model table](../exports/model.json) · [Communication](communication.md)

Run `python3 scripts/openbind/profiling/input_report.py` at the repository root to rebuild these numbers and figures from the linked exports. For the queue model alone run `python3 scripts/openbind/profiling/simulate.py docs/research/profiling/h100-20261223/exports/first/M01-timeline.json`.

## Paired ready-batch test

[The 24-update test](../results/R01-R02.md) reduced the timed interval from 163.51 to 108.10 s. Preparation took 105.00 s outside the window. This confirms that earlier delivery can shift the last arrival. It leaves the benefit of a faster preprocessing implementation unmeasured.
