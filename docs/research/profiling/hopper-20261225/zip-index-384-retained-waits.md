# Late inputs in the retained 384-token trial

[10060 → 10061](zip-index-384-retained.json) used one eight-H100 worker, depth 12 and retained the final 16 blocks in both arms. Only the trial batched indexing checks. Both processed 494,281 timed valid tokens.

**Measured** throughput rose 703.6 → 707.2 valid tokens/s (+0.52%) and +0.58% across [complete jobs](scorecard-allocations.json) (1035 → 1029 s). The trial won 10 of 12 [timing blocks](zip-index-384-retained-blocks.json). The observed 20.06 ms saved per update fell below the [61.86–62.07 ms projection](zip-index-384-transfer.md). At the measured costs outside the timed window, 1% over the allocation needed 43.65 ms/update.

On the 173 updates where every input was ready on both arms, the trial saved 14.92 s (86.2 ms/update). It lost 11.42 s on the 7 updates with at least one late input. That consumed 76.6% of the first group's saving.

This partition uses mean rank duration, which adds across updates. Official throughput uses the slowest cumulative rank. Faster training can itself drain a queue. Selecting only ready updates would bias the result, and subtracting the waits would assume they were fully exposed.

[Receiver clocks](zip-index-384-retained-waits.json) show seconds of advance at the delayed rank. Negative means late. Update duration averages all ranks.

| Update | Rank | Control lead s | Trial lead s | Control s | Trial s | Saved s |
|---:|---:|---:|---:|---:|---:|---:|
| 260 | 2 | -5.198 | -6.001 | 8.705 | 9.436 | -0.730 |
| 261 | 2 | -0.312 | -0.220 | 4.366 | 4.397 | -0.031 |
| 264 | 2 | -5.932 | -5.318 | 9.683 | 9.208 | +0.475 |
| 373 | 3 | +5.745 | -3.603 | 3.932 | 7.427 | -3.495 |
| 377 | 3 | +5.788 | -0.679 | 4.197 | 4.654 | -0.457 |
| 385 | 3 | +1.783 | -5.431 | 3.374 | 8.505 | -5.131 |
| 386 | 3 | +0.002 | -2.320 | 3.184 | 5.239 | -2.055 |

GPU activity was 80.64 → 83.09% and mean gauge power 377.3 → 382.6 W/GPU. Multiplying wall time by activity estimates 79.1 ms more active time per update and 99.1 ms less idle time. Collective waits count toward activity. The observations cannot identify how much of this change was useful arithmetic.

The four late trial deliveries on rank 3 coincide with the two losing blocks. The 1% target for another change uses the indexed job as its baseline.

## Would earlier refill help?

Assume one ordered producer per rank. Its next delivery can start after both the previous batch is ready and the next slot is freed. If the receiver requests and refills within the enclosing update, we can compare the latest possible refill with the earliest previous readiness. This includes all 20 warmup updates.

On rank 3 in the trial, 186 of 188 refills would already be early enough. Even crediting every ambiguous interval gives at most 0.73 s for advancing that producer at fixed service time and unchanged initial deliveries. This bound applies only to the model. CPU work and IPC can overlap.

For a point estimate, place requests at update start, refill at receiver return and keep the first 12 deliveries fixed. Infer remaining service time after the later prerequisite. Move all future requests by the change in the largest positive delay across ranks, either in full or by half. Keep receiver handling overhead fixed. The service scenarios shorten each inferred interval, including worker and IPC time, by the stated fraction.

All inferred service intervals were positive for the indexed run. In the control this approximation reverses the order of two arrivals on rank 7 at update 219 by 0.111 s. The receiver logged relative offsets. Treat this as a sensitivity test on the indexed job alone.

Projected seconds saved across the 200 indexed updates, before extra startup cost. A 1% gain over the indexed job needs 10.19 s.

| Depth | Exposed | Same service | 1% shorter | 2% shorter |
|---:|---:|---:|---:|---:|
| 12 | 50% | 0.00 | 6.00 | 8.25 |
| 12 | 100% | 0.00 | 6.93 | 11.19 |
| 16 | 50% | 0.21 | 6.75 | 11.79 |
| 16 | 100% | 0.00 | 6.93 | 13.85 |

Defer a depth-only replay. Measure worker preparation, decompression, IPC and distribution of heavy draws on ranks 2 and 3 before investing in another 384-token input change.
