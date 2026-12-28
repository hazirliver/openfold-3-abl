# CPU service on two historical training schedules

**Measured training** saved 101.0 ms/update when increasing [queue depth from 12 to 16](zip16-bounded-depth.json). The helper ran [only on CPUs](zip16-bounded-service.md).

**Hold the helper.** At depth 16 the per-draw replay and rank-window ratios disagree on the direction of the change. Both predict a slowdown at depth 12. The same-decoder comparison produces a larger apparent effect than either helper estimate.

**Projections only.** Positive values favor the second case over updates 221–400. Each cell shows half / full exposure of changes in the longest delivery delay across ranks. Late counts are simulated rank deliveries.

| Training clock | Scenario | Late before | Late after | ms saved/update | All 200 s saved |
|---|---|---:|---:|---:|---:|
| 9602 · D16 | 9648 foreground → helper | 18 / 14 | 20 / 16 | -22.9 / -34.3 | -3.7 / -5.5 |
| 9602 · D16 | 9648 charge planning only to helper | 18 / 14 | 20 / 16 | -26.5 / -38.5 | -4.3 / -6.3 |
| 9602 · D16 | 9648 rank and window ratios | 8 / 8 | 5 / 6 | +15.5 / +21.0 | +3.6 / +4.9 |
| 9602 · D16 | 9548 same decoder, different sources | 17 / 14 | 10 / 9 | +67.1 / +79.8 | +13.2 / +15.7 |
| 9602 · D16 | 9548 D16 gaps, change queue depth | 17 / 13 | 10 / 9 | +115.7 / +130.1 | +20.8 / +23.4 |
| 9602 · D16 | Training gaps, change queue depth | 18 / 12 | 8 / 8 | +86.1 / +97.9 | +15.5 / +17.6 |
| 9603 · D12 | 9648 foreground → helper | 29 / 22 | 31 / 22 | -28.6 / -28.2 | -4.5 / -4.4 |
| 9603 · D12 | 9648 charge planning only to helper | 29 / 22 | 31 / 22 | -32.6 / -32.0 | -5.3 / -5.2 |
| 9603 · D12 | 9648 rank and window ratios | 13 / 13 | 16 / 14 | -27.5 / -31.0 | -4.2 / -4.5 |
| 9603 · D12 | 9548 same decoder, different sources | 26 / 19 | 18 / 15 | +73.9 / +72.3 | +14.5 / +14.3 |
| 9603 · D12 | 9548 D16 gaps, change queue depth | 18 / 15 | 10 / 10 | +114.1 / +136.8 | +20.5 / +24.6 |
| 9603 · D12 | Training gaps, change queue depth | 13 / 13 | 6 / 9 | +86.5 / +125.5 | +15.6 / +22.6 |

For each rank, reconstruct readiness from the CPU target and lag. Subtract the later of the preceding arrival and the refill request’s return, including request slip. Replay these gaps in order on each [training clock](zip16-bounded-depth-pace.md), preserving its first arrival and handoff overhead. Gaps include processing, I/O and IPC. Every scenario uses the training clock’s queue depth unless changing the depth explicitly.

Both CPU arms plan archives. As a sensitivity check, subtract the mean 4.67 ms planning cost from each foreground gap. The ratio scenario instead scales observed training gaps by the helper to foreground ratio of total gaps per rank over updates 202–220, 221–244 and 245–400.

The [9548](zip16-bounded-receive-cpu-timings.json) same-decoder comparison swaps gaps from its D12 and D16 arms at fixed simulated depth. Any apparent gain there can arise from source depth, contention or order. The depth checks hold the gaps fixed and switch only the queue from 12 to 16. These checks cannot bound prediction errors.

CPU runs used one host with independent clocks and historical waits. The helper ran second and may have seen warmer files. Each scenario holds startup fixed. Any later speed claim needs a matched two-host training comparison and checkpoint quality checks.
