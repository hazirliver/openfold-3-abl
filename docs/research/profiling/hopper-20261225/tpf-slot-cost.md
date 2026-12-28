# Replay cache at 768 tokens on eight H100s

[9434](tpf-replay-cache-768.json) saved a paired median of 1.851 ms on one captured call with 297 MiB retained. [9451](tpf-slot-768-window.json) sampled a minimum of 17.297 GiB free per GPU across eight ranks and 44 updates with 32 slots.

Assume one fully exposed replay per slot per update at that cost and linear memory growth. The last column gives the extra hook, contention and transfer time that would reduce the saving versus stock to 100 ms. A dash means even zero overhead misses the target.

| GPU + host slots | GPU GiB | Free GPU GiB | Gross ms saved | Budget ms |
|---|---:|---:|---:|---:|
| 32 + 0 | 9.28 | 17.297 | 59.23 | — |
| 48 + 0 | 13.92 | 12.656 | 88.84 | — |
| 56 + 0 | 16.24 | 10.336 | 103.65 | 3.65 |
| 60 + 0 | 17.40 | 9.176 | 111.05 | 11.05 |
| 64 + 0 | 18.56 | 8.016 | 118.45 | 18.45 |
| 48 + 48 | 13.92 | 12.656 | 177.68 | 77.68 |

**Measured 60-slot margin.** [9663](tpf-slot-60-inputs.json) matched
12,000 packed operands and 2,400 output sets over five updates with
12.670 GiB free at the lowest sample. [9665](tpf-slot-60-window.json)
covered 44 updates including 21,120 output sets, 73,920 RNG checks and 1,056
gradient reductions. Minimum free fell to **9.582 GiB on rank 2**,
1.582 GiB above the guard. No allocator retries or
out-of-memory events. Both diagnostics executed the original recomputation.

**Keep 60 GPU slots for validation.** At 64 the projected margin over the
8 GiB GPU guard is just 16 MiB. Sampling
can miss peaks. Require exact replay and backward parity before timing.

**Input diagnostic only.** [9480](tpf-slot-768-inputs.json) retained
13.71 GiB of host snapshots per rank at 32 slots. At 60 this
projects to 25.71 GiB per rank. Charging only the increase
across all eight ranks reduces the sampled shared headroom from 258.53
to 162.56 GiB against one 32 GiB node guard.
GPU-only replay excludes these diagnostic copies.

**Spill ceiling.** Moving 48 slots each way costs 13.92 GiB per
rank per direction (111.38 GiB per node). Before staging buffers
and exposed transfer costs, the most this model adds is 88.84 ms over
48 GPU slots or 66.63 ms over 60. No training gain has been measured.
