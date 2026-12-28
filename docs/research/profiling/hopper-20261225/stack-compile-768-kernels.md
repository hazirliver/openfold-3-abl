# H100 kernel costs at 768 tokens

Job 9359, rank 0. Nsight Systems measured updates 233–237 between consecutive EMA starts. The five windows averaged 10,547.4 ms (8,438.3–11,917.6 ms) with 1, 4, 2, 3 and 3 trunk rounds. Use clean runs for throughput comparisons.

**Backward · Attention** accounted for the most time running alone (1,295.0 ms/update). **Backward** issued 34,925 kernels per update (21.5% of launches). Its GPU work ran alone for 4,878.7 ms per update (46.3% of wall time).

## Time by phase

All times are ms per update. The innermost host marker owns each instant. Busy counts the union of recorded GPU activity inside that marker. Gap counts time without recorded activity. Work sums device durations by launch time, including any portion that ran past the issuing phase. Solo counts only time in these windows without other recorded GPU work.

| Phase | Wall | Busy | Gap | Work | Past phase | Solo | Kernels/update |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 10,547.4 | 8,769.7 | 1,777.7 | 8,770.7 | 771.9 | 8,768.7 | 162,610.4 |
| Backward | 5,012.0 | 4,879.7 | 132.3 | 4,880.6 | 0.0 | 4,878.7 | 34,924.6 |
| Pairformer | 1,840.6 | 1,811.3 | 29.3 | 1,897.7 | 276.6 | 1,897.7 | 15,724.8 |
| Sampling | 1,082.9 | 561.3 | 521.6 | 455.5 | 0.0 | 455.5 | 41,062.0 |
| Outside markers | 476.1 | 70.3 | 405.8 | 68.0 | 0.0 | 68.0 | 22,164.6 |
| Gradient synchronization | 446.8 | 280.3 | 166.6 | 280.3 | 0.0 | 280.3 | 8,336.0 |
| Template | 273.7 | 268.2 | 5.5 | 265.2 | 173.3 | 265.2 | 2,241.2 |
| Other trunk work | 219.8 | 191.6 | 28.2 | 23.5 | 6.7 | 23.5 | 743.8 |
| Diffusion training | 208.8 | 202.7 | 6.1 | 324.9 | 122.2 | 324.9 | 2,236.6 |
| Remaining phases | 986.7 | 504.4 | 482.3 | 575.1 | 193.1 | 575.1 | 35,176.8 |

## Largest costs by phase and family

Rows rank by solo time. Families are inferred from kernel names. Fused kernels count once. Calls include copies and memory fills. NCCL may include waits for peers.

The last column assumes a 2× speedup of one row and gives the time saved if every microsecond removed from summed work shortened the update. Overlap, queues and dependencies can reduce the saving. Treat each row separately.

| Phase | Family | Calls/update | µs/call | Work ms/update | Solo ms/update | 2× ceiling, ms/update |
|---|---|---:|---:|---:|---:|---:|
| Backward | Attention | 1,344.0 | 963.53 | 1,295.0 | 1,295.0 | 647.5 |
| Backward | Pointwise | 7,098.0 | 128.08 | 909.1 | 908.0 | 454.6 |
| Backward | GEMM | 7,637.6 | 98.49 | 752.2 | 751.6 | 376.1 |
| Backward | Copy or cast | 11,768.0 | 55.75 | 656.1 | 656.0 | 328.1 |
| Pairformer | Attention | 499.2 | 1,201.18 | 599.6 | 599.6 | 299.8 |
| Pairformer | Pointwise | 3,868.8 | 90.53 | 350.2 | 350.2 | 175.1 |
| Pairformer | Triangle multiplication | 499.2 | 667.55 | 333.2 | 333.2 | 166.6 |
| Pairformer | GEMM | 3,494.4 | 90.03 | 314.6 | 314.6 | 157.3 |
| Backward | Layer normalization | 1,555.0 | 175.91 | 273.5 | 273.5 | 136.8 |
| Backward | Other kernels | 957.0 | 268.13 | 256.6 | 256.6 | 128.3 |

## Launch counts and overlap

- The trace matched 813,052 kernels and 148,796 copies or fills to launches across five updates. 0 copy and 3,304 fill API calls had no matching device record. Earlier launches contributed 0 operations.
- Other CPU threads issued 198,615 of 198,620 backward operations. Attribution uses API entry time in the same process, including autograd workers.
- Kernel launch APIs averaged 30.57 µs. A 10% cut would remove 497.2 ms per update from summed host API time. This can overlap GPU execution.
- Concurrent GPU work added 0.96 ms per update above the busy union. The longest gap within one phase was 227.32 ms. A gap alone cannot prove idleness.
