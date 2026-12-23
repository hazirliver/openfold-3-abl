# Nsight Systems · where the GPU waited

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

In [S01](../results/S01.md), update 236 took 6.56 s longer than 237. Rank 0 waited for input with no recorded GPU activity for **6.34 s** versus 0.08 s. NCCL ran alone for 10.9 and 7.5 ms. The long wait precedes compute on this rank. Identifying the first late worker requires all ranks’ timestamps.

![Rank 0 busy time and gaps in cuEq 384](../figures/S01.svg)

## What changed under collection?

Each trace covers one rank of an eight-H100 restart from the verified step-200 checkpoint. Nsight Systems 2025.3.2 collected CUDA, NVTX and OS runtime events inside the rank. Wall spans consecutive EMA starts. Busy is the union of kernels, copies and memory sets across streams. Gap is wall minus busy. Input reports the portion of trainer fetch inside that gap. All durations below are means per update in ms.

| Note | Path | Rank | Steps | Wall | Busy | Gap | Input | Control Δ |
|---|---|---:|---|---:|---:|---:|---:|---|
| [S01](../results/S01.md) | cuEq 384 | 0 | 233–237 | 7,582.3 | 3,106.7 | 4,475.5 | 1,376.9 | [A1](../exports/panel/A1.json) +9.3% |
| [S02](../results/S02.md) | Native 384 | 0 | 233–237 | 8,346.0 | 5,273.8 | 3,072.2 | 750.5 | [B1](../exports/panel/B1.json) +8.0% |
| [S03](../results/S03.md) | Triton 384 | 0 | 233–237 | 7,563.6 | 3,883.0 | 3,680.6 | 1,211.9 | [C1](../exports/panel/C1.json) +9.1% |
| [S04](../results/S04.md) | cuEq 640 | 0 | 233–237 | 10,864.9 | 8,384.2 | 2,480.7 | 111.7 | [D1](../exports/panel/D1.json) +6.9% |
| [S05](../results/S05.md) | cuEq 768 | 0 | 233–237 | 13,890.5 | 11,474.0 | 2,416.5 | 123.4 | [E1](../exports/panel/E1.json) +5.0% |
| [S06](../results/S06.md) | cuEq 384 | 0 | 320–323 | 6,153.9 | 2,784.7 | 3,369.2 | 70.2 | [A1](../exports/panel/A1.json) +34.5% |
| [S07](../results/S07.md) | cuEq 384 | 1 | 233–237 | 7,202.1 | 3,968.3 | 3,233.7 | 95.4 | [A1](../exports/panel/A1.json) +3.9% |

Control Δ compares the longest rank’s callback window in each diagnostic with the same updates in one clean run. An asterisk uses the traced rank’s EMA interval as numerator. A dash means the control export is missing. Different placements and run variation confound these estimates. S06 changes steps and S07 changes rank in a separate run. None measures an optimization speedup.

## Which operation changed?

- **S02 minus S01** gave +2,167.0 ms of GPU work per update. Attention contributed +1,177.2 ms, multiplication +516.9 ms, explicit copies -0.2 ms and the residual +596.6 ms. Marked recomputation across all groups changed by +487.0 ms.
- **S03 minus S01** gave +776.3 ms of GPU work per update. Attention contributed +138.8 ms, multiplication +512.5 ms, explicit copies +0.3 ms and the residual +250.5 ms. Marked recomputation across all groups changed by +196.2 ms.
- **S05 minus S04** gave +3,089.8 ms of GPU work per update. Attention contributed +1,223.9 ms, multiplication +235.9 ms, explicit copies +1.9 ms and the residual +1,595.6 ms. Marked recomputation across all groups changed by +513.8 ms.

The table adds recorded device durations, including concurrent work. Each record belongs to the innermost range on its submitting CPU thread. CUDA correlation IDs connect calls to kernels. The residual reconciles the full duration of marked records against activity clipped to the window, including launches outside marked ranges. GPU work may overlap other work or waits on another rank.

| Mean ms per update | S01 | S02 | S03 | S04 | S05 | S06 | S07 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attention adapters and generic attention | 364.7 | 1,530.7 | 540.7 | 1,232.7 | 2,123.6 | 351.2 | 356.2 |
| Triangle attention outside the adapters | 288.2 | 299.4 | 251.0 | 775.1 | 1,108.1 | 280.5 | 287.8 |
| cuEq multiplication | 110.4 | 0.0 | 0.0 | 294.1 | 422.2 | 108.1 | 110.6 |
| Native projection combination | 10.2 | 147.9 | 147.8 | 60.5 | 112.5 | 9.9 | 10.2 |
| Other triangle multiplication | 47.8 | 537.5 | 533.2 | 133.0 | 188.8 | 46.7 | 47.9 |
| Diffusion and mini-rollout | 277.6 | 277.0 | 277.6 | 383.7 | 452.6 | 251.2 | 246.7 |
| Transitions and outer product | 226.6 | 226.2 | 225.0 | 574.1 | 808.8 | 220.7 | 226.6 |
| Gradient handling, Adam and EMA | 101.3 | 101.5 | 101.5 | 101.5 | 100.8 | 101.7 | 100.0 |
| Remaining labelled kernels | 219.6 | 219.8 | 219.0 | 501.4 | 686.3 | 179.3 | 183.5 |
| Direct backward marker | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| NCCL | 135.6 | 8.8 | 9.2 | 918.3 | 462.8 | 9.1 | 1,176.7 |
| Memory copies | 26.0 | 25.8 | 26.3 | 28.7 | 30.7 | 27.0 | 26.4 |
| Memory sets | 4.9 | 8.8 | 7.7 | 5.7 | 5.7 | 4.7 | 4.6 |
| Unassigned work and edge correction | 1,294.6 | 1,891.2 | 1,545.1 | 3,376.4 | 4,972.0 | 1,195.4 | 1,192.1 |
| All GPU work | 3,107.6 | 5,274.6 | 3,883.8 | 8,385.2 | 11,475.0 | 2,785.5 | 3,969.2 |

These additional views overlap the preceding rows. The last row is a device interval union intersected with host backward, including recomputation and any earlier launches still running.

| Mean ms per update | S01 | S02 | S03 | S04 | S05 | S06 | S07 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All attention groups | 652.9 | 1,830.1 | 791.7 | 2,007.9 | 3,231.8 | 631.7 | 644.0 |
| All multiplication groups | 168.4 | 685.4 | 680.9 | 487.7 | 723.5 | 164.8 | 168.7 |
| All marked recomputation kernels | 310.8 | 797.8 | 507.0 | 900.7 | 1,414.5 | 308.1 | 307.3 |
| Attention during recomputation | 196.9 | 535.9 | 247.0 | 597.0 | 974.5 | 194.2 | 193.7 |
| Multiplication during recomputation | 49.0 | 197.1 | 195.6 | 139.7 | 208.0 | 49.0 | 48.7 |
| GPU busy during host backward | 1,559.8 | 2,644.8 | 2,007.5 | 4,218.2 | 6,318.9 | 1,464.6 | 1,457.6 |

The attention group includes `_attention`, `_cueq_triangle_attn` and `_triton_evo_attn`, plus the outer triangle modules. Generic attention also runs elsewhere. The data cannot isolate triangle attention alone. Multiplication includes `_cueq_triangle_mult`, native `_combine_projections` and outer incoming and outgoing modules. Stock OF3 Triton retains native training multiplication. Explicit copies exclude layout conversions implemented by kernels.

The direct backward marker covers calls issued on the marked thread. Autograd workers can launch kernels on other threads. The residual therefore includes unknown backward work. Assigning the entire residual to gradients would overstate the evidence.

## Were collectives or scalar reads responsible?

NCCL alone counts the union of NCCL kernel intervals outside other device activity. A kernel may be waiting for peers. The peak column identifies the largest individual update. Sync and sync in gap use the host synchronization API union inside gradient averaging. Small reads are 1–8 byte device-to-host transfers in that phase.

| Trace | NCCL alone ms | Peak step · ms | Median ms | Small reads/update | Sync ms | Sync in gap ms | Labelled device records |
|---|---:|---:|---:|---:|---:|---:|---:|
| [S01](../exports/S01.json) | 135.7 | 233 · 640.9 | 9.8 | 4,148.0 | 31.7 | 21.0 | 674,006/984,836 |
| [S02](../exports/S02.json) | 8.9 | 236 · 12.5 | 8.4 | 4,148.0 | 31.8 | 21.2 | 730,086/1,063,996 |
| [S03](../exports/S03.json) | 9.3 | 236 · 10.6 | 9.9 | 4,148.0 | 32.0 | 21.5 | 710,726/1,031,316 |
| [S04](../exports/S04.json) | 918.4 | 234 · 4,555.9 | 8.9 | 4,148.0 | 31.3 | 21.3 | 676,796/1,018,933 |
| [S05](../exports/S05.json) | 462.9 | 234 · 2,278.3 | 10.0 | 4,148.0 | 31.6 | 21.5 | 677,014/1,036,214 |
| [S06](../exports/S06.json) | 9.2 | 322 · 11.3 | 9.3 | 4,148.0 | 31.8 | 21.3 | 534,197/773,595 |
| [S07](../exports/S07.json) | 1176.8 | 236 · 5,540.8 | 10.0 | 4,148.0 | 30.8 | 20.9 | 670,522/980,132 |

The [S01 all-rank timeline](../exports/first/S01-timeline.json) places rank 3 at the first reduction 633.2 ms after rank 0 on update 233. Rank 0 recorded 640.9 ms of NCCL without other GPU activity. This agreement is consistent with waiting for a peer. On update 236 the last arrival was rank 0, with 8,370.5 ms between first and last arrivals. Profiling one rank can itself change that order.

The read count is consistent with per-parameter participation checks and a global count in `openfold3/core/utils/grad_manager.py`. Sync in gap excludes concurrent GPU work but misses host dispatch between calls. It cannot establish savings from changing the branch.

The exporter cannot verify dropped events. Inspect the private logs before treating gaps as idle time. Nsight and CUPTI share a source of device events.

## Rebuild

Run this command from the project root. Individual notes document how to extract each private SQLite file on a CPU worker.

```bash
python3 scripts/openbind/profiling/nsys_panel.py docs/research/profiling/h100-20261223
```
