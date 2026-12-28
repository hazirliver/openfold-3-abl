# Where did the sampler wait?

The host spent **121.34 ms/update** in synchronization APIs. The GPU had no recorded work during **2.52 ms** of those calls. Another **1.66 ms** of gaps immediately followed their returns. Together those account for 0.80% of the 521.63 ms gap inside the sampling marker.

The [original Nsight trace](stack-compile-768-kernels.md) covers rank zero of job 9359 at 768 tokens on updates 233–237. All [405 device-to-host copies](stack-sampler-sync.json) had a sync as the next tracked CUDA call on the issuing thread. Each copy finished during that call. One byte came first, followed by 20 identical sequences of 1, 8, 1 and 4 bytes. Size and order alone cannot identify a source line.

## Measured ms per update

| Copy position | Calls | Copy work | Sync | Prior GPU | Sampler GPU | Idle in sync | Gap after |
|---|---:|---:|---:|---:|---:|---:|---:|
| First, 1 B | 1 | 0.002 | 107.330 | 105.543 | 0.020 | 1.767 | 0.053 |
| Repeated 1, 1 B | 20 | 0.046 | 13.185 | 0.000 | 12.900 | 0.286 | 0.473 |
| Repeated 2, 8 B | 20 | 0.045 | 0.525 | 0.000 | 0.274 | 0.251 | 0.364 |
| Repeated 3, 1 B | 20 | 0.045 | 0.155 | 0.000 | 0.045 | 0.110 | 0.293 |
| Repeated 4, 4 B | 20 | 0.045 | 0.149 | 0.000 | 0.045 | 0.104 | 0.480 |
| All | 81 | 0.184 | 121.345 | 105.543 | 13.284 | 2.517 | 1.663 |

Prior GPU, sampler GPU and idle time partition each sync. Prior GPU covers work launched before the sampling marker. Copy work is already included in device activity when it overlaps. Each gap after return stops at the first recorded device work, the next sync or marker end.

A wait can prevent the CPU from submitting later work even while the GPU is busy. The idle column measures direct overlap only. The host duration also cannot be treated as a predicted saving. A later read may simply reintroduce the wait. Check how much earlier submission can persist to the end of the sampler before prioritizing scalar batching. See [phase budgets on newer runs](index-phase-windows.md).
