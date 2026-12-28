# Triangle multiplication on H100 at 768 tokens

Job 9359, rank 0, updates 233–237. The [trace](stack-trimul-768-trace.json) matches all four [wheel symbols](stack-trimul-768-sass.json) by digest. Input grid width identifies the following output launch in the same step and phase. All original counts and exclusive durations reconcile. The table excludes the separate PyTorch matrix multiplication.

| Width | Role | Calls in five steps | Solo ms/update | µs/call | Projected calls/update | Projected ms/update |
|---:|---|---:|---:|---:|---:|---:|
| 128 | input | 1872 | 285.73 | 763.17 | 354.76 | 270.74 |
| 128 | output | 1872 | 212.60 | 567.85 | 354.76 | 201.45 |
| 128 | gate | 520 | 71.11 | 683.76 | 104.00 | 71.11 |
| 128 | fold | 520 | 1.56 | 15.02 | 104.00 | 1.56 |
| 64 | input | 288 | 21.34 | 370.55 | 54.58 | 20.22 |
| 64 | output | 288 | 23.18 | 402.47 | 54.58 | 21.97 |
| 64 | gate | 80 | 4.87 | 304.57 | 16.00 | 4.87 |
| 64 | fold | 80 | 0.17 | 10.54 | 16.00 | 0.17 |

The trace measures 620.58 ms/update in this family. Projection uses the 9310 schedule with 254 extra cycles in 180 updates, unchanged per-call times and one recomputation per update. Only width 128 counts towards the proposed specialization.

## Width-128 output projection

The compiled path executes 128 BF16 HMMA instructions in the contraction. The accumulator has 16 local vector stores to clear it, 16 to write the result and 32 local vector loads before gating. That gives 768 logical bytes per thread. Across 256 threads and 4,608 tiles, the total is 864 MiB per call. Caches can serve local memory. This count cannot determine DRAM traffic or time saved.

Saving 100 ms per update requires 281.9 µs per wide call. Output alone would need 49.6% less time, or at most 286.0 µs per call on this trace. Input and output together need 21.2% less time.

Compare the installed wheel, a stock rebuild and a width-128 rebuild on synthetic inputs. Preserve the operation order and check exact output and saved statistics. Recheck the compiled local instructions. A detached speedup still needs a matched training test.

## Detached SM90a measurements on one H100

[Job 9707](tpf-trimul-768.json) used synthetic inputs in both orientations. All three builds matched the output, saved tensors and 11 gradients bit for bit. Input, contraction and backward used the same code. The candidate output kernel contains 128 HMMA, 0 LDL and 0 STL sites and uses 125 registers and 0 bytes of stack per thread.

| 24 balanced rounds | Wheel µs | Rebuilt µs | Wide µs | Saved vs wheel µs | Wins | Saved vs rebuild µs | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Output with saves | 576.9 | 581.8 | 413.6 | +163.8 | 24 | +167.4 | 24 |
| Output only | 515.0 | 514.8 | 362.2 | +152.5 | 24 | +152.6 | 24 |
| Full forward | 1531.8 | 1530.8 | 1363.4 | +168.0 | 24 | +167.2 | 24 |
| Forward + backward | 4789.3 | 4792.2 | 4620.5 | +168.4 | 24 | +172.9 | 24 |

Times are median CUDA event spans. Savings are medians of matched differences. The first event can include host launch delay. The wheel saves state if any prepared tensor requires gradients. The main projection multiplies that paired saving by 354.76 calls per update.

A separate estimate weights full forward by 250.76 calls and forward plus backward by 104 before taking the median. The last two columns show this estimate by orientation. Both projections assume unchanged exposure and exclude integration costs.

| Control | With saves ms/update | Full ms/update | Incoming | Outgoing |
|---|---:|---:|---:|---:|
| wheel | +58.12 | +59.77 | +60.17 | +59.73 |
| stock | +59.39 | +59.48 | +60.28 | +59.29 |

The two estimates cover the same output work. Only matched training can establish end-to-end throughput.

## Share input normalization across channel groups

[Job 9708](tpf-trimul-joint-768.json) used a 512-thread block per 64 rows and 128 channels with 228,352 dynamic shared bytes. The input kernel compiled with 128 registers, 0 stack bytes, 160 HMMA, 0 LDL and 0 STL sites. All five arms matched the installed implementation exactly with and without saving state, including 11 gradients with saves.

| Arm | Input µs | Full forward µs | Forward + backward µs |
|---|---:|---:|---:|
| Installed | 769.4 | 1560.7 | 4825.1 |
| Rebuild | 770.8 | 1565.6 | 4825.9 |
| Input alone | 485.2 | 1278.5 | 4538.5 |
| Output alone | 772.0 | 1397.9 | 4656.2 |
| Both | 485.8 | 1110.1 | 4374.6 |

Forty matched rounds balance arm position and orientation. The estimates below use the complete forward and backward event spans from this job with the same schedule weights as above. Wins count rounds where the combined change improved each event span.

| Both vs | Forward wins | Forward + backward wins | Projected ms saved/update | Incoming | Outgoing |
|---|---:|---:|---:|---:|---:|
| Installed | 40/40 | 40/40 | +160.16 | +159.47 | +160.61 |
| Rebuild | 40/40 | 40/40 | +161.52 | +161.56 | +161.17 |
| Input alone | 40/40 | 40/40 | +59.58 | +59.66 | +59.58 |
| Output alone | 40/40 | 40/40 | +101.83 | +100.65 | +102.50 |

**Eligible for a live parity check.** The combined change needs at least 100 ms projected against each stock control, positive estimates for both directions, 160 input HMMA sites, at most 128 registers and no input stack traffic. A synthetic result does not establish a training gain.
