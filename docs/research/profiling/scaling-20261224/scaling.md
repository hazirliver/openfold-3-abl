# OpenFold3 · H100 scaling

Each cell uses its own native reference. Training speed covers updates 221–400. Fixed batch splits eight ranks across two hosts. Weak scaling doubles ranks and global batch, using an independently trained parent. Efficiency is the ratio of single-node to two-node seconds per update. Different hosts and samples can affect these ratios.

Selection score differences use round 1 EMA checkpoints and matched evaluation seeds. Four validation targets can flag regressions but cannot establish equivalent accuracy. One timing round per configuration is exploratory.

## 384 tokens

Candidate repeats native with identical source and dispatch.

| Arm | 1×8 speed | 2×4 speed | 2×8 speed | Fixed batch vs 1×8 | 16 vs 8 crops/s | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1.000× | 1.000× | 1.000× | +3.9% | 1.896× | 94.8% |
| Triton | 1.074× | 1.074× | 1.054× | +3.9% | 1.860× | 93.0% |
| cuEq | 1.112× | 1.126× | 1.086× | +5.2% | 1.851× | 92.5% |
| TPF attention | 1.082× | 1.087× | 1.062× | +4.4% | 1.861× | 93.0% |
| TPF multiply | 1.048× | 1.051× | 1.035× | +4.2% | 1.873× | 93.6% |
| TPF both | 1.109× | 1.122× | 1.093× | +5.1% | 1.868× | 93.4% |
| Native repeat | 1.000× | 1.010× | 0.998× | +5.0% | 1.891× | 94.6% |

| EMA selection Δ vs native | 1×8 | 2×4 | 2×8 |
|---|---:|---:|---:|
| Native | +0.00000 | +0.00000 | +0.00000 |
| Triton | -0.00004 | -0.00184 | -0.00059 |
| cuEq | -0.00159 | +0.00008 | +0.00002 |
| TPF attention | -0.00099 | -0.00145 | -0.00139 |
| TPF multiply | -0.00207 | -0.00000 | -0.00137 |
| TPF both | -0.00143 | -0.00059 | -0.00218 |
| Candidate | -0.00005 | -0.00074 | -0.00067 |

![Throughput](scaling-384.svg)

## 640 tokens

Candidate repeats native with identical source and dispatch.

| Arm | 1×8 speed | 2×4 speed | 2×8 speed | Fixed batch vs 1×8 | 16 vs 8 crops/s | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1.000× | 1.000× | 1.000× | +0.2% | 1.933× | 96.7% |
| Triton | 1.455× | 1.462× | 1.451× | +0.7% | 1.928× | 96.4% |
| cuEq | 1.913× | 1.946× | 1.838× | +1.9% | 1.857× | 92.9% |
| TPF attention | 1.559× | 1.569× | 1.545× | +0.8% | 1.916× | 95.8% |
| TPF multiply | 1.224× | 1.228× | 1.221× | +0.5% | 1.929× | 96.5% |
| TPF both | 1.940× | 1.972× | 1.862× | +1.9% | 1.855× | 92.8% |
| Native repeat | 0.999× | 1.000× | 0.999× | +0.3% | 1.934× | 96.7% |

| EMA selection Δ vs native | 1×8 | 2×4 | 2×8 |
|---|---:|---:|---:|
| Native | +0.00000 | +0.00000 | +0.00000 |
| Triton | +0.00138 | +0.00121 | +0.00153 |
| cuEq | +0.00136 | +0.00095 | +0.00068 |
| TPF attention | +0.00288 | +0.00025 | +0.00119 |
| TPF multiply | +0.00070 | -0.00008 | +0.00204 |
| TPF both | +0.00234 | +0.00092 | -0.00011 |
| Candidate | +0.00194 | +0.00109 | +0.00258 |

![Throughput](scaling-640.svg)
