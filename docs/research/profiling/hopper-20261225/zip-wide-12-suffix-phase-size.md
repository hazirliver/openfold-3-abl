# Size and queue sensitivity at 384 tokens

## Measured windows and assumed sizes

Control 9594 and retention 9595 each cover 872 rank updates on eight H100s at depth 12 in steps 221–329. All valid-token counts match S06 by step and rank, including 626 at 384 tokens. Matching counts cannot establish draw identity. We assume the same atom-mask lengths N (342–6,847, mean 2,744.3). Pearson correlations use N² and stream times after subtracting each update’s eight-rank mean. Times include submission gaps. Arrival is entry to gradient sync.

| Job | Late draws | Mean N on last rank | Loss r | Backward r | Arrival r |
|---|---:|---:|---:|---:|---:|
| 9594 | 2 | 4,051.8 | 0.975 | 0.916 | 0.715 |
| 9595 | 3 | 4,005.5 | 0.977 | 0.896 | 0.576 |

## Projected earlier arrivals

Each row scales one paired H100 saving by the squared size ratio. The compiler includes reuse. Rows are alternatives. Each τ column shows mean ms per update and how often the last rank changed in 109 updates. Fixed last holds the original rank and waits constant.

| Job | Calibration N | ms at 4,401 | Fixed last | τ = 0 | τ = ½ | τ = 1 | Cold s | Payback updates by τ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 9594 | Reuse 4,401 | 66.69 | 61.13 | 36.83 (6) | 46.57 (6) | 60.71 (5) | — | — |
| 9594 | Compile 4,401 | 192.44 | 176.40 | 104.47 (18) | 121.01 (18) | 171.00 (16) | 58.40 | 559 / 483 / 342 |
| 9594 | Compile 14,388 | 183.02 | 167.77 | 99.57 (17) | 115.65 (17) | 163.00 (15) | 58.60 | 589 / 507 / 360 |
| 9595 | Reuse 4,401 | 66.69 | 60.14 | 37.50 (6) | 41.40 (7) | 59.80 (6) | — | — |
| 9595 | Compile 4,401 | 192.44 | 173.54 | 105.22 (19) | 115.15 (19) | 167.49 (19) | 58.40 | 556 / 508 / 349 |
| 9595 | Compile 14,388 | 183.02 | 165.05 | 100.28 (19) | 109.88 (19) | 159.70 (19) | 58.60 | 585 / 534 / 367 |

Start with zero lead at 221. Each receiver inherits at most the previous sync advance, limited to its measured ready lead plus τ times that advance. At τ = 0 readiness stays fixed. At τ = 1 it advances with the trainer. Each step recomputes the latest arrival. Payback divides the first compiled call’s excess over its warm median by the projected mean and rounds up. These scenarios assume unchanged overlap and work outside the modeled saving. They extrapolate below 4,401 and cannot establish training throughput or numerical parity.
