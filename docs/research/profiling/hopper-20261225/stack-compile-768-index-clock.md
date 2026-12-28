# Index call sensitivity at 768 tokens

Updates 221–244 on eight ranks. **Investigate further.** Both ceilings reach 100 ms per update.

Each scenario shortens one span on every rank with all other costs fixed. Savings are the mean advance in gradient synchronization entry on the original latest rank and after selecting the latest rank again.

| Span | Clock | Reduction | Fixed rank ms | Reselected ms | Rank changes |
|---|---|---:|---:|---:|---:|
| Index call | host | 20% | 50.99 | 50.99 | 0/24 |
| Index call | host | 40% | 101.98 | 101.98 | 0/24 |
| Index call | host | 60% | 152.97 | 152.97 | 0/24 |
| Index call | host | 100% | 254.95 | 254.95 | 0/24 |
| Index call | stream | 20% | 50.99 | 50.99 | 0/24 |
| Index call | stream | 40% | 101.98 | 101.98 | 0/24 |
| Index call | stream | 60% | 152.97 | 152.97 | 0/24 |
| Index call | stream | 100% | 254.95 | 254.95 | 0/24 |
| Post-rollout | host | 20% | 61.16 | 61.16 | 0/24 |
| Post-rollout | host | 40% | 122.31 | 122.27 | 1/24 |
| Post-rollout | host | 60% | 183.47 | 183.01 | 2/24 |
| Post-rollout | host | 100% | 305.78 | 303.90 | 2/24 |
| Post-rollout | stream | 20% | 60.80 | 60.80 | 0/24 |
| Post-rollout | stream | 40% | 121.60 | 121.56 | 1/24 |
| Post-rollout | stream | 60% | 182.40 | 181.95 | 2/24 |
| Post-rollout | stream | 100% | 304.00 | 302.12 | 2/24 |

Only the 100% index-call rows set the screen. The outer span includes the index call. Both clocks observe the same work. Do not add the estimates. Stream intervals include queued waits and idle time. Calibration affects close arrivals, with ties resolved by rank order. These ceilings establish neither CPU attribution nor training speedup.

## GPU readings

[Job 9718](stack-compile-768-index-clock.json) verified all 352 draws and 11,264 compiled calls. The 24 timed updates cover 192 rank windows. Maximum drift was 0.96 ms and calibration uncertainty was 0.01 ms.

| Interval | ms per rank update | Active | Gauge W | Counter W | Full activity at ≥630 W |
|---|---:|---:|---:|---:|---:|
| All timed work | 9953.85 | 91.20% | 494.8 | 494.6 | 732/18024 |
| Index call | 174.05 | 77.63% | 363.0 | 241.4 | 0/316 |

Readings are time weighted within calibrated stream boundaries. Short intervals can include work sampled outside them. The last column counts simultaneous readings on individual GPUs. The index call is included in the total.
