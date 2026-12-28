# Post-rollout sensitivity at 768 tokens

Job 9575 · updates 221–244 · eight ranks on one host. Mean post-rollout span per rank was 202.25 ms on the host and 200.49 ms between current-stream events.

Each scenario shortens the corresponding interval on every rank and holds all other costs fixed. The table shows mean advance in gradient sync arrival per update, first on the original latest rank and then after selecting the latest rank again on each update.

| Clock | Reduction | Fixed rank ms | Reselected ms | Rank changes |
|---|---:|---:|---:|---:|
| host | 20% | 59.70 | 59.25 | 1/24 |
| stream | 20% | 59.35 | 58.90 | 1/24 |
| host | 40% | 119.41 | 117.24 | 2/24 |
| stream | 40% | 118.69 | 116.52 | 2/24 |
| host | 60% | 179.11 | 174.48 | 2/24 |
| stream | 60% | 178.04 | 173.40 | 2/24 |
| host | 100% | 298.51 | 288.95 | 2/24 |
| stream | 100% | 296.73 | 287.16 | 2/24 |

The two clocks describe the same work. Do not add the columns or clocks. Event intervals may include idle time and waits for host submissions. Clock calibration and close arrivals can affect which rank is latest. These scenarios cannot establish a training speedup.
