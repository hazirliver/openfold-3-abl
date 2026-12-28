# How a faster trainer changes input stalls on two hosts

[Jobs 9602 and 9603](zip16-bounded-depth.json) each have [3,200 ordered deliveries](zip16-bounded-depth-pace.json) on 16 ranks. Unchanged rows replay [observed late draws](zip16-bounded-depth-waits.md). All other rows are projections.

At each step, advance subsequent requests on every rank by the assumed trainer saving and the exposed change in the longest delivery delay. Columns show half and full exposure. These cases measure sensitivity. Positive values favor the change.

| Job · depth | Change | Late draws, ½ / full | Timed ms saved per update, ½ / full | All 200 s saved, ½ / full |
|---|---|---:|---:|---:|
| 9602 · 16 | Unchanged | 8 / 8 | 0.0 / 0.0 | 0.0 / 0.0 |
| 9602 · 16 | First delivery 1 s earlier | 7 / 8 | 0.7 / 0.0 | 1.0 / 1.0 |
| 9602 · 16 | First delivery 30 s earlier | 4 / 6 | 43.9 / 43.3 | 17.5 / 27.0 |
| 9602 · 16 | Shorten service 1% | 7 / 7 | 18.9 / 20.5 | 3.8 / 4.3 |
| 9602 · 16 | Shorten service 2% | 6 / 7 | 37.2 / 41.0 | 7.5 / 8.6 |
| 9602 · 16 | Shorten service 5% | 2 / 2 | 58.2 / 93.3 | 12.2 / 19.7 |
| 9602 · 16 | Shorten service 5% only on ranks 8 and 9 | 2 / 2 | 65.2 / 109.7 | 11.7 / 19.7 |
| 9602 · 16 | Save 50 ms on trainer | 9 / 8 | 32.4 / 31.1 | 5.8 / 5.6 |
| 9602 · 16 | Save 100 ms on trainer | 10 / 9 | 64.4 / 62.2 | 11.6 / 11.2 |
| 9602 · 16 | Shorten service 5% and save 50 ms on trainer | 2 / 4 | 107.4 / 133.7 | 21.0 / 27.0 |
| 9603 · 12 | Unchanged | 13 / 13 | 0.0 / 0.0 | 0.0 / 0.0 |
| 9603 · 12 | First delivery 1 s earlier | 13 / 13 | 0.6 / 0.0 | 1.0 / 1.0 |
| 9603 · 12 | First delivery 30 s earlier | 13 / 13 | 19.9 / 14.2 | 13.1 / 21.5 |
| 9603 · 12 | Shorten service 1% | 11 / 12 | 38.8 / 45.6 | 7.4 / 8.8 |
| 9603 · 12 | Shorten service 2% | 8 / 11 | 63.5 / 85.4 | 12.2 / 16.5 |
| 9603 · 12 | Shorten service 5% | 4 / 6 | 111.0 / 174.5 | 21.7 / 34.3 |
| 9603 · 12 | Shorten service 5% only on ranks 8 and 9 | 10 / 12 | 53.1 / 60.2 | 9.6 / 10.8 |
| 9603 · 12 | Save 50 ms on trainer | 20 / 15 | 9.3 / 2.5 | 1.7 / 0.5 |
| 9603 · 12 | Save 100 ms on trainer | 27 / 17 | 14.3 / 5.0 | 2.6 / 0.9 |
| 9603 · 12 | Shorten service 5% and save 50 ms on trainer | 5 / 7 | 153.5 / 200.4 | 29.4 / 39.0 |

A producer starts each draw after the previous arrival and the return of the request that freed its slot. Service is the remaining gap to arrival. It includes CPU work, I/O and transfer of storage handles. The model keeps post-arrival overhead fixed and uses relative clocks within each rank. Actual service can change with contention.

Advancing the first delivery preserves later service durations. A 30 s lead is hypothetical. Worker initialization and the available overlap were not observed. Service savings apply after the first draw, including warmup. Trainer savings begin at step 221. Ranks 8 and 9 were chosen after observing stalls. Only a fresh training comparison can establish a speedup.
