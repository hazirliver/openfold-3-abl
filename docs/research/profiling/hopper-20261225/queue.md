# How queue depth can change the payoff from faster GPU work

This is a sensitivity calculation in **milliseconds saved per update** relative to the recorded depth-2 cuEq schedule. The rows are hypotheses. The M01 trace covers one node, eight ranks and updates 221–400.

Assume 258.7 ms saved before the first gradient reduction and 161.2 ms after it on every rank. The MSA scenario reduces the observed service time for that phase by 20%.

| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | Queue + MSA | All three |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.0 | 140.0 | 140.0 | 650.9 | 804.3 |
| 3 | 912.4 | 1031.1 | 118.7 | 1433.4 | 1599.4 |
| 4 | 1382.6 | 1489.6 | 106.9 | 1756.7 | 1968.9 |
| 6 | 1695.5 | 1839.5 | 144.0 | 1871.1 | 2190.9 |
| 8 | 1831.2 | 2029.8 | 198.6 | 1909.6 | 2269.9 |
| 16 | 1831.2 | 2150.8 | 319.6 | 1909.6 | 2269.9 |

The model moves the worker's earliest start from the later of the previous collation and the request two draws back to the corresponding bound at the target depth. It preserves residual gaps, propagates the latest rank's arrival and freezes starts before the window. Deeper queues can expose more benefit from faster GPU work by keeping ranks supplied. It omits cold fill, cache, host contention and memory effects. Check the full 200-update cost, input hashes and measured control variation before making a decision.
