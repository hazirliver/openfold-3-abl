# How queue depth can change the payoff from faster GPU work

This is a sensitivity calculation in **milliseconds saved per update** relative to the recorded depth-8 cuEq schedule. The rows are hypotheses. The M01 trace covers one node, eight ranks and updates 221–400.

Assume 306.0 ms saved before the first gradient reduction and 161.0 ms after it on every rank. The MSA scenario reduces the observed service time for that phase by 20%.

| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | Queue + MSA | All three |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0 | 155.7 | 155.7 | 281.7 | 554.9 |
| 10 | 173.7 | 303.5 | 129.8 | 313.8 | 686.5 |
| 12 | 232.8 | 349.4 | 116.6 | 313.8 | 712.6 |
| 16 | 232.8 | 349.4 | 116.6 | 313.8 | 712.6 |
| 24 | 232.8 | 349.4 | 116.6 | 313.8 | 712.6 |

The model moves the worker's earliest start from the later of the previous collation and the original queue boundary to the corresponding bound at the target depth. It preserves residual gaps, propagates the latest rank's arrival and freezes starts before the window. Deeper queues can expose more benefit from faster GPU work by keeping ranks supplied. It omits cold fill, cache, host contention and memory effects. Check the full 200-update cost, input hashes and measured control variation before making a decision.
