# How queue depth can change the payoff from faster GPU work

This is a sensitivity calculation in **milliseconds saved per update** relative to the recorded depth-8 cuEq schedule. The rows are hypotheses. The M01 trace covers one node, eight ranks and updates 221–400.

Assume 306.0 ms saved before the first gradient reduction and 161.0 ms after it on every rank. The MSA scenario reduces the observed service time for that phase by 20%.

| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | Queue + MSA | All three |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0 | 203.2 | 203.2 | 92.8 | 488.5 |
| 10 | 75.7 | 361.2 | 285.4 | 92.8 | 545.6 |
| 12 | 92.8 | 429.3 | 336.5 | 92.8 | 559.8 |
| 16 | 92.8 | 451.3 | 358.5 | 92.8 | 559.8 |
| 24 | 92.8 | 451.3 | 358.5 | 92.8 | 559.8 |

The model moves the worker's earliest start from the later of the previous collation and the original queue boundary to the corresponding bound at the target depth. It preserves residual gaps, propagates the latest rank's arrival and freezes starts before the window. Deeper queues can expose more benefit from faster GPU work by keeping ranks supplied. It omits cold fill, cache, host contention and memory effects. Check the full 200-update cost, input hashes and measured control variation before making a decision.

## Transfer between CPU processes

Projected milliseconds saved per update relative to the measured depth-8 schedule. Vary only the time to receive shared storage descriptors, then vary MSA service and GPU work as above. The model carries the new refill times into future worker starts. It excludes added packing work.

| Depth | Descriptor time removed | Queue and descriptors | With 20% less MSA time | With MSA and GPU savings |
|---:|---:|---:|---:|---:|
| 8 | 0% | 0.0 | 92.8 | 488.5 |
| 8 | 50% | 47.7 | 188.7 | 548.5 |
| 8 | 80% | 73.6 | 239.3 | 574.5 |
| 8 | 100% | 88.3 | 268.7 | 589.1 |
| 12 | 0% | 92.8 | 92.8 | 559.8 |
| 12 | 50% | 174.4 | 194.6 | 639.4 |
| 12 | 80% | 217.0 | 250.1 | 682.0 |
| 12 | 100% | 242.2 | 282.1 | 707.2 |
