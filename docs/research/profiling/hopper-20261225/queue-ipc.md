# How queue depth can change the payoff from faster GPU work

This is a sensitivity calculation in **milliseconds saved per update** relative to the recorded depth-8 cuEq schedule. The rows are hypotheses. The M01 trace covers one node, eight ranks and updates 221–400.

Assume 306.0 ms saved before the first gradient reduction and 161.0 ms after it on every rank. The MSA scenario reduces the observed service time for that phase by 20%.

| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | Queue + MSA | All three |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0 | 146.7 | 146.7 | 257.1 | 537.8 |
| 10 | 164.2 | 291.1 | 126.9 | 280.2 | 674.9 |
| 12 | 215.4 | 316.6 | 101.2 | 280.2 | 693.2 |
| 16 | 215.4 | 316.6 | 101.2 | 280.2 | 693.2 |
| 24 | 215.4 | 316.6 | 101.2 | 280.2 | 693.2 |

The model moves the worker's earliest start from the later of the previous collation and the original queue boundary to the corresponding bound at the target depth. It preserves residual gaps, propagates the latest rank's arrival and freezes starts before the window. Deeper queues can expose more benefit from faster GPU work by keeping ranks supplied. It omits cold fill, cache, host contention and memory effects. Check the full 200-update cost, input hashes and measured control variation before making a decision.

## Transfer between CPU processes

Projected milliseconds saved per update relative to the measured depth-8 schedule. Vary only the time to receive shared storage descriptors, then vary MSA service and GPU work as above. The model carries the new refill times into future worker starts. It excludes added packing work.

| Depth | Descriptor time removed | Queue and descriptors | With 20% less MSA time | With MSA and GPU savings |
|---:|---:|---:|---:|---:|
| 8 | 0% | 0.0 | 257.1 | 537.8 |
| 8 | 50% | 36.2 | 349.6 | 586.3 |
| 8 | 80% | 51.7 | 398.8 | 607.6 |
| 8 | 100% | 61.4 | 418.5 | 619.1 |
| 12 | 0% | 215.4 | 280.2 | 693.2 |
| 12 | 50% | 284.9 | 397.1 | 780.4 |
| 12 | 80% | 288.3 | 458.4 | 801.8 |
| 12 | 100% | 290.4 | 494.6 | 804.0 |
