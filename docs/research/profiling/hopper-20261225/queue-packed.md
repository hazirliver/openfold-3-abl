# How queue depth can change the payoff from faster GPU work

This is a sensitivity calculation in **milliseconds saved per update** relative to the recorded depth-8 cuEq schedule. The rows are hypotheses. The M01 trace covers one node, eight ranks and updates 221–400.

Assume 306.0 ms saved before the first gradient reduction and 161.0 ms after it on every rank. The MSA scenario reduces the observed service time for that phase by 20%.

| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | Queue + MSA | All three |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0 | 148.9 | 148.9 | 340.2 | 552.5 |
| 10 | 148.2 | 224.2 | 75.9 | 384.1 | 694.6 |
| 12 | 185.2 | 224.2 | 38.9 | 384.1 | 705.6 |
| 16 | 185.2 | 224.2 | 38.9 | 384.1 | 705.6 |
| 24 | 185.2 | 224.2 | 38.9 | 384.1 | 705.6 |

The model moves the worker's earliest start from the later of the previous collation and the original queue boundary to the corresponding bound at the target depth. It preserves residual gaps, propagates the latest rank's arrival and freezes starts before the window. Deeper queues can expose more benefit from faster GPU work by keeping ranks supplied. It omits cold fill, cache, host contention and memory effects. Check the full 200-update cost, input hashes and measured control variation before making a decision.

## Transfer between CPU processes

Projected milliseconds saved per update relative to the measured depth-8 schedule. Vary only the time to receive shared storage descriptors, then vary MSA service and GPU work as above. The model carries the new refill times into future worker starts. It excludes added packing work.

| Depth | Descriptor time removed | Queue and descriptors | With 20% less MSA time | With MSA and GPU savings |
|---:|---:|---:|---:|---:|
| 8 | 0% | 0.0 | 340.2 | 552.5 |
| 8 | 50% | 15.0 | 365.8 | 567.5 |
| 8 | 80% | 22.6 | 377.5 | 575.0 |
| 8 | 100% | 25.9 | 382.9 | 578.4 |
| 12 | 0% | 185.2 | 384.1 | 705.6 |
| 12 | 50% | 187.6 | 429.2 | 707.9 |
| 12 | 80% | 188.9 | 450.2 | 709.2 |
| 12 | 100% | 189.7 | 459.6 | 710.0 |
