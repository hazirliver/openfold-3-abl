# How queue depth can change the payoff from faster GPU work

This is a sensitivity calculation in **milliseconds saved per update** relative to the recorded depth-8 cuEq schedule. The rows are hypotheses. The instrumented 9271 run covers one node, eight ranks and updates 221–400.

Assume 100.0 ms saved before the first gradient reduction and 0.0 ms after it on every rank. The MSA scenario reduces the observed service time for that phase by 20%.

| Depth | Queue alone | Queue + GPU work | Incremental GPU gain | Queue + MSA | All three |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0 | 31.7 | 31.7 | 297.2 | 345.8 |
| 10 | 153.9 | 168.9 | 15.0 | 376.2 | 450.9 |
| 12 | 225.3 | 235.3 | 9.9 | 381.6 | 457.8 |
| 16 | 226.9 | 235.3 | 8.3 | 381.6 | 457.8 |
| 24 | 226.9 | 235.3 | 8.3 | 381.6 | 457.8 |

The model moves the worker's earliest start from the later of the previous collation and the original queue boundary to the corresponding bound at the target depth. It preserves residual gaps, propagates the latest rank's arrival and freezes starts before the window. Deeper queues can expose more benefit from faster GPU work by keeping ranks supplied. It omits cold fill, cache, host contention and memory effects. Check the full 200-update cost, input hashes and measured control variation before making a decision.

## What changes on this stack

Depth 8 is already running the bounded reader, graph replay and batched optimizer work. A further hypothetical 100 ms reduction before the first collective would save 32 ms at depth 8. At depth 12 it would save 10 ms. Faster service would allow more of that device improvement to reach training.

The following results use the same `hopper_queue.simulate` with `reference_depth=8` and `msa_fraction=0.1`. Savings are **incremental at each depth**. The base time at depth 12 is simulated, so do not add the estimates to a speedup from a different pair.

| Depth | 10% shorter MSA service | 100 ms less device work | Both | Both with 300 ms less device work |
|---:|---:|---:|---:|---:|
| 8 | 160.8 | 31.7 | 204.1 | 269.1 |
| 10 | 137.1 | 15.0 | 188.4 | 241.5 |
| 12 | 103.3 | 9.9 | 160.4 | 224.3 |
| 16 | 101.7 | 8.3 | 177.8 | 222.7 |
