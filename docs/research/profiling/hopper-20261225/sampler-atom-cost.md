# Repeated work in the atom encoder

On rank zero at 768 tokens, **62.42 ms** per update (13.7% of GPU work issued by the sampler) fell in the candidate regions after their first use. This is a trace estimate. The time saved in a training update remains unknown.

## Measured spans at inferred boundaries

Milliseconds per profiled update. The first of 20 calls stays in the model. The changing coordinate projection and its addition stay in all 20 calls. Columns cover only the other work for the 19 potential hits. The launch count and host time exclude both normalizations. The last column sums GPU kernel durations only.

| Workload | Rank | Updates | Encoder launches | Host span | Encoder GPU | Two norms GPU | Total GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 384 · 1×8 native | 0 | 7 | 3,211.0 | 70.23 | 16.63 | 24.91 | 41.55 |
| 384 · 1×8 compiled | 0 | 7 | 3,211.0 | 72.98 | 16.61 | 24.84 | 41.45 |
| 384 · 2×8 native | 0 | 7 | 3,208.3 | 68.98 | 13.54 | 18.00 | 31.54 |
| 384 · 2×8 native | 8 | 7 | 3,194.7 | 68.83 | 15.70 | 22.87 | 38.57 |
| 384 · 2×8 compiled | 0 | 7 | 3,208.3 | 68.67 | 13.51 | 17.97 | 31.47 |
| 384 · 2×8 compiled | 8 | 7 | 3,194.7 | 70.77 | 15.66 | 22.78 | 38.44 |
| 768 · 1×8 · 9359 | 0 | 5 | 3,230.0 | 62.21 | 23.19 | 39.23 | 62.42 |
| 768 · update 233 | 0 | 1 | 3,211.0 | 60.54 | 13.98 | 18.41 | 32.39 |
| 768 · update 234 | 0 | 1 | 3,211.0 | 59.24 | 16.17 | 22.79 | 38.96 |
| 768 · update 235 | 0 | 1 | 3,211.0 | 63.18 | 24.55 | 43.53 | 68.08 |
| 768 · update 236 | 0 | 1 | 3,306.0 | 65.32 | 41.94 | 80.56 | 122.50 |
| 768 · update 237 | 0 | 1 | 3,211.0 | 62.76 | 19.31 | 30.88 | 50.19 |

## Attribution and limits

The [reader](../../../../scripts/openbind/profiling/sampler_landmarks.py) checks one ordered launch stream, 20 reference charge operations, projection and residual patterns, then two normalizations with the same padded atom grid. Update 236 used two launches for each of its three projections. The two normalizations have separate weights. Check their outputs independently.

These boundaries come from the kernel sequence and [source](../../../../openfold3/core/model/layers/sequence_local_atom_attention.py#L456). Profiler overhead and intervening waits affect host spans. Host and GPU times overlap. The encoder already includes 19 count-based broadcasts. Do not add those savings or the [queue estimate](stack-sampler-queue.md) to this table.

The 384 traces cover updates 232–238 from the earlier observability runs. The [9359 trace](stack-compile-768-kernels.md) covers 233–237. All five host durations match the [wait report](stack-sampler-sync.md). Changes in shape, ranks and stacks preclude a direct comparison. Check byte equality, RNG, peak memory and actual end-to-end timing.
