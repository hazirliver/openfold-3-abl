# Where can the next 1% come from at 768 tokens?

Sampling was the largest source of low GPU activity in all three profiles. With indexing and fusion it averaged **765.4 ms** per GPU at **74.0%** activity. The [matched clean run](index-adds-768-pair.json) would need **92.73 ms** less time per update for 1% more throughput.

## Last arrival at gradient synchronization

Each row uses a separate 44-update run on eight H100s. The baseline has the original indexing, 9723 batches indexing, and 10007 also fuses the ordered additions. None uses the batched optimizer.

| Job | Sampling ms | Activity | Low activity ms | Shifted range ms | 10% shorter sampling | 5% shorter PairFormer | 2% shorter backward |
|---|---:|---:|---:|---:|---:|---:|---:|
| [9718](index-phase-windows-9718.json) | 779.0 | 73.0% | 210.4 | 175.0–243.1 | 82.13 ms | 89.55 ms | 102.57 ms |
| [9723](index-phase-windows-9723.json) | 766.5 | 74.0% | 199.5 | 164.2–232.5 | 78.89 ms | 92.53 ms | 102.07 ms |
| [10007](index-phase-windows-10007.json) | 765.4 | 74.0% | 198.6 | 163.4–231.0 | 79.79 ms | 97.35 ms | 96.64 ms |

The final three columns estimate time saved. For each rank, shorten only the named phase between the preceding sync exit and the next entry. Select the last arrival again. This keeps the previous exit times, all other work and the common sync cost fixed. It assumes no new waits or overhead. The estimates overlap and cannot be added.

The 23 complete intervals end at updates 222–244. Each includes post-sync optimizer work from the preceding update. The first partial interval and final tail contribute only to sensor totals. Each interval reconstructs the same elapsed nanoseconds between last arrivals from all eight rank clocks.

| Phase in 10007 | Last rank ms | Estimated saving | Omit 240 and 241 | Reduction needed for 1% |
|---|---:|---:|---:|---:|
| `backward` at −2% | 4831.79 | 96.64 ms | 96.84 ms | 1.92% |
| `pairformer_stack` at −5% | 1947.00 | 97.35 ms | 96.35 ms | 4.76% |
| `sample_diffusion` at −10% | 797.93 | 79.79 ms | 79.75 ms | 11.62% |

Earlier synthetic CUDA Graph tests saved [58.03 ms for the sampler](rollout-amp-768.json) and [67.68 ms for its transformer](rollout-graph-768.json). These overlap and both fall short of the 1% target. Prioritize backward and PairFormer for the next timing test. For sampling, measure the cost outside the captured transformer before expanding graph coverage.

## Activity and power in 10007

The [original Other bucket](index-adds-768-clock.md) contributes 667.1 of 796.1 ms per GPU update below full activity. Low activity ms weights each exclusive duration by one minus its integrated GPU utilization fraction. This is a sensor estimate. Activity includes waiting collectives. Counter power uses board joules over the same spans.

| Phase | ms/GPU | GPU activity | Low activity ms | Shifted range ms | Counter W | Full and ≥630 W |
|---|---:|---:|---:|---:|---:|---:|
| `sample_diffusion` | 765.4 | 74.0% | 198.6 | 163.4–231.0 | 347.3 | 64/1,397 |
| `_sync_and_average_grads` | 618.7 | 87.0% | 80.6 | 76.8–85.0 | 145.6 | 0/1,136 |
| `pairformer_stack` | 1785.5 | 96.1% | 70.0 | 50.0–115.5 | 625.6 | 670/3,247 |
| `ema` | 115.3 | 42.6% | 66.2 | 41.3–71.3 | 160.7 | 0/207 |
| `unassigned` | 166.7 | 64.6% | 59.0 | 40.5–70.6 | 171.8 | 0/303 |
| `template` | 242.9 | 75.7% | 58.9 | 45.2–61.8 | 471.9 | 47/440 |
| `aux_embedding` | 184.3 | 70.6% | 54.2 | 35.1–62.9 | 471.6 | 0/334 |
| `backward` | 4660.5 | 99.0% | 48.5 | 43.2–63.3 | 561.6 | 15/8,463 |
| `msa_module` | 229.5 | 81.4% | 42.6 | 19.5–55.7 | 561.2 | 38/414 |
| `_train_diffusion` | 221.0 | 80.9% | 42.2 | 38.3–45.9 | 524.4 | 0/394 |
| `run_trunk` | 42.8 | 55.1% | 19.2 | 16.6–19.2 | 312.9 | 3/79 |
| `transfer` | 25.0 | 39.9% | 15.0 | 13.2–15.0 | 153.0 | 0/48 |
| `adam` | 54.0 | 74.8% | 13.6 | 5.7–26.1 | 162.8 | 0/92 |
| `reset_accumulator` | 18.3 | 66.1% | 6.2 | 2.4–9.9 | 169.2 | 0/38 |
| `loss` | 46.4 | 87.8% | 5.6 | 3.7–8.7 | 568.1 | 0/92 |
| `clip_and_accumulate` | 97.3 | 95.0% | 4.8 | 0.3–19.6 | 303.6 | 0/183 |
| `index_call` | 29.6 | 83.9% | 4.8 | 4.8–7.1 | 404.4 | 0/47 |
| `post_rollout` | 29.2 | 84.2% | 4.6 | 4.6–7.8 | 464.8 | 0/52 |
| `aux_heads` | 5.2 | 75.1% | 1.3 | 0.9–1.7 | 467.6 | 0/8 |
| `wait` | 0.1 | 39.7% | 0.0 | 0.0–0.0 | 151.8 | 0/0 |
| `_rollout` | 0.1 | 71.0% | 0.0 | 0.0–0.0 | 394.8 | 0/0 |

These means use all 192 rank-updates per job. The last column counts samples at full activity with a direct reading of at least 90% of the 700 W limit. The range shifts the activity signal by one median sample period in either direction (104.8 ms on average) and includes zero shift. All three estimates use the same interior time, dropping one period at each end of the trace. This tests alignment sensitivity only. Short spans can inherit activity from nearby phases.

In the earlier [single-rank Nsight trace](stack-compile-768-kernels.md), sampling launched 41,062 kernels per update and the marker contained 521.6 ms with no recorded device work. Its 81 sync API calls averaged 121.3 ms in total per update, potentially overlapping device work. Instrumentation, host marker boundaries and the training configuration differ. That gap cannot be counted as a saving in this run. See also the [sync carryover check](index-sync-carryover.md).
