# OpenFold3 training benchmarks

**[Next session](hopper-handoff.md)** · [Campaign review](hopper-review-20261228.md) · [Optimization ladder](hopper-plan.md#ladder-status) · [Detailed log](hopper-plan.md#run-log) · [Runner and replay checks](../../scripts/openbind/profiling/)

The [December 28 experiments](hopper-execution.md) extend the first 43 matched comparisons with two-seed kernel timings, live graph and reduction trials, a fused gate and new [device timelines](hopper-timing.html). The fastest combination used one timing seed. Read the [numerical and quality checks](hopper-execution.md#checkpoint-regression-screen) before using the result.

The trials use a fixed step-200 parent for each seed, BF16 mixed precision and 32 diffusion training samples per crop. Training continued through update 400. Steady throughput includes input waits over updates 221–400. Full-job measurements also charge startup, warmup and verification.

## Fastest recorded configurations

| Crop | H100s | Seconds/update ↓ | Valid tokens/s ↑ | GPU active | W/GPU |
|---|---:|---:|---:|---:|---:|
| [384 tokens](profiling/hopper-20261225/zip-index-384-retained.json) | 8 | 3.883 | 707.2 | 83.1% | 383 |
| [384 tokens](profiling/hopper-20261225/zip16-wide-12-reverse.json) | 16 | 4.260 | 1,290.1 | 79.3% | 375 |
| [768 tokens, experimental](profiling/hopper-20261228/live.json) | 8 | 8.592 | 524.3 | 94.0% | 523 |
| [768 tokens](profiling/hopper-20261225/stack16-adds-768-pair.json) | 16 | 9.702 | 922.9 | 91.4% | 489 |

Each node has eight GPUs. Doubling the nodes also doubled the global batch and changed the data schedule. Use the [matched scaling analysis](profiling/hopper-20261225/stack16-adds-768-transfer.md#eight-to-sixteen-h100s-on-seed-42) to evaluate scaling. The H100 power limit stayed at 700 W. Activity includes collective waits and recomputation. [Power and activity](profiling/hopper-20261225/power-activity.md) shows which measurements track useful work.

## Which changes held up?

Each row uses its own control. Gains overlap and cannot be added. Quality checks cover four targets. The results support further testing, and long-run convergence remains open.

| Change | Measured training throughput | What affects the decision |
|---|---|---|
| [Compile triangle operations](profiling/observability-20261225/) | +6.21% on 8 GPUs, +4.93% on 16 | 384 tokens. One round per layout. |
| [Prefetch in order](profiling/hopper-20261225/prefetch-8-1x8-analysis.md) | +38.7% on 8 GPUs | Depth 2 → 8 at 384. [Two-node repeats](hopper-plan.md#evidence-behind-the-decisions) gained 35.7–46.0%. |
| [Fuse diffusion attention additions](profiling/hopper-20261225/stack16-adds-768-transfer.md) | +3.39–3.54% on 8 GPUs, +4.15% on 16 | 768 tokens, standard optimizer. The paired two-node selection score fell on all five evaluation seeds. |
| [Batch optimizer operations](profiling/hopper-20261225/index-optimizer-seeds-768.md) | +2.80% on 8 GPUs | 768 with indexing and fusion. +2.44% including startup. |
| [Tune TurboPairFormer](profiling/hopper-20261225/tpf-progress.md#does-the-cold-start-gain-repeat) | +2.82% on 8 GPUs | 768 with standard optimizer. Overlapping compilation with setup retained +2.04% over the full job. |

**The next decision** concerns combining the last two rows. [Job 10110](profiling/hopper-20261225/tpf-optimizer-768-prefix.json) checked gradients on 40 draws with the installed outputs feeding training. No draws clipped. [Expected savings](profiling/hopper-20261225/tpf-overlap-768-transfer.md) remain projections until the combination passes clipping checks and a matched timing comparison.

## Explore offline

Open [hopper.html](hopper.html) in a browser from this checkout. The HTML pages contain the charts. Keep the surrounding directories for linked measurements and downloads.

| Question | Evidence |
|---|---|
| Which comparisons improved steady and full-job throughput? | [Scorecard](profiling/hopper-20261225/scorecard.html) · [Hopper dashboard](profiling/hopper-20261225/dashboard.html) · [Review questions](hopper-review-20261228.md#questions-for-the-review) |
| Where did each update spend time? | [768-token phase breakdown](profiling/hopper-20261225/stack-compile-768-phases-receiver.md) · [Sampler](profiling/hopper-20261225/sampler-768-clock.md) · [Backward kernels](profiling/hopper-20261225/stack-compile-768-backward-symbols.md) |
| How stable are the controls? | [Original dashboard](profiling/dashboard.html) · [Control variation](experiment-qa.md) · [Two-node matrix](profiling/scaling-20261224/) · [Quality sensitivity](profiling/hopper-20261225/zip-panel.md) |
| How do I inspect a trace? | [Profiling index](profiling/) · [Original 51-run catalogue](profiling/h100-20261223/RUNS.md) · [Flamegraphs](profiling/h100-20261223/gpu.md) · [Hopper instruction audit](profiling/tpf-sass.md) |
| How do I reproduce the comparisons? | [Verify locally](../../scripts/openbind/profiling/#verify-the-scorecard) · [Historical runner ZIP](openfold3-hopper-suite.zip) · [Experiment guide](../../scripts/openbind/profiling/RERUN.md) · [Baseline configuration](baseline.py) |

This branch contains derived measurements, reports, experimental patches and tests. Raw Nsight captures, SQLite databases, model checkpoints, datasets and private cluster configuration remain outside Git.
