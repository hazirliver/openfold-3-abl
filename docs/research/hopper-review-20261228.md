# OpenFold3 on H100 · review point, 28 December 2026

**Paused for analysis.** The 25–27 December campaign finished with 43 matched comparisons. All jobs submitted for this campaign reached a terminal state. The last job, 10110, passed its replay checks. No follow-up runs are queued by this work. Production defaults are unchanged.

[Results index](README.md) · [Offline overview](hopper.html) · [Run log and optimization ladder](hopper-plan.md) · [Matched scorecard](profiling/hopper-20261225/scorecard.html) · [Hopper dashboard](profiling/hopper-20261225/dashboard.html) · [Original dashboard](profiling/dashboard.html)

## What changed

The largest early gain came from getting inputs ready. At 384 tokens, increasing ordered prefetch depth from 2 to 8 [improved throughput by 38.7% on one node](profiling/hopper-20261225/prefetch-8-1x8-analysis.md) and [35.7–46.0% on two](hopper-plan.md#evidence-behind-the-decisions). The initial [native to torch.compile comparison](profiling/observability-20261225/README.md) gained 6.21% and 4.93% respectively. Each comparison has its own control. The percentages cannot be added.

| Fastest observed run | Seconds/update | Valid tokens/s | GPU active | Mean W/GPU |
|---|---:|---:|---:|---:|
| [384 tokens · 8 H100s](profiling/hopper-20261225/zip-index-384-retained.json) | 3.883 | 707.2 | 83.1% | 383 |
| [768 tokens · 8 H100s](profiling/hopper-20261225/index-optimizer-768-pair.json) | 9.149 | 492.4 | 92.8% | 514 |
| [384 tokens · 16 H100s](profiling/hopper-20261225/zip16-wide-12-reverse.json) | 4.260 | 1,290.1 | 79.3% | 375 |
| [768 tokens · 16 H100s](profiling/hopper-20261225/stack16-adds-768-pair.json) | 9.702 | 922.9 | 91.4% | 489 |

Times include input waits over updates 221–400. Watts in this table are gauge readings. The 8-GPU records give 2.06× and 3.34× the throughput of their respective historical native runs. Multiple settings changed between runs. The 16-GPU records used different schedules and have quality concerns. Training covered up to two of the eleven nodes. Four-node diagnostics measured placement and collectives.

## What the matched runs establish

- **TurboPairFormer.** At 768 tokens with the standard optimizer, replacing selected attention and multiplication calls [improved steady throughput by 2.82%](profiling/hopper-20261225/tpf-progress.md#does-the-cold-start-gain-repeat) across two training seeds. The trial won all 24 blocks. Sequential builds had erased the steady gain on short jobs. Compiling alongside rank setup saved 93 seconds over the two complete allocations, 4,643 → 4,550 seconds, **+2.04% including startup**. Training seed and launch order changed together.
- **Diffusion attention.** [Fusing two ordered FP32 additions](profiling/hopper-20261225/stack16-adds-768-transfer.md) at 768 tokens saved 330–340 ms per update on one node across two training seeds. On two nodes it saved 403 ms (+4.15%). Selection fell on all five evaluation seeds in that two-node pair. [Sampler reuse](profiling/hopper-20261225/sampler-768-clock.md) separately saved 55 ms inside sampling. The estimated improvement to the update fell below 1%.
- **Hardware.** In those same runs, time-weighted activity moved from 91.6% to 91.5% and counter power from 499 to 495 W/GPU. The limit stayed at 700 W. Busy samples include collective waits. [Power and activity](profiling/hopper-20261225/power-activity.md) and [kernel timing](profiling/hopper-20261225/stack-compile-768-kernels.md) explain why these gauges alone cannot establish useful Tensor Core throughput.
- **Quality.** Both matched checkpoint panels improved mean selection and RMSD on four targets. [Reusing the trials with nine earlier controls](profiling/hopper-20261225/tpf-progress.md#how-sensitive-are-the-concurrent-results-to-the-control) preserved the timing advantage. Selection improved in five of nine comparisons. Seed 43 had worse RMSD against all four earlier controls. Long-run quality remains open.
- **Faster optimizer configuration.** [Batching after indexing and fusion](profiling/hopper-20261225/index-optimizer-seeds-768.md) gained 2.80% steady and 2.44% including startup. This configuration still used the installed TurboPairFormer operations. [Job 10110](profiling/hopper-20261225/tpf-optimizer-768-prefix.json) checked both new kernels on 40 draws with installed outputs feeding training. It covered 6,240 gradient checks, zero clipped draws and no background receiver. The [combined speedup](profiling/hopper-20261225/tpf-overlap-768-transfer.md) remains a projection.

## Questions for the review

1. What quality variation is acceptable before a longer trial? The [clipping comparison](profiling/hopper-20261225/tpf-overlap-seed43-768-clip.md) found ten disagreements across 3,200 draws. Earlier optimizer runs shared clipped events at [306 on rank 3](profiling/hopper-20261225/index-optimizer-768-clip.json) and [330 on rank 7](profiling/hopper-20261225/index-optimizer-seed43-768-clip.json). These events may move on replay.
2. Does the faster configuration retain enough of the kernel savings to clear 1% over a full allocation? The [transfer model](profiling/hopper-20261225/tpf-overlap-768-transfer.md) requires about 165 ms/update on seed 42 and 106 ms on seed 43 under the observed outside costs.
3. At 384 tokens, do the [seven late inputs](profiling/hopper-20261225/zip-index-384-retained-waits.md) reflect feature preparation, delivery or the trainer consuming its lead? [Five earlier traces](profiling/hopper-20261225/zip-index-384-retained-phases.md) implicate structure and MSA preparation. They used a different reader.

## Evidence and reproduction

The [profiling index](profiling/h100-20261223/index.md), [flamegraphs](profiling/h100-20261223/visuals/GPU-flamegraphs.zip), [single-node report](profiling/observability-20261225/1x8/comparison.html) and [two-node report](profiling/observability-20261225/2x8/comparison.html) provide the earlier context. The [rerun guide](../../scripts/openbind/profiling/RERUN.md) documents the experimental code. The [portable suite](openfold3-hopper-suite.zip) contains a selected subset of the evidence.

[Verify the published scorecard and pinned runner](../../scripts/openbind/profiling/#verify-the-scorecard) locally. The runner archive preserves the measured version. Raw profiles, checkpoints and training data stay in private storage.

### Publication checks

The offline scorecard regenerated byte-for-byte. The pinned runner also rebuilt identically from a fresh checkout of `3fa4cbbd`. The two dashboards opened on desktop and at 390 px. All 280 suite and tab combinations rendered. All 2,258 dashboard file links resolved with matching sizes where provided.

The focused checks covered 54 branch tests and 95 tests from the archived runner. The latter included local scheduler simulations and CPU PyTorch checks for diffusion sampling and ordered additions. They verify the saved work without repeating GPU training.
