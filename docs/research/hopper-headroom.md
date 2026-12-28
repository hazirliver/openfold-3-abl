# Where to spend the next H100 training run

The [December 28 follow-up](hopper-execution.md) reports the new training pairs, checkpoint screens, profiler coverage and decisions for the experiments proposed here.

OpenFold3 · 28 December 2026 · base `3fa4cbbd` · [Interactive rank timing](hopper-arrivals.html) · [Recomputed evidence](hopper-headroom.json) · [Original scorecard](profiling/hopper-20261225/scorecard.html) · [Run log](hopper-plan.md)

**Run the two tuned triangle operators on the fastest 768-token stack first. At 384, instrument the current reader before speeding up compute again.** Both should get a fresh profile on the exact configuration. The existing studies explain a lot about earlier versions, but the newest training recipes have outpaced the detailed traces.

[Profiling coverage](#did-we-rerun-and-annotate-the-full-stack) · [Phase costs](#where-the-time-goes) · [Power](#what-would-100-activity-and-700-w-buy) · [Rank balance](#new-test-of-padding-and-load-balance) · [Experiment queue](#next-experiments-in-execution-order) · [FlashAttention](#what-to-borrow-from-flashattention) · [Capture plan](#how-to-tell-when-the-next-profile-is-complete)

I rechecked the archived files locally. I did not run new GPU training, change power settings, or change training defaults. The experimental code and results are local additions to the base checkout. The [prior review](hopper-review-20261228.md) describes the snapshot. This analysis uses the local campaign, including later evidence than the original profiling branch.

## What the team achieved

The one-node target of 4 seconds at crop 384 was met. The tables use the longest cumulative rank time on updates 221–400, including input stalls, after resuming from step 200. GPU activity and watts here are averaged gauge readings per GPU. The study used one example per rank, 32 diffusion samples, sampled recycle counts and BF16 mixed precision. Compare within crop, rank count and schedule.

| Fastest elapsed update by layout | s/update | Valid tokens/s | GPU active | W/GPU | Interpretation |
|---|---:|---:|---:|---:|---|
| [384 × 8 · 10061](profiling/hopper-20261225/zip-index-384-retained.json) | 3.883 | 707.2 | 83.1% | 383 | cuEq, wide reader, depth 12, background delivery, scheduled GC, final 16 blocks retained, batched indexing |
| [768 × 8 · 10013](profiling/hopper-20261225/index-optimizer-seeds-768.md) | 9.149 | 492.4 | 92.8% | 514 | Depth 8, background delivery, installed TurboPairFormer (TPF) trunk, hybrid attention, compiled loss, batched indexing, ordered addition fusion and optimizer batching |
| [384 × 16 · 9468](profiling/hopper-20261225/zip16-panel.md) | 4.260 | 1,290.1 | 79.3% | 375 | Earlier decoder comparison outside the 43-pair scorecard. Mean selection fell in both orders |
| [768 × 16 · 9954](profiling/hopper-20261225/stack16-adds-768-transfer.md) | 9.702 | 922.9 | 91.4% | 489 | Standard optimizer, ordered additions. Lower selection on all five evaluation seeds |

Job 10041 used a different seed and had slightly more valid tokens/s (492.6) at 9.255 s. Avoid ranking kernels by tiny differences between those workloads. Relative to [historical native runs](hopper-plan.md#progress-at-a-glance), throughput grew **2.06× at 384** (8.0115 → 3.8827 s) and **3.34× at 768** (30.5588 → 9.1491 s). Against [historical TPF at depth eight](profiling/hopper-20261225/tpf-progress.md) the respective gains were 31.9% and 35.3%. Several pieces changed across those comparisons.

### What individual comparisons support

| Change | Throughput gain in its own comparison | Where it matters |
|---|---:|---|
| [Ordered prefetch 2 → 8](profiling/hopper-20261225/prefetch-8-1x8-analysis.md) | +38.7% on eight GPUs, [35.7–46.0% on sixteen](hopper-plan.md#evidence-behind-the-decisions) | Largest early 384 intervention. The later reader, background receiver and GC schedule addressed different parts of the wait |
| [Compile the two native triangle functions](profiling/observability-20261225/README.md) | +6.21% / +4.93% on 8 / 16 GPUs | Early 384 baseline. Both ran at lower watts |
| [Hybrid confidence attention](profiling/hopper-20261225/hybrid-attn-prefetch-8-1x8-768-analysis.md) | +7.12% at 768, [only +0.14% at 384](profiling/hopper-20261225/hybrid-attn-prefetch-8-1x8-384-analysis.md) | Replaced a fallback. Saved 9.44 GiB at 768 |
| [Compiled loss on the ordered BF16 path](profiling/hopper-20261225/stack-compile-prefetch-8-1x8-768-analysis.md) | +5.93% steady, +3.12% over 200 updates | 768 peak allocation 59.68 → 49.08 GiB. First use was expensive |
| [Ordered FP32 additions](profiling/hopper-20261225/stack-seed43-adds-768.md) | +3.39–3.88% across four 8-GPU pairs | Preserved addition order. Checkpoint scores varied |
| [Batched indexing](profiling/hopper-20261225/group-index-batch-768-2x8-transfer.md) | +1.74–2.34% across five pairs | 768. At 384 with retention, [only +0.52%](profiling/hopper-20261225/zip-index-384-retained-waits.md) |
| [Optimizer batching after indexing and fusion](profiling/hopper-20261225/index-optimizer-seeds-768.md) | +2.80% steady, +2.44% allocation | Both seeds, all 24 timing blocks. Still used installed TPF |
| [Modified TPF attention and multiplication with concurrent build](profiling/hopper-20261225/tpf-progress.md) | +2.82% steady, +2.04% allocation | Standard optimizer and original indexing. 4,643 → 4,550 s total. Sequential cold builds previously lost 16.81% over the short allocations |

Each row has a different control. Gains overlap. **There is no measured result for the last two changes together.** [Job 10110](profiling/hopper-20261225/tpf-optimizer-768-prefix.json) checked 40 draws and 6,240 gradient comparisons in shadow mode. Installed outputs drove training, no draw clipped and the background receiver was absent. [Its staging code](../../scripts/openbind/profiling/tpf_optimizer_prefix_stage.py) is a verification path.

## Did we rerun and annotate the full stack?

**I found no complete rerun on the record configurations.** There were substantial partial reruns. Distinguish a clean elapsed-time comparison, a calibrated phase measurement, kernel accounting, and attribution to a particular source operation and dependency.

| Layer of evidence | What exists | What remains unresolved |
|---|---|---|
| [Original study](profiling/h100-20261223/index.md) | Clean controls, all-rank markers, CPU and loader profiles, allocator snapshots, PyTorch, CUPTI, Nsight Systems, Nsight Compute and isolated calls. [S01–S07](profiling/h100-20261223/reports/nsys.md) varied crop, backend, window and rank | [PyTorch T01](profiling/h100-20261223/reports/torch.md) was one update on rank 0. Export and rendering disrupted the next update. [U01](profiling/h100-20261223/reports/cupti.md) matched device totals, with little copy-byte attribution |
| [Matched 384 native vs compiled](profiling/observability-20261225/README.md) | Six SQLite exports, five EMA-to-EMA intervals each, ranks 0 or 0 and 8, updates 233–237. All kernel time accounted for by symbol | Incomplete same-thread ranges, no simultaneous device trace for all ranks, older backend |
| [Graph replay](profiling/hopper-20261225/graph-loop-prefetch-8-nsys.json) and [retention](profiling/hopper-20261225/zip-wide-12-suffix-phases.md) | Job 9277 traced 100 graph launches at node granularity on rank 0. Jobs 9594/9595 measured 1,440 rank-updates each with phase clocks | Neither reproduces the complete 10061 reader and indexing path. Its seven late deliveries lack matching producer-stage times |
| [768 job 9359](profiling/hopper-20261225/stack-compile-768-kernels.md) | Rank 0, five interior updates, 813,052 kernels plus 148,796 copies/fills. Launch and device spans, solo time, [backward tail](profiling/hopper-20261225/stack-compile-768-backward-tail.md), [symbols](profiling/hopper-20261225/stack-compile-768-backward-symbols.md), [copy chains](profiling/hopper-20261225/stack-compile-768-chains.md) | The process-wide backward window catches off-thread work but cannot identify its autograd parent. Predates multiple fusions, indexing and optimizer changes |
| [Later 768 profiles](profiling/hopper-20261225/index-phase-windows.md) | 9718, 9723, 10007 cover 24 measured updates on eight ranks each. [10040](profiling/hopper-20261225/sampler-768-clock.md) tested sampler reuse. [Operator counters](profiling/hopper-20261225/README.md) and [48-block tests](profiling/hopper-20261225/tpf-progress.md) cover forward and backward | 10007 still has the standard optimizer. No matching complete phase, memory, worker, kernel and hardware-counter analysis for 10013/10041 or the combined kernels |

### New audit of all six local SQLite exports

I verified each SQLite checksum and joined CUDA runtime calls to **5,180,946 kernel records**. Both the kernel counts and summed durations clipped to the 30 windows matched the original exports. A kernel has a same-thread marker when its issuing API call starts inside an OpenFold3 NVTX range on that CPU thread. Recompute counts as marked. Memcpy and memset activity records are excluded here.

| Layout · rank | Arm | Summed kernel seconds | With marker, by duration | Unmarked launched by a different thread during backward, s |
|---|---|---:|---:|---:|
| 1×8 · 0 | Native | 24.45 | 67.7% | 7.75 |
| 1×8 · 0 | Compiled | 20.64 | 63.7% | 7.35 |
| 2×8 · 0 | Native | 27.28 | 73.0% | 7.24 |
| 2×8 · 8 | Native | 24.30 | 68.3% | 7.55 |
| 2×8 · 0 | Compiled | 27.69 | 74.8% | 6.87 |
| 2×8 · 8 | Compiled | 22.50 | 63.3% | 7.16 |

**45.73 of 146.86 summed kernel-seconds (31.1%) lacked a same-thread marker.** Other threads launched 43.92 s of that work during the host backward span (96.0% of the unmarked duration). Those kernels executed even though their labels were missing. Temporal overlap alone cannot identify the responsible operator. The newer 9359 trace independently found 198,615 of 198,620 backward operations issued on other threads. Carry that cross-thread accounting into the next run and add autograd lineage. Kernel durations include overlap and collective waits. These fractions describe the archived 384 traces only.

## Where the time goes

The following are exclusive **current-stream phase intervals** with sampled board activity. They include submission stalls and can overlap work on other streams. [9595](profiling/hopper-20261225/zip-wide-12-suffix-phases.md) and [10007](profiling/hopper-20261225/index-phase-windows.md) are the closest useful diagnostics here, distinct from the record runs.

| Phase | 384 · 9595 · ms / activity | 768 · 10007 · ms / activity | First question |
|---|---:|---:|---|
| Backward including replay | 1,533 / 93.5% | 4,661 / 99.0% | How much is recompute, gradient math, casts, or temporary storage? |
| PairFormer forward including recycles | 692 / 77.6% | 1,786 / 96.1% | Are short launches starving the GPU at 384? Which pipelines limit 768? |
| Sampling | 387 / 68.9% | 765 / 74.0% | Is the next launch waiting for a host read, graph boundary, or preparation? |
| Gradient sync wrapper | 350 / 85.0% | 619 / 87.0% | Who arrived late? What is the common interval and actual transfer cost? |
| Training diffusion | 108 / 60.4% | 221 / 80.9% | How do atom counts change the last rank? |
| EMA | 54 / 63.3% | 115 / 42.6% | Which costs remain after optimizer batching? |
| Transfer | 13 / 51.7% | 25 / 39.9% | Small standalone budget. Check overlap with packing before changing buffers |
| Unassigned | 133 / 73.3% | 167 / 64.6% | Resolve Python, hooks, logging, allocator and missing ranges |

**Backward is the largest compute target, sampling the largest low-activity target at 768.** In 10007 backward plus PairFormer occupied 69.0% of the 9.338 s phase window. The sampler contributed an estimated 199 ms below full activity, backward only 49 ms. Across 23 complete intervals with the latest arrival reselected, cutting backward 2%, PairFormer 5%, or sampling 10% independently projects 96.6, 97.4 or 79.8 ms earlier sync. These are alternative sensitivities.

In [9359](profiling/hopper-20261225/stack-compile-768-kernels.md) the GPU had no recorded activity for 1.778 of 10.547 s/update, including 522 ms inside sampling, 406 ms outside markers and 132 ms inside backward. A later [width check](hopper-plan.md#current-decision) puts backward attention near 1.403 s after reclassifying 108 ms. Pointwise kernels took 909 ms, GEMMs 752 ms and copies/casts 656 ms by launch attribution. These times include replay. Remeasure those costs on the newer configuration. Profiler gaps can include collection overhead.

**Most apparent synchronization time is rank imbalance.** In [10007](profiling/hopper-20261225/index-adds-768-clock.md) 463 of the mean 619 ms per rank occurred before the last rank entered. The last-entry to last-exit median was 156 ms, including local work. An 890 ms outlier on update 240 did [little to delay the next barrier](profiling/hopper-20261225/index-sync-carryover.md). The sync wrapper averaged just 146 W despite 87% activity. Optimize the late path before tuning link bandwidth.

## What would 100% activity and 700 W buy?

[NVML GPU utilization](https://docs.nvidia.com/deploy/nvidia-smi/) measures the fraction of sampled time during which at least one kernel was executing. A waiting collective, a small kernel and a large tensor-core product can all register 100%. In the [sustained H100 calibration](profiling/hopper-20261225/shape-power.md), 768-token matrix products reached about 697–699 W and elementwise add reached 570–572 W. Both reported 100% activity. The boards can use their power envelope.

I rebuilt the [scorecard](profiling/hopper-20261225/scorecard.html) and pooled its **86 endpoints**. The scorecard selects matched improvements and omits other attempts. Counts use unrounded readings and include small differences within run variability.

| Crop | Faster trials with lower activity | Lower gauge watts | Both lower | Samples at 100% and ≥630 W | Highest board average over a timed update |
|---|---:|---:|---:|---:|---:|
| 384 | 7/12 | 6/12 | 4/12 | 0 / 82,238 | 485 W |
| 768 | 15/31 | 11/31 | 10/31 | 36,703 / 522,482 (7.0%) | 615 W |

No individual board-update averaged 630 W over the 146,880 timed rank-updates in those pairs. Short peaks can fall between readings. [10013](profiling/hopper-20261225/index-optimizer-768-power.md) alone registered 100% in 77.5% of samples, yet only 5.66% of samples simultaneously reached 630 W. Batching raised counter power and lowered energy per update from 37.86 to 37.61 kJ across eight GPUs. Concurrent TPF compilation and new kernels delivered their speedup with lower mean power.

A thought experiment with the record runs gives almost the same **0.66 s/update per GPU below full activity** at both crops. Compressing every inactive interval to zero, holding active duration fixed and assuming perfect exposure, would give +20.3% throughput at 384 or +7.7% at 768. Even assigning all measured energy to active time gives only about 460 and 554 W respectively. These are sensor-based scenarios using `t × (1 − u)`, `1/u − 1` and `P/u`. Ranks overlap, gauges lag and active work can also get faster. There is no corresponding limit on kernel improvements. See the [power analysis](profiling/hopper-20261225/power-activity.md).

**Primary measures** are time to a fixed quality target, valid tokens per GPU-second and end-to-end updates per allocated GPU-hour on equivalent work. Report startup, queue fill, validation and checkpoint I/O separately, plus p50/p95/p99 step time, joules per valid token and worst-rank memory. For hardware efficiency use non-collective device busy union, exposed gaps on the critical path, SM and tensor-pipe activity, achieved throughput, HBM/L2 traffic, stalls, clocks and power-limit reasons. Separate required work, padding and recompute in any FLOP accounting. The [existing pair-block FLOP model](profiling/hopper-20261225/pair-work.md) covers only part of the workload. Full-model utilization remains unknown.

## New test of padding and load balance

[Explore the individual ranks](hopper-arrivals.html) · [Input dimensions](profiling/h100-20261223/exports/dims.json) · [384 clocks](profiling/hopper-20261225/zip-wide-12-suffix-phase-size.json) · [768 clocks](profiling/hopper-20261225/index-phase-windows.md)

Removing padded work looks attractive. In the 768 prefix, replacing every dense cubic term by its valid-length equivalent would remove 45.5% of that *term* across GPUs. But a synchronous update still waits for the last rank. For every update in these captures, at least one rank had a full crop. Holding those arrivals fixed, the maximum advance from arbitrarily accelerating shorter ranks is the time from the last full-length arrival to the last arrival overall.

| Job | Full-length draws | Full-length rank last | Shorter ranks only, upper bound | Save 100 ms on each shorter rank | Save 100 ms on each full rank |
|---|---:|---:|---:|---:|---:|
| 384 · 9594 | 626/872 | 103/109 | 4.1 ms | 3.0 ms | 92.1 ms |
| 384 · 9595 | 626/872 | 103/109 | 3.5 ms | 3.0 ms | 90.6 ms |
| 768 · 9718 | 82/192 | 23/24 | 24.5 ms | 4.2 ms | 95.5 ms |
| 768 · 9723 | 82/192 | 22/24 | 40.6 ms | 8.3 ms | 90.6 ms |
| 768 · 10007 | 82/192 | 23/24 | 17.4 ms | 4.2 ms | 95.8 ms |

Numbers are mean advances per update at gradient sync after reselecting the last rank. Each column is independent. In 10007 the entire 17.4 ms upper bound comes from update **225**, rank **4**. The 384 timing matrices include valid counts for 221–329. At 768 I inferred valid counts from S05 for 221–244 after checking all 192 atom counts against the archived compiled-loss heights. A position and count match cannot prove sample identity. Repeated profiles share schedules. The model ignores carryover and changes to contention. It excludes effects on full ranks, shared workloads, memory capacity and energy.

**Prioritize dense full-size paths.** Ragged kernels can still save energy, release memory, or let a short rank take work from a long one. Simply permuting the same eight examples across equivalent GPUs leaves the maximum workload unchanged. In an [earlier balance study](profiling/hopper-20261225/stack-rank-balance.md), waiting until the helper entered synchronization was already too late for forward results. Explore splitting independent work early only after including transfer, gradient return and stream interference.

**Separate schedule-changing hypothesis.** I reused the [height-dependent backward fit](profiling/hopper-20261225/index-backward-size.md) from five trace windows on rank 0. For each of 180 updates, take the largest modeled size component across ranks, using `34.82h + 2.014h²` ms with h in thousands of rows. In blocks of W updates, sort each rank's heights separately within each recycle count so similar sizes coincide. This preserves each rank's set of heights and their recycle classes but changes which examples share an optimizer step.

| W | Original order | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Mean maximum of this component, ms | 442.4 | 391.4 | 359.8 | 327.0 | 293.9 |
| Modeled reduction, ms | 0 | 51.0 | 82.6 | 115.4 | 148.5 |

The 32-update result merits a simulation with actual queue costs before spending GPUs. The 115 ms reduction applies only to the modeled component. It omits all other work and extrapolates beyond the calibration sizes. Exact post-crop heights may require expensive lookahead. Check preparation cost, simultaneous large-draw memory pressure, draw RNG, tails and convergence. Keep this outside the equivalent-work benchmark.

## Next experiments in execution order

**1. Measure the combined 768 configuration and profile both arms.** Reproduce 10013 and 10041 including the background receiver. Switch only the eligible width-32 attention and width-128 multiplication calls from installed TPF to the tuned builds. First pass real trial outputs through training, including a clipped and disabled-parameter case, with dispatch and gradient checks. Compare cold concurrent compilation and verified warm artifacts separately. The [transfer model](profiling/hopper-20261225/tpf-overlap-768-transfer.md) requires about 165 ms/update saved on seed 42 or 106 ms on seed 43 to clear +1% allocation throughput at previously observed outside costs. Half to full transfer would mean +0.74–2.49% over the allocation, still unmeasured. The faster code could expose new waits.

**2. Protect 384 from producer stalls.** [10061](profiling/hopper-20261225/zip-index-384-retained-waits.md) saved 14.92 s on the 173 mutually ready updates and gave back 11.42 s on seven with a late delivery. That split is descriptive. The maximum observed receiver wait was 6.00 s despite p95 below 0.1 ms. At 768, [10013](profiling/hopper-20261225/index-optimizer-768-pair.json) had 1,440/1,440 timed inputs ready. Instrument the current depth-12 worker, including queue fill and refill, decode, feature stages, collation, IPC, pinning and H2D. Focus on [rank 2 at 260/264 and rank 3 at 373/377/385/386](profiling/hopper-20261225/zip-index-384-retained-phases.md) and compare ordinary draws. Try a bounded pool preparing deterministic inputs ahead of demand with ordered delivery, immutable caching, and explicit per-draw RNG. Measure shared memory, RSS, page faults and CPU locality. More depth alone has little support. After stabilizing supply, compare compiled loss against reuse on a long job or a warm cache. The [earlier 384 estimate](profiling/hopper-20261225/zip-wide-12-suffix-phase-size.md) needed hundreds of updates to pay for compilation.

**3. Attack full-size backward and replay traffic.** First resolve the highest-cost copy and cast chains to tensors. Record strides, sizes, storage aliasing, autograd consumer, recompute status and dtype. Test direct writes in the next consumer's layout or fuse a cast, gate and residual into one pass while preserving accumulation order. Recheck which original copies survived ordered-add fusion. Profile large-atom ranks separately. [Whole atom-attention intervals](profiling/hopper-20261225/atom-attention-768-cost.md) needed roughly 53% reduction for 1% on an earlier model. Adds alone were too small. A joint attack on reductions, casts and normalization has more scope. For checkpointing, rank saved tensors by exposed recompute milliseconds per incremental GiB at peak. [Shared attention buffers](profiling/hopper-20261225/tpf-slot-share-screen.md) reached [only +1.19% in training](profiling/hopper-20261225/tpf-slot-share-768-pair.json). Recheck memory, clip behavior and the opportunity after the tuned forward gets cheaper. [Selective checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/) supplies a policy model for supported operators.

**4. Remove recurring CPU pauses and extend graph coverage selectively.** [9956](profiling/hopper-20261225/trainer-gc-768.md) observed 16 full collections over 24 updates across eight ranks, averaging 823 ms per collection. Eliminating their entire presync overlap modeled 98 ms/update, 64 ms omitting the largest. Test a coordinated bounded collection cadence at 768 against stock, include final drains, check memory growth and measure actual pauses on both arms. For sampling, cover the CPU work surrounding replay, group scalar reads and test longer fixed-shape graph segments with device-resident state. Verify all 20 steps, RNG and masks. [Prior sampler reuse](profiling/hopper-20261225/sampler-768-clock.md) left only 28–39 ms projected downstream. [A single removed wait](profiling/hopper-20261225/stack-sampler-queue.md) moved the old sampler boundary by only 0.47 ms. Kill a variant that moves the wait to the next phase.

**5. Work on communication only after remeasuring the common tail.** Separate local packing, count reductions, peer arrival, transport, averaging, EMA and optimizer. [Manual clipping](../../openfold3/projects/of3_all_atom/runner.py#L388) disables automatic DDP sync and [averaging uses per-parameter participation](../../openfold3/core/utils/grad_manager.py#L183). Reducing raw gradients as soon as a bucket fills can change the math. Test persistent flat FP32 gradient storage, batched participation handling and pipelined reductions **after** the per-sample clip coefficient is known. Compare to the already batched path. Verify zero participation, multi-microbatch accumulation, optimizer and EMA state. Time the common tail and next barrier, including packing and copies.

**6. Scale the winner.** Repeat 1×8 and 2×4 at fixed global batch before 2×8 with its own audited parent. The [early fused 768 comparison](profiling/hopper-20261225/stack16-adds-768-transfer.md) retained 98.16% of per-GPU token rate going from eight to sixteen GPUs with doubled batch. The study measured training on at most two nodes, 4×4 placement and [4×8 synthetic collectives](profiling/hopper-20261225/placement-collective-9599.json). Eleven nodes described inventory. Verify placement, rank count support, synchronized clocks and new audits before testing 4×8 and larger training. Track strong scaling at fixed work separately from weak scaling and independent trials. Extra nodes can run independent paired repeats without changing global batch.

## What to borrow from FlashAttention

[FlashAttention-3](https://papers.neurips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) is the closest hardware reference for H100. [FlashAttention-4](https://arxiv.org/abs/2603.05451) targets Blackwell. Its useful lesson is to measure what limits each pipeline stage and move work off that resource. Blackwell tensor memory and two-CTA MMA do not transfer directly to SM90. [Hopper's tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) covers TMA, asynchronous copies and cluster resources.

**Start from existing TPF.** [Triangle attention](https://arxiv.org/abs/2610.05854) has a shared pair-bias gradient across slices. The [adapter](../../scripts/openbind/turbo.py) passes mask and bias separately. A generic attention substitution must preserve both orientations, the bias gradient and the saved state. TPF already reconstructs probabilities once in backward, uses ordered reductions and retains a rounding residual. The local [forward](profiling/hopper-20261225/tpf-pv-768.json) and [backward](profiling/hopper-20261225/tpf-dkv-768.json) changes already used warpgroup products for PV and dK/dV, in addition to existing TMA and QK work. [The joint variant](profiling/hopper-20261225/tpf-joint-768.json) added shared statistics and scratch layout changes. Repeating that experiment is unlikely to unlock a new factor of two.

| Hypothesis | Evidence to collect first | Experiment and rejection rule |
|---|---|---|
| TMA or WGMMA dependencies limit throughput | On the **new** binary measure eligible warps, scoreboard and barrier stalls, tensor-pipe use, shared traffic, registers, spill loads and achieved residency | Overlap a next-tile load and QK with current softmax/PV or backward reduction. Sweep one extra pipeline stage and a producer/consumer warp split. Reject if residency or full-call time regresses |
| Exponentials or rescaling serialize forward | Count max changes per tile and entire warp group, inspect special-function pressure and instruction mix | Test skipping identity rescaling when the max is unchanged. Measure divergence and all-masked rows. Only then try [FA4 thresholded rescaling or mixed exponential evaluation](https://arxiv.org/html/2603.05451v1). Treat altered rounding as a numerical experiment |
| Bias and query reductions dominate backward | Time leaf, partial-buffer stores, final reductions and layout conversion separately at head widths 16 and 32 | Test tile ownership or staged ordered partial reductions with fewer round trips. Preserve reduction order, output compensation and mask semantics. Check dQ/dK/dV/dBias and parameter gradients with actual incoming gradients |
| Faster libraries can replace custom code | [Archived runtime](turbopairformer.md) used Torch 2.10.0+cu128, cuEq 0.10.0 and TPF 0.1.3.post1 | Benchmark a separate compatible runtime with old and new paths. [NVIDIA's 0.14 release notes](https://docs.nvidia.com/cuda/cuequivariance/changelog.html) restrict training shapes and warn that mixed autocast with FP32 weights can fall back. Verify dispatch before attributing a win |
| FP8 helps select matrix products | Demonstrate compute limits and include activation scaling, conversion, saved state and replay bytes | Test a fused producer for one large eligible linear map. Monitor saturation and gradient error. Defer standalone casts, global FP8 and changes to sensitive reductions |

The [old width-32 census](profiling/hopper-20261225/tpf-joint-impact-768.json) contained 63,856 forwards including replay and 18,720 backwards over 180 updates. If those frequencies survive, 1% at 9.149 s requires about **255 μs per forward** if forward alone changes or **871 μs per backward** if backward alone changes, before overhead. Use the entire operation including layout and saved buffers in the benchmark. A [prior efficient SDPA trial](profiling/hopper-20261225/bias-sdpa-upstream-768-rejected.json) was faster but failed real-gradient checks. Exclude that variant.

## How to tell when the next profile is complete

1. **Match the real candidate.** Record the effective patch, build digests, runtime, placement, data and checkpoint hashes, rank schedule, precision, actual dispatch, fallbacks, optimizer, receiver and clip settings. Keep separate clean and instrumented replays. Budget about **38.4 ms at 384 or 90.6 ms at 768** for a 1% steady throughput gain (`time / 101`). Include 201–400, startup and teardown when judging allocation benefit.
2. **Lightweight clocks on every rank, every update.** Mark producer start/ready, ordered queue release, host request, transfer, GPU events on each stream, recycle count, full forward, loss, backward, clip, collective entries/exits, step, EMA, GC and logging. Record input sizes, CPU runnable versus blocked time, allocation retries and memory peaks. Correlate clocks with uncertainty across hosts. Separate launch latency, device execution, actual starvation and overlap. Keep an uninstrumented control to quantify observer impact.
3. **Select detailed replays from those clocks.** Include a typical and slow update for each recycle count, large and small atom counts, clipping, late inputs and checkpoint I/O. Start with 233–237 and 240–244 at 768 and 260–264, 373–377 and 385–386 at 384, then extend where new tails occur. Include a guard on each side. Rotate Nsight Systems across the measured straggler and an early peer, add a short simultaneous all-rank capture to verify ordering. Keep graph nodes visible. Do not assume rank zero is representative.
4. **Join forward, replay and true backward.** Extend [the existing labels](../../scripts/openbind/profiling/trace_rank.py#L138) with block index, operator, orientation, shape, provider and a replay ID. Use an explicit checkpoint recompute context. In separate short captures use [autograd sequence and stashed sequence IDs](https://docs.pytorch.org/docs/stable/autograd.html) with thread provenance, plus CUDA correlation IDs to link launches. Instrument custom backward functions directly where compilation obscures lineage. Keep hooks outside compiled regions and check graph breaks. Use a targeted PyTorch shape/stack or allocator capture separately. Export after the timed region. Verify against CUPTI totals and report unmatched records and time explicitly.
5. **Account for device time without double counting.** For each device and interval, partition wall time into no recorded activity, NCCL alone, non-NCCL alone and simultaneous activity. Break out copies and fills within those categories. For every large gap inspect the preceding dependency, next runnable operation, CPU launch, device queue, GC and peer arrival. Rank by time exposed at the next barrier. A proposed acceptance criterion is ≥95% of non-NCCL kernel duration assigned to a named operation and pass, with every remaining large gap or unknown region listed and the ten largest individually reviewed.
6. **Measure hardware limits separately.** On supported workers sample [DCGM profiling fields](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html) in a compatible pass. Replay representative calls under [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) with cache and clock policy recorded. Include memory throughput, tensor and scalar pipes, achieved occupancy, warp stalls, instruction mix, bank conflicts and spills. Time ordinary calls outside profiler replay. Compare with measured same-shape ceilings on the same board.
7. **Require replicated speed and quality.** Counterbalance control/trial order within each training seed on the same boards, use multiple independent pairs, and report block variation and failed runs. The existing two-seed trials confounded order with seed. Check real outputs, loss components, gradients, participation, clipping, optimizer, EMA, restart and peak memory. [Concurrent TPF disagreed on clipping 10 times in 3,200 draws](profiling/hopper-20261225/tpf-overlap-seed43-768-clip.md). A four-target checkpoint panel is a regression screen. Before promotion use independent training seeds, longer trajectories, a larger validation panel and a predeclared quality tolerance based on repeated controls.

### Reproduce this audit

Run from the repository root with Python 3.12. The first command omits the private trace pass. The second reads the six local SQLite exports in immutable read-only mode and includes aggregated attribution. No remote access is needed.

```bash
python3 -BS -m scripts.openbind.profiling.hopper_headroom
python3 -BS -m scripts.openbind.profiling.hopper_headroom --raw > /tmp/hopper-audit.json
cmp /tmp/hopper-audit.json docs/research/hopper-headroom.json
python3 -BS -m unittest scripts.openbind.profiling.test_hopper_headroom
```

[Audit code](../../scripts/openbind/profiling/hopper_headroom.py) · [Tests](../../scripts/openbind/profiling/test_hopper_headroom.py) · [Original experiment guide](../../scripts/openbind/profiling/RERUN.md). The aggregate export excludes endpoints, paths to private stages, raw trace content and user data.
