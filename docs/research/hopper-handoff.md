# OpenFold3 on H100 · next profiling session

[December 28 results](hopper-execution.md) · [Timing explorer](hopper-timing.html) · [Decision log](hopper-execution.md#decisions-against-the-original-plan) · [Numeric reports](profiling/hopper-20261228/)

**Start by finding where two runs from the same state first disagree.** Then test direct projection-gradient stores in training and measure how much recomputation can be removed within the memory budget. Keep each change independently switchable and use fresh, uninstrumented runs to decide whether it helped.

Work on `profiling/h100-20261223`. The [results commit](https://github.com/hazirliver/openfold-3-abl/commit/e4582c9ef4bf5b52cc5525780f46c0e077667bf9) contains the experiment code and reports. Production settings and the 700 W cap are unchanged. The fastest run remains experimental.

## Resume without disturbing the workspace

The original workspace has a pinned `main` with untracked research files. Leave those in place. From that workspace, use Bash and a separate worktree for the profiling branch. If already on the branch, skip the first three commands.

```bash
work="$(mktemp -d)/profiling"
git worktree add "$work" profiling/h100-20261223
cd "$work"
git status --short --branch
python3 -BS -m unittest scripts.openbind.profiling.test_{campaign_summary,height_tail,training_drift,latency_quality,hopper_timing,hopper_headroom}
python3 -BS -m scripts.openbind.profiling.hopper_timing --check
```

Those 26 tests run on a CPU. For the [full suite](hopper-execution.md#full-local-test-suite) and launcher rehearsals, [prepare a separate replay checkout](hopper-execution.md#reproduction) at `3fa4cbbd` with the verified suite extracted last. The launcher checks the Git revision and helper bytes. All 107 tests passed in that environment. Preserve the checks when adding new experiment variants.

The original workspace also has an optional, ignored `snapshots/openfold3-hopper-20261228-followup/RESUME.md`. Its verification script reproduces 16 reports from saved numeric inputs. Raw traces and checkpoints are separate private artifacts. Keep local access details and run directories out of Git.

## What to beat

[Matched 768-token runs](profiling/hopper-20261228/live.json) on eight H100s resumed seed 42 at update 200. Warmup covers 201–220. Steady measurement covers 221–400, including input waits. The full allocation charges setup through teardown. All arms matched 1,600 draws across ranks.

| Job and cumulative change | Steady s/update | Steady valid tokens/s | Allocation s | Allocation valid tokens/s |
|---|---:|---:|---:|---:|
| 10321 installed | 9.167 | 491.46 | 2,149 | 419.51 |
| 10320 tuned attention and multiplication | 8.868 | 508.03 | 2,101 | 429.10 |
| 10397 sampler transformer graph and post-clip buffer | 8.700 | 517.83 | 2,067 | 436.15 |
| 10615 fused BF16 gate | 8.592 | 524.33 | 2,051 | 439.56 |

10615 won all twelve 15-update blocks against each earlier control, with one timing seed. Relative to installed, it gained **6.69% steady, 4.78% over the allocation and 4.86% per measured GPU joule**. Peak allocation was 50.77 GiB. GPU activity averaged 94.0% and power 523 W. Of 6,159 samples, 4,819 showed 100% activity and none reached 700 W. Collective waits and repeated computation count as active.

Only the [tuned operators](hopper-execution.md#clean-training-results) have paired timing on seeds 42 and 43. Pooled gains were 2.89% steady and 1.69% over the allocation. The full combination still needs independent repeats.

**Proposed stretch goal** — gain another 10% in valid tokens per allocated second at fixed work. That would take 2,051 s down to about 1,865 s. A separate 10% steady gain would require about 576.76 valid tokens/s or 7.81 s/update, saving 781 ms. Even a 1% gain requires saving about 20 allocation seconds or 85 ms/update in the respective windows. Use these budgets to rank experiments.

## First batch · isolate the gradient spikes

[Drift report](profiling/hopper-20261228/drift.json) · [Component reader](../../scripts/openbind/profiling/training_drift.py) · [Live checks](../../scripts/openbind/profiling/live_gate.py) · [Checkpoint screen](hopper-execution.md#checkpoint-regression-screen)

- Rank 3 at update 371 had a pre-clip norm of **359.38** in 10615, 0.90 in 10397 and 1.02 in the instrumented repeat 10716. Rank 6 at 303 reached **166.56** in 10716 and 0.97 in 10615. The repeats differed in placement and instrumentation.
- Seven clip decisions changed between 10615 and installed. First-update gate checks matched 1,152 activations and 384 gradient comparisons. The 800 graph and 160 post-clip comparisons passed. Those checks leave late updates open. Even same-build diagnostic runs differed at update 201, before the first graph replay at 202.
- [Evaluation 10889](profiling/hopper-20261228/quality-live_gate.json) covered four targets and five evaluation seeds. Installed → 10615 selection fell from 0.888647 to 0.888429 and RMSD rose from 1.00980 to 1.01933. The cause and long-run effect are unknown.

1. First repeat unchanged software on identical boards with the same parent, rank mapping and observer settings. Compare update 201 per rank. Check input fingerprints, RNG state, active heads, component losses and gradients before clipping. Establish repeat variability before assigning a cause.
2. Check whether exact pre-update states exist. If missing, capture them on a diagnostic repeat before 303 and 371, including the optimizer, EMA, sampler state and rank RNGs. Verify a restored control against uninterrupted execution. Label new captures as new trajectories.
3. Replay identical inputs and incoming gradients through reference and candidate, toggling one of gate, graph or reduction at a time. Locate the first divergent component and parameter group. Test the reader against missing ranks and mismatched draws. Report any unexplained spike before advancing a candidate.

## Performance experiments in order

Direct stores provide a small, measurable test of whether a stack improvement survives full training. Even if the entire 44.66 ms transfers, steady throughput would rise by only about 0.5%. Pursue the larger opportunity by measuring which recompute and backward kernels actually delay the last rank. Adding kernel durations to rank skew would double-count some of the same time.

| Batch | Why it is worth testing | What would count as a win |
|---|---|---|
| 1. [Direct gradient stores](../../scripts/openbind/profiling/projection_store.py) | [10515](profiling/hopper-20261228/direct-gate.json) saved **44.66 ms** incrementally over the gate in 12/12 synthetic stack rounds. Separate checks removed 288 inverse-layout copies. 10615 used neither direct stores nor split dQ. | Extend the [live launcher](../../scripts/openbind/profiling/live_gate_stage.py) in isolation. Keep ordered dQ and guard shape, stride, dtype and the 56-leaf plan. Check dispatch on the autograd worker, masks, gradients, RNG and fallback. Measure the incremental full-update effect. |
| 2. Selective checkpointing | [10716](profiling/hopper-20261228/profile.json) averaged **1,223 ms** of recompute kernels per captured rank-update. Pairformer contributed 654 ms, training diffusion 187 ms and auxiliary heads 182 ms. [Retaining three blocks](hopper-execution.md#retaining-activations-at-768) cost 18.25 GiB extra for 57.68 ms saved in isolation. | Trace storage aliases and lifetimes across forward, recompute and backward. Test retaining one final block first, including the largest atom counts. Rank smaller saved tensors by exposed time saved per extra peak GiB. Verify gradients, dropout RNG, peak reserved memory and allocator retries. |
| 3. Backward and rank imbalance | Named backward outside recompute averaged **3,148 ms**, including 875 ms of triangle attention. The last rank arrived a mean 270 ms after the penultimate rank. These windows can overlap. | Trace the critical rank across consecutive updates. Attribute stalls to work shape, launch delays or dependencies. For a hot attention call, measure memory traffic, tensor-core issue and stalls before testing a new overlap schedule. Verify ordered reductions and all-masked rows. |

## Profiling boundaries and stopping rules

The [trace audit](hopper-execution.md#profiling-the-fastest-combination) covered 32 Nsight Systems exports, 126 complete rank-updates, 14,004,062 kernels and 284 gaps of at least 100 ms. Lightweight clocks cover all 200 updates. The latest all-rank shape windows cover 304–307 with guards at 303 and 308. The 99.54% direct attribution applies to non-NCCL kernel duration in that 10716 window. Nsight Compute covered an isolated call. Full kernel coverage of all updates, both crop sizes and multiple hosts remains open.

Use [integrated_profile.py](../../scripts/openbind/profiling/integrated_profile.py) and [allrank_report.py](../../scripts/openbind/profiling/allrank_report.py) for a new matched pair. Keep shape collection separate from clean timing. Inspect gaps against peer slack at the current **and next** synchronization. All ten longest [Adam gaps](hopper-execution.md#final-gap-and-gradient-checks) had zero isolated effect on the next sync. A shorter synchronization tail also disappeared by callback completion.

Deprioritize the tested third TMA slot, producer warp, split dQ, FP8 substitution and 2 GiB archive cache. Revisit only with a changed hypothesis. At 384 tokens, [input delivery](hopper-execution.md#producer-stalls-at-384) still needs restart-safe parallel preparation without a serial RNG recording pass.

For each batch record the hypothesis, exact revisions and plan hashes, paired controls, peak memory, full allocation rate, steady rate, energy, quality and a keep or discard decision. Counterbalance run order within each training seed. Set quality tolerances from repeated controls before the final comparison. Require longer trajectories, broader evaluation and a verified restart before promotion. Qualify one node first, then compare two nodes at fixed total work before changing global batch size.
