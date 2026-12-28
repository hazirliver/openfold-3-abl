# OpenFold3 on H100 · December 28 experiments

[Inspect clean timing, device intervals and gaps](hopper-timing.html) · [Original audit and hypotheses](hopper-headroom.md) · [Experiment code](../../scripts/openbind/profiling/) · [Receipts](profiling/hopper-20261228/)

These experiments keep the published checkout at `3fa4cbbd` and use isolated copies of the research patches. Training defaults, cluster configuration and the 700 W board limit stay unchanged. The main decision metric is valid tokens per second on the full allocation. Steady throughput, energy per valid token, replay verification and quality are separate checks.

**Best measured speed.** With tuned attention and multiplication, transformer graph replay, persistent post-clip reduction and a fused BF16 gate, seed 42 reached **524.33 valid tokens/s**. That is **+6.69% steady, +4.78% over the allocation and +4.86% per measured GPU joule** relative to installed kernels. This combination ran once for timing. The two-seed evidence covers the tuned operators alone and gives **+1.69% over the allocation**. Changes in clipping, a large pre-clip gradient spike and the limited quality evidence rule out a production recommendation from this study.

[Quality and drift](#checkpoint-regression-screen) · [Input supply at 384](#producer-stalls-at-384) · [Forward and recompute](#forward-and-recompute) · [Backward](#true-backward-and-launch-attribution) · [All-rank gaps](#which-gaps-could-delay-a-whole-update) · [Decisions and open work](#decisions-against-the-original-plan)

## Graph replay and post-clip reduction in training

[Integrated trial](profiling/hopper-20261228/integrated.json) · [Implementation](../../scripts/openbind/profiling/latency_trial.py) · [Launcher](../../scripts/openbind/profiling/latency_stage.py)

Job 10397 resumed the same seed-42 workload on the same eight GPUs as 10320 and 10321. It kept the tuned kernels, captured the sampler's transformer and reduced one persistent FP32 buffer after clipping. The comparisons use the earlier controls, with one additional trial and no concurrent control. All 12 consecutive 15-update blocks improved against each control. They share a single trajectory.

| Job | Steady s/update | Steady valid tokens/s | Allocation s | Allocation valid tokens/s | Mean active | Mean W |
|---|---:|---:|---:|---:|---:|---:|
| 10321 installed | 9.167 | 491.46 | 2,149 | 419.51 | 92.85% | 516.10 |
| 10320 tuned | 8.868 | 508.03 | 2,101 | 429.10 | 93.11% | 515.35 |
| 10397 tuned, graph and reduction | 8.700 | 517.83 | 2,067 | 436.15 | 93.78% | 518.00 |
| 10615 same, plus BF16 gate | **8.592** | **524.33** | **2,051** | **439.56** | 94.00% | 523.13 |

Relative to installed, job 10397 saved 466.8 ms per steady update and 82 allocation seconds. Steady throughput rose 5.37% and valid tokens per measured GPU joule rose 4.05%. The incremental improvement over tuned was 167.7 ms per steady update (78.3–329.6 ms per update across blocks), +1.93% steady, +1.64% over the allocation and +0.15% per joule. The allocation includes 9.23 s of exposed compilation. All 1,440 steady inputs were ready. Peak allocation rose from 49.08 to 50.77 GiB, including a persistent buffer of 1.37 GiB. Of 6,239 timed readings, 4,863 reported 100% active, 242 combined 100% with at least 630 W and none reached 700 W.

All 31,840 scheduled transformer replays ran. The 800 warmup comparisons on updates 202–206 matched eager output bytes. The first 20 updates on all ranks produced 160 bitwise gradient comparisons against the incumbent post-clip reduction, including 15 with partial participation. These checks use the same incoming data. The complete runs diverged, with six different clip decisions in 1,600 rank-updates against each control and mean loss 1.213103 for the trial. Replaying the transformer leaves the outer sampler and its randomness outside the graph.

### Did the BF16 gate transfer to training

[Training receipt](profiling/hopper-20261228/live.json) · [Gate checks](../../scripts/openbind/profiling/live_gate.py) · [Isolated launcher](../../scripts/openbind/profiling/live_gate_stage.py)

Job 10615 added the revised BF16 gate to the 48 trunk pair transitions in 10397 on the same boards. Direct projection-gradient writes and split dQ remained off. It saved another **107.94 ms/update** (37.75–241.22 ms across 12 blocks), +1.26% steady and +0.78% on the allocation. The trial beat each of the three earlier controls in all 12 blocks. The total saving versus installed was 574.75 ms per steady update and **98 seconds in the allocation**, equal to 784 H100-seconds. Compilation remained exposed for 17.45 seconds.

The reader verified 263,808 gate forwards including recomputation and 76,800 backwards. On the first update, 1,152 gate activation checks and 384 checks of both input derivatives against the incoming training gradients matched byte for byte. It also verified 31,840 graph replays, 800 eager comparisons and 160 post-clip comparisons. Peak allocation was 50.77 GiB and all steady inputs were ready. Of 6,159 readings, 4,819 showed 100% activity, 383 combined that with at least 630 W and none reached 700 W.

**Clipping requires investigation.** Seven of 1,600 clip decisions differed from installed and seven differed from 10397. On rank 3 at 371, the pre-clip norm was **359.38** against 0.90 for 10397. Its rank loss was 0.95145 against 0.94843. The diffusion component moved 0.93756 → 0.94051, scaled distogram 0.01052 → 0.01058 and confidence rounded to 0.00035 for both. The new run's neighboring norms were 2.64 and 0.69. No nonfinite update was observed. The gate derivative checks cover the first update only. The [component record](profiling/hopper-20261228/drift.json) reports the surrounding two updates on both sides of each pair's largest norm discrepancy. Replaying this draw from a matched pre-update state and comparing component gradients before clipping would help locate the spike.

### How much of the sampler saving survived the next boundary

[Crossover records](profiling/hopper-20261228/crossover.json) · [Schedule](../../scripts/openbind/profiling/sampler_switch.py) · [Analysis](../../scripts/openbind/profiling/campaign_summary.py)

Jobs 10337 and 10338 assigned graph and eager in complementary order on all eight ranks with ten of each per 20-update block. Mean sampler times fell from 760.8 to 615.0 ms with installed kernels and 762.3 to 618.2 ms with tuned kernels. Each update first subtracts its corresponding earlier clean time for the same kernel build and draw. The difference of those changes between the eager and graph arms saved **111.5 ms** on average, with a median of 111.3 ms, 134 of 180 favorable updates and eight of nine favorable blocks. Block means ranged from −64.7 to +248.4 ms. The two treatment groups contain different samples within an arm, so their raw step means can be misleading. The crossover used a different host from the clean pair. It estimates how much improvement persisted to the update boundary. It does not isolate every downstream wait or replace the full training measurement.

## Clean training results

**The combined kernels saved 93.08 s in 360 steady updates.** Including startup, warmup and shutdown in the Slurm job clocks, they saved 72 seconds across the two runs, or 576 H100-seconds. The comparison uses identical valid-token counts on the same boards within each pair. Queueing before allocation and separate evaluation jobs are excluded.

| Training seed | Installed → tuned, s/update | Valid tokens/s | Steady gain | Allocation gain | More valid tokens/J | Clip changes |
|---|---:|---:|---:|---:|---:|---:|
| [42](profiling/hopper-20261228/seed42.json) | 9.167 → 8.868 | 491.46 → 508.03 | +3.37% | +2.28% | +3.90% | 6/1,600 |
| [43](profiling/hopper-20261228/seed43.json) | 9.236 → 9.018 | 493.59 → 505.52 | +2.42% | +1.12% | +3.62% | 7/1,600 |
| Pooled | 9.202 → 8.943 | 492.53 → 506.76 | **+2.89%** | **+1.69%** | **+3.76%** | **13/3,200** |

Pooled rates divide totals. Steady work was 1,631,544 valid tokens against 3,312.61 and 3,219.53 s, with 13.75 and 13.25 MJ of measured GPU energy. All 1,815,072 tokens over 4,324 and 4,252 allocation seconds give 419.77 → 426.87 valid tokens/s. Residual exposed build times were 13.60 and 17.47 s. All 24 within-run blocks favored tuning. Savings spanned 202–382 ms/update on seed 42 and 71–374 ms/update on seed 43. All timed inputs were ready. Maximum allocated memory matched within each pair at 49.08 and 49.76 GiB.

Each pair matched 1,600 samples and rank heights, 200 learning rates, 51,200 compiled calls per arm, the optimizer and execution plan, and eight endpoint replay records. These checks establish the workload. The trajectories differ. Mean losses were 1.21310 → 1.21309 and 1.20360 → 1.20417. Thirteen clip decisions changed across the two seeds. Keep the experimental switch out of production defaults.

### Checkpoint regression screen

The [seed 42](profiling/hopper-20261228/quality42.json) and [seed 43](profiling/hopper-20261228/quality43.json) panels used jobs 10395 and 10429. Each compared two EMA checkpoints at update 400 using four targets, five paired evaluation seeds and five rollouts per target under the archived evaluator. Selection is higher-is-better and RMSD is lower-is-better. Each mean gives the same weight to every evaluation seed.

| Training seed | Installed → tuned selection | Selection change | Evaluation seeds with higher selection | Installed → tuned RMSD |
|---|---:|---:|---:|---:|
| 42 | 0.888647 → 0.888563 | −0.000084 | 2/5 | 1.00980 → 1.00754 |
| 43 | 0.888382 → 0.888110 | −0.000272 | 1/5 | 1.00964 → 1.01014 |

Both selection means decreased. Omitting one evaluation seed at a time moves the mean difference through zero on both panels, spanning −0.000266 to +0.000177 and −0.001331 to +0.000548. RMSD improved on one training seed and worsened on the other. The ten paired evaluations reuse four targets and just two training trajectories. This evidence cannot establish quality equivalence. The independent seed-43 launcher initially refused the new receiver field during preflight. Its [updated check](../../scripts/openbind/profiling/combined_quality.py) requires the background receiver and optimizer prefix 10110 in the training plan.

**The integrated run warrants extra caution.** [Job 10540](profiling/hopper-20261228/quality-integrated.json) scored checkpoint 10397 on the same four targets and five evaluation seeds. Selection was **0.887126**, down 0.001521 from installed and 0.001437 from tuned. Only two of five paired evaluations improved against either control. Leaving out any one seed still gives a decrease, ranging from −0.002343 to −0.000077 against installed. RMSD improved to **1.00508**. A repeat of training with unchanged code on the same boards and a broader evaluation panel are needed to interpret this difference.

[Job 10889](profiling/hopper-20261228/quality-live_gate.json) evaluated the fastest timed run, 10615. Selection was **0.888429**, 0.000218 below installed, 0.000134 below tuned and 0.001303 above 10397. It beat installed on two of five evaluation seeds. The leave-one-out mean change versus installed spans −0.000824 to +0.000269. RMSD rose from 1.00980 to **1.01933**. The trial has both a numerical warning in training and a worse mean RMSD on this panel. The observations do not establish a causal connection.

### When trajectories first differ

[Component comparisons](profiling/hopper-20261228/drift.json) · [Reader](../../scripts/openbind/profiling/training_drift.py)

The reader compares all 1,600 rank-updates per arm including warmup. It checks the crop hash, draw, token count, recycle schedule, learning rate and head participation within each seed before comparing numerical values. It checks every total loss and gradient norm against the independent run readback. Missing confidence components are excluded on both sides. There were 1,455 paired observations of those components in the seed-42 clean pair.

| Control → trial | Largest absolute loss difference at 201 | Mean absolute rank loss difference over 200 updates | Clip differences |
|---|---:|---:|---:|
| 10321 → 10320, installed → tuned | 0.000043 | 0.005437 | 6 |
| 10326 → 10327, second seed | 0.000069 | 0.005043 | 7 |
| 10321 → 10325, installed → installed with clocks | 0.000042 | 0.005440 | 7 |
| 10320 → 10324, tuned → tuned with clocks | 0.000039 | 0.005582 | 6 |
| 10320 → 10412, tuned → tuned with shapes | 0.000043 | 0.005445 | 11 |
| 10320 → 10397, tuned → integrated | 0.000058 | 0.004583 | 6 |
| 10397 → 10615, integrated → BF16 gate | 0.000022 | 0.005081 | 7 |

At step 201 the distogram component agreed on every rank in the comparisons in the table. The diffusion and confidence components already differed on all eight ranks. For 10397 this occurs before the first sampler replay at 202 and before its first post-clip reduction could affect weights. In the separate 10716 profile, even the first distogram differed on one rank by 0.000268 from both 10412 and 10615. Later differences can have many causes. Same-build diagnostic runs also diverge and involve different placements and instrumentation. They cannot quantify the clean repeat distribution or assign the selection drop to a particular optimization.

### Activity and power

| Run | Mean GPU active | Mean board W | 100% samples | 100% and ≥630 W | ≥700 W |
|---|---:|---:|---:|---:|---:|
| 42 installed | 92.85% | 516.10 | 5,106/6,571 | 399 | 0 |
| 42 tuned | 93.11% | 515.35 | 5,000/6,360 | 283 | 0 |
| 43 installed | 92.62% | 523.29 | 5,090/6,623 | 849 | 0 |
| 43 tuned | 91.54% | 516.23 | 4,881/6,464 | 698 | 0 |

The 700 W limit was unchanged. No sample in these four timed windows reached it. Short excursions could fall between readings. In seed 42 tuned, the zero-recycle group averaged 91.6% and 499 W. Three recycles averaged 94.4% and 536 W. The work mix matters. An active sample can include waiting collectives and low-occupancy kernels. Seed 43 completed more useful work per second and joule despite lower activity. Use elapsed and energy measurements to judge additional changes.

## Design

Each single-node training pair uses eight H100s on the same host. Each arm resumes from update 200, runs 20 warmup updates and measures 221–400. A dependent job runs the second arm after success of the first. Wall time is the maximum of the eight cumulative rank times over the window. Fifteen-update blocks show variation within a run. They share samples, hardware and state and cannot establish independent replication.

| Workload | First job | Second job | Measurement |
|---|---|---|---|
| 768 seed 42 | 10320 tuned | 10321 installed | Clean timing and board telemetry |
| 768 seed 43 | 10326 installed | 10327 tuned | Clean timing from the independent seed-43 parent |
| 768 seed 42 | 10324 tuned | 10325 installed | Phase clocks on every update plus bounded Nsight Systems captures |
| 768 seed 42 | 10337 tuned | 10338 installed | Complementary sampler treatments |
| 768 seed 42 | 10397 integrated | — | Transformer graph and persistent post-clip buffer |
| 768 seed 42 | 10412 tuned | — | All-rank shapes, separate from clean timing |
| 768 seed 42 | 10615 integrated with BF16 gate | — | Live activation and gradient checks followed by steady timing |
| 768 seed 42 | 10716 integrated with BF16 gate | — | Separate all-rank capture and scheduler clocks |
| 384 seed 42 | 10322 control | 10323 indexed | Input pipeline clocks on every draw |
| 768 saved attention call | 10328 | Same GPU | CUDA event timing, then separate Nsight Compute replay |

**768.** Both arms include the 10013 background receiver, ordered additions, grouped indexing and optimizer path. Both use the 8399 runtime. The trial changes eligible width-32 attention and width-128 multiplication with a concurrent cold build and dispatch receipts. [10110](profiling/hopper-20261225/tpf-optimizer-768-prefix.json) is the prior prefix gate. Order and seed remain confounded across the two clean pairs. The instrumented pair is excluded from throughput and quality decisions.

**384.** Both arms retain the last 16 Pairformer blocks and use depth 12, scheduled collection and the same receiver. The [probe](../../scripts/openbind/profiling/delivery_probe.py) measures the producer and receiver independently. The [reader](../../scripts/openbind/profiling/delivery_report.py) checks ordinal, submission, completion and consumption times against the original delivery receipts. A one-worker simulation must reconstruct every readiness timestamp exactly. A two-worker scenario preserves submission and request times, service time for each draw and ordered delivery. It ignores extra contention, state dependencies and the effect of faster steps on later requests.

**Profiler windows.** Update labels in [the reader](../../scripts/openbind/profiling/timeline_sql.py) denote the interval from that EMA entry to the following one. The metrics callback advances the counter before the module applies the preceding update’s EMA. The following forward and backward therefore belong to the interval’s own update label. The all-rank intervals begin at EMA 232 and 233. Rank 0 extends to EMA 238 and rank 3 to EMA 245. Rank 3 has additional autograd shape tracing in update 233. Its overhead can delay every rank. Device intervals use the union over every recorded stream, partitioned into idle, NCCL alone, other work alone and simultaneous activity. A gap is classified against the *next* launch. A launch that enters during a gap can explain at most part of the gap. Garbage collection, CPU scheduling, synchronization and other work may contribute. Launch-thread ranges, autograd lineage and host-thread enclosure are separate evidence.

## Reproduction

The [offline checks](#offline-checks) run on the profiling branch. Full rehearsals and the broader test suite require the exact base revision and the historical helper files. The preflight rejects a different HEAD by design. From a checkout of the profiling branch with full history, use Bash to create a disposable replay tree. Copy the branch tools and receipts first. Extracting the verified suite last restores the measured launcher while retaining the December 28 additions.

```bash
set -euo pipefail
study="$PWD/docs/research/openfold3-hopper-suite.zip"
replay="$(mktemp -d)/replay"
git clone -q --no-hardlinks --no-checkout . "$replay"
git -C "$replay" checkout -q --detach 3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569
git archive HEAD docs/research scripts/openbind | tar -x -C "$replay"
cd "$replay"
python3 -B -m zipfile -e "$study" .
sha256sum --quiet --check openfold3-suite.sha256
```

From that replay tree, these launch commands with no flags only rehearse locally. Use the existing pilot environment and a free worker for cluster work. Preserve the plan, manifest, job ledger, ranks and monitor receipts together. No credentials or raw training traces belong in this directory.

```bash
python3 -BS -m scripts.openbind.profiling.combined_768 worker-6
python3 -BS -m scripts.openbind.profiling.combined_seed43 dry worker-9
python3 -BS -m scripts.openbind.profiling.timeline_768 worker-8
python3 -BS -m scripts.openbind.profiling.allrank_stage worker-3
python3 -BS -m scripts.openbind.profiling.latency_stage worker-6
python3 -BS -m scripts.openbind.profiling.live_gate_stage worker-6
python3 -BS -m scripts.openbind.profiling.integrated_profile worker-3
python3 -BS -m scripts.openbind.profiling.delivery_stage worker-7
python3 -BS -m scripts.openbind.profiling.joint_counters worker-10
```

The [combined reader](../../scripts/openbind/profiling/combined_report.py) takes the installed job ID, tuned job ID and expected plan SHA-256 in that order, independent of launch order. Run it from the private campaign root with the staged candidate source on the Python path. The [panel builder](../../scripts/openbind/profiling/combined_quality.py) requires a clean pair. The abbreviated four-target panel is a regression screen. A promotion decision also needs longer runs, independent repeats, restart checks and an agreed quality tolerance.

### Offline checks

For a fast offline check of the public comparisons, run the following from the profiling branch or the prepared replay tree. The integrated control test reconstructs both comparisons. The pooled check independently recovers the token denominators and combines elapsed times and energy. The timing check verifies the interactive data against the numeric summaries.

```bash
python3 -BS -m unittest \
    scripts.openbind.profiling.test_campaign_summary \
    scripts.openbind.profiling.test_height_tail \
    scripts.openbind.profiling.test_training_drift \
    scripts.openbind.profiling.test_latency_quality \
    scripts.openbind.profiling.test_hopper_timing
python3 -BS -m scripts.openbind.profiling.hopper_timing --check
```

### Full local test suite

Use the [prepared replay tree](#reproduction), Bash and the project's CPU test environment with PyTorch. This includes multiprocess Gloo and forkserver checks, temporary local sockets, staging and dry runs. It allocates no GPUs.

```bash
checks=(
    combined_768 combined_seed43 combined_quality combined_report
    delivery_probe delivery_report timeline_sql training_timeline
    index_optimizer_clip ordered_cpu flat_postclip sampler_switch
    campaign_summary flat_bench hopper_headroom latency_stage delivery_clocks
    direct_layout rescale_probe layout_stack allrank reorder_screen
    gate_bench hopper_timing latency_quality tpf_pipeline triangle_census
    cache_screen live_gate height_tail training_drift paced_delivery
)
python -B -m unittest "${checks[@]/#/scripts.openbind.profiling.test_}"
```

To rebuild the private analysis, keep the checked run readbacks in one directory. The [campaign reducer](../../scripts/openbind/profiling/campaign_summary.py) uses Slurm elapsed seconds and calculates energy only over the timed window. For each shape diagnostic run [timeline_sql](../../scripts/openbind/profiling/timeline_sql.py) with `--shapes` and [timeline_blocks](../../scripts/openbind/profiling/timeline_blocks.py) on the attempt directory after all eight exports finish. Pass the checked `combined_report --shapes` output, the JSON Lines from the first reader and the ownership JSON from the second to [allrank_report](../../scripts/openbind/profiling/allrank_report.py). The component reader additionally verifies the private crop schedule on the controller. The commands below use the public job numbers. They do not launch Slurm jobs.

```bash
python3 -BS -m scripts.openbind.profiling.campaign_summary "$READBACKS" pair768 --elapsed 10320 2101 10321 2149
python3 -BS -m scripts.openbind.profiling.campaign_summary "$READBACKS" pair43 --elapsed 10326 2175 10327 2151
python3 -BS -m scripts.openbind.profiling.campaign_summary "$READBACKS" pairClock --elapsed 10325 2357 10324 2268
python3 -BS -m scripts.openbind.profiling.campaign_summary "$READBACKS" pairSwitch --elapsed 10337 2080 10338 2129
python3 -BS -m scripts.openbind.profiling.campaign_summary "$READBACKS" integrated --elapsed 10320 2101 10321 2149 10397 2067
python3 -BS -m scripts.openbind.profiling.campaign_summary "$READBACKS" live_gate --elapsed 10320 2101 10321 2149 10397 2067 10615 2051
```

## Producer stalls at 384

[Per-draw delivery analysis](profiling/hopper-20261228/delivery.json) · [Loader reader](../../scripts/openbind/profiling/delivery_report.py)

The diagnostic run reached 3.9054 → 3.8384 s/update (703.1 → 715.4 valid tokens/s, +1.74%). Both rows include probe overhead. The indexed arm spent **6.06 seconds more waiting for delivery** despite finishing the timed window 12.05 seconds sooner.

| Rank and step | Control lead, s | Indexed lead, s | Main cost |
|---|---:|---:|---|
| 2 · 260 | −4.57 | −6.28 | Structure, 11.26 and 11.43 s |
| 2 · 261 | −0.31 | −0.24 | Short carryover after 260 |
| 2 · 264 | −5.34 | −5.97 | Structure, 9.27 and 9.93 s |
| 3 · 373 | 3.82 | 0.58 | Ready in both |
| 3 · 377 | 4.19 | −0.02 | Marginal miss on indexed |
| 3 · 385 | −0.66 | −4.42 | MSA, 7.83 and 7.55 s |
| 3 · 386 | −2.18 | −2.19 | Structure, 4.51 and 4.33 s |

A negative lead means the receiver requested that draw before it was ready. The two arms had 5 and 6 late draws out of 1,440 timed. Measured lateness summed over the slowest input per update was 13.06 and 19.12 seconds. Features accounted for 12.03 and 18.12 seconds. On the control, ordinary H2D took 13.3 ms of CUDA-stream time on average. Moving the transfer earlier would leave most of these delays intact.

**Two-worker screen, job 10331.** [CPU implementation](../../scripts/openbind/profiling/ordered_cpu.py) · [Tests](../../scripts/openbind/profiling/test_ordered_cpu.py). The fixed-request model predicted zero misses for two workers. The independent CPU run used the two affected ranks, the original depth of 12, one worker for the reference and two workers with six outstanding requests each for the trial. Both replayed 200 draws. All 400 full batch fingerprints, audit records, Python, NumPy and Torch RNG states after collation and final loader generator states matched. Each worker's RNG state was restored per draw, including repeated indices.

| Rank | Serial, s | Parallel, s | Speedup | Sum of peak worker RSS, GiB |
|---|---:|---:|---:|---:|
| 2 | 717.45 | 435.39 | 1.65× | 6.93 → 13.41 |
| 3 | 735.71 | 407.53 | 1.81× | 7.08 → 13.89 |

The summed peaks can occur at different times. The serial reference supplied the state for the second pass. That costs more than a single pass on fresh data and order can favor a warm filesystem. The speedups measure unpaced CPU service. They exclude GPU demand and eight-rank contention. A production path must obtain independent random states without the recorder. A new per-draw seed scheme changes draws and requires its own checkpoint and quality study. Existing checkpoint identity binds worker count, so changing only the number of workers is unsafe.

### What happens when the consumer gets faster

[Paced model](../../scripts/openbind/profiling/paced_delivery.py) · [Results](profiling/hopper-20261228/paced.json) · [Tests](../../scripts/openbind/profiling/test_paced_delivery.py)

The second model replays actual submissions, worker startup, per-draw overhead, service, handoff and rank requests. It reconstructs every single-worker readiness timestamp before any substitution. Keep warmup fixed, move the next request with the change in the maximum lateness across ranks and shift each refill with consumption of the draw 12 places earlier. Assume that the entire change in that maximum affects elapsed time. In the two-worker columns, substitute job 10331's alternating worker service times on ranks 2 and 3 from update 221. Leave the remaining six workers at their measured service. The calculation omits the state-recording pass and contention among the additional processes.

| Nominal compute saving per update | Installed loader, control / indexed late seconds | Two workers on ranks 2 and 3, control / indexed late seconds |
|---:|---:|---:|
| 0 ms | 13.06 / 19.12 | 0.00 / 0.52 |
| 50 ms | 17.16 / 27.37 | 0.00 / 3.97 |
| 100 ms | 23.13 / 35.62 | 0.13 / 8.95 |
| 150 ms | 31.38 / 43.87 | 3.24 / 14.85 |

In the indexed arm, a nominal 100 ms per update saves 18 seconds over the timed window but induces 16.5 seconds of extra late supply at depth 12. Moving ranks 2 and 3 to two workers gives a modeled 28.17 seconds saved relative to the original indexed run, including the original stalls removed. The remaining three late draws all move to rank 7. Increasing the substituted service times by 25% leaves that result unchanged. This sensitivity is a reason to measure every rank under demand. It cannot establish a training gain. The [prior cold loss compilation study](profiling/hopper-20261225/zip-wide-12-suffix-phase-size.md) also measured roughly 58 seconds of extra first-call cost. A long or warm 384 run with stable input supply is still needed for a loss comparison.

### Input locality and cache feasibility

[Replay model](../../scripts/openbind/profiling/cache_screen.py) · [Read-only cache](../../scripts/openbind/profiling/cache_cpu.py) · [Measurements](profiling/hopper-20261228/cache.json)

The audit contains 787 distinct structures in 1,600 draws. Per worker, a cold LRU of 16 entries would hit on 61 of 1,440 timed requests summed over ranks. At 64 entries that rises to 189 and at 200 to 274. Only immutable input data are candidates. Crop selection and random features must still run on each draw. Reuse by structure ID alone says little about the size of a safe entry.

| Illustrative reduction in worker service | Control late time, s | Indexed late time, s |
|---|---:|---:|
| Reconstructed order | 13.06 | 19.12 |
| 25% of native archive time on all draws | 2.70 | 5.68 |
| 25% of structure feature time on 16-entry hits | 6.36 | 10.20 |
| 25% of structure feature time on 64-entry hits | 5.24 | 7.62 |

The simulations hold submission and consumer request times fixed and reapply the observed handoff delay. Earlier savings can help a later miss. The archive timer includes all work while the member is open. The fractions above are sensitivities, with no measurements of the gains from caching those fractions. No major faults were observed. Minor faults totaled 137.0M and 138.9M. The worker ran on a different CPU at the end of 1,012 and 1,010 timed draws than at entry, out of 1,440 per arm. Affinity allowed eight logical CPUs. At least 1,433 GiB of shared memory was free at the sampled boundaries. These observations do not establish a causal effect from migration or fault handling.

**Measured cache, job 10491.** A 2 GiB per-worker LRU keyed by immutable archive member identity served shadow lookups on ranks 2 and 3. The test decoded fresh data and checked every hit over 400 draws, with 79 hits in 4,311 requests, including 61 in 3,931 timed requests. Both workers reached the cap within 1 MiB. Peak process RSS was 9.13 and 9.23 GiB. Recovered decode service was only 2.18 s over seven timed draws before charging 0.45 s of lookup and insertion overhead. Applying just that decode saving, capped by each measured archive interval, moves modeled late time to 11.52 and 16.90 s, with four misses on each arm. These are CPU measurements and a queue simulation. The low reuse argues against deploying a 2 GiB cache per rank.

## Width-32 attention and ordered reductions

[Job 10328](profiling/hopper-20261228/counters.json) repeated capture 8138 on one H100 with the ordinary CUDA-event timer before running Nsight Compute 2025.3.1. Each of 24 kernel launches used five passes, kernel replay, cache flushes and unchanged clocks. Percentages below are launch means. Counts sum the four backward waves. Hardware replay can change cache behavior. All event timings are from the independent ordinary run.

| Metric | Installed | Tuned |
|---|---:|---:|
| Combined forward and backward median | 10.554 ms | 9.758 ms |
| Forward median | 2.520 ms | 2.417 ms |
| Backward median | 8.059 ms | 7.343 ms |
| Backward leaf eligible warps per scheduler cycle | 0.89 | 1.01 |
| Backward leaf achieved occupancy | 24.23% | 24.25% |
| Shared load / store bank conflicts | 103.6M / 177.6M | 5.0M / 5.0M |
| Local load / store instructions | 8,847,360 / 368,640 | 0 / 0 |
| Backward leaf tensor pipe active | 11.44% | 10.82% |
| dQ final reduction DRAM throughput | 92.37% | 92.18% |

All 24 paired full calls improved. The new leaf still has 128 registers per thread and 111,616 dynamic shared bytes per CTA. Tensor-pipe utilization decreased while total runtime improved. On the tuned path, QKV packing reached 83.5% of peak DRAM throughput, bias finalization 74.2% and the final dQ fold 92.2%. The last two together transferred about 2.91 GB through DRAM per replay. The dQ fold spent 97.2% of active warp issue cycles stalled on long scoreboard dependencies. These observations motivated the following scheduling test.

**[New dQ schedule](../../scripts/openbind/profiling/tpf_wave.py).** Jobs [10334](profiling/hopper-20261228/wave.json) and [10336](profiling/hopper-20261228/wide.json) use the original fold over all twelve key blocks. Four leaf waves complete 224, 224, 224 and 96 distinct outer planes. Events let another stream begin each completed set and join the main stream before returning. Bias still uses the original order. The experiment explicitly gates the full, single-batch, 768-token plan. The parity pass checks output, gradients for Q, K, V and bias, saved data, dispatch and RNG on the captured inputs.

The serial split lost 0.017 ms per full call. A 16-block grid lost 7.44 ms. At 1,024 blocks, paired savings were **0.085 ms in 26 of 28 wins**, then **0.065 ms in 30 of 32 wins**. The second sweep saved about 0.075 ms at 2,048 to 8,192 blocks. This establishes a small local improvement on one shape. Projecting even 96 calls at 0.075 ms gives only 7.2 ms/update before contention. The extra stream requires a live backward and graph-capture audit before integration.

### Measuring both attention widths in training

[Width reader](../../scripts/openbind/profiling/triangle_census.py) · [Measurements](profiling/hopper-20261228/widths.json)

The compiled template names identify the head width of the forward and each backward wave. To classify kernels without a width in their name, the reader requires the exact order on one stream, the pack and reduction grid sizes, four leaf grids of 56, 56, 56 and 24 slices, and a consistent width. It checks the call counts against the recycle schedule. Every stage agrees to the nanosecond with the independent kernel totals on the 31 complete rank-updates per arm. The 16-wide path contributes 1,760 forwards and 496 backwards per arm. Width 32 contributes 11,440 and 3,224.

| Width and build | Pack | Forward | Delta | Backward leaves | Bias folds | dQ fold |
|---|---:|---:|---:|---:|---:|---:|
| 16 installed, control run | 166 | 1,650 | 467 | 5,065 | 405 | 320 |
| 16 installed, tuned run | 166 | 1,651 | 467 | 5,062 | 405 | 320 |
| 32 installed | 316 | 2,058 | 469 | 6,640 | 403 | 635 |
| 32 tuned | 316 | 1,970 | 470 | 5,916 | 403 | 635 |

Cells give mean microseconds per call including all waves of that stage. Applying these rates to the full 180-update schedule gives 199 ms/update for width 16 on both arms and 1,689 → 1,583 ms/update for width 32. That projects a **106 ms** saving from the width-32 attention kernels alone. The overall change also includes multiplication, launch gaps, overlap and rank skew. The estimate uses device sums and excludes caller operations. A 1% steady gain at 8.94 s would require saving about 89 ms. That is roughly 45% of the width-16 total or 5.6% of the tuned width-32 total. The next schedule experiment therefore targets width 32.

## Sampler and optimizer checks

[Job 10335](profiling/hopper-20261228/sampler.json) ran an independent shadow test using actual training inputs on the earlier 9968 harness. The transformer graph consumed changing inputs and masks. All 800 comparisons to eager transformer output on the same input matched byte for byte. The outer rollout preserved RNG and input versions. Each of the 40 repeated eager and graph rollouts differed from the delivered coordinates. Maximum relative errors were 0.00800 and 0.00849 within the existing diagnostic bound of 0.01. The full sampler averaged 734.2 → 602.0 ms, with median paired savings of 133.8 ms and 40 wins out of 40. These samples share the same first five update positions.

The [persistent gradient buffer](../../scripts/openbind/profiling/flat_postclip.py) combines global and parameter participation counts and issues reductions only after clipping and accumulation. [Two-rank Gloo tests](../../scripts/openbind/profiling/test_flat_postclip.py) checked one large bucket and several small buckets over four optimizer updates with three microbatches each. They compared gradient, optimizer and EMA bytes with the patched incumbent. They also exercised missing, disabled, rank-local and globally inactive parameters, empty accumulation and resets. An all-disabled sample triggered `StopIteration` in the original norm routine. A [private guard](../../scripts/openbind/profiling/grad-disabled.patch) handles that case. The guard is independent of the reduction prototype. Neither change modifies the main training tree.

### Post-clip reduction across placements

[One host](profiling/hopper-20261228/flat.json) · [Two hosts with four GPUs each](profiling/hopper-20261228/flat24.json) · [Two hosts with eight GPUs each](profiling/hopper-20261228/flat28.json) · [Benchmark](../../scripts/openbind/profiling/flat_bench.py)

The benchmark builds the actual 4,147-parameter layout on the meta device. It supplies synthetic post-clip FP32 accumulators covering 368,293,788 elements per rank. The dense case has all ranks participating. The sparse case activates 243 confidence parameters on just three ranks. Both use the same seed per rank across placements. Each measurement starts from a barrier and includes staging, count handling, reduction and writing optimizer gradients. The strategy adapter uses a direct NCCL sum. Data loading, backward, skew, Lightning strategy overhead and the optimizer step are outside this timer.

The table reports median maximum-rank wall time across 24 interleaved repeats after two warmups. Each cell gives **dense / sparse** time in milliseconds.

| GPUs | Job | Existing grouped manager | One persistent buffer | 12 persistent buckets |
|---|---:|---:|---:|---:|
| 1×8 | 10358 | 53.53 / 53.37 | 10.88 / 11.16 | 9.86 / 9.91 |
| 2×4 | 10366 | 53.50 / 55.24 | 12.93 / 13.16 | 12.26 / 12.37 |
| 2×8 | 10368 | 54.69 / 54.38 | 11.64 / 11.54 | 11.87 / 11.81 |

Each treatment won all 24 pairs in each case. Both matched every FP32 gradient bit in the separate parity pass for each case and placement. Job 10352 failed its reporting check when the sparse result replaced a field containing the number of sparse parameters. The corrected schema has a [regression test](../../scripts/openbind/profiling/test_flat_bench.py). Only the rerun contributes measurements.

The 1.37 GiB buffer is allocated before the timer. Each strategy needs its own buffer in the benchmark. The incumbent also allocates approximately 2.8 GiB during synchronization. The observed zero incremental bytes for a persistent buffer excludes its resident storage. A 43 ms saving could contribute about 0.5% to a 9-second update if fully exposed. These are synchronized synthetic reductions. They do not measure distributed training speedup. The clocks inside the existing synchronization routine start **after** the manager clones accumulator tensors. The standalone comparison includes those clones, so it can save more than the observed inner synchronization tail.

### Warm startup

[Job 10364](profiling/hopper-20261228/warm.json) · [Restoration code](../../scripts/openbind/profiling/warm_extensions.py)

One isolated job built both copies of each of the four extensions through the same verified builder. It copied the result to fresh scratch, checked complete file digests retained by the controller and verified the two original manifests and instruction hashes. Each of four pairs started eight fresh processes twice, alternating the first role. Both arms initialized Torch and CUDA. The load arm additionally verified and imported all four extensions.

| Quantity | Result |
|---|---:|
| Cold build including verification and subprocess startup | 101.610 s |
| Copy and verify on local scratch | 19.3 ms |
| Warm minus initialization wall time, including copy | 1.824, 1.973, 2.274, 1.970 s |
| Median additional wall time | 1.971 s |

Cold training already pays import time and hides much of compilation behind setup. Use the measured exposed build wait on each clean run to assess the potential benefit. The warm result excludes cross-job staging, eviction and cross-host distribution. No binaries were shared between jobs. Reuse across allocations needs an independent trusted digest for the complete host and device files together with a matching runtime.

## What the new traces establish

[Observer](../../scripts/openbind/profiling/training_timeline.py) · [Device interval reader](../../scripts/openbind/profiling/timeline_sql.py) · [Forward module join](../../scripts/openbind/profiling/timeline_blocks.py) · [Summary](../../scripts/openbind/profiling/timeline_report.py)

There are **16 fresh Nsight Systems exports**. Both arms have exactly 3,449,042 kernel records in 31 complete rank-updates apiece. The reader clipped activity at EMA anchors, counted calls, checked sums and verified zero duplicate launch correlation IDs in the analyzed intervals. Activity censored by the outer edges is excluded. Each row below is a mean over the eight ranks. Times are milliseconds of the device timeline. No overlap between NCCL and other operations was recorded in these windows.

| Step | Arm | No recorded device work | NCCL only | Other device work only |
|---|---|---:|---:|---:|
| 232 | Installed | 1,349 | 418 | 9,304 |
| 232 | Tuned | 1,240 | 456 | 8,949 |
| 233 | Installed | 1,708 | 1,388 | 6,432 |
| 233 | Tuned | 1,586 | 1,351 | 6,246 |

Turning on shape tracing on rank 3 at 233 incurs overhead on that rank and queueing elsewhere. The profiler stops on six ranks after 234 and on rank 0 after 238. The long stalls on the remaining ranks in 235 and 239 coincide with those stops. In particular, averaging all captured NCCL time and treating it as network latency would be misleading. The outer windows are still valuable for identifying operator launches and copies.

### Forward and recompute

The separate ownership pass connects a forward checkpoint closure to the innermost annotated module on its own thread. It joins backward replay on rank, update and closure ID. These are kernel sums, divided by 31 rank-updates. They cover checkpointed calls only. A full forward can also run earlier recycles under no-grad.

| Module | Calls per rank-update | Installed forward / replay, ms | Tuned forward / replay, ms |
|---|---:|---:|---:|
| Pairformer | 48 | 723.9 / 722.5 | 672.5 / 671.6 |
| Diffusion training | 32 | 189.5 / 185.5 | 189.6 / 185.5 |
| Auxiliary heads | 4 | 182.9 / 182.2 | 182.9 / 182.2 |
| MSA | 7 | 96.8 / 95.4 | 92.6 / 91.2 |
| Template embedding | 2 | 88.4 / 88.2 | 88.5 / 88.2 |
| Loss | 16 | 18.4 / 18.4 | 18.4 / 18.4 |
| Trunk outside child labels | 5 | 2.7 / 2.6 | 2.7 / 2.6 |
| Unknown parent | 3 | 8.1 / 0 | 8.1 / 0 |

Each arm accounts for 3,627 forward closures with device activity. All 3,534 with labeled parents had replay kernels. The remaining 93 have no observed replay. All 1,488 Pairformer calls per arm have both passes and a zero-based block index. Retaining every eligible activation would exceed HBM. The auxiliary heads and template embedding also warrant consideration at about 45 ms of replay per closure. That number alone cannot establish time saved per GiB.

### True backward and launch attribution

For the shaped step on rank 3 the reader uses direct autograd node names, removing kernel time explicitly tagged as checkpoint recompute. The tuned triangle attention backward fell from 951.1 to 877.0 ms. Other leading nodes stayed close, including matrix multiplication at 479 ms, custom triangle multiplication at 364 ms, elementwise multiplication at 324 ms and batched matrix multiplication at 213 ms. Nested checks must use the exclusive table. For instance, an outer multiplication backward can trigger an entire checkpoint replay.

Across *all* non-collective kernel time, launch-thread module or direct engine-node evidence covers **59.81% installed and 59.32% tuned**. Adding enclosing calls on the main thread raises that to 99.76% and 99.75%. A caller waiting inside backward is weaker evidence than a named operation.

On rank 3 step 233, the initial direct attribution was 94.48% and 94.32%. I found a further 324 ms on each arm inside worker-thread `autograd::engine::evaluate_function` spans, outside the narrower sequence-tagged nodes. For example 135 ms on the tuned arm fell inside ViewBackward0 and 60 ms inside MmBackward0 at this level. These denote work in the engine handling the node, which can include accumulation around its own backward. The [revised reader](../../scripts/openbind/profiling/timeline_sql.py) requires the API call on the same thread and prefers the narrower node. Direct coverage rose to **99.47% and 99.46%** on the shaped step. It assigns no new forward sequence IDs. I reprocessed all 16 exports and compared both versions. Kernel counts, durations, device partitions, gaps and checkpoint pairs stayed identical.

**The strict 95% goal remains open across the capture as a whole.** The per-arm export includes all unmatched compute symbols, paired checkpoint medians, the top backward and copy contexts and the ten largest internal device gaps. The uncovered work includes optimizer operations and elementwise and indexing kernels. Neither a nonempty GPU queue nor the presence of a launch in a gap proves the host was the sole cause.

## Retaining activations at 768

[Job 10348](profiling/hopper-20261228/retention.json) isolated 48 tuned Pairformer blocks with synthetic inputs, dropout 0.25, two warmups and 12 counterbalanced rounds. At each of two verification seeds the reference repeat and both retention policies agreed exactly on outputs, both input gradients, all 2,736 parameter gradients and RNG states. Wall time includes the forward and backward passes.

| Last blocks kept | Median time, ms | Median paired saving, ms | Faster pairs | Peak allocated, GiB |
|---:|---:|---:|---:|---:|
| 0 | 3,925.57 | — | — | 25.21 |
| 1 | 3,905.93 | 19.19 | 12/12 | 24.94 |
| 3 | 3,867.74 | 57.68 | 11/12 | 43.46 |

The last block saved 125 distinct storages totaling 9.55 GiB. Its lifetimes overlap the backward working set, so adding 9.55 GiB to the full-model peak would be misleading. Three blocks cost an extra 18.25 GiB, or 3.16 ms saved per additional GiB. One is the first candidate to test in the full model with the largest atom counts and the new gradient buffer. The isolated peak cannot establish the safe full-model count.

A separate [layout trace](../../scripts/openbind/profiling/retention_768.py) found 288 backward BF16 clones under ViewBackward0 with shape `[1,768,768,4,32]`. Strides change from `[75497472,98304,32,24576,1]` to `[75497472,98304,128,32,1]`. The destinations total **40.5 GiB** per stack. Another 720 backward BF16 to FP32 conversions write 202.5 GiB. These are logical sizes. Actual HBM traffic depends on caching. The live shaped trace has other expensive copies under BmmBackward that this isolated stack cannot resolve.

## Coordinated Python collection

[Jobs 10339 and 10353](profiling/hopper-20261228/gc.json) compared 24 updates with the default collector enabled on both arms. Both forced a full collection at 220 and included two final drains per rank at 244 inside the clock. The trial added one coordinated full collection per rank at 232. Unscheduled full collections fell from eight to zero. Both runs therefore had 24 timed full collections across eight ranks. Their summed duration fell from 19.04 to 18.36 rank-seconds. Maximum RSS at the final drain was 13.97 and 13.98 GiB. Both reserved up to 50.46 GiB on device at that point.

The longest rank took 236.82 and 236.37 seconds, a saving of **18.93 ms/update (+0.19%)**. This short ordered pair is insufficient to recommend changing the default. Scheduling recovered far less than a model that removes the entire pause. Keep final drains inside the comparison.

## Writing the projection gradients directly

[Job 10388](profiling/hopper-20261228/direct.json) · [CUDA store edits](../../scripts/openbind/profiling/projection_store.py) · [Replay](../../scripts/openbind/profiling/direct_layout.py)

For capture 8138 the last BF16 stores of dK/dV and the ordered dQ fold write a contiguous row × head × channel layout. The wrapper presents the old logical shape to autograd. The downstream transpose and reshape now alias storage. The control copies. Both sides pay for their actual downstream conversion. The FP32 continuation, BF16 partials, reduction order and pair bias stay unchanged. The specialization requires one batch, 768 rows, four heads of width 32 and the exact 56-leaf plan.

| Mode | Median full call, ms | Paired saving vs tuned, ms | Faster rounds |
|---|---:|---:|---:|
| Installed | 11.096 | −0.811 | 0/20 |
| Tuned | 10.297 | — | — |
| Split reduction | 10.217 | 0.067 | 20/20 |
| Direct layout | 9.834 | 0.467 | 20/20 |
| Direct plus split | 9.740 | 0.550 | 20/20 |

Outputs, dQ, dK, dV, dBias, auxiliary tensors and RNG passed the reference checks. The direct backward leaf kept 128 registers, no local or spill instructions and two resident blocks per SM. Projecting 96 calls at 0.550 ms would yield 52.8 ms/update if fully exposed. This model excludes surrounding work and cannot establish actual step savings.

## Clock coverage, stragglers and the longest gaps

[Phase and trace tables](profiling/hopper-20261228/clock.json) cover all 200 updates on all eight ranks per arm. The following host results exclude warmup and 231–246, leaving 164 updates. Median earliest-to-latest entry into gradient synchronization was **845 and 900 ms**. Median host time from last entry to last return was just **35.5 and 33.7 ms**. To the last metrics boundary it was 169.6 and 159.3 ms. An early rank waited an average of 498 and 519 ms when averaged over all ranks, including the last. The median last-to-penultimate margin was 188 and 179 ms. Rank 0 was last 38/164 times on the tuned arm, rank 3 just 19. No allocation retries occurred in the selected updates.

| Phase | Installed host / stream, ms | Tuned host / stream, ms |
|---|---:|---:|
| Transfer | 28 / 28 | 26 / 26 |
| Trunk including recycles | 2,217 / 2,323 | 2,091 / 2,189 |
| Rollout | 1,298 / 1,193 | 1,239 / 1,142 |
| Diffusion sample within rollout | 1,105 / 999 | 1,048 / 950 |
| Training diffusion | 145 / 225 | 142 / 222 |
| Loss | 135 / 56 | 131 / 52 |
| Backward including replay | 4,662 / 4,663 | 4,529 / 4,530 |
| Clip and accumulate | 75 / 76 | 70 / 71 |
| Gradient flatten | 5 / 9 | 5 / 9 |
| Large reduction call | 5 / 6 | 5 / 6 |
| Adam | 62 / 62 | 56 / 56 |
| EMA of prior update | 64 / 64 | 61 / 61 |

Values are means over all ranks. Some spans nest. A stream interval includes waits, and a host call can enqueue work asynchronously. The main-thread backward CPU measurement of 16 ms omits autograd worker time. Calibration uncertainty at each endpoint was below 0.044 ms. Host versus device elapsed time differed by up to 15.37 ms over the job. The arrival comparison uses the common host clock alone. Both arms show 97 generation-2 collections in these updates. Advancing each rank by the full pause before sync and reselecting the latest arrival models 134 and 147 ms/update on average. The **measured** coordinated experiment above shows how little of that model a cadence change actually captured.

### Review of the ten longest internal device gaps per arm

The rows pair similar neighboring launches. The order differs on the two arms. Durations are milliseconds. Steps are the next EMA-labeled work interval. All twenty next launches entered during the gap, near its end. Only the first row has an overlapping full GC. Eight rows in each arm come from the shape-instrumented step on rank 3. Repeating a kernel family on the two sides does not identify the exact parameter. Raw API names, enclosing phases and each intersection are in the receipt.

| Installed rank · step · ms | Tuned rank · step · ms | Prior → next activity and evidence |
|---|---|---|
| 3 · 241 · 821.7 | 3 · 239 · 686.9 | Elementwise → GEMM inside Pairformer checkpoint forward. About 821 and 686 ms overlap full collection |
| 3 · 233 · 273.8 | 3 · 233 · 240.3 | Multi-tensor → multi-tensor inside Adam |
| 3 · 233 · 258.8 | 3 · 233 · 230.6 | A second optimizer launch gap within Adam |
| 3 · 233 · 226.0 | 3 · 233 · 182.8 | Elementwise → multi-tensor, host unflatten within synchronization |
| 3 · 233 · 194.3 | 3 · 233 · 150.0 | Multi-tensor → multi-tensor across synchronization return and Adam |
| 3 · 233 · 119.8 | 3 · 233 · 113.2 | Multi-tensor → multi-tensor under clip and accumulate |
| 3 · 233 · 86.7 | 3 · 233 · 62.6 | Reduction → concatenation in clipping |
| 3 · 233 · 86.4 | 3 · 233 · 82.0 | Third within-Adam multi-tensor gap |
| 3 · 233 · 83.4 | 3 · 233 · 72.0 | NCCL → concatenation during local flattening |
| 0 · 236 · 53.0 | 3 · 235 · 55.9 | DtoD → multi-tensor under EMA |

The three Adam gaps alone exceed the ordinary mean duration of Adam many times over. Treat them as observer-sensitive until reproduced without shape recording. The last row overlaps EMA, with possible host scheduling delay. CPU runnable-state sampling was disabled. These records cannot distinguish preemption from expensive host processing in every gap.

## Scheduling with observed input availability

[Simulation](../../scripts/openbind/profiling/reorder_screen.py) · [Results](profiling/hopper-20261228/regroup.json). The model follows the measured latest host arrival through the same 164 updates. Keep the rank, recycle count and each slot's delay from the prior barrier to input demand. Move the observed demand-to-sync service time with the draw, sorting by post-crop height inside each window on each rank. The original draw order must reproduce the measured boundary within one microsecond per window. The start time resets at every window. This sensitivity changes optimizer batches.

| Window | Ideal ready, installed / tuned | Wait on selected draw | Wait for full rank window |
|---:|---:|---:|---:|
| 4 | +25 / +59 ms | +25 / +59 ms | +25 / +59 ms |
| 6 | +38 / +47 ms | +18 / +47 ms | −185 / −93 ms |
| 8 | +39 / +62 ms | −256 / −226 ms | −1,690 / −1,537 ms |
| 32 | +86 / +112 ms | Beyond prefetch | Beyond prefetch |

Each entry is mean time saved per update. At width eight just four early requests on the tuned arm erased the modeled advantage. Window four is the safer scheduling hypothesis. Observed service includes GC and unrelated timing variation. Worker service and future refill timestamps are held fixed. Exact heights may be unavailable before collation. This is insufficient evidence to alter the sampler or to count a speedup.

## Softmax rescaling

[Job 10398](profiling/hopper-20261228/scale.json) · [Kernels and counters](../../scripts/openbind/profiling/tpf_rescale.py). The separate counter binary collected 12 key tiles, each covering 2,359,296 logical rows on the 8138 capture. The running maximum was unchanged for 66.83% of row tiles. Both lane rows had unit scale 58.90% of the time. The entire warp qualified 41.39% of the time and the warp group 29.24%. There were zero empty row prefixes under the kernel's exact negative-infinity convention. That leaves the all-masked edge case open.

The timed variants bypass only the output accumulator multiply when **both computed scales equal one**. The lane condition saved a median 31.4 μs forward and 30.3 μs for the call, winning 22/24 full calls. The warp vote saved 23.5 and 26.7 μs, winning 21/24. The same tuned backward ran throughout. Both variants matched the installed outputs, gradients and saved state for this capture. Projected across roughly 355 eligible forwards per update, the lane version contributes about 11 ms before contention. There is no evidence here to pay for a change in exponential precision or max thresholds.

### Extra TMA stage and warp specialization

[Job 10483](profiling/hopper-20261228/pipeline.json) · [Source transformations and checks](../../scripts/openbind/profiling/tpf_pipeline.py)

The third stage prefetches K, V and bias two tiles ahead, with three independent barrier slots per operand. The mask keeps two slots. The other trial dedicates a fifth warp to the existing two-slot loads and keeps one block-wide barrier per iteration with four consumer warps. Both passed the real 8138 call, including outputs, gradients, auxiliary state and RNG, before timing. Both used the same tuned backward. Static instruction counts and the driver residency limit came from the selected SM90a cubin.

| Schedule | Threads | Dynamic shared bytes | Registers/thread | Blocks/SM limit | Median forward, ms | Median call, ms | Wins vs tuned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned | 128 | 38,400 | 93 | 5 | 2.352 | 9.654 | — |
| Three slots | 128 | 54,784 | 82 | 4 | 2.491 | 9.794 | 0/24 |
| Producer warp | 160 | 38,400 | 96 | 4 | 2.470 | 9.770 | 0/24 |

Median paired slowdowns were 134 and 122 μs per full call. Neither trial showed spill loads. Both reduced possible residency and lost every forward comparison. Reject these two schedules. This does not test overlapping a second QK product with the current PV or changing exponential precision.

## Pair transition and precision

[Model dimensions](../../openfold3/projects/of3_all_atom/config/model_config.py#L293) · [SwiGLU](../../openfold3/core/model/primitives/activations.py#L32) · [Producer and projection trial](profiling/hopper-20261228/gate.json)

Job 10432 used synthetic BF16 inputs matching a 768² × 512 gate and a 512 × 128 output projection. CUDA event medians below are over 24 trials after four warmups. The eager path materializes SiLU before multiplication. The fused kernel explicitly rounds this intermediate to BF16 in registers. The FP8 path also clips and converts the activations using the previous scale, computes the next scale, scales and converts weights, and calls the scaled matrix product with BF16 output. Timed repeats reuse the same input. The two numerical checks each used an independent draw and the scale of the preceding draw.

| Operation | Median, ms | Interpretation |
|---|---:|---|
| Eager activation, multiply and BF16 projection | 1.247 | Separate producer operations |
| Fused BF16 producer and BF16 projection | 0.859 | 0.388 ms saved, 24/24 |
| Fused FP8 producer and FP8 projection | 0.705 | Another 0.154 ms saved, 24/24 |
| BF16 matrix product alone | 0.271 | 285.3 TFLOP/s |
| FP8 matrix product alone | 0.180 | 428.4 TFLOP/s with prepared operands |
| BF16 contiguous copy, 768² × 512 | 0.405 | 2,984 logical GB/s |
| BF16 inverse layout, 768² × 128 | 0.224 | 1,351 logical GB/s |
| BF16 to FP32, 768² × 128 | 0.238 | 1,906 logical GB/s |

Matrix FLOPs use 2MNK. Copy bandwidth counts logical reads plus writes. Neither estimates physical counters. There was no observed FP8 saturation. Relative L2 error was still 2.67% on gate activations and 3.75% on outputs. Explicit straight-through estimates of both input gradients and the weight gradient differed by 2.66–2.69%. **Exclude this FP8 arm** from equivalent training. These surrogate gradients were a screening calculation. They do not establish backward performance or convergence.

### Correcting BF16 backward

[Fast exponential, job 10440](profiling/hopper-20261228/grad.json) · [Revised arithmetic, job 10447](profiling/hopper-20261228/precise.json) · [Revised kernel](../../scripts/openbind/profiling/gate_precise.py)

A second test ran genuine autograd on the activation and multiply alone. Both input gradients are written in one kernel. SiLU is recomputed, reducing the saved tensor footprint from 1,728 to 1,152 MiB. The first trial matched forward values but changed 33 and 24 elements of the first input gradient on two 301,989,888-element draws. Maximum absolute error was 0.0078125. The largest relative L2 error was 1.39 × 10⁻⁶. The second input gradient matched. The earlier surrogate used the reference derivative and missed this discrepancy.

I followed the [PyTorch 2.10 SiLU CUDA arithmetic](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L20-L51) using a device-library exponential, round-to-nearest division, explicit fused multiply-add and BF16 intermediate rounding. The revised output and both gradients were bitwise equal on both full-size draws and on a grid of BF16 encodings up to magnitude 80 with unit multipliers. The grid does not exercise every pair of operands. Median eager versus revised forward-plus-backward time was 2.758 → 1.622 ms. Paired savings were 0.365 ms forward and 0.770 ms backward. Both directions and total time improved in all 24 measurements. This is an isolated gate with contiguous gradients, excluding projections, optimizer and compilation.

## Which gains reached 48 blocks

[Layout, job 10443](profiling/hopper-20261228/layout.json) · [Gate and layout, job 10456](profiling/hopper-20261228/gated.json) · [Stack replay](../../scripts/openbind/profiling/layout_stack.py) · [Gate adapter](../../scripts/openbind/profiling/gate_stack.py)

Each trial used a synthetic 768-token stack with 48 blocks, training dropout and the tuned extensions. The two verification seeds compared outputs, two input gradients, 2,736 parameter gradients and RNG state. Each treatment and a reference repeat passed. The 12 paired rounds follow two warmups, with each arm in each timing position three times. Peak allocation is the maximum across the timed rounds. Savings are medians of paired wall-time differences. Compare within each job.

| Job | Treatment | Median wall, ms | Paired saving, ms | Faster | Peak GiB |
|---|---|---:|---:|---:|---:|
| 10443 | Tuned reference | 3,940.66 | — | — | 25.21 |
| 10443 | Direct gradient stores | 3,896.50 | 44.06 | 11/12 | 25.21 |
| 10443 | Direct with split dQ | 3,916.95 | 23.92 | 12/12 | 25.21 |
| 10443 | Direct with split dQ, retain last block | 3,897.55 | 42.69 | 12/12 | 24.94 |
| 10456 | Tuned reference | 3,947.05 | — | — | 25.21 |
| 10456 | Revised BF16 gate | 3,869.93 | 76.77 | 11/12 | 24.65 |
| 10456 | Direct with split dQ | 3,925.57 | 22.16 | 11/12 | 25.21 |
| 10456 | Gate and direct with split dQ | 3,850.52 | 95.77 | 12/12 | 24.65 |
| 10515 | Tuned reference | 3,936.03 | — | — | 25.21 |
| 10515 | Revised BF16 gate | 3,861.31 | 74.66 | 11/12 | 24.65 |
| 10515 | Direct gradient stores | 3,890.91 | 45.94 | 11/12 | 25.21 |
| 10515 | Gate and direct gradient stores | 3,816.35 | **119.53** | 12/12 | 24.65 |

[Job 10515](profiling/hopper-20261228/direct-gate.json) used [the original dQ schedule](../../scripts/openbind/profiling/direct_gate_probe.py) in both timing and separate copy checks. Adding direct writes to the gate alone saved a median **44.66 ms**, winning all 12 paired comparisons. The combination's forward and backward medians were 903.9 and 2,910.4 ms, down from 923.2 and 3,011.7 ms. This is a 48-block replay. Its 119.53 ms cannot be added to the training savings without a live comparison.

The separate copy observations kept one final block on both arms. They found **288 → 0** inverse-layout materializations. Tracked large copy destinations fell from 483.89 to 443.39 GiB, a 40.5 GiB difference. The secondary reduction stream lost a median 19.86 ms to direct stores alone in job 10443. It won just one of 12 rounds head to head despite its advantage on a single call. The gate reduced peak allocation by 576 MiB and improved both forward and backward.

Job 10403 stopped at its dispatch assertion. The C++ extension stores the schedule in thread-local state. Setting it on the forward caller left the backward worker on the default schedule. The [corrected launch](../../scripts/openbind/profiling/layout_stack.py) sets it on the worker before every call and requires exactly four split waves or zero for the sequential arm. The [test](../../scripts/openbind/profiling/test_layout_stack.py) exercises the cross-thread issue. The failed run contributes no measurements.

## Library compatibility

The [archived runtime](turbopairformer.md) used Torch 2.10.0+cu128 and cuEquivariance 0.10.0. The [cuEquivariance release notes](https://docs.nvidia.com/cuda/cuequivariance/changelog.html) list PyTorch 2.11 and later for 0.14 and explain that the expanded triangle multiplication coverage is inference-only. The [0.13 training route](https://github.com/NVIDIA/cuEquivariance/releases/tag/v0.13.0) requires CUDA 13 wheels on supported hardware and specific shapes. The current mixed-autocast convention with FP32 weights would still select the older path in 0.14. Explicitly casting the pair before normalization changes rounding. No replacement wheel was installed or benchmarked. A separate runtime experiment needs both old and new providers, a dispatch check on the real shapes, an isolated precision comparison and the original gradient screen.

## All-rank shape capture

[Device attribution](profiling/hopper-20261228/shapes.json) · [Reader](../../scripts/openbind/profiling/allrank_report.py) · [Timeline explorer](hopper-timing.html)

The additional eight Nsight Systems exports in job 10412 record autograd shapes on **every rank** in four consecutive updates of the tuned 768 configuration, with guards at 303 and 308. These complement the 16 mixed-coverage exports above. There are 3,557,853 kernels, 274,870 fills and 245,339 copies in the complete intervals. Every rank-update clears the proposed 95% direct attribution threshold, ranging from 98.91% to 99.71% and reaching **99.51%** by non-NCCL kernel duration in aggregate. No duplicate runtime correlation IDs were observed. This metric accepts launch-thread phases or autograd engine nodes. A named phase can still contain multiple operations. It does not establish source-level ownership of every compiled instruction.

| Update | Recycles | Mean no activity, ms | Mean NCCL only, ms | Mean other only, ms |
|---|---:|---:|---:|---:|
| 304 | 3 | 3,700 | 469 | 8,943 |
| 305 | 2 | 3,814 | 800 | 8,041 |
| 306 | 0 | 3,819 | 526 | 6,220 |
| 307 | 1 | 3,992 | 742 | 7,254 |

No overlapping NCCL and non-NCCL activity was recorded. These large empty intervals include the cost of shape tracing on all ranks. The export delay itself occurs outside these interior anchors. All 1,536 Pairformer closures were joined to a forward and a replay. They averaged 673.3 and 672.4 ms per rank-update. Direct backward time outside replay averaged 874.4 ms for triangle attention, 474.5 ms for matrix multiplication, 366.8 ms for triangle multiplication, 322.0 ms for multiplication and 225.3 ms for ViewBackward. The leading copy ranges contributed 79.9 ms under batched matrix multiplication backward, 72.8 ms under the inverse-layout view and 66.7 ms under matrix multiplication backward. They overlap the node totals.

The remaining 1,188.8 ms across 32 intervals average 37.2 ms per rank-update. Multi-tensor launches account for 503.6 ms of that residual. The reader keeps each unmatched kernel family and all gaps of at least 100 ms. The full set of 200 updates still uses the lighter phase clocks. The detailed captures cover selected intervals only.

The independent width census projects **199.5 and 1,585.6 ms** for widths 16 and 32 in this run, within 3 ms of the earlier tuned estimates. Training completed all 200 updates in 2,264 allocated seconds including setup and teardown. Its 9.692 s per steady update is about 9.3% above the clean tuned control. Placement and order also differ. Do not subtract all of the gaps from the clean time.

### Which gaps could delay a whole update

[Earlier clocks and gaps](profiling/hopper-20261228/clock.json) · [All-rank gaps](profiling/hopper-20261228/shapes.json) · [Peer comparison](../../scripts/openbind/profiling/timeline_report.py)

Reprocessing all 24 exports found **174 internal gaps of at least 100 ms** over 94 complete rank-updates. All next runtime calls entered during the gap, with more than 99.9% of combined gap time preceding API entry. The first 16 exports reproduced all prior fields exactly. No recorded large gap crossed the EMA anchor. Gaps censored by capture edges are excluded.

| Run | Large gaps | Combined rank-seconds | With full GC | Before sync entry | Could move this entry alone | Could move the following entry alone |
|---|---:|---:|---:|---:|---:|---:|
| 10325 installed | 6 | 1.89 | 1 | 2 | 1 | 0 |
| 10324 tuned | 6 | 1.60 | 1 | 2 | 2 | 0 |
| 10412 tuned, all ranks shaped | 162 | 32.30 | 4 | 34 | 3 | 12 |

For each individual gap, split elapsed time at the host synchronization call's entry and return. Before entry, take the smaller of the gap portion and how long this rank arrived after the latest other rank. After return, apply the same test to the following update's arrival, assuming that every saved millisecond survives. Leave time inside the call unresolved. Each test holds all peers fixed. Several gaps can share the same margin. The counts cannot be summed into a speedup, and simultaneous delays on all ranks can matter even when removing one alone does little.

For job 10412 the largest host intersections were Adam in 96 gaps, synchronization in 32, clip and accumulate in 30 and the trunk in four. The ten longest are below. All four trunk gaps fall inside a pair-stack checkpoint forward during a full collection. The other six separate multi-tensor Adam launches. Slack is how early the rank arrived at the relevant barrier, using this update for the trunk and the next update for Adam.

| Rank | Step | Gap ms | Host evidence | Slack ms | Possible isolated advance ms |
|---:|---:|---:|---|---:|---:|
| 2 | 307 | 828.4 | 827.9 ms GC | 426.5 | 0 |
| 3 | 307 | 805.6 | 805.0 ms GC | 172.9 | 0 |
| 4 | 305 | 677.6 | 677.4 ms GC | 0 | 377.4 |
| 6 | 307 | 656.1 | 655.8 ms GC | 350.1 | 0 |
| 1 | 305 | 301.2 | Adam | 218 | 0 |
| 2 | 304 | 298.5 | Adam | 750 | 0 |
| 1 | 305 | 294.8 | Adam | 218 | 0 |
| 1 | 304 | 284.5 | Adam | 1,258 | 0 |
| 6 | 304 | 280.5 | Adam | 377 | 0 |
| 4 | 305 | 278.4 | Adam | 662 | 0 |

The other two positive pre-sync tests in 10412 concern clipping at rank 2 step 306 and rank 4 step 305. The 12 post-return cases share four following entries. The shape observer greatly expands these host costs. A phase on the host does not establish why the thread could not launch earlier. Direct engineering priorities should come from the clean runs and lower-overhead clocks.

### How atom count affects the last rank

[Data and fit](profiling/hopper-20261228/heights.json) · [Estimator](../../scripts/openbind/profiling/height_tail.py)

Taking the shortest and tallest post-crop inputs separately within each of the four updates, named backward kernels outside recomputation averaged 3,077 and 3,343 ms respectively. `CompiledFunctionBackward` grew from 3.9 to 104.2 ms, and `MmBackward0` from 456.2 to 496.8 ms. The compiled node label alone cannot uniquely identify its source. Over 32 ranks and steps, the correlation between its duration and squared height was 0.99994. A through-zero fit of 1.274 ms per million squared rows had maximum in-sample error 0.82 ms for heights 827–11,302.

For each earlier non-capture update, subtract a fraction of that fitted cost from each rank's measured sync entry and find the last rank again. Only 113 of 164 updates kept all ranks within the measured range. Halving the node projects 33.2 and 34.5 ms saved per eligible update for installed and tuned. Removing it entirely projects 65.1 and 67.7 ms. Both fall below the roughly 89 ms needed for 1% at 8.94 s. This model holds all other work fixed and omits 51 updates, including sizes outside calibration. The node is a useful explanation for skew and too small on its own to justify an aggressive rewrite.

## Profiling the fastest combination

[Diagnostic recipe](../../scripts/openbind/profiling/integrated_profile.py) · [Profile and clocks](profiling/hopper-20261228/profile.json) · [Interval reader](../../scripts/openbind/profiling/allrank_report.py)

Job 10716 repeated the 10615 recipe on the eight boards used by 10412. It completed in 2,172 allocation seconds. The two shape runs and 16 earlier mixed exports bring the total to **32 Nsight Systems exports, 126 complete rank-updates and 14,004,062 kernels**. In both all-rank runs, all 32 rank-updates pass the 95% direct attribution test. The same guards, four updates and recycle counts make the shape windows comparable. A captured call can still be delayed by the profiler.

| Per-rank measurement | 10412 tuned | 10716 tuned, graph, reduction and gate |
|---|---:|---:|
| Kernels across 32 intervals | 3,557,853 | 3,548,125 |
| Copies across 32 intervals | 245,339 | 115,771 |
| Fills across 32 intervals | 274,870 | 274,870 |
| Direct coverage of non-NCCL kernel time | 99.51% | 99.54% |
| Mean copy activity sum | 50.00 ms | 46.87 ms |
| Mean Pairformer forward, checkpointed calls only | 673.3 ms | 654.4 ms |
| Mean Pairformer recompute | 672.4 ms | 653.8 ms |
| Mean named backward outside recompute | 3,185.1 ms | 3,148.1 ms |
| Mean no activity | 3,831.2 ms | 2,322.9 ms |
| Mean NCCL alone | 634.5 ms | 702.5 ms |
| Mean other alone | 7,614.8 ms | 7,497.0 ms |
| Mean simultaneous NCCL and other work | 0.00 ms | 1.47 ms |

The device categories in the last four rows partition time. The other rows include nested activity. The change in copy count is exactly 4,049 fewer per rank-update, yet the copy activity sum fell only **3.13 ms**. Launch overhead and waits lie outside that sum. Empty time is highly sensitive to recording overhead. The roughly 1.5 seconds of empty time removed from the shaped window substantially exceeds the unprofiled speed improvement.

Both runs paired all 1,536 tracked Pairformer forwards with recompute. Named multiply backward decreased 322.0 → 265.9 ms and SiLU backward 43.0 → 15.2 ms. The newly named fused gate backward contributed 47.2 ms. The three families together saved about **36.8 ms per measured rank-update**. They also contain work outside the gate. Triangle attention backward remained at 874.5 ms and matrix multiplication backward at 474.5 ms. The inverse-layout view copy still accounted for 72.8 ms. This strengthens the case for testing the direct layout path in training once numerical stability has been investigated.

Direct coverage ranged from 98.94% to 99.75%. The unmatched 1,085.5 ms summed over 32 rank-updates include 448.5 ms of multi-tensor kernels. Duplicate runtime correlation IDs were zero. No kernel was counted toward both nested replay and exclusive backward. Nsight Compute here covers the isolated tuned attention call. There was no new hardware replay of every gate, optimizer and graph node.

### Where the time went outside shape capture

The comparison excludes warmup and 302–309, leaving the same 172 updates on all eight ranks in both runs. Values are means in milliseconds. A stream interval includes waits. Rollout includes sampling, and backward includes checkpoint replay. Time from the latest sync entry to the latest sync return or callback finish is a single host-clock difference per update. Other rows give means over all ranks.

| Phase or boundary | 10412 | 10716 |
|---|---:|---:|
| Trunk stream | 2,175.3 | 2,128.3 |
| Rollout stream | 1,073.9 | 840.9 |
| Sampler stream within rollout | 882.5 | 648.2 |
| Training diffusion stream | 222.5 | 226.4 |
| Loss stream | 52.5 | 51.2 |
| Backward stream | 4,525.1 | 4,472.2 |
| Clip and accumulation stream | 69.9 | 68.8 |
| Mean spread of sync entry times | 877.2 | 917.5 |
| Latest entry through latest sync return | 38.6 | 20.8 |
| Adam stream | 53.1 | 66.4 |
| Latest entry through latest callback finish | 163.5 | 167.0 |
| Prior EMA stream | 59.2 | 56.9 |

The rollout was the largest change at **233 ms on stream** and 235 ms of host time. Trunk and backward fell by 47 and 53 ms. This comparison combines three changes, one run each, different observers and drifting training trajectories. Use the sampler crossover for a separate estimate and 10615 for clean timing. A reduced sync tail did not translate into an earlier callback finish in this pair. Average outer sync time on stream actually rose from 534.4 to 544.5 ms, including time waiting for peers. The new reader checks one flat synchronization, two sum calls and one normalization per update. The 0.54 ms average host time of the two asynchronous sum launches excludes their later completion.

For 10716 the observer sampled the calling thread's [Linux scheduler counters](https://docs.kernel.org/scheduler/sched-stats.html) around each host span. Mean time waiting on a runqueue was 0.97 ms in the trunk, 0.14 ms in rollout, 0.06 ms in sync and 0.01 ms in backward. Maxima were 4.49, 1.46, 1.04 and 0.34 ms. The main backward call averaged 4,472.2 ms elapsed and 16.6 ms of thread CPU time. It excludes CPU time on autograd workers. These figures make main-thread CPU starvation a low priority for these intervals. They cannot identify every blocking dependency, spin loop or worker delay. Neither shape diagnostic recorded an allocation retry.

The independent width check projects 199.5 ms for width 16 and 1,586.8 ms for width 32. Both agree closely with the tuned-only capture. Direct gradient writes are the next measured layout candidate because their 48-block advantage persisted when the gate was active.

### Final gap and gradient checks

There were a further **110 gaps of at least 100 ms**, bringing the total to 284. All 110 following launches entered during the gap. Combined gap duration was 19.32 rank-seconds. The longest host intersections were Adam in 79 and clipping in 31. No large gap overlapped a full collection in these four updates. Only three could individually advance the current sync boundary, all in clipping. Their estimated limits were 45.3 ms for rank 6 at 306, 104.4 ms for rank 6 at 305 and 103.4 ms for rank 5 at 307. Ten post-return gaps could individually move the following sync boundary. Each receipt contains both surrounding device activities, API entry delay, phase intersections, peer slack and separate isolated bounds.

All ten longest gaps separated consecutive multi-tensor Adam launches. The corresponding ranks arrived early at the next sync. Each has zero isolated advance under the same peer test.

| Rank | Update | Gap ms | Early at next sync, ms |
|---:|---:|---:|---:|
| 5 | 305 | 262.4 | 710 |
| 5 | 307 | 258.4 | 235 |
| 5 | 304 | 258.3 | 324 |
| 1 | 306 | 257.2 | 1,069 |
| 5 | 305 | 255.7 | 710 |
| 0 | 304 | 244.5 | 864 |
| 4 | 306 | 239.3 | 1,067 |
| 3 | 304 | 232.2 | 656 |
| 2 | 304 | 230.8 | 433 |
| 7 | 305 | 227.4 | 281 |

**The extreme norm did not recur on the same draw.** At rank 3 update 371 the new diagnostic measured 1.02 versus 359.38 in 10615. Instead rank 6 update 303 reached 166.56 in the diagnostic, versus 0.97 in 10615 and 15.00 in 10412. The two runs using the gate disagreed on eight clip decisions. These are different executions with different observers and boards. A repeated first-step gate check cannot certify derivative accuracy 170 optimizer updates later.

## Decisions against the original plan

| Work | Evidence reached | Decision and remaining work |
|---|---|---|
| Combine the two tuned 768 operators | Clean pairs on two seeds, phase clocks, detailed captures, counters and checkpoint screens | Keep as an experimental control. Counterbalance order within each seed. Check warm restoration in a full allocation before counting startup savings. |
| Stabilize input supply at 384 | Eight-rank delivery clocks, exact recorded-state CPU replay, immutable cache trial and paced refill model | Reject the 2 GiB cache. A loader without a serial recording pass still needs draw-state and restart validation. Measure rank 7 as well as ranks 2 and 3 before comparing warm compiled loss against reuse. |
| Reduce copy and replay traffic | Gradient layouts, activation lifetimes, BF16 gate, 48-block training replays | Preserve ordered dQ. Direct gradient stores and retaining one block still need a full training transfer test. The full tensor alias map and a broader selective checkpoint policy remain open. |
| Reduce CPU pauses | Bounded GC test, 20-call transformer graph, crossover and integrated run | Keep graph replay for controlled repeats. Coordinated GC alone saved 0.19% on a short run. Extending the graph through the outer rollout would need new controls for changing shapes, RNG and masks. |
| Shorten the post-clip tail | Multi-microbatch parity, dense and sparse reductions across three placements, live comparisons on eight GPUs | Keep the single-buffer variant for evaluation. Recheck resident memory and repeat optimizer, EMA and checkpoint continuation on the chosen distributed setup. |
| Transfer attention ideas to SM90 | Nsight Compute, both widths, lane rescaling, a third TMA slot, producer warp, dQ scheduling and FP8 screen | Reject both slower pipelines and FP8 for equivalent work. Width 16 was measured only. Changed exponential precision, overlapping a second QK, forced all-masked cases and a compatible cuEq runtime remain separate experiments. |
| Scale the winner | Isolated reductions on 1×8, 2×4 and 2×8 | No new full multi-node training result. First qualify quality and restart on 1×8. Compare 2×4 at identical work, then 2×8 with a matched parent and a separate batch-size analysis. Larger placements need independent workload and clock verification. |

**Promotion criteria.** Repeat the unchanged software on the same boards to quantify natural variation. Randomize the order of candidate and control within each training seed. Set the acceptable quality difference from the repeated controls before measuring the final comparison on longer trajectories and more targets. Compare the same crop, draws, rank topology, batch, optimizer, learning rate and restart state. Include compilation, final drains, checkpoint writes and teardown in the allocation rate. Check first-update component equality and incoming-gradient agreement separately from training drift.

**Profiling limits.** Complete lightweight clocks and selected per-kernel captures answer different questions. The mixed windows miss direct ownership of much of backward. Some compiled nodes in the shape windows still group operations. The hot call counter pass and board samples do not provide continuous DCGM profiling for every kernel, stream and update. The current work does not include a device-wide capture of every update at both crop sizes, every producer stall and checkpoint I/O, or synchronized full-model training across hosts.
