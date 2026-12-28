# Run and trace OpenFold3 training

For the December 28 follow-up, see the [matched measurements](../../../docs/research/hopper-execution.md), [offline checks](../../../docs/research/hopper-execution.md#offline-checks) and [pinned replay setup](../../../docs/research/hopper-execution.md#reproduction). The historical ZIP alone predates the new experiments.

[Campaign review](../../../docs/research/hopper-review-20261228.md) · [Results and figures](../../../docs/research/) · [Full run guide](RERUN.md) · [Historical S02 walkthrough](RERUN.md#optional-paired-nsight-traces)

## Verify the scorecard

From the repository root with Python 3.12, check the 43 timing comparisons, power readings and checkpoint summaries. These checks run on CPU, use saved measurements and require no cluster access.

```bash
python3 -BS -m scripts.openbind.profiling.hopper_scorecard |
  cmp - docs/research/profiling/hopper-20261225/scorecard.html
python3 -B -m unittest scripts.openbind.profiling.test_hopper_scorecard \
  scripts.openbind.profiling.test_scorecard_allocations \
  scripts.openbind.profiling.test_dashboard \
  scripts.openbind.profiling.test_dashboard_power \
  scripts.openbind.profiling.test_dashboard_seeds \
  scripts.openbind.profiling.test_rerun \
  scripts.openbind.profiling.test_nsys_extract
```

The [scorecard generator](hopper_scorecard.py) reads the JSON receipts beside [the scorecard](../../../docs/research/profiling/hopper-20261225/scorecard.html). The dashboard supports two collections. [The original study](../../../docs/research/profiling/dashboard.html) covers controls, scaling and compilation. [The Hopper dashboard](../../../docs/research/profiling/hopper-20261225/dashboard.html) covers 27 follow-up comparisons. Later experiments appear in the scorecard and [run log](../../../docs/research/hopper-plan.md).

## Replay the pinned campaign

Some tests check the exact Git revision, source files and helper hashes used for the measurements. The [historical suite](../../../docs/research/openfold3-hopper-suite.zip) contains those files and selected evidence. Use a fresh checkout of the base commit for these tests. The following commands prepare a temporary clone and run local checks with simulated scheduling. They leave the current checkout untouched.

```bash
set -eu
study="$PWD/docs/research/openfold3-hopper-suite.zip"
tmp=$(mktemp -d)
git clone -q --no-hardlinks --no-checkout . "$tmp/replay"
(
  cd "$tmp/replay"
  git checkout -q --detach 3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569
  python3 -B -m zipfile -e "$study" .
  sha256sum --quiet --check openfold3-suite.sha256
  python3 -B scripts/openbind/profiling/bundle.py "$tmp/rebuilt.zip"
  cmp "$study" "$tmp/rebuilt.zip"
  python3 -B -m unittest scripts.openbind.profiling.test_tpf_progress \
    scripts.openbind.profiling.test_adds16_launch
)
```

The branch retains a preflight for optional historical capture modes and a test for missing private helpers. The archived launcher predates that preflight. Use the archive for reproducing the measured sources. The archive excludes private inputs, raw traces, authentication and checkpoints. Live continuations require a separately prepared stage, replay states, an authorized allocation and the pinned training environment. See [Quick start](RERUN.md#quick-start).

## Find the experiment

| Area | Evidence | Implementation and checks |
|---|---|---|
| Inputs and timing | [Prefetch comparison](../../../docs/research/profiling/hopper-20261225/prefetch-8-1x8-analysis.md) | [Candidate patch](../../../docs/research/profiling/hopper-20261225/prefetch-8-1x8/candidate.patch) · [Timing blocks](paired_blocks.py) |
| GPU utilization | [Activity by phase](../../../docs/research/profiling/hopper-20261225/stack-compile-768-phases-receiver.md) | [Phase clock](phase_clock.py) · [GPU observations](observations.py) |
| Diffusion | [Attention fusion](../../../docs/research/profiling/hopper-20261225/stack16-adds-768-transfer.md) · [Rollout](../../../docs/research/profiling/hopper-20261225/sampler-768-clock.md) | [Numerical checks](RERUN.md#check-ordered-fp32-additions) · [Sampler clock](sampler_clock.py) |
| Optimizer | [Two-seed report](../../../docs/research/profiling/hopper-20261225/index-optimizer-seeds-768.md) | [Matched timing](RERUN.md#time-optimizer-batching-with-indexing-and-fusion) · [Report reader](index_optimizer_seed_report.py) |
| TurboPairFormer | [Single-operation and training comparisons](../../../docs/research/profiling/hopper-20261225/tpf-progress.md) | [Concurrent builds](RERUN.md#time-concurrent-compilation-through-200-training-updates) · [Progress reader](tpf_progress.py) |
| Combined replay | [40-draw check](../../../docs/research/profiling/hopper-20261225/tpf-optimizer-768-prefix.json) | [Checks and limits](RERUN.md#rehearse-the-hopper-kernels-with-indexed-inputs-fusion-and-optimizer-batching) |

## From a change to a comparison

Start with [a local rehearsal](RERUN.md#test-a-hypothesis). The table follows the order of a submitted comparison. The [full guide](RERUN.md) documents the separate checks, submissions and evidence readers.

| Order | File | What happens |
|---|---|---|
| 1 | [rerun.py](rerun.py) | Snapshot the two versions and prepare the experiment. |
| 2 | [run_pair.sh](run_pair.sh) | Schedule timing runs, traces and analysis in order. |
| 3 | [launch.sh](launch.sh) | Turn [pilot.sbatch](../pilot.sbatch) into a job file and submit it. |
| 4 | [rank.sh](rank.sh) | Start GPU telemetry and Nsight Systems on the selected process. |
| 5 | [trace_rank.py](trace_rank.py) | Start and stop capture at the selected training updates. |
| 6 | [compare_runs.py](compare_runs.py) | Check that the workloads match and write the comparison. |

[Find an existing trace](../../../docs/research/profiling/h100-20261223/RUNS.md) · [Rebuild reports from saved data](../reports/) · [All tools](../)
