# H100 training activity and board power

## Clean updates 221–400

Each row covers all GPUs in one run. GPU activity and mean watts use time-weighted averages per rank, then equal weight per rank. The 95th percentile and peak use pooled readings sampled about every two seconds. Brief peaks can fall between readings.

| Nodes × GPUs · crop | Arm · round | GPU active | Mean W | P95 W | Peak W | 100% active / samples | Below 200 W at 100% | ≥500 W at 100% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1×8 · 384 | Native · 1 | 82.9% | 368.7 | 545.0 | 563.9 | 3,605 / 5,747 | 21.2% | 45.7% |
| 1×8 · 384 | Triton · 1 | 81.9% | 307.2 | 508.6 | 536.4 | 3,301 / 5,304 | 36.6% | 12.5% |
| 1×8 · 384 | cuEq · 1 | 78.9% | 276.0 | 516.5 | 548.1 | 2,869 / 5,137 | 53.4% | 16.1% |
| 1×8 · 384 | TPF attention · 1 | 80.2% | 307.9 | 534.0 | 559.5 | 3,170 / 5,251 | 39.4% | 25.4% |
| 1×8 · 384 | TPF multiply · 1 | 83.0% | 352.9 | 559.1 | 576.6 | 3,473 / 5,479 | 29.5% | 40.2% |
| 1×8 · 384 | TPF both · 1 | 78.5% | 273.3 | 524.5 | 558.1 | 2,872 / 5,184 | 55.8% | 17.2% |
| 1×8 · 384 | torch.compile · 1 | 83.3% | 342.6 | 572.4 | 623.2 | 3,406 / 5,415 | 36.8% | 36.4% |
| 2×8 · 384 | Native · 1 | 85.5% | 363.9 | 548.0 | 582.2 | 8,019 / 12,048 | 26.3% | 43.7% |
| 2×8 · 384 | torch.compile · 1 | 83.6% | 329.3 | 575.2 | 639.8 | 7,438 / 11,497 | 40.8% | 33.1% |

The last two columns divide by the number of samples reporting exactly 100% GPU activity. The power bands describe the readings and carry no pass threshold. GPU activity indicates kernel execution. The readings alone cannot distinguish math from collective waits or reveal Tensor Core throughput. Power and activity sensors can use different averaging windows.

## Separate Nsight replays

Each row covers five EMA-to-EMA intervals at updates 233–237 on one GPU per node in the first round. Times are mean milliseconds per update. The percentages divide total recorded time in each category by total wall time.

| Nodes × GPUs · crop | Arm | Rank | Wall ms | Idle ms | Input during idle ms | NCCL alone ms | Busy | Busy excluding NCCL alone |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1×8 · 384 | Native | 0 | 8202 | 2924 | 920 | 10 | 64.4% | 64.2% |
| 1×8 · 384 | torch.compile | 0 | 7630 | 3366 | 1112 | 218 | 55.9% | 53.0% |
| 2×8 · 384 | Native | 0 | 7936 | 2100 | 67 | 750 | 73.5% | 64.1% |
| 2×8 · 384 | Native | 8 | 7932 | 2683 | 538 | 49 | 66.2% | 65.6% |
| 2×8 · 384 | torch.compile | 0 | 7879 | 2214 | 72 | 1805 | 71.9% | 49.0% |
| 2×8 · 384 | torch.compile | 8 | 7872 | 3235 | 969 | 656 | 58.9% | 50.6% |

Busy time counts overlapping device intervals once. The last column removes only intervals where NCCL was the sole recorded activity. It retains copies, fills, recomputation and work concurrent with NCCL. Idle means the trace recorded no GPU activity. Input during idle is a subset of that interval.

These replays have instrumentation overhead and sample only the listed ranks. Use all-rank arrival times to distinguish peer waits from transport costs. Compare throughput in the clean matched runs, never by subtracting these intervals from training time.

## Reproduce the baseline

The [one-node suite](observability-20261225/1x8/comparison.md) and [two-node screen](observability-20261225/2x8/comparison.md) used global batches of eight and sixteen respectively. Only native and compiled training have paired traces here. The next hardware comparison should profile the cuEq and TurboPairFormer paths on matched inputs.

Run `python3 -B scripts/openbind/profiling/hopper_report.py` from the repository root. Pass collected suite directories as arguments to inspect other runs. The generator verifies the saved observation hashes and checks the step and trace accounting offline.
