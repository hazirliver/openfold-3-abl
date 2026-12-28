# OpenFold3 observability validation · 25 December 2026

[Experiment guide](../../../../scripts/openbind/profiling/RERUN.md#monitoring-and-automatic-profiling) · [Full 1×8 report](1x8/comparison.md) · [Profiled 2×8 screen](2x8/comparison.md)

Both tests used 384 tokens, the same two native triangle `@torch.compile` decorators and runtime 8399. The full suite compared all six controls with the candidate. The screen compared only native and candidate. Both used the existing audited parent for their rank count. No new optimization was introduced.

| Run | Wall time including profiles and validation | Profile jobs | Checkpoint/seed records | Results |
|---|---:|---|---:|---|
| 1×8 H100, jobs 8856–8866 | 4h 50m 15s | 8863, 8864 | 35 | [Standalone HTML](1x8/comparison.html) · [Rank CSV](1x8/infrastructure.csv) · [Kernels](1x8/kernels.csv) |
| 2×8 H100, jobs 8850–8855 | 1h 36m 41s | 8852, 8853 | 2 | [Standalone HTML](2x8/comparison.html) · [Rank CSV](2x8/infrastructure.csv) · [Kernels](2x8/kernels.csv) |

## What changed in this test

| Layout | Throughput vs native | Native → compiled GPU kJ/update | Mean W/GPU | Memory active | Peak sampled temperature | Selection Δ |
|---|---:|---:|---:|---:|---:|---:|
| 1×8 | +6.21% | 23.90 → 20.51 | 369 → 343 | 38.0% → 31.0% | 68 → 69 °C | +0.00115 |
| 2×8 | +4.93% | 49.09 → 42.39 | 364 → 329 | 37.4% → 28.6% | 71 → 73 °C | −0.00302 |

The example saved 14.18% and 13.65% of GPU board energy per update. Compare within rows because doubling ranks doubles the batch size. No non-idle clock events were sampled in the timed phases. Host power is excluded. A lower memory activity percentage does not establish a change in achieved bandwidth.

The trace replays showed shorter host launch API intervals and more time with NCCL as the only recorded GPU activity. On two nodes the respective changes averaged −880 and +831 ms per update across two sampled ranks. These intervals can overlap. Collective time can reflect waiting for another rank. The next diagnostic would be to compare arrival times across ranks before treating the link as a bottleneck. Each replay covers five interior intervals on one GPU per node, separately from all throughput measurements.

One timing round per layout, four validation targets, five seeds for the full suite and one for the screen are sufficient for a workflow check. The two-node score change needs a larger evaluation before drawing conclusions about quality. Monitoring overhead has not been isolated in a randomized on/off comparison.

## Independent checks

- Reconciled 11,200 single-node and 6,400 two-node rank updates with the original training logs. Recomputed joules from independent endpoint interpolation. The largest discrepancy between sampled mean watts times elapsed time and the cumulative energy counter was 1.71% on one node and 2.32% on two. Both readings come from the same GPUs.
- Recomputed all 30 windows from six original Nsight SQLite exports on CPU workers. The duration sweep matched GPU busy time, total work and EMA wall time. Independent SQL grouping matched each kernel's launch count and clipped time. The raw files stay on the private stage.
- Found that Python markers only covered about two thirds of activity records. Re-extracted complete kernel totals from the same traces, checked every previous measurement field was unchanged and rebuilt the reports. The current launcher includes these totals directly. The initial SQLite checker also exposed a Python 3.14 parameter-binding issue, fixed before the final audits.
- Rejected 11 altered copies including wrong rank, device, counter reset, missing samples, incomplete window, mismatched replay identity and absent kernel data. Each failed a semantic check even after recomputing file hashes. The tests also cover invalid clocks, CPU counter resets and non-finite readings.
- The live tests exercised the cluster instrumentation and original paired launch path. Later changes to validation, complete kernel rankings, file hashes and plots were tested against the saved inputs and on CPU workers. The 2×4 layout, other crop sizes and new candidates were not run in this validation.

To recheck the portable data without cluster access, use Python 3.12 or later with the runner installed in the checkout.

```bash
for layout in 1x8 2x8; do
  dir="docs/research/profiling/observability-20261225/$layout"
  python3 scripts/openbind/profiling/collect.py "$dir"
  python3 scripts/openbind/profiling/verify_observations.py "$dir"
done
```
