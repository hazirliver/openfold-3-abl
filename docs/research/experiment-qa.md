# Experiment readiness review · 25 December 2026

**Ready for exploratory H100 comparisons.** Use a short screen to check that the intended code executes, then run the full comparator suite and confirm close results with alternating order. A 200-update continuation and four validation targets support screening. They cannot establish long-run convergence or quality equivalence.

[Dashboard](profiling/dashboard.html) · [Offline results](hopper.html) · [Historical runner](openfold3-hopper-suite.zip) · [Run guide](../../scripts/openbind/profiling/RERUN.md)

## What the unchanged controls tell us

These eight experiments used an unchanged native candidate. Each row is a single matched round within its own allocation. Throughput is 100 × (native seconds per update / candidate seconds per update − 1). The selection difference is candidate minus native.

| Control | Throughput change | Selection difference | Largest absolute update loss difference |
|---|---:|---:|---:|
| [Original 1×8, crop 384](profiling/control-20261223/comparison.html) | −0.471% | −0.000266 | 0.03698 |
| [1×8, crop 384](profiling/scaling-20261224/1x8-384/comparison.html) | +0.020% | −0.000054 | 0.03407 |
| [1×8, crop 640](profiling/scaling-20261224/1x8-640/comparison.html) | −0.125% | +0.001938 | 0.03971 |
| [1×8, crop 768](profiling/scaling-20261224/1x8-768/comparison.html) | −0.027% | −0.000178 | 0.04792 |
| [2×4, crop 384](profiling/scaling-20261224/2x4-384/comparison.html) | +1.031% | −0.000739 | 0.03039 |
| [2×4, crop 640](profiling/scaling-20261224/2x4-640/comparison.html) | +0.015% | +0.001090 | 0.06294 |
| [2×8, crop 384](profiling/scaling-20261224/2x8-384/comparison.html) | −0.214% | −0.000670 | 0.03231 |
| [2×8, crop 640](profiling/scaling-20261224/2x8-640/comparison.html) | −0.062% | +0.002584 | 0.01446 |

A single apparent 1% win falls within the observed spread. This range pools distinct configurations and is not a confidence interval. For a close decision use `--pairs 3`, review each paired difference, and repeat on the target layout. Compare GPU board energy per update alongside throughput. Validation and traced replays cover round 1. Treat profile timings separately from the clean training windows.

## Independent review

Three reviewers examined runner and staging behavior, training and quality calculations, and dashboard behavior. Fault injection used disposable copies. No training jobs were submitted during this review.

| Finding | Change and retest |
|---|---|
| A missing or malformed CPU audit could pass preflight. | Validate parent step, epoch, world size, completion, seed, replay files, and both audit epochs before staging. Empty audit, malformed parent and wrong crop failed. Read-only checks passed on 1×8, 2×4 and 2×8, including the seed-43 crop-640 parent. Worker names in the two-node check were placeholders. No live allocation or network test was performed. |
| Duplicate job IDs and a falsified maximum loss difference were accepted. | Verify unique positive IDs across training, analysis and profile jobs. Recompute maximum loss differences against native for each round. Both mutations failed. |
| Telemetry could shift by an update or leave a chart blank. | Check the complete rank and phase grid, order, finite measurements and energy totals. Reconcile elapsed boundaries, learning rates and token trajectories. Reject altered training CSVs, step files and trace views. |
| The portable export swept up unrelated CSVs, omitted verification files, and lost history on regeneration. | Restrict measurement filenames and include receipts, figures and history metadata. The clean extraction retained all 13 suites, 71 older job records and two SSH retrieval commands. Legacy references outside the portable archive are labeled. Raw Nsight and SQLite files remain private. |
| Raw links could point to corrupted local files. | Expose local profiles only with matching SHA-256 receipts. Downloaded original files remain separate from the portable ZIP. |

The existing data passed cross-checks covering 78 training runs, 15,600 updates, 17,600 rank-level telemetry rows and 354 saved evaluation receipts. Five suites have the inputs for full offline collector verification. The eight older control suites have reduced receipts. Historical curve checksums were recorded after the review and detect subsequent changes. They cannot establish the original chain of custody.

Chromium exercised 546 arm and tab combinations per dashboard, including cross-suite selections, rank 8, chart export, downloads, search and a 390-pixel viewport. The local and portable dashboards had 686 and 662 working direct links respectively. A fresh extraction passed the five full collector checks. The latest export checks were exercised by regenerating reports from saved measurements. A fresh end-to-end GPU run of this runner revision remains untested.

## Repeat the local checks

These checks apply to the 25 December dashboard before the Hopper follow-ups. From the repository root, use Python 3.12 and Git to work on a temporary copy. See the [campaign checks](../../scripts/openbind/profiling/#verify-the-scorecard) for the later comparisons.

```bash
python3 -B -m unittest scripts.openbind.profiling.test_dashboard
tmp=$(mktemp -d)
for study in control-20261223 scaling-20261224 hypothesis-20261224 observability-20261225; do
  git archive HEAD "docs/research/profiling/$study" | tar -x -C "$tmp" --strip-components=3
done
for plan in "$tmp"/hypothesis-20261224/*/plan.json "$tmp"/observability-20261225/*/plan.json; do
  python3 -B scripts/openbind/profiling/collect.py "${plan%/*}" --dashboard-root "$tmp"
done
python3 -B scripts/openbind/profiling/dashboard.py "$tmp"
```

The initial 25 December environment lacked PyTorch and TurboPairFormer. That review skipped one gradient test and two TurboPairFormer tests. Run these in the qualified GPU environment when changing numerical kernels. For new work, retain the runner ZIP alongside the collected source patch, plan and measurement receipts.
