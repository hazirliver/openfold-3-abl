# 384-token loss compilation and the startup budget

## Measured controls

Jobs [9528](zip-wide-12-suffix-gc.json) and [9569](zip-wide-12-suffix-gc-reverse.json)
kept 16 blocks with depth 12, background delivery and scheduled collections.
They took 3.9016 and 3.8946 s/update on eight H100s.
The first 20 updates took 100.78 and 101.47 s.
The [allocations](scorecard-allocations.json) lasted
1037 and 1034 s.

## Linear screen for 1% more throughput

The longer run requires 1037 / 101 = 10.267 s saved.
The lowest [projected saving](zip-wide-12-suffix-phase-size.json)
for job 9595 is 100.280 ms/update
(probe 9240, τ = 0).
This includes loss reuse. Extrapolating to 180 timed updates gives
18.050 s with zero warmup credit. **Extra cost may total at most
7.783 s** under this model, or 5.793 s
if each allocation clock moves one second against the trial.

## Queue sensitivity

Job 9595 supplies gradient sync entries and delivery offsets on steps 221–329.
Savings scale with the square of atom length from S06. Valid token counts
match by step and rank, but draw identity is assumed.
Start each of 109 rotations with zero lead. Repeat whole updates cyclically
to 180, carrying the lead across wraps and reselecting the last rank each step.
At τ = 0 readiness stays fixed. At τ = 1 it advances with the trainer.
Late deliveries at steps 260, 261, 264 can erase earlier savings.

| τ | Start at 221, s | Min s | Median s | Max s | Below 1% even with free startup |
|---|---:|---:|---:|---:|---:|
| 0 | 5.168 | 0.016 | 6.988 | 14.031 | 78/109 |
| 0.5 | 6.678 | 1.531 | 8.942 | 16.527 | 65/109 |
| 1 | 29.053 | 27.704 | 28.691 | 29.638 | 0/109 |

These are hypothetical final leads, conditional on unchanged work elsewhere.
The rotations share data and cannot estimate probabilities or recover steps 330–400.

## What to charge

[9418 and 9419](job-overhead-9418-9419.json) had 22–23 s
after runtime setup before rank launch and roughly 99–100 s
from launch to the first epoch. Those jobs used different delivery settings.
[9474](compile-restart-4401.json) took 69.49–73.23 s
per cold synthetic process, including checks.
The [first-call excess](loss-compile-14388.json)
of 58.60 s is a separate calibration.
Neither measures ahead-of-time artifact transfer.

Time an isolated producer alongside setup. Count exposed build and publication,
contention, verification, load through the last rank and first-use delays once.
Include all warmup, checkpoint and verification time in the matched allocation.
Only that comparison can establish the gain.
