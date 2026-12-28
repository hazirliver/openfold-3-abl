# Attention replay at 768 tokens on eight H100s

**Defer a clean pair.** Require at least 100 ms saved in Pairformer plus backward against both controls (combined ≤6,575.65 ms). Backward and total time excluding input wait and gradient sync must each improve.

Current-stream means in ms per rank and update, steps 221–244. The saving compares each control’s combined time with 9672.

| Run | Pairformer | Backward | Combined | Saved | Excl. wait, sync | All | GPU active | Mean W/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [9333 synchronous](stack-compile-768-phases.json) | 1,770.09 | 4,905.56 | 6,675.65 | +94.62 | 9,204.19 | 10,262.57 | 89.5% | 491 |
| [9349 delivery](stack-compile-768-phases-receiver.json) | 1,774.02 | 4,906.18 | 6,680.21 | +99.18 | 9,205.28 | 9,900.06 | 91.1% | 504 |
| [9665 guard](tpf-slot-60-window.json) | 1,772.11 | 5,007.68 | 6,779.80 | — | 9,361.22 | 10,416.50 | 88.1% | 484 |
| [9672 restore](tpf-slot-60-skip.json) | 1,784.35 | 4,796.68 | 6,581.03 | — | 9,053.26 | 10,107.23 | 89.4% | 484 |

GPU activity includes collective waits.
9665 retained the outputs and ran the original replay with extra checks.
Its combined time exceeded 9333 by 104.15 ms.
Across 44 updates, 9672 restored 21,120 slots
with 63,360 device copies and no retries or OOMs.
Minimum sampled free memory was 9.582 GiB against an 8 GiB guard.

[9434](tpf-replay-cache-768.json) projects 111.05 ms for 60 fully exposed replays
(scaled paired IQR 108.99–113.80 ms), leaving 11.05 ms
for extra overhead. The replay already charges the three restored buffers,
checkpointing, a common output clone and backward. First forwards and recycles
still run. The projection assumes no overlap and excludes host spill.

Six stock-optimizer delivery controls ranged from 9.87339
to 9.92356 s/update (spread 50.17 ms).
At their median, 100 ms would mean +1.02% throughput and
18 seconds saved over 180 timed updates. These profiles
cannot establish end-to-end gains. A clean comparison needs the same GPUs,
stock optimizer and background delivery on both arms.
