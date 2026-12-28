# Multiplication startup and execution after transfer

[Job 9872](tpf-tri-handoff.json) built two private libraries in 203.47 s and verified them in 0.095 s. Each load arm wrote and synced 4,209,516 bytes to a new unnamed file on the results filesystem. Read time includes staging a fresh local copy and checking the bytes and CUDA instructions.

Each pair compares eight fresh processes starting Torch and CUDA with and without verified imports. All eight imports must overlap. Times are seconds.

| Pair | First | Init wall | Load wall | Slowest check | Slowest import | Read + wall Δ | Screen cost | Write | Read |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | init | 10.921 | 12.673 | 0.0074 | 2.0322 | +1.852 | 2.140 | 0.018 | 0.100 |
| 2 | load | 10.654 | 12.459 | 0.0099 | 2.0828 | +1.907 | 2.194 | 0.015 | 0.102 |
| 3 | load | 11.012 | 12.353 | 0.0089 | 2.1309 | +1.426 | 2.226 | 0.020 | 0.086 |
| 4 | init | 10.600 | 12.531 | 0.0099 | 2.0238 | +2.021 | 2.123 | 0.016 | 0.090 |

Median read plus wall difference was +1.879 s. The screen charges readback and local staging plus the larger of the wall difference and the sum of the slowest check and slowest import. 4/4 fit the estimated 200-update margins of [30 s](tpf-tri-768-clock.md) and [22 s](tpf-tri-seed43-768-clock.md). Including each write, the largest charge was 2.245 s. Remaining time under the smaller margin is +19.755 s.

A separate wave executed both projections on each of 8 H100s using synthetic inputs in both orientations. Against the installed wheel, 32 outputs, 672 saved-state slots (including empty placeholders) and 176 gradients matched bitwise. Each rank also checked inputs and both random number generator states. The backward kernels came from the installed wheel.

Both CUDA instruction hashes matched the independent [9769 build](tpf-tri-restore.json). 0/2 full library hashes matched across builds. Reuse would require a trusted source for the exact files, including host code.

## Estimated return on a reusable build

Remove the estimated prebuild from both historical allocations and charge the trial the largest write-inclusive cost each time. The final column counts identical 200-update launches needed to repay one historical trial build and finish ahead. Warmup and teardown stay fixed. All durations are in seconds.

| Seed | Control | Warm trial | Throughput | Build | Launches |
|---:|---:|---:|---:|---:|---:|
| 42 | 2296 | 2268.25 | +1.22% | 212 | 8 |
| 43 | 2334 | 2314.25 | +0.85% | 214 | 11 |

This extends the [local import test](tpf-tri-restore.md). All pairs used one build. Same-job readback may hit the page cache. The projections exclude the separate execution wave and cross-job verification. The job ran no training and retained no libraries.
