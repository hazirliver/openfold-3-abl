# Concurrent attention library startup on eight H100s

[Job 9727](tpf-parallel-restore.json) created one private build (314.40 s), verified its outputs (0.208 s) and staged a shared local copy (0.177 s). All three pairs used that copy within one job.

Each arm launches eight fresh processes, one per GPU. Both initialize Torch and CUDA. Only the load arm verifies and imports the extensions. The eight import intervals must overlap. All times are in seconds.

| Pair | First | Init wall | Load wall | Slowest check | Slowest import | Stage + wall Δ | Screen cost |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | init | 10.329 | 10.775 | 0.0080 | 0.0262 | +0.623 | 0.623 |
| 2 | load | 10.465 | 11.700 | 0.0076 | 0.0289 | +1.412 | 1.412 |
| 3 | init | 10.623 | 10.657 | 0.0094 | 0.0304 | +0.211 | 0.217 |

Median staging plus wall difference was +0.623 s. For the screening estimate, add the staging cost to the larger of the wall difference and the sum of both slowest component times. 3/3 fit the estimated [20 s budget](stack-build-clock.md) for 200 updates.

Both recorded GPU instruction digests matched the independent [one-GPU build](tpf-build-restore.json). 0/2 complete library files matched across jobs. Any future reuse needs to verify the exact files approved for that build, including the host code.

The original training pair already included verified imports in both arms. These measurements test local contention and process startup. They exclude cross-job storage, build provenance checks across jobs and training. All temporary libraries were discarded.
