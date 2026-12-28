# Starting the multiplication extensions on eight H100s

[Job 9769](tpf-tri-restore.json) built two private extensions in 199.84 s, verified them in 0.079 s and staged one shared local copy in 0.149 s. The CUDA instruction digests matched the [independent builds](tpf-tri-build-768.json).

An untimed check verified eight device identities before compilation. Each timed arm initializes Torch and CUDA in eight fresh processes. Only the load arm checks and imports the shared files. It also rechecks the compiled instructions on every rank. All eight import intervals must overlap. Times are seconds.

| Pair | First | Init wall | Load wall | Slowest check | Slowest import | Stage + wall Δ | Screen cost |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | init | 10.605 | 12.914 | 0.0105 | 2.0684 | +2.457 | 2.457 |
| 2 | load | 10.393 | 12.387 | 0.0091 | 2.0325 | +2.142 | 2.190 |
| 3 | init | 10.601 | 12.485 | 0.0082 | 2.0724 | +2.033 | 2.229 |

The median wall difference including staging was +2.142 s. The screen charges staging plus the larger of the wall difference or the sum of the slowest check and slowest import. 3/3 were below both estimated 200-update margins of [30 s](tpf-tri-768-clock.md) and [22 s](tpf-tri-seed43-768-clock.md).

This test covered local file staging and import within one allocation. It excluded cross-job trust, file transfer, kernel execution and training. The job discarded its temporary libraries.
