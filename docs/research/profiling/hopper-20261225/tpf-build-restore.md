# Local startup of the two attention kernels

[Job 9713](tpf-build-restore.json) ran one cold build and five restores within a single allocation on one H100. Each restore used a new local directory and a new Python process. The 5.17 MiB payload included two private extensions and their manifest. Each copy matched all three file hashes and the prior CUDA instructions.

The cold process took 314.89 s. The parent then spent 0.178 s verifying the originals. Both costs were paid once in this test.

| Trial | Stage and check (s) | Fresh process (s) | Torch and GPU (s) | Extra hash check (s) | Verified import (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 0.1752 | 3.6500 | 2.6959 | 0.0077 | 0.0205 |
| 2 | 0.1836 | 3.6746 | 2.6914 | 0.0077 | 0.0206 |
| 3 | 0.1930 | 3.7157 | 2.7428 | 0.0078 | 0.0254 |
| 4 | 0.2036 | 3.7395 | 2.7779 | 0.0079 | 0.0211 |
| 5 | 0.1664 | 3.7034 | 2.7086 | 0.0083 | 0.0217 |

The last three columns are inside the fresh process. It also includes interpreter startup and shutdown. Training already paid for rank initialization and verified imports in [both jobs](stack-build-clock.md).

Median local staging was 0.1836 s and the maximum was 0.2036 s. Including the extra rank hash check, 5/5 trials fit the estimated 20 s margin for 200 updates. The margin assumes both builds are removed and all other costs are unchanged. It excludes any cost of establishing a trusted source between jobs.

These timings cover a local copy with warm filesystem caches. They do not measure concurrent rank launches, shared storage, or training throughput. All generated libraries were discarded.
