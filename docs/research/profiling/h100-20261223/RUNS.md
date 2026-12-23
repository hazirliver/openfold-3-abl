# Which run should I open?

**Start with S01** for the GPU timeline, **M01** to compare all eight processes, or **A1** for training speed without profiling.

[Download the searchable catalogue](visuals/RUNS.html) · [Interactive profiles](visuals/H100-offline.zip) · [All reports](index.md)

Save RUNS.html and open it in a browser. Search by ID, filename, profiler or token limit. The catalogue covers 51 experiments. The [job ledger](run-index.csv) also lists setup, retries and analysis jobs.

## Decode S01-cueq-384

The S identifies a training trace from Nsight Systems. 01 identifies the capture. The number is independent of GPU rank, update and speed. The middle label gives the GPU implementation. The final number is the maximum molecular tokens per example on each GPU.

Native is the standard model implementation. Triton changes triangle attention. NVIDIA cuEquivariance (cuEq) also changes triangle multiplication. Each training update combines eight examples and changes the weights once. Numbering continues from checkpoint 200. After 20 warm-ups, 236 and 237 are the 16th and 17th timed updates.

[Repeat a run with your code](../../../../scripts/openbind/profiling/RERUN.md) · [See the Slurm template](../../../../scripts/openbind/pilot.sbatch)

### Seven recordings in the private nsys/ folder

| ID | Open in Nsight Systems | Updates | Rank | Purpose |
|---|---|---|---|---|
| [S01](results/S01.md) | `S01-cueq-384.nsys-rep` | 233–237 | 0 | Start here. Compare the slow and fast neighboring updates 236 and 237. |
| [S02](results/S02.md) | `S02-native-384.nsys-rep` | 233–237 | 0 | Compare stock OpenFold3 with S01 at the same crop size. |
| [S03](results/S03.md) | `S03-triton-384.nsys-rep` | 233–237 | 0 | Compare Triton attention with native (S02) and cuEq (S01). |
| [S04](results/S04.md) | `S04-cueq-640.nsys-rep` | 233–237 | 0 | Compare the middle crop size with S01 and S05. |
| [S05](results/S05.md) | `S05-cueq-768.nsys-rep` | 233–237 | 0 | Inspect the largest crop. Compare with S04 for the cost of moving from 640 to 768. |
| [S06](results/S06.md) | `S06-cueq-384-later.nsys-rep` | 320–323 | 0 | Check whether the same input stalls recur later in training. Compare with S01. |
| [S07](results/S07.md) | `S07-cueq-384-rank1.nsys-rep` | 233–237 | 1 | Follow a second GPU process. This is a separate restart, so clocks cannot be aligned with S01. |

Use S01–S03 to compare code at a fixed input size. Use S01, S04 and S05 to compare input sizes with fixed code. The table gives analyzed intervals. The recorder includes surrounding updates, which explains the wider bounds in the ledger.

S01 finished recording before the audit failed to resolve a file path. The repeat audit passed all 352 observed crops. The trace is usable.

### Why are there several entries for one run?

- Open `S01-cueq-384.nsys-rep` in NVIDIA Nsight Systems for the interactive timeline. Its `.sqlite` sibling holds the same recording for SQL queries.
- `S01-cueq-384/` holds the capture configuration, job log and per-rank timing logs. `rank-0/` is the first of eight training processes.
- `S01-run/` holds the training application's metrics and dispatch records. The trailing number inside identifies the scheduler job. Both folders belong to S01.
- `exports/` contains analysis summaries. `isolated-replays/N02/` holds timings of individual operations from case K02. `smoke/` and `preflight/` contain setup checks.
- S06 and S07 both have folders ending in `cueq-384/`. The extra filename labels `later` and `rank1` apply to their report and SQLite files.

## The other run families

| Question | Open | Archive folder |
|---|---|---|
| How fast was training? | [A1–C3](reports/controls.md) compare implementations. D1–F2 compare sizes. The letter identifies matched GPUs and the digit gives launch order. | `controls/` |
| Which process arrived late? | [M01](results/M01.md) follows all eight processes. [H01](results/H01.md) measures CPU time. | `markers/`, `host-timing/` |
| What was the CPU doing? | [P01](results/P01.md) samples the trainer and loader. [I01](results/I01.md) profiles Python input preparation. | `perf/`, `cprofile/` |
| What if data were already prepared? | [R01 and R02](results/R01-R02.md) compare regular and prepared batches. | `input-replay/` |
| Which operation launched the kernel? | [T01](results/T01.md) traces training. [T02](results/T02.md) replays two operations. [U01](results/U01.md) records CUDA activity. | `pytorch/`, `cupti/` |
| What uses GPU memory? | [L01–L04](reports/memory.md) record allocator snapshots. | `memory/` |
| What limits a kernel? | [K01–K08 and N01–N08](reports/cases.md) link saved inputs to hardware counters. | `kernel-inputs/`, `ncu/` |

**Numbers match only for the K and N pairs.** For example, K02 captured cuEq inputs at 768 tokens. N02 replayed those inputs on one GPU. S02 is a separate native training trace at 384 tokens.

Paths are relative to the private study archive. GitHub hosts the sanitized reports. The raw recordings require archive access. A partial verification covers the recorded portion of a deliberately shortened run. [Audit notes](reports/evidence.md)
