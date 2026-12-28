# OpenBind training and profiling

[Benchmark results](../../docs/research/) · [Runner index](profiling/) · [Experiment walkthrough](profiling/RERUN.md) · [Published findings](../../docs/research/profiling/h100-20261223/) · [Run catalogue](../../docs/research/profiling/h100-20261223/RUNS.md)

| Directory | Use it to |
|---|---|
| [profiling](profiling/) | Launch experiments, collect Nsight traces and compare the two versions. |
| [analysis](analysis/) | Extract timings, GPU activity and memory measurements from existing traces. |
| [counters](counters/) | Replay individual GPU operations with Nsight Compute. |
| [reports](reports/) | Regenerate charts, the offline explorer and the searchable catalogue. |

The files here run training. [pilot.sbatch](pilot.sbatch) requests the GPUs and starts one [training process](pilot_rank.py) per GPU. [metrics.py](metrics.py) records each update and [summarize.py](summarize.py) compares runs.
