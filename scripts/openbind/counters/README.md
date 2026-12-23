# GPU hardware counters

[Read the findings](../../../docs/research/profiling/h100-20261223/reports/ncu.md) · [Download the measurements](../../../docs/research/profiling/h100-20261223/exports/counters.csv) · [All tools](../)

[replay.sbatch](replay.sbatch) uses [isolate.py](isolate.py) to replay one captured operation on a GPU. [counters.py](counters.py) checks the captured launches against the training trace. Replay requires private tensors and the staged runtime.

For a full training timeline, use the [Nsight Systems walkthrough](../profiling/RERUN.md).
