# Run and trace training

**[Start with the S02 walkthrough](RERUN.md)** to compare a code change with the original native implementation on eight H100s.

| Order | File | What happens |
|---|---|---|
| 1 | [rerun.py](rerun.py) | Snapshot the two versions and prepare the experiment. |
| 2 | [run_pair.sh](run_pair.sh) | Schedule timing runs, traces and analysis in order. |
| 3 | [launch.sh](launch.sh) | Turn [pilot.sbatch](../pilot.sbatch) into a job file and submit it. |
| 4 | [rank.sh](rank.sh) | Start GPU telemetry and Nsight Systems on the selected process. |
| 5 | [trace_rank.py](trace_rank.py) | Start and stop capture at the selected training updates. |
| 6 | [compare_runs.py](compare_runs.py) | Check that the workloads match and write the comparison. |

[Find an existing trace](../../../docs/research/profiling/h100-20261223/RUNS.md) · [Rebuild reports from saved data](../reports/) · [All tools](../)
