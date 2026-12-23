# Analyze saved traces

[Find a recording](../../../docs/research/profiling/h100-20261223/RUNS.md) · [All tools](../)

- **Nsight Systems** — [extract a training window](../profiling/nsys_extract.py) or [aggregate GPU stacks](../profiling/gpu_extract.py). These scripts live with the capture tools.
- **CUPTI** — [activity extractor](cupti_extract.py) and [record format](../profiling/cupti.md).
- **Training and memory** — [timeline](timeline.py), [peak memory](peak.py) and [operation details](details.py).

To work from the public exports alone, [rebuild the reports](../reports/).
